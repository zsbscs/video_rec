"""Unified protocol comparison for IBCF vs Hybrid reranker.

Protocol:
- fixed sampled users
- per user: 1 positive + N random negatives
- no target injection
- evaluate HR@K / NDCG@K on identical candidate sets
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recsys.checkpoint import load_din_weights, temporal_din_weights_path
from recsys.config import TrainConfig
from recsys.hybrid_data import build_train_val_test, load_hybrid_corpus
from recsys.item_cf import _fit_sparse_cooccurrence, score_candidates_ibcf
from recsys.temporal_din import TemporalDIN, rerank_with_temporal_din


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _sample_eval_rows(rows, n_users: int, rng: random.Random):
    if n_users <= 0 or len(rows) <= n_users:
        return rows
    return rng.sample(rows, n_users)


def _build_candidate_cache(rows, n_items: int, num_neg: int, rng: random.Random):
    cache: list[tuple[int, list[int], list[int], list[int], int]] = []
    for uid, hist, tgt in rows:
        hist_items = [x[0] for x in hist]
        hist_ts = [x[1] for x in hist]
        target_item, target_ts = tgt
        current_ts = int(hist_ts[-1]) if hist_ts else int(target_ts)
        seen = set(hist_items + [target_item])
        negs: list[int] = []
        while len(negs) < num_neg:
            x = rng.randint(1, n_items)
            if x not in seen:
                negs.append(x)
        cands = [target_item] + negs
        cache.append((uid, hist_items, hist_ts, cands, current_ts))
    return cache


def _metrics_from_ranked(target_item: int, ranked_topk: list[int]) -> tuple[float, float]:
    if target_item in ranked_topk:
        rank = ranked_topk.index(target_item) + 1
        return 1.0, float(1.0 / np.log2(rank + 1))
    return 0.0, 0.0


def evaluate_ibcf_on_candidates(cache, train_histories, topk: int):
    co, deg = _fit_sparse_cooccurrence(train_histories)
    hit, ndcg = 0.0, 0.0
    n = len(cache)
    for _uid, hist_items, _hist_ts, cands, _target_ts in cache:
        target_item = cands[0]
        scores = score_candidates_ibcf(hist_items, cands, co, deg)
        order = np.argsort(-scores)
        top_items = [cands[i] for i in order[:topk]]
        h, d = _metrics_from_ranked(target_item, top_items)
        hit += h
        ndcg += d
    return hit / n, ndcg / n


def evaluate_hybrid_reranker_on_candidates(cache, model: TemporalDIN, max_len: int, device: str, topk: int):
    hit, ndcg = 0.0, 0.0
    n = len(cache)
    for _uid, hist_items, hist_ts, cands, current_ts in cache:
        target_item = cands[0]
        ranked, _scores = rerank_with_temporal_din(model, hist_items, hist_ts, cands, current_ts, max_len, device)
        top_items = ranked[:topk]
        h, d = _metrics_from_ranked(target_item, top_items)
        hit += h
        ndcg += d
    return hit / n, ndcg / n


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified IBCF vs Hybrid evaluation")
    parser.add_argument("--subsample-users", type=int, default=2000, metavar="N")
    parser.add_argument("--num-neg-eval", type=int, default=100, metavar="N")
    parser.add_argument("--topk", type=int, default=10, metavar="K")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = TrainConfig()
    cfg.seed = args.seed
    cfg.topk = args.topk
    cfg.num_neg_eval = args.num_neg_eval
    cfg.eval_subsample_users = args.subsample_users

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    device = _device()

    corpus = load_hybrid_corpus(cfg)
    train_rows, val_rows, test_rows = build_train_val_test(corpus)
    print(
        f"[UnifiedCompare] users={corpus.n_users}, items={corpus.n_items}, "
        f"train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}",
        flush=True,
    )

    vr = _sample_eval_rows(val_rows, cfg.eval_subsample_users, rng)
    tr = _sample_eval_rows(test_rows, cfg.eval_subsample_users, rng)

    val_cache = _build_candidate_cache(vr, corpus.n_items, cfg.num_neg_eval, rng)
    test_cache = _build_candidate_cache(tr, corpus.n_items, cfg.num_neg_eval, rng)

    val_histories = [[x[0] for x in hist] for _uid, hist, _tgt in val_rows]
    test_histories = [[x[0] for x in hist] for _uid, hist, _tgt in test_rows]

    ibcf_val = evaluate_ibcf_on_candidates(val_cache, val_histories, cfg.topk)
    ibcf_test = evaluate_ibcf_on_candidates(test_cache, test_histories, cfg.topk)

    din_ckpt = temporal_din_weights_path(cfg)
    model = TemporalDIN(cfg, corpus).to(device)
    load_din_weights(model, din_ckpt)
    hyb_val = evaluate_hybrid_reranker_on_candidates(val_cache, model, cfg.max_len, device, cfg.topk)
    hyb_test = evaluate_hybrid_reranker_on_candidates(test_cache, model, cfg.max_len, device, cfg.topk)

    print("\n[UnifiedCompare] protocol: one_pos_plus_sampled_negs_no_inject", flush=True)
    print(
        f"[UnifiedCompare][IBCF] Val HR@{cfg.topk}={ibcf_val[0]:.4f} NDCG@{cfg.topk}={ibcf_val[1]:.4f} | "
        f"Test HR@{cfg.topk}={ibcf_test[0]:.4f} NDCG@{cfg.topk}={ibcf_test[1]:.4f}",
        flush=True,
    )
    print(
        f"[UnifiedCompare][Hybrid-TemporalDIN] Val HR@{cfg.topk}={hyb_val[0]:.4f} NDCG@{cfg.topk}={hyb_val[1]:.4f} | "
        f"Test HR@{cfg.topk}={hyb_test[0]:.4f} NDCG@{cfg.topk}={hyb_test[1]:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
