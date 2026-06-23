"""Unified ranking comparison across IBCF / TwoTower / Fusion / TemporalDIN.

Supported protocols:
1) sampled (legacy):
   - sampled users
   - per user: 1 positive + N sampled random negatives
2) shared_candidates (fairer default):
   - build a shared candidate pool per user from TwoTower-recall and IBCF-recall
   - evaluate all models on the same candidate set
   - optional target injection controls whether recall miss is reflected in ranking score
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recsys.checkpoint import load_din_weights, temporal_din_weights_path, two_tower_weights_path
from recsys.config import TrainConfig
from recsys.hybrid_data import build_train_val_test, load_hybrid_corpus
from recsys.item_cf import _fit_sparse_cooccurrence, score_candidates_ibcf
from recsys.temporal_din import TemporalDIN, rerank_with_temporal_din
from recsys.two_tower import TwoTower, recall_candidates


def _sample_eval_rows(rows, n_users: int, rng: random.Random):
    if n_users <= 0 or len(rows) <= n_users:
        return rows
    return rng.sample(rows, n_users)


def _build_candidate_cache_sampled(rows, n_items: int, num_neg: int, rng: random.Random):
    cache = []
    for uid, hist, tgt in rows:
        hist_items = [x[0] for x in hist]
        hist_ts = [x[1] for x in hist]
        target_item, target_ts = tgt
        current_ts = int(hist_ts[-1]) if hist_ts else int(target_ts)
        seen = set(hist_items + [target_item])
        negs = []
        while len(negs) < num_neg:
            x = rng.randint(1, n_items)
            if x not in seen:
                negs.append(x)
        cands = [target_item] + negs
        cache.append((uid, hist_items, hist_ts, target_item, current_ts, cands))
    return cache


def _ibcf_recall_topn(hist_items: list[int], co, deg, topn: int) -> list[int]:
    seen = set(int(x) for x in hist_items)
    pool = []
    for it in seen:
        row = co.get(int(it), {})
        for j in row.keys():
            if int(j) not in seen:
                pool.append(int(j))
    if not pool:
        return []
    uniq = list(set(pool))
    s = score_candidates_ibcf(hist_items, uniq, co, deg)
    order = np.argsort(-s)
    return [uniq[i] for i in order[:topn]]


def _shared_pool_from_tt_ibcf(tt: list[int], ib: list[int], topn: int) -> list[int]:
    rt = {int(x): i + 1 for i, x in enumerate(tt)}
    ri = {int(x): i + 1 for i, x in enumerate(ib)}
    merged = list(dict.fromkeys([int(x) for x in tt] + [int(x) for x in ib]))
    scored = []
    for x in merged:
        st = 1.0 / float(rt[x]) if x in rt else 0.0
        si = 1.0 / float(ri[x]) if x in ri else 0.0
        scored.append((st + si, x))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [x for _s, x in scored[:topn]]


def _build_candidate_cache_shared(
    rows,
    tt_model: TwoTower,
    co,
    deg,
    recall_topn: int,
    candidate_topn: int,
    inject_target: bool,
    device: str,
    cfg: TrainConfig,
):
    cache = []
    for uid, hist, tgt in rows:
        hist_items = [x[0] for x in hist]
        hist_ts = [x[1] for x in hist]
        target_item, target_ts = tgt
        current_ts = int(hist_ts[-1]) if hist_ts else int(target_ts)
        seen = set(int(x) for x in hist_items)

        tt = recall_candidates(tt_model, uid, hist_items, max(10, recall_topn), device, cfg)
        tt = [int(x) for x in tt if int(x) not in seen]
        ib = _ibcf_recall_topn(hist_items, co, deg, max(10, recall_topn))
        cand = _shared_pool_from_tt_ibcf(tt, ib, max(1, candidate_topn))

        if inject_target and int(target_item) not in set(cand):
            cand = [int(target_item)] + cand
        if int(target_item) in set(cand):
            cand = [int(target_item)] + [int(x) for x in cand if int(x) != int(target_item)]

        cache.append((uid, hist_items, hist_ts, int(target_item), current_ts, cand[: max(1, candidate_topn)]))
    return cache


def _hr_ndcg(target_item: int, ranked: list[int], topk: int):
    top = ranked[:topk]
    if target_item in top:
        r = top.index(target_item) + 1
        return 1.0, float(1.0 / np.log2(r + 1))
    return 0.0, 0.0


def _rank_ibcf(hist_items, cands, co, deg):
    scores = score_candidates_ibcf(hist_items, cands, co, deg)
    order = np.argsort(-scores)
    return [cands[i] for i in order.tolist()]


def _rank_two_tower(uid, hist_items, cands, model, device, cfg):
    rec = recall_candidates(model, uid, hist_items, max(len(cands), cfg.topk), device, cfg)
    rank_map = {int(it): i for i, it in enumerate(rec)}
    fallback = len(rank_map) + 10_000
    ranked = sorted(cands, key=lambda x: rank_map.get(int(x), fallback + int(x)))
    return ranked


def _rank_fusion(uid, hist_items, cands, model, device, cfg, co, deg, alpha: float):
    rec = recall_candidates(model, uid, hist_items, max(len(cands), cfg.topk), device, cfg)
    tt_rank = {int(it): i + 1 for i, it in enumerate(rec)}
    ib_scores = score_candidates_ibcf(hist_items, cands, co, deg).astype(np.float32)
    ib_min = float(np.min(ib_scores))
    ib_max = float(np.max(ib_scores))
    if ib_max - ib_min < 1e-8:
        ib_norm = np.full_like(ib_scores, 0.5, dtype=np.float32)
    else:
        ib_norm = (ib_scores - ib_min) / (ib_max - ib_min)
    scored = []
    for idx, it in enumerate(cands):
        st = 1.0 / float(tt_rank.get(int(it), 10_000))
        si = float(ib_norm[idx])
        s = alpha * st + (1.0 - alpha) * si
        scored.append((s, int(it)))
    scored.sort(reverse=True)
    return [it for _s, it in scored]


def evaluate(cache, rank_fn, topk: int):
    hit = nd = 0.0
    for uid, hist_items, hist_ts, target, current_ts, cands in cache:
        ranked = rank_fn(uid, hist_items, hist_ts, cands, current_ts)
        h, n = _hr_ndcg(target, ranked, topk)
        hit += h
        nd += n
    n_users = max(1, len(cache))
    return hit / n_users, nd / n_users


def main():
    parser = argparse.ArgumentParser(description="Unified sampled-neg comparison for all models")
    parser.add_argument("--protocol", type=str, default="shared_candidates", choices=["sampled", "shared_candidates"])
    parser.add_argument("--subsample-users", type=int, default=2000)
    parser.add_argument("--num-neg-eval", type=int, default=100)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--recall-topn", type=int, default=500, help="shared_candidates: recall pool size per method")
    parser.add_argument("--candidate-topn", type=int, default=500, help="shared_candidates: final shared candidate size")
    parser.add_argument("--no-inject-target", action="store_true", help="shared_candidates: do not inject ground-truth target")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fusion-alpha", type=float, default=0.7)
    parser.add_argument(
        "--two-tower-ckpt",
        type=str,
        default="",
        metavar="PATH",
        help="双塔权重；默认 checkpoints/two_tower_weights.pt",
    )
    args = parser.parse_args()

    cfg = TrainConfig()
    cfg.seed = args.seed
    cfg.topk = args.topk
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    corpus = load_hybrid_corpus(cfg)
    train_rows, _val_rows, test_rows = build_train_val_test(corpus)
    tr = _sample_eval_rows(test_rows, args.subsample_users, rng)

    train_histories = [[x[0] for x in hist] for _uid, hist, _tgt in train_rows]
    co, deg = _fit_sparse_cooccurrence(train_histories)

    tt_pt = Path(args.two_tower_ckpt.strip()).expanduser() if args.two_tower_ckpt.strip() else two_tower_weights_path(cfg)
    if not tt_pt.is_file():
        raise FileNotFoundError(f"TwoTower checkpoint not found: {tt_pt}")
    tt = TwoTower(cfg, corpus).to(device)
    tt.load_state_dict(torch.load(tt_pt, map_location=device), strict=True)
    tt.eval()

    din = TemporalDIN(cfg, corpus).to(device)
    load_din_weights(din, temporal_din_weights_path(cfg))
    din.eval()

    if args.protocol == "sampled":
        cache = _build_candidate_cache_sampled(tr, corpus.n_items, args.num_neg_eval, rng)
    else:
        cache = _build_candidate_cache_shared(
            tr,
            tt,
            co,
            deg,
            recall_topn=int(args.recall_topn),
            candidate_topn=int(args.candidate_topn),
            inject_target=not bool(args.no_inject_target),
            device=device,
            cfg=cfg,
        )

    ib = evaluate(cache, lambda uid, h, ht, c, ts: _rank_ibcf(h, c, co, deg), cfg.topk)
    tw = evaluate(cache, lambda uid, h, ht, c, ts: _rank_two_tower(uid, h, c, tt, device, cfg), cfg.topk)
    fu = evaluate(
        cache,
        lambda uid, h, ht, c, ts: _rank_fusion(uid, h, c, tt, device, cfg, co, deg, float(args.fusion_alpha)),
        cfg.topk,
    )
    dn = evaluate(
        cache,
        lambda uid, h, ht, c, ts: rerank_with_temporal_din(din, h, ht, c, ts, cfg.max_len, device)[0],
        cfg.topk,
    )

    if args.protocol == "sampled":
        pdesc = f"one_pos_plus_{args.num_neg_eval}_sampled_negs"
    else:
        inj = "inject_target" if not args.no_inject_target else "no_target_inject"
        pdesc = f"shared_candidates(tt+ibcf)_recall{args.recall_topn}_cand{args.candidate_topn}_{inj}"
    print(f"[UnifiedAll] protocol={pdesc} topk={cfg.topk} users={len(cache)}", flush=True)
    print(f"[UnifiedAll][IBCF] HR@{cfg.topk}={ib[0]:.4f} NDCG@{cfg.topk}={ib[1]:.4f}", flush=True)
    print(f"[UnifiedAll][TwoTower] HR@{cfg.topk}={tw[0]:.4f} NDCG@{cfg.topk}={tw[1]:.4f}", flush=True)
    print(
        f"[UnifiedAll][Fusion a={args.fusion_alpha:.2f}] HR@{cfg.topk}={fu[0]:.4f} NDCG@{cfg.topk}={fu[1]:.4f}",
        flush=True,
    )
    print(f"[UnifiedAll][TemporalDIN] HR@{cfg.topk}={dn[0]:.4f} NDCG@{cfg.topk}={dn[1]:.4f}", flush=True)


if __name__ == "__main__":
    main()

