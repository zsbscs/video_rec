from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from recsys.checkpoint import (
    load_din_weights,
    temporal_din_weights_path,
    two_tower_weights_path,
)
from recsys.config import TrainConfig
from recsys.hybrid_data import build_train_val_test, load_hybrid_corpus
from recsys.metrics_log import log_metrics_stage
from recsys.temporal_din import TemporalDIN, rerank_with_temporal_din, train_temporal_din
from recsys.two_tower import TwoTower, recall_candidates, train_two_tower


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _zscore(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32)
    if scores.size == 0:
        return scores
    std = float(scores.std())
    if std < 1e-8:
        return np.zeros_like(scores, dtype=np.float32)
    return (scores - float(scores.mean())) / std


def _rerank_with_fusion(din_model, hist_items, hist_ts, candidates, current_ts, cfg, device):
    if not candidates:
        return []
    _ranked, din_scores = rerank_with_temporal_din(
        din_model, hist_items, hist_ts, candidates, current_ts, cfg.max_len, device
    )
    alpha = float(getattr(cfg, "hybrid_rerank_fusion_alpha", 0.25))
    alpha = min(1.0, max(0.0, alpha))
    if alpha <= 0:
        return _ranked
    # candidates are in TwoTower recall order, so this is a cheap recall prior.
    tt_prior = np.asarray([1.0 / float(i + 1) for i in range(len(candidates))], dtype=np.float32)
    fused = alpha * _zscore(tt_prior) + (1.0 - alpha) * _zscore(din_scores)
    order = sorted(range(len(candidates)), key=lambda i: (-float(fused[i]), i))
    return [candidates[i] for i in order]


def _evaluate_recall_only(corpus, tt_model, rows, cfg, device: str, split_name: str):
    """仅 DSSM 召回 Top-K，**不**将 target 注入候选；用于分阶段指标。"""
    hit, ndcg = 0.0, 0.0
    diag_ks = [k for k in (50, 100, 200, 500, 1000) if k <= int(cfg.recall_topn)]
    recall_hits = {k: 0.0 for k in diag_ks}
    n = len(rows)
    if n == 0:
        return 0.0, 0.0, {f"recall_at_{k}": 0.0 for k in diag_ks}
    for uid, hist, tgt in rows:
        hist_items = [x[0] for x in hist]
        target_item, _ = tgt
        rec = recall_candidates(tt_model, uid, hist_items, cfg.recall_topn, device, cfg)
        rec = [x for x in rec if x not in set(hist_items)]
        for k in diag_ks:
            if target_item in rec[:k]:
                recall_hits[k] += 1.0
        topk = rec[: cfg.topk]
        if target_item in topk:
            hit += 1
            rank = topk.index(target_item) + 1
            ndcg += 1.0 / np.log2(rank + 1)
    recall_diag = {f"recall_at_{k}": recall_hits[k] / n for k in diag_ks}
    return hit / n, ndcg / n, recall_diag


def _evaluate_hybrid(corpus, tt_model, din_model, rows, cfg, device: str, split_name: str):
    hit, ndcg = 0.0, 0.0
    n = len(rows)
    topk_rows = []
    inject_target = bool(getattr(cfg, "hybrid_eval_target_inject", False))
    for i, (uid, hist, tgt) in enumerate(rows, 1):
        hist_items = [x[0] for x in hist]
        hist_ts = [x[1] for x in hist]
        target_item, target_ts = tgt
        # Query-time should come from observed history rather than the future target event.
        current_ts = int(hist_ts[-1]) if hist_ts else int(target_ts)
        rec = recall_candidates(tt_model, uid, hist_items, cfg.recall_topn, device, cfg)
        rec = [x for x in rec if x not in set(hist_items)]
        if inject_target and target_item not in rec:
            rec = [target_item] + rec[:-1]
        cand = rec[: cfg.recall_topn]
        ranked = _rerank_with_fusion(din_model, hist_items, hist_ts, cand, current_ts, cfg, device)
        topk = ranked[: cfg.topk]
        if target_item in topk:
            hit += 1
            rank = topk.index(target_item) + 1
            ndcg += 1.0 / np.log2(rank + 1)
        raw_user = corpus.idx2user[uid]
        raw_topk = [corpus.idx2item[x] for x in topk]
        raw_target = corpus.idx2item[target_item]
        topk_rows.append(
            {
                "split": split_name,
                "user_id": raw_user,
                "target_item": raw_target,
                "topk_items": " ".join(map(str, raw_topk)),
                "hit": int(raw_target in raw_topk),
            }
        )
        if getattr(cfg, "hybrid_eval_verbose", True):
            print(
                f"[HybridEval][{split_name}] {i}/{n} user={raw_user} "
                f"target={raw_target} topk={raw_topk}",
                flush=True,
            )
    if cfg.save_topk_results:
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = cfg.output_dir / f"hybrid_topk_{split_name.lower()}.csv"
        pd.DataFrame(topk_rows).to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"[HybridEval] saved topk results -> {out_path}", flush=True)
    return hit / n, ndcg / n


def run_hybrid_pipeline(cfg: TrainConfig | None = None):
    cfg = cfg or TrainConfig()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    device = _device()
    print(f"[Hybrid] device={device}", flush=True)

    corpus = load_hybrid_corpus(cfg)
    train_rows, val_rows, test_rows = build_train_val_test(corpus)
    print(f"[Hybrid] users={corpus.n_users}, items={corpus.n_items}, train={len(train_rows)}", flush=True)

    tt_ckpt = two_tower_weights_path(cfg)
    din_ckpt = temporal_din_weights_path(cfg)

    vr = val_rows if cfg.run_full_eval else random.sample(val_rows, min(cfg.eval_subsample_users, len(val_rows)))
    tr = test_rows if cfg.run_full_eval else random.sample(test_rows, min(cfg.eval_subsample_users, len(test_rows)))

    if cfg.do_train:
        tt_model = train_two_tower(cfg, corpus, train_rows, device, val_rows=vr, test_rows=tr)
        torch.save(tt_model.state_dict(), tt_ckpt)
        print(f"Saved TwoTower weights to {tt_ckpt}", flush=True)

        hr_v_r, nd_v_r, rec_v = _evaluate_recall_only(corpus, tt_model, vr, cfg, device, "val")
        hr_t_r, nd_t_r, rec_t = _evaluate_recall_only(corpus, tt_model, tr, cfg, device, "test")
        print(
            f"[Hybrid][recall_only@after_two_tower] Val HR@{cfg.topk}={hr_v_r:.4f} NDCG@{cfg.topk}={nd_v_r:.4f} "
            f"({len(vr)} users) | Test HR@{cfg.topk}={hr_t_r:.4f} NDCG@{cfg.topk}={nd_t_r:.4f} ({len(tr)} users)",
            flush=True,
        )
        print(f"[Hybrid][recall_diag@after_two_tower] val={rec_v} test={rec_t}", flush=True)
        log_metrics_stage(
            cfg,
            pipeline="hybrid",
            stage="hybrid_recall_only_after_two_tower",
            metrics={
                "val_hr": float(hr_v_r),
                "val_ndcg": float(nd_v_r),
                "test_hr": float(hr_t_r),
                "test_ndcg": float(nd_t_r),
            },
            eval_context={
                "split_val_users": len(vr),
                "split_test_users": len(tr),
                "topk": cfg.topk,
                "recall_topn": cfg.recall_topn,
                "match_retrieval_backend": cfg.match_retrieval_backend,
                "protocol": "recall_topk_only_no_target_inject",
                "when": "after_two_tower_train_before_temporal_din",
                "recall_diag_val": rec_v,
                "recall_diag_test": rec_t,
            },
        )

        min_recall_gate = float(getattr(cfg, "hybrid_min_test_recall_at_1000", 0.0) or 0.0)
        test_r1000 = float(rec_t.get("recall_at_1000", 0.0))
        if min_recall_gate > 0.0 and test_r1000 < min_recall_gate:
            print(
                f"[Hybrid][gate] stop ranking: test recall@1000={test_r1000:.4f} < gate={min_recall_gate:.4f}",
                flush=True,
            )
            metrics = {
                "val_hr": float("nan"),
                "val_ndcg": float("nan"),
                "test_hr": float("nan"),
                "test_ndcg": float("nan"),
                "recall_only_val_hr": hr_v_r,
                "recall_only_val_ndcg": nd_v_r,
                "recall_only_test_hr": hr_t_r,
                "recall_only_test_ndcg": nd_t_r,
                "recall_diag_val": rec_v,
                "recall_diag_test": rec_t,
            }
            return tt_model, None, corpus, metrics

        din_model = train_temporal_din(cfg, corpus, train_rows, device, rng, val_rows=vr, test_rows=tr)
        torch.save(din_model.state_dict(), din_ckpt)
        print(f"Saved TemporalDIN weights to {din_ckpt}", flush=True)
    else:
        tt_model = TwoTower(cfg, corpus).to(device)
        load_din_weights(tt_model, tt_ckpt)
        din_model = TemporalDIN(cfg, corpus).to(device)
        load_din_weights(din_model, din_ckpt)

        hr_v_r, nd_v_r, rec_v = _evaluate_recall_only(corpus, tt_model, vr, cfg, device, "val")
        hr_t_r, nd_t_r, rec_t = _evaluate_recall_only(corpus, tt_model, tr, cfg, device, "test")
        print(
            f"[Hybrid][recall_only@checkpoint] Val HR@{cfg.topk}={hr_v_r:.4f} NDCG@{cfg.topk}={nd_v_r:.4f} "
            f"({len(vr)} users) | Test HR@{cfg.topk}={hr_t_r:.4f} NDCG@{cfg.topk}={nd_t_r:.4f} ({len(tr)} users)",
            flush=True,
        )
        print(f"[Hybrid][recall_diag@checkpoint] val={rec_v} test={rec_t}", flush=True)
        log_metrics_stage(
            cfg,
            pipeline="hybrid",
            stage="hybrid_recall_only_from_checkpoint",
            metrics={
                "val_hr": float(hr_v_r),
                "val_ndcg": float(nd_v_r),
                "test_hr": float(hr_t_r),
                "test_ndcg": float(nd_t_r),
            },
            eval_context={
                "split_val_users": len(vr),
                "split_test_users": len(tr),
                "topk": cfg.topk,
                "recall_topn": cfg.recall_topn,
                "match_retrieval_backend": cfg.match_retrieval_backend,
                "protocol": "recall_topk_only_no_target_inject",
                "when": "loaded_weights_eval_only",
                "recall_diag_val": rec_v,
                "recall_diag_test": rec_t,
            },
        )

    uid = next(iter(corpus.user_events.keys()))
    hist = corpus.user_events[uid][:-1]
    hist_items = [x[0] for x in hist]
    hist_ts = [x[1] for x in hist]
    current_ts = int(hist_ts[-1]) if hist_ts else int(corpus.user_events[uid][-1][1])
    recall = recall_candidates(tt_model, uid, hist_items, cfg.recall_topn, device, cfg)
    reranked = _rerank_with_fusion(din_model, hist_items, hist_ts, recall, current_ts, cfg, device)
    print(f"[Hybrid] sample user={corpus.idx2user[uid]} top{cfg.topk}: {[corpus.idx2item[x] for x in reranked[:cfg.topk]]}")

    hr_v, nd_v = _evaluate_hybrid(corpus, tt_model, din_model, vr, cfg, device, "val")
    hr_t, nd_t = _evaluate_hybrid(corpus, tt_model, din_model, tr, cfg, device, "test")
    print(f"Val HR@{cfg.topk}={hr_v:.4f} NDCG@{cfg.topk}={nd_v:.4f}", flush=True)
    print(f"Test HR@{cfg.topk}={hr_t:.4f} NDCG@{cfg.topk}={nd_t:.4f}", flush=True)

    log_metrics_stage(
        cfg,
        pipeline="hybrid",
        stage="hybrid_rerank_end_to_end",
        metrics={
            "val_hr": float(hr_v),
            "val_ndcg": float(nd_v),
            "test_hr": float(hr_t),
            "test_ndcg": float(nd_t),
        },
        eval_context={
            "split_val_users": len(vr),
            "split_test_users": len(tr),
            "topk": cfg.topk,
            "recall_topn": cfg.recall_topn,
            "hybrid_rerank_fusion_alpha": float(getattr(cfg, "hybrid_rerank_fusion_alpha", 0.25)),
            "protocol": (
                "recall_then_rerank_target_injected_if_missing_from_recall"
                if bool(getattr(cfg, "hybrid_eval_target_inject", False))
                else "recall_then_rerank_no_target_inject"
            ),
        },
    )

    metrics = {
        "val_hr": hr_v,
        "val_ndcg": nd_v,
        "test_hr": hr_t,
        "test_ndcg": nd_t,
        "recall_only_val_hr": hr_v_r,
        "recall_only_val_ndcg": nd_v_r,
        "recall_only_test_hr": hr_t_r,
        "recall_only_test_ndcg": nd_t_r,
    }
    return tt_model, din_model, corpus, metrics
