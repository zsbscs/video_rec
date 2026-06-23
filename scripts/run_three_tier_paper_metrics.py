"""Three-tier paper metrics: recall (full-catalog style) -> shared rerank -> recall/rank e2e.

Tier 1: TwoTower vs IBCF vs TT+IBCF fusion, Recall@K — same truncation as `two_tower._recall_at_ks`:
  global top max(K) by model scores, then remove history items, then hit if target in first K.

Tier 2: On `shared_candidates` (TT recall + IBCF recall merged), HR@topk / NDCG@topk for
  IBCF / TwoTower / Fusion / TemporalDIN rerank (same protocol as compare_unified_all_models).

Tier 3: different recall sources (TwoTower / TT+IBCF fusion) crossed with different rankers
  (recall order / TemporalDIN / recall-order+DIN fusion), HR@topk / NDCG@topk.

Writes timestamped JSON, CSV, and Markdown under outputs/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from datetime import datetime, timezone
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
from recsys.two_tower import TwoTower, _recall_at_ks, recall_candidates


def _sample_eval_rows(rows, n_users: int, rng: random.Random):
    if n_users <= 0 or len(rows) <= n_users:
        return rows
    return rng.sample(rows, n_users)


def _ibcf_recall_topn(hist_items: list[int], co, deg, topn: int) -> list[int]:
    seen = {int(x) for x in hist_items}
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


def _fuse_ranked_lists(tt: list[int], ib: list[int], topn: int, alpha: float) -> list[int]:
    """Reciprocal-rank fusion for TT and IBCF candidate lists."""
    alpha = min(1.0, max(0.0, float(alpha)))
    rt = {int(x): i + 1 for i, x in enumerate(tt)}
    ri = {int(x): i + 1 for i, x in enumerate(ib)}
    merged = list(dict.fromkeys([int(x) for x in tt] + [int(x) for x in ib]))
    scored = []
    for x in merged:
        st = 1.0 / float(rt[x]) if x in rt else 0.0
        si = 1.0 / float(ri[x]) if x in ri else 0.0
        scored.append((alpha * st + (1.0 - alpha) * si, x))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [x for _s, x in scored[:topn]]


def _shared_pool_from_tt_ibcf(tt: list[int], ib: list[int], topn: int) -> list[int]:
    return _fuse_ranked_lists(tt, ib, topn, alpha=0.5)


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
        # Avoid future leakage: use query-time from observed history.
        current_ts = int(hist_ts[-1]) if hist_ts else int(target_ts)
        seen = {int(x) for x in hist_items}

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


def _tt_recall_unseen_topn(
    tt_model: TwoTower,
    uid: int,
    hist_items: list[int],
    topn: int,
    device: str,
    cfg: TrainConfig,
    n_items: int,
    ensure_unseen_topn: bool,
) -> list[int]:
    seen = {int(x) for x in hist_items}
    need = max(1, int(topn))
    fetch = max(need, 10)
    if ensure_unseen_topn:
        fetch = min(n_items, max(fetch, need + len(seen) + 16))

    while True:
        rec = recall_candidates(tt_model, uid, hist_items, fetch, device, cfg)
        dedup_unseen = []
        used = set()
        for x in rec:
            xi = int(x)
            if xi in seen or xi in used:
                continue
            used.add(xi)
            dedup_unseen.append(xi)
            if len(dedup_unseen) >= need:
                return dedup_unseen[:need]

        if not ensure_unseen_topn or fetch >= n_items:
            return dedup_unseen[:need]

        nxt = min(n_items, max(fetch * 2, need + len(seen) + 16))
        if nxt <= fetch:
            return dedup_unseen[:need]
        fetch = nxt


def _build_candidate_cache_tier3(
    rows,
    tt_model: TwoTower,
    co,
    deg,
    recall_topn: int,
    recall_method: str,
    recall_fusion_alpha: float,
    inject_target: bool,
    ensure_unseen_topn: bool,
    device: str,
    cfg: TrainConfig,
    n_items: int,
):
    recall_method = str(recall_method).strip().lower()
    if recall_method not in {"two_tower", "tt_ibcf_fusion"}:
        raise ValueError(f"Unsupported Tier3 recall_method: {recall_method}")

    cache_all = []
    cache_raw_recalled = []
    raw_hits = 0
    total_len = 0
    for uid, hist, tgt in rows:
        hist_items = [x[0] for x in hist]
        hist_ts = [x[1] for x in hist]
        target_item, target_ts = tgt
        # Avoid future leakage: use query-time from observed history.
        current_ts = int(hist_ts[-1]) if hist_ts else int(target_ts)
        tt_rec = _tt_recall_unseen_topn(
            tt_model,
            int(uid),
            hist_items,
            max(10, int(recall_topn)),
            device,
            cfg,
            n_items,
            ensure_unseen_topn=bool(ensure_unseen_topn),
        )
        if recall_method == "two_tower":
            rec_raw = tt_rec
        else:
            ib_rec = _ibcf_recall_topn(hist_items, co, deg, max(10, int(recall_topn)))
            rec_raw = _fuse_ranked_lists(tt_rec, ib_rec, max(1, int(recall_topn)), recall_fusion_alpha)

        raw_hit = int(target_item) in set(rec_raw)
        if raw_hit:
            raw_hits += 1
            cache_raw_recalled.append((uid, hist_items, hist_ts, int(target_item), current_ts, rec_raw))

        rec_final = rec_raw
        if inject_target and int(target_item) not in set(rec_final):
            need = max(1, int(recall_topn))
            if len(rec_final) >= need:
                rec_final = rec_final[: need - 1] + [int(target_item)]
            else:
                rec_final = rec_final + [int(target_item)]
        rec_final = rec_final[: max(1, int(recall_topn))]
        total_len += len(rec_final)
        cache_all.append((uid, hist_items, hist_ts, int(target_item), current_ts, rec_final))

    n_users = max(1, len(rows))
    diag = {
        "raw_recall_at_topn": raw_hits / float(n_users),
        "raw_recalled_users": int(raw_hits),
        "avg_candidates": float(total_len) / float(n_users),
        "recall_method": recall_method,
    }
    return cache_all, cache_raw_recalled, diag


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
    return sorted(cands, key=lambda x: rank_map.get(int(x), fallback + int(x)))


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


def _zscore(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32)
    std = float(scores.std())
    if std < 1e-8:
        return np.zeros_like(scores, dtype=np.float32)
    return (scores - float(scores.mean())) / std


def _rank_tier3_tt_din_fusion(hist_items, hist_ts, cands, current_ts, din_model, device, cfg, alpha: float):
    """Fuse TT recall order with DIN logits so rerank does not discard recall-stage signal."""
    if not cands:
        return []
    alpha = min(1.0, max(0.0, float(alpha)))
    tt_prior = np.asarray([1.0 / float(i + 1) for i in range(len(cands))], dtype=np.float32)
    _ranked, din_scores = rerank_with_temporal_din(
        din_model, hist_items, hist_ts, cands, current_ts, cfg.max_len, device
    )
    fused = alpha * _zscore(tt_prior) + (1.0 - alpha) * _zscore(din_scores)
    order = sorted(range(len(cands)), key=lambda i: (-float(fused[i]), i))
    return [cands[i] for i in order]


def _evaluate_rerank(cache, rank_fn, topk: int):
    hit = nd = 0.0
    for uid, hist_items, hist_ts, target, current_ts, cands in cache:
        ranked = rank_fn(uid, hist_items, hist_ts, cands, current_ts)
        h, n = _hr_ndcg(target, ranked, topk)
        hit += h
        nd += n
    n_users = max(1, len(cache))
    return hit / n_users, nd / n_users


def _evaluate_tier3_method(
    rows,
    recall_method: str,
    tt_model: TwoTower,
    din_model: TemporalDIN,
    co,
    deg,
    recall_topn: int,
    recall_fusion_alpha: float,
    tt_din_alpha: float,
    inject_target: bool,
    ensure_unseen_topn: bool,
    device: str,
    cfg: TrainConfig,
    n_items: int,
) -> dict:
    cache, cache_raw_recalled, diag = _build_candidate_cache_tier3(
        rows,
        tt_model,
        co,
        deg,
        recall_topn=recall_topn,
        recall_method=recall_method,
        recall_fusion_alpha=recall_fusion_alpha,
        inject_target=inject_target,
        ensure_unseen_topn=ensure_unseen_topn,
        device=device,
        cfg=cfg,
        n_items=n_items,
    )

    rankers = {
        "recall_order": lambda uid, h, ht, c, ts: c,
        "temporal_din": lambda uid, h, ht, c, ts: rerank_with_temporal_din(
            din_model, h, ht, c, ts, cfg.max_len, device
        )[0],
        "recall_din_fusion": lambda uid, h, ht, c, ts: _rank_tier3_tt_din_fusion(
            h, ht, c, ts, din_model, device, cfg, tt_din_alpha
        ),
    }

    out = {
        "raw_recall_at_topn": float(diag["raw_recall_at_topn"]),
        "raw_recalled_users": int(diag["raw_recalled_users"]),
        "avg_candidates": float(diag["avg_candidates"]),
        "rankers": {},
    }
    for name, fn in rankers.items():
        hr, ndcg = _evaluate_rerank(cache, fn, cfg.topk)
        chr_, cndcg = _evaluate_rerank(cache_raw_recalled, fn, cfg.topk)
        out["rankers"][name] = {
            "hr": float(hr),
            "ndcg": float(ndcg),
            "cond_hr": float(chr_),
            "cond_ndcg": float(cndcg),
        }
    return out


def _ibcf_recall_at_ks_same_protocol(
    rows,
    co,
    deg,
    n_items: int,
    ks: list[int],
    chunk_size: int,
) -> dict[str, float]:
    """Match `two_tower._recall_at_ks`: global top max(ks), drop history, then Recall@k."""
    if not rows:
        return {f"recall_at_{k}": 0.0 for k in ks}
    topn = max(ks)
    hits = {k: 0.0 for k in ks}
    scores_buf = np.empty(n_items + 1, dtype=np.float64)
    n_done = 0
    for _uid, hist, tgt in rows:
        hist_items = [x[0] for x in hist]
        target_item, _ = tgt
        hset = {int(x) for x in hist_items}
        scores_buf.fill(-np.inf)
        for lo in range(1, n_items + 1, chunk_size):
            hi = min(lo + chunk_size - 1, n_items)
            cands = list(range(lo, hi + 1))
            sc = score_candidates_ibcf(hist_items, cands, co, deg)
            scores_buf[lo : hi + 1] = sc
        order_all = np.argsort(-scores_buf[1:]) + 1
        top_list = [int(x) for x in order_all[:topn]]
        rec = [x for x in top_list if x not in hset]
        for k in ks:
            if int(target_item) in rec[:k]:
                hits[k] += 1.0
        n_done += 1
        if n_done % 200 == 0:
            print(f"[ThreeTier][IBCF recall] users={n_done}/{len(rows)}", flush=True)
    n = float(len(rows))
    return {f"recall_at_{k}": hits[k] / n for k in ks}


def _tt_ibcf_fusion_recall_at_ks_same_protocol(
    rows,
    tt_model: TwoTower,
    co,
    deg,
    ks: list[int],
    device: str,
    cfg: TrainConfig,
    alpha: float,
) -> dict[str, float]:
    """Tier1 recall for TT+IBCF reciprocal-rank fusion at max(K)."""
    if not rows:
        return {f"recall_at_{k}": 0.0 for k in ks}
    topn = max(ks)
    hits = {k: 0.0 for k in ks}
    n_done = 0
    for uid, hist, tgt in rows:
        hist_items = [x[0] for x in hist]
        target_item, _ = tgt
        seen = {int(x) for x in hist_items}
        tt = recall_candidates(tt_model, uid, hist_items, topn, device, cfg)
        tt = [int(x) for x in tt if int(x) not in seen]
        ib = _ibcf_recall_topn(hist_items, co, deg, topn)
        fused = _fuse_ranked_lists(tt, ib, topn, alpha)
        for k in ks:
            if int(target_item) in fused[:k]:
                hits[k] += 1.0
        n_done += 1
        if n_done % 200 == 0:
            print(f"[ThreeTier][TT+IBCF recall] users={n_done}/{len(rows)}", flush=True)
    n = float(len(rows))
    return {f"recall_at_{k}": hits[k] / n for k in ks}


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Three-tier paper metrics (recall / shared rerank / recall-rank e2e)")
    parser.add_argument("--dataset-source", type=str, default="microlens", help="microlens | kuairec")
    parser.add_argument("--dataset-dir", type=str, default="", metavar="DIR")
    parser.add_argument("--kuairec-max-rows", type=int, default=0, metavar="N", help="仅对 KuaiRec: 读取 small_matrix 前 N 行")
    parser.add_argument("--subsample-users", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tier1-ks", type=str, default="50,100,200,500,1000", help="comma-separated K for recall")
    parser.add_argument("--topk", type=int, default=10, help="HR/NDCG@ for tier 2 and 3")
    parser.add_argument("--recall-topn", type=int, default=500, help="TT+IBCF recall width for shared pool / tier3")
    parser.add_argument("--candidate-topn", type=int, default=500, help="shared candidate list size")
    parser.add_argument("--no-inject-target", action="store_true")
    parser.add_argument("--fusion-alpha", type=float, default=0.7)
    parser.add_argument(
        "--recall-fusion-alpha",
        type=float,
        default=0.5,
        help="TT weight for TT+IBCF reciprocal-rank fusion recall.",
    )
    parser.add_argument("--ibcf-chunk", type=int, default=4096, help="item id chunk size for full-catalog IBCF scores")
    parser.add_argument("--tier3-inject-target", action="store_true", help="inject target into Tier3 recall pool")
    parser.add_argument(
        "--tier3-tt-din-alpha",
        type=float,
        default=0.8,
        help="Tier3 fusion weight for TT recall order prior; final=(alpha*TT + (1-alpha)*DIN).",
    )
    parser.add_argument(
        "--tier3-no-ensure-unseen-topn",
        action="store_true",
        help="disable over-fetch; Tier3 may contain fewer than recall_topn unseen items",
    )
    parser.add_argument("--two-tower-ckpt", type=str, default="", metavar="PATH")
    parser.add_argument("--temporal-din-ckpt", type=str, default="", metavar="PATH")
    parser.add_argument("--use-tt-features", action="store_true", help="TemporalDIN checkpoint expects TT score/rank features")
    parser.add_argument("--out-dir", type=str, default="outputs", metavar="DIR")
    args = parser.parse_args()

    tier1_ks = [int(x.strip()) for x in args.tier1_ks.split(",") if x.strip()]
    if not tier1_ks:
        tier1_ks = [50, 100, 200, 500, 1000]

    cfg = TrainConfig()
    cfg.seed = args.seed
    cfg.topk = args.topk
    cfg.temporal_din_use_tt_features = bool(args.use_tt_features)
    if args.dataset_dir.strip():
        cfg.dataset_dir = Path(args.dataset_dir.strip()).expanduser()
    if int(args.kuairec_max_rows) > 0:
        cfg.kuairec_max_inter_rows = int(args.kuairec_max_rows)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    corpus = load_hybrid_corpus(cfg, dataset_source=args.dataset_source)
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

    din_pt = Path(args.temporal_din_ckpt.strip()).expanduser() if args.temporal_din_ckpt.strip() else temporal_din_weights_path(cfg)
    if not din_pt.is_file():
        raise FileNotFoundError(f"TemporalDIN checkpoint not found: {din_pt}")
    din = TemporalDIN(cfg, corpus).to(device)
    load_din_weights(din, din_pt)
    din.eval()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"three_tier_paper_{stamp}"

    # --- Tier 1 ---
    print(f"[ThreeTier] Tier1 Recall@K users={len(tr)} ks={tier1_ks} device={device}", flush=True)
    tt_recall = _recall_at_ks(tt, tr, device, tier1_ks)
    print(f"[ThreeTier] TwoTower tier1: {tt_recall}", flush=True)
    ibcf_recall = _ibcf_recall_at_ks_same_protocol(
        tr, co, deg, corpus.n_items, tier1_ks, int(args.ibcf_chunk)
    )
    print(f"[ThreeTier] IBCF tier1: {ibcf_recall}", flush=True)
    tt_ibcf_recall = _tt_ibcf_fusion_recall_at_ks_same_protocol(
        tr,
        tt,
        co,
        deg,
        tier1_ks,
        device,
        cfg,
        alpha=float(args.recall_fusion_alpha),
    )
    print(f"[ThreeTier] TT+IBCF fusion tier1: {tt_ibcf_recall}", flush=True)

    # --- Tier 2 ---
    cache_shared = _build_candidate_cache_shared(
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
    inj = "inject_target" if not args.no_inject_target else "no_target_inject"
    tier2_protocol = (
        f"shared_candidates(tt+ibcf)_recall{args.recall_topn}_cand{args.candidate_topn}_{inj}"
    )
    print(f"[ThreeTier] Tier2 protocol={tier2_protocol} topk={cfg.topk}", flush=True)

    t2_ib = _evaluate_rerank(
        cache_shared, lambda uid, h, ht, c, ts: _rank_ibcf(h, c, co, deg), cfg.topk
    )
    t2_tt = _evaluate_rerank(
        cache_shared, lambda uid, h, ht, c, ts: _rank_two_tower(uid, h, c, tt, device, cfg), cfg.topk
    )
    t2_fu = _evaluate_rerank(
        cache_shared,
        lambda uid, h, ht, c, ts: _rank_fusion(uid, h, c, tt, device, cfg, co, deg, float(args.fusion_alpha)),
        cfg.topk,
    )
    t2_dn = _evaluate_rerank(
        cache_shared,
        lambda uid, h, ht, c, ts: rerank_with_temporal_din(din, h, ht, c, ts, cfg.max_len, device)[0],
        cfg.topk,
    )
    print(f"[ThreeTier] Tier2 IBCF HR/NDCG: {t2_ib}", flush=True)
    print(f"[ThreeTier] Tier2 TwoTower HR/NDCG: {t2_tt}", flush=True)
    print(f"[ThreeTier] Tier2 Fusion HR/NDCG: {t2_fu}", flush=True)
    print(f"[ThreeTier] Tier2 TemporalDIN HR/NDCG: {t2_dn}", flush=True)

    # --- Tier 3: recall source x ranker on dedicated tier3 candidates ---
    tier3_results = {}
    tier3_recall_methods = ["two_tower", "tt_ibcf_fusion"]
    for recall_method in tier3_recall_methods:
        print(f"[ThreeTier] Tier3 recall_method={recall_method} topn={args.recall_topn}", flush=True)
        res = _evaluate_tier3_method(
            tr,
            recall_method,
            tt,
            din,
            co,
            deg,
            recall_topn=int(args.recall_topn),
            recall_fusion_alpha=float(args.recall_fusion_alpha),
            tt_din_alpha=float(args.tier3_tt_din_alpha),
            inject_target=bool(args.tier3_inject_target),
            ensure_unseen_topn=not bool(args.tier3_no_ensure_unseen_topn),
            device=device,
            cfg=cfg,
            n_items=int(corpus.n_items),
        )
        tier3_results[recall_method] = res
        print(
            f"[ThreeTier] Tier3 {recall_method} raw_recall@{args.recall_topn}={res['raw_recall_at_topn']:.4f} "
            f"raw_hits={res['raw_recalled_users']}/{len(tr)} avg_cands={res['avg_candidates']:.1f}",
            flush=True,
        )
        for ranker_name, metrics in res["rankers"].items():
            print(
                f"[ThreeTier] Tier3 {recall_method}+{ranker_name} "
                f"HR/NDCG={metrics['hr']:.4f}/{metrics['ndcg']:.4f} "
                f"cond={metrics['cond_hr']:.4f}/{metrics['cond_ndcg']:.4f}",
                flush=True,
            )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "n_items": corpus.n_items,
        "subsample_users": len(tr),
        "seed": args.seed,
        "tier1": {
            "protocol": "global_top_maxK_then_drop_history (same as two_tower._recall_at_ks)",
            "ks": tier1_ks,
            "two_tower": tt_recall,
            "ibcf": ibcf_recall,
            "tt_ibcf_fusion": tt_ibcf_recall,
            "tt_ibcf_fusion_alpha": float(args.recall_fusion_alpha),
            "ibcf_chunk_size": int(args.ibcf_chunk),
        },
        "tier2": {
            "protocol": tier2_protocol,
            f"hr_at_{cfg.topk}": {
                "ibcf": t2_ib[0],
                "two_tower": t2_tt[0],
                "fusion": t2_fu[0],
                "temporal_din": t2_dn[0],
            },
            f"ndcg_at_{cfg.topk}": {
                "ibcf": t2_ib[1],
                "two_tower": t2_tt[1],
                "fusion": t2_fu[1],
                "temporal_din": t2_dn[1],
            },
        },
        "tier3": {
            "protocol": (
                f"recall_source_x_ranker_top{args.recall_topn}"
                f"_inject_target={bool(args.tier3_inject_target)}"
                f"_ensure_unseen_topn={not bool(args.tier3_no_ensure_unseen_topn)}"
            ),
            "recall_topn": int(args.recall_topn),
            "recall_methods": tier3_recall_methods,
            "results": tier3_results,
            "tt_ibcf_fusion_alpha": float(args.recall_fusion_alpha),
            "tt_din_fusion_alpha": float(args.tier3_tt_din_alpha),
            "temporal_din_use_tt_features": bool(cfg.temporal_din_use_tt_features),
        },
        "paths": {"two_tower_ckpt": str(tt_pt.resolve()), "temporal_din": str(din_pt.resolve())},
    }

    json_path = base.with_suffix(".json")
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_rows = []
    for name, d in [("two_tower", tt_recall), ("ibcf", ibcf_recall), ("tt_ibcf_fusion", tt_ibcf_recall)]:
        for kk, v in d.items():
            k = int(kk.replace("recall_at_", ""))
            csv_rows.append({"tier": 1, "metric": "recall", "model": name, "k": k, "value": v})
    csv_rows.append({"tier": 2, "metric": f"hr@{cfg.topk}", "model": "ibcf", "k": "", "value": t2_ib[0]})
    csv_rows.append({"tier": 2, "metric": f"ndcg@{cfg.topk}", "model": "ibcf", "k": "", "value": t2_ib[1]})
    csv_rows.append({"tier": 2, "metric": f"hr@{cfg.topk}", "model": "two_tower", "k": "", "value": t2_tt[0]})
    csv_rows.append({"tier": 2, "metric": f"ndcg@{cfg.topk}", "model": "two_tower", "k": "", "value": t2_tt[1]})
    csv_rows.append({"tier": 2, "metric": f"hr@{cfg.topk}", "model": "fusion", "k": "", "value": t2_fu[0]})
    csv_rows.append({"tier": 2, "metric": f"ndcg@{cfg.topk}", "model": "fusion", "k": "", "value": t2_fu[1]})
    csv_rows.append({"tier": 2, "metric": f"hr@{cfg.topk}", "model": "temporal_din", "k": "", "value": t2_dn[0]})
    csv_rows.append({"tier": 2, "metric": f"ndcg@{cfg.topk}", "model": "temporal_din", "k": "", "value": t2_dn[1]})
    for recall_method, res in tier3_results.items():
        csv_rows.append(
            {
                "tier": 3,
                "metric": f"raw_recall@{args.recall_topn}",
                "model": recall_method,
                "k": "",
                "value": res["raw_recall_at_topn"],
            }
        )
        for ranker_name, metrics in res["rankers"].items():
            model_name = f"{recall_method}+{ranker_name}"
            csv_rows.append({"tier": 3, "metric": f"hr@{cfg.topk}", "model": model_name, "k": "", "value": metrics["hr"]})
            csv_rows.append({"tier": 3, "metric": f"ndcg@{cfg.topk}", "model": model_name, "k": "", "value": metrics["ndcg"]})
            csv_rows.append({"tier": 3, "metric": f"cond_hr@{cfg.topk}", "model": model_name, "k": "", "value": metrics["cond_hr"]})
            csv_rows.append({"tier": 3, "metric": f"cond_ndcg@{cfg.topk}", "model": model_name, "k": "", "value": metrics["cond_ndcg"]})

    csv_path = base.with_suffix(".csv")
    _write_csv(csv_path, csv_rows)

    md_lines = [
        "# Three-tier paper metrics",
        "",
        f"- Generated (UTC): `{payload['generated_at_utc']}`",
        f"- Users: **{len(tr)}** | seed: **{args.seed}** | device: **{device}**",
        f"- TwoTower ckpt: `{tt_pt}`",
        "",
        "## Tier 1 — Recall@K (catalog)",
        "",
        f"Protocol: {payload['tier1']['protocol']}.",
        "",
        "| K | TwoTower | IBCF | TT+IBCF Fusion |",
        "|---|----------|------|----------------|",
    ]
    for k in tier1_ks:
        md_lines.append(
            f"| {k} | {tt_recall.get(f'recall_at_{k}', 0):.4f} | "
            f"{ibcf_recall.get(f'recall_at_{k}', 0):.4f} | "
            f"{tt_ibcf_recall.get(f'recall_at_{k}', 0):.4f} |"
        )
    md_lines += [
        "",
        "## Tier 2 — HR / NDCG on shared candidates",
        "",
        f"Protocol: `{tier2_protocol}`. Top **{cfg.topk}**.",
        "",
        "| Model | HR | NDCG |",
        "|-------|-----|------|",
        f"| IBCF | {t2_ib[0]:.4f} | {t2_ib[1]:.4f} |",
        f"| TwoTower | {t2_tt[0]:.4f} | {t2_tt[1]:.4f} |",
        f"| Fusion (α={args.fusion_alpha}) | {t2_fu[0]:.4f} | {t2_fu[1]:.4f} |",
        f"| TemporalDIN | {t2_dn[0]:.4f} | {t2_dn[1]:.4f} |",
        "",
        "## Tier 3 — Recall source × ranker",
        "",
        f"Recall width **{args.recall_topn}**, inject_target={bool(args.tier3_inject_target)}, "
        f"ensure_unseen_topn={not bool(args.tier3_no_ensure_unseen_topn)}.",
        "",
        "| Recall | Ranker | Raw Recall | HR | NDCG | Cond-HR | Cond-NDCG |",
        "|--------|--------|-----------:|---:|-----:|--------:|----------:|",
    ]
    ranker_labels = {
        "recall_order": "Recall order",
        "temporal_din": "TemporalDIN",
        "recall_din_fusion": f"Recall+DIN Fusion (α={args.tier3_tt_din_alpha})",
    }
    for recall_method in tier3_recall_methods:
        res = tier3_results[recall_method]
        recall_label = "TwoTower" if recall_method == "two_tower" else f"TT+IBCF Fusion (α={args.recall_fusion_alpha})"
        for ranker_name, metrics in res["rankers"].items():
            md_lines.append(
                f"| {recall_label} | {ranker_labels.get(ranker_name, ranker_name)} | "
                f"{res['raw_recall_at_topn']:.4f} | {metrics['hr']:.4f} | {metrics['ndcg']:.4f} | "
                f"{metrics['cond_hr']:.4f} | {metrics['cond_ndcg']:.4f} |"
            )
    md_lines += [
        "",
        f"Files: `{json_path.name}`, `{csv_path.name}`",
    ]
    md_path = base.with_suffix(".md")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"[ThreeTier] wrote {json_path}", flush=True)
    print(f"[ThreeTier] wrote {csv_path}", flush=True)
    print(f"[ThreeTier] wrote {md_path}", flush=True)


if __name__ == "__main__":
    main()
