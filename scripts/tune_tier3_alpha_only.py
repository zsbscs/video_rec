"""Tune Tier3 TT+DIN fusion alpha only (no Tier1/Tier2).

This script:
1) builds Tier3 candidates from TwoTower recall
2) computes DIN scores once per user candidate list
3) sweeps alpha for fused score = alpha * zscore(tt_prior) + (1-alpha) * zscore(din_scores)
4) reports HR/NDCG@K overall and conditional-on-recalled users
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
from recsys.item_cf import _fit_sparse_cooccurrence
from recsys.temporal_din import TemporalDIN, rerank_with_temporal_din
from recsys.two_tower import TwoTower
from scripts.run_three_tier_paper_metrics import _build_candidate_cache_tier3, _hr_ndcg, _sample_eval_rows, _zscore


def _parse_float_list(raw: str) -> list[float]:
    out = []
    for x in raw.split(","):
        x = x.strip()
        if not x:
            continue
        out.append(float(x))
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune Tier3 alpha only")
    parser.add_argument("--subsample-users", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--recall-topn", type=int, default=500)
    parser.add_argument("--alphas", type=str, default="0.2,0.3,0.4,0.5,0.6,0.7,0.8")
    parser.add_argument("--tier3-inject-target", action="store_true")
    parser.add_argument("--tier3-no-ensure-unseen-topn", action="store_true")
    parser.add_argument("--two-tower-ckpt", type=str, default="", metavar="PATH")
    parser.add_argument("--temporal-din-ckpt", type=str, default="", metavar="PATH")
    parser.add_argument("--out-dir", type=str, default="outputs", metavar="DIR")
    args = parser.parse_args()

    alphas = [min(1.0, max(0.0, a)) for a in _parse_float_list(args.alphas)]
    if not alphas:
        raise ValueError("No valid --alphas provided")

    cfg = TrainConfig()
    cfg.seed = int(args.seed)
    cfg.topk = int(args.topk)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    corpus = load_hybrid_corpus(cfg)
    train_rows, _val_rows, test_rows = build_train_val_test(corpus)
    tr = _sample_eval_rows(test_rows, int(args.subsample_users), rng)
    train_histories = [[x[0] for x in hist] for _uid, hist, _tgt in train_rows]
    co, deg = _fit_sparse_cooccurrence(train_histories)

    tt_pt = Path(args.two_tower_ckpt.strip()).expanduser() if args.two_tower_ckpt.strip() else two_tower_weights_path(cfg)
    if not tt_pt.is_file():
        raise FileNotFoundError(f"TwoTower checkpoint not found: {tt_pt}")
    din_pt = Path(args.temporal_din_ckpt.strip()).expanduser() if args.temporal_din_ckpt.strip() else temporal_din_weights_path(cfg)
    if not din_pt.is_file():
        raise FileNotFoundError(f"TemporalDIN checkpoint not found: {din_pt}")

    tt = TwoTower(cfg, corpus).to(device)
    tt.load_state_dict(torch.load(tt_pt, map_location=device), strict=True)
    tt.eval()
    din = TemporalDIN(cfg, corpus).to(device)
    load_din_weights(din, din_pt)
    din.eval()

    cache_t3, cache_t3_raw_recalled, diag = _build_candidate_cache_tier3(
        tr,
        tt,
        co,
        deg,
        recall_topn=int(args.recall_topn),
        recall_method="two_tower",
        recall_fusion_alpha=0.5,
        inject_target=bool(args.tier3_inject_target),
        ensure_unseen_topn=not bool(args.tier3_no_ensure_unseen_topn),
        device=device,
        cfg=cfg,
        n_items=int(corpus.n_items),
    )
    raw_keys = {(int(uid), int(tgt), int(ts)) for uid, _h, _ht, tgt, ts, _c in cache_t3_raw_recalled}

    rows_pre = []
    for idx, (uid, hist_items, hist_ts, target, current_ts, cands) in enumerate(cache_t3, start=1):
        if not cands:
            continue
        _ranked_din, din_scores = rerank_with_temporal_din(din, hist_items, hist_ts, cands, current_ts, cfg.max_len, device)
        din_z = _zscore(np.asarray(din_scores, dtype=np.float32))
        tt_prior = np.asarray([1.0 / float(i + 1) for i in range(len(cands))], dtype=np.float32)
        tt_z = _zscore(tt_prior)
        din_order = np.argsort(-np.asarray(din_scores, dtype=np.float32))
        din_ranked = [cands[int(i)] for i in din_order.tolist()]
        is_raw = (int(uid), int(target), int(current_ts)) in raw_keys
        rows_pre.append(
            {
                "uid": int(uid),
                "target": int(target),
                "current_ts": int(current_ts),
                "cands": cands,
                "tt_z": tt_z,
                "din_z": din_z,
                "din_ranked": din_ranked,
                "is_raw_recalled": bool(is_raw),
            }
        )
        if idx % 200 == 0:
            print(f"[Tier3Tune] prepared users={idx}/{len(cache_t3)}", flush=True)

    def eval_from_ranked(extractor):
        hit = nd = 0.0
        hit_c = nd_c = 0.0
        n = max(1, len(rows_pre))
        n_c = max(1, sum(1 for r in rows_pre if r["is_raw_recalled"]))
        for r in rows_pre:
            ranked = extractor(r)
            h, d = _hr_ndcg(r["target"], ranked, cfg.topk)
            hit += h
            nd += d
            if r["is_raw_recalled"]:
                hit_c += h
                nd_c += d
        return (hit / n, nd / n), (hit_c / n_c, nd_c / n_c)

    tt_all, tt_cond = eval_from_ranked(lambda r: r["cands"])
    din_all, din_cond = eval_from_ranked(lambda r: r["din_ranked"])

    sweep = []
    for a in alphas:
        def _rank(r):
            fused = float(a) * r["tt_z"] + (1.0 - float(a)) * r["din_z"]
            order = np.argsort(-fused)
            return [r["cands"][int(i)] for i in order.tolist()]

        all_m, cond_m = eval_from_ranked(_rank)
        row = {
            "alpha": float(a),
            "hr": float(all_m[0]),
            "ndcg": float(all_m[1]),
            "cond_hr": float(cond_m[0]),
            "cond_ndcg": float(cond_m[1]),
        }
        sweep.append(row)
        print(
            f"[Tier3Tune] alpha={a:.3f} hr={row['hr']:.4f} ndcg={row['ndcg']:.4f} "
            f"cond_hr={row['cond_hr']:.4f} cond_ndcg={row['cond_ndcg']:.4f}",
            flush=True,
        )

    best = sorted(sweep, key=lambda x: (-x["hr"], -x["ndcg"], -x["cond_hr"], -x["cond_ndcg"]))[0]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"tier3_alpha_tune_{stamp}"

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "subsample_users": len(tr),
        "seed": int(args.seed),
        "topk": int(args.topk),
        "recall_topn": int(args.recall_topn),
        "tier3_diag": diag,
        "tt_only": {
            "hr": float(tt_all[0]),
            "ndcg": float(tt_all[1]),
            "cond_hr": float(tt_cond[0]),
            "cond_ndcg": float(tt_cond[1]),
        },
        "tt_then_din": {
            "hr": float(din_all[0]),
            "ndcg": float(din_all[1]),
            "cond_hr": float(din_cond[0]),
            "cond_ndcg": float(din_cond[1]),
        },
        "sweep": sweep,
        "best": best,
        "paths": {
            "two_tower_ckpt": str(tt_pt.resolve()),
            "temporal_din_ckpt": str(din_pt.resolve()),
        },
    }

    json_path = base.with_suffix(".json")
    csv_path = base.with_suffix(".csv")
    md_path = base.with_suffix(".md")
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_csv(csv_path, sweep)

    md = [
        "# Tier3 alpha tuning only",
        "",
        f"- users={len(tr)} topk={cfg.topk} recall_topn={args.recall_topn}",
        f"- raw_recall@{args.recall_topn}={diag['raw_recall_at_topn']:.4f} ({diag['raw_recalled_users']}/{len(tr)})",
        f"- TT-only HR/NDCG={tt_all[0]:.4f}/{tt_all[1]:.4f}",
        f"- TT->DIN HR/NDCG={din_all[0]:.4f}/{din_all[1]:.4f}",
        "",
        "## Sweep",
        "",
        "| alpha | HR | NDCG | cond_HR | cond_NDCG |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in sweep:
        md.append(
            f"| {r['alpha']:.3f} | {r['hr']:.4f} | {r['ndcg']:.4f} | {r['cond_hr']:.4f} | {r['cond_ndcg']:.4f} |"
        )
    md += [
        "",
        f"**Best alpha**: `{best['alpha']:.3f}` "
        f"(HR={best['hr']:.4f}, NDCG={best['ndcg']:.4f}, cond_HR={best['cond_hr']:.4f}, cond_NDCG={best['cond_ndcg']:.4f})",
        "",
    ]
    md_path.write_text("\n".join(md), encoding="utf-8")

    print(f"[Tier3Tune] wrote {json_path}", flush=True)
    print(f"[Tier3Tune] wrote {csv_path}", flush=True)
    print(f"[Tier3Tune] wrote {md_path}", flush=True)


if __name__ == "__main__":
    main()

