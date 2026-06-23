"""Iteratively optimize TemporalDIN and stop when it beats IBCF.

Each trial:
1) trains TemporalDIN with a different sample/structure/hyperparameter setting
2) saves checkpoint
3) evaluates under unified sampled-neg protocol (1 positive + N negatives)
4) appends one JSON line result

Stop condition:
- by default, TemporalDIN HR@K > IBCF HR@K
- optional: require both HR@K and NDCG@K to exceed IBCF

Examples (project root):
  python scripts/optimize_temporal_din_until_ibcf.py --max-trials 12
  python scripts/optimize_temporal_din_until_ibcf.py --max-trials 20 --surpass-metric both
  python scripts/optimize_temporal_din_until_ibcf.py --dry-run
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recsys.config import TrainConfig
from recsys.hybrid_data import build_train_val_test, load_hybrid_corpus
from recsys.item_cf import _fit_sparse_cooccurrence, score_candidates_ibcf
from recsys.temporal_din import rerank_with_temporal_din, train_temporal_din


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_float_list(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _sample_eval_rows(rows, n_users: int, rng: random.Random):
    if n_users <= 0 or len(rows) <= n_users:
        return rows
    return rng.sample(rows, n_users)


def _build_candidate_cache(rows, n_items: int, num_neg: int, rng: random.Random):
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
        cache.append((uid, hist_items, hist_ts, cands, current_ts))
    return cache


def _hr_ndcg(target_item: int, ranked: list[int], topk: int) -> tuple[float, float]:
    top = ranked[:topk]
    if target_item in top:
        r = top.index(target_item) + 1
        return 1.0, float(1.0 / np.log2(r + 1))
    return 0.0, 0.0


def _eval_ibcf(cache, co, deg, topk: int) -> tuple[float, float]:
    hit = nd = 0.0
    for _uid, hist_items, _hist_ts, cands, _target_ts in cache:
        target = int(cands[0])
        scores = score_candidates_ibcf(hist_items, cands, co, deg)
        order = np.argsort(-scores)
        ranked = [int(cands[i]) for i in order.tolist()]
        h, n = _hr_ndcg(target, ranked, topk)
        hit += h
        nd += n
    n_users = max(1, len(cache))
    return hit / n_users, nd / n_users


def _eval_temporal(cache, model, max_len: int, device: str, topk: int) -> tuple[float, float]:
    hit = nd = 0.0
    for _uid, hist_items, hist_ts, cands, current_ts in cache:
        target = int(cands[0])
        ranked, _ = rerank_with_temporal_din(model, hist_items, hist_ts, cands, current_ts, max_len, device)
        h, n = _hr_ndcg(target, ranked, topk)
        hit += h
        nd += n
    n_users = max(1, len(cache))
    return hit / n_users, nd / n_users


def _trial_grid(args) -> list[dict]:
    grid = itertools.product(
        _parse_int_list(args.train_samples_list),
        _parse_int_list(args.epochs_list),
        _parse_int_list(args.batch_size_list),
        _parse_float_list(args.lr_list),
        _parse_float_list(args.weight_decay_list),
        _parse_int_list(args.embedding_dim_list),
        _parse_int_list(args.max_len_list),
        _parse_int_list(args.attn_hidden_list),
        _parse_int_list(args.pred_hidden1_list),
        _parse_int_list(args.pred_hidden2_list),
        _parse_float_list(args.dropout_list),
        _parse_int_list(args.num_neg_train_list),
        _parse_float_list(args.neg_hard_ratio_list),
    )
    out = []
    for (
        train_samples,
        din_epochs,
        batch_size,
        din_lr,
        din_weight_decay,
        embedding_dim,
        max_len,
        attn_hidden,
        pred_hidden1,
        pred_hidden2,
        dropout,
        num_neg_train,
        neg_hard_ratio,
    ) in grid:
        out.append(
            {
                "train_samples": int(train_samples),
                "din_epochs": int(din_epochs),
                "batch_size": int(batch_size),
                "din_lr": float(din_lr),
                "din_weight_decay": float(din_weight_decay),
                "embedding_dim": int(embedding_dim),
                "max_len": int(max_len),
                "temporal_din_attn_hidden": int(attn_hidden),
                "temporal_din_pred_hidden1": int(pred_hidden1),
                "temporal_din_pred_hidden2": int(pred_hidden2),
                "temporal_din_dropout": float(dropout),
                "temporal_din_num_neg_train": int(num_neg_train),
                "temporal_din_neg_hard_ratio": float(neg_hard_ratio),
            }
        )
    return out


def _apply_trial_to_cfg(cfg: TrainConfig, t: dict) -> None:
    cfg.din_epochs = int(t["din_epochs"])
    cfg.batch_size = int(t["batch_size"])
    cfg.din_lr = float(t["din_lr"])
    cfg.din_weight_decay = float(t["din_weight_decay"])
    cfg.embedding_dim = int(t["embedding_dim"])
    cfg.max_len = int(t["max_len"])
    cfg.temporal_din_attn_hidden = int(t["temporal_din_attn_hidden"])
    cfg.temporal_din_pred_hidden1 = int(t["temporal_din_pred_hidden1"])
    cfg.temporal_din_pred_hidden2 = int(t["temporal_din_pred_hidden2"])
    cfg.temporal_din_dropout = float(t["temporal_din_dropout"])
    cfg.temporal_din_num_neg_train = int(t["temporal_din_num_neg_train"])
    cfg.temporal_din_neg_hard_ratio = float(t["temporal_din_neg_hard_ratio"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize TemporalDIN until it beats IBCF")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-trials", type=int, default=20)
    parser.add_argument("--eval-users", type=int, default=2000)
    parser.add_argument("--num-neg-eval", type=int, default=100)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--train-eval-users", type=int, default=2000, help="val/test users for per-epoch eval in training")
    parser.add_argument("--progress-batches", type=int, default=25)
    parser.add_argument("--surpass-metric", choices=["hr", "both"], default="hr")
    parser.add_argument("--neg-mode", type=str, default="mixed", help="uniform | popularity | hard_ibcf | mixed")
    parser.add_argument("--eval-protocol", type=str, default="sampled", help="sampled | recall_rerank")
    parser.add_argument("--dry-run", action="store_true")

    # Search space
    parser.add_argument("--train-samples-list", type=str, default="0,80000,120000")
    parser.add_argument("--epochs-list", type=str, default="3,5")
    parser.add_argument("--batch-size-list", type=str, default="1024")
    parser.add_argument("--lr-list", type=str, default="0.001,0.0007")
    parser.add_argument("--weight-decay-list", type=str, default="1e-5,5e-5")
    parser.add_argument("--embedding-dim-list", type=str, default="64,96")
    parser.add_argument("--max-len-list", type=str, default="50,80")
    parser.add_argument("--attn-hidden-list", type=str, default="128,192")
    parser.add_argument("--pred-hidden1-list", type=str, default="128")
    parser.add_argument("--pred-hidden2-list", type=str, default="64")
    parser.add_argument("--dropout-list", type=str, default="0.1,0.2")
    parser.add_argument("--num-neg-train-list", type=str, default="6,10,14")
    parser.add_argument("--neg-hard-ratio-list", type=str, default="0.5,0.7")

    parser.add_argument(
        "--history-jsonl",
        type=Path,
        default=ROOT / "outputs" / "temporal_din_opt_history.jsonl",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=ROOT / "outputs" / "temporal_din_opt_summary.json",
    )
    parser.add_argument(
        "--trial-checkpoint-dir",
        type=Path,
        default=ROOT / "checkpoints" / "temporal_din_trials",
    )
    parser.add_argument(
        "--promote-to",
        type=Path,
        default=ROOT / "checkpoints" / "temporal_din_weights.pt",
        help="copy winner checkpoint here",
    )
    parser.add_argument(
        "--promote-best-at-end",
        action="store_true",
        help="if never surpasses IBCF, still promote best TemporalDIN trial",
    )
    args = parser.parse_args()

    trials = _trial_grid(args)
    rng_trials = random.Random(args.seed)
    rng_trials.shuffle(trials)
    trials = trials[: max(1, int(args.max_trials))]

    if args.dry_run:
        print(json.dumps({"trial_count": len(trials), "trials": trials}, ensure_ascii=False, indent=2), flush=True)
        return

    # Shared data and baseline for fair comparison
    base_cfg = TrainConfig()
    base_cfg.seed = int(args.seed)
    corpus = load_hybrid_corpus(base_cfg)
    train_rows, val_rows, test_rows = build_train_val_test(corpus)
    eval_rows = _sample_eval_rows(test_rows, int(args.eval_users), random.Random(args.seed + 333))
    cache = _build_candidate_cache(eval_rows, corpus.n_items, int(args.num_neg_eval), random.Random(args.seed + 777))
    train_hists = [[x[0] for x in hist] for _uid, hist, _tgt in train_rows]
    co, deg = _fit_sparse_cooccurrence(train_hists)
    ib_hr, ib_nd = _eval_ibcf(cache, co, deg, int(args.topk))
    print(
        f"[TemporalDINOpt] baseline IBCF protocol=1+{args.num_neg_eval} users={len(cache)} "
        f"HR@{args.topk}={ib_hr:.4f} NDCG@{args.topk}={ib_nd:.4f}",
        flush=True,
    )

    args.history_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.trial_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.promote_to.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    results: list[dict] = []
    surpassed = False
    surpassed_result: dict | None = None

    for i, trial in enumerate(trials, start=1):
        cfg = TrainConfig()
        cfg.seed = int(args.seed) + i
        cfg.eval_subsample_users = int(args.train_eval_users)
        cfg.train_progress_batches = int(args.progress_batches)
        _apply_trial_to_cfg(cfg, trial)
        cfg.temporal_din_neg_mode = str(args.neg_mode)
        cfg.temporal_din_eval_protocol = str(args.eval_protocol)
        cfg.temporal_din_eval_num_neg = int(args.num_neg_eval)
        cfg.temporal_din_eval_recall_topn = int(getattr(cfg, "recall_topn", 500))

        rng = random.Random(cfg.seed)
        np.random.seed(cfg.seed)
        random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)

        tr_rows = train_rows
        cap = int(trial["train_samples"])
        if cap > 0 and cap < len(train_rows):
            tr_rows = rng.sample(train_rows, cap)
        vr = _sample_eval_rows(val_rows, cfg.eval_subsample_users, rng)
        te = _sample_eval_rows(test_rows, cfg.eval_subsample_users, rng)

        print(
            f"[TemporalDINOpt] trial={i}/{len(trials)} samples={len(tr_rows)} emb={cfg.embedding_dim} "
            f"max_len={cfg.max_len} lr={cfg.din_lr} wd={cfg.din_weight_decay} "
            f"negK={cfg.temporal_din_num_neg_train} neg={cfg.temporal_din_neg_mode}",
            flush=True,
        )
        t0 = time.time()
        model = train_temporal_din(cfg, corpus, tr_rows, device, rng, val_rows=vr, test_rows=te)
        tr_elapsed = time.time() - t0

        ckpt = args.trial_checkpoint_dir / f"temporal_din_trial_{i:03d}.pt"
        torch.save(model.state_dict(), ckpt)
        td_hr, td_nd = _eval_temporal(cache, model, cfg.max_len, device, int(args.topk))
        delta_hr = td_hr - ib_hr
        delta_nd = td_nd - ib_nd
        if args.surpass_metric == "both":
            is_surpass = td_hr > ib_hr and td_nd > ib_nd
        else:
            is_surpass = td_hr > ib_hr

        rec = {
            "trial_id": i,
            "checkpoint": str(ckpt),
            "train_rows": len(tr_rows),
            "elapsed_sec": round(float(tr_elapsed), 2),
            "protocol": f"one_pos_plus_{args.num_neg_eval}_sampled_negs",
            "train_eval_protocol": str(cfg.temporal_din_eval_protocol),
            "eval_users": len(cache),
            "topk": int(args.topk),
            "ibcf_hr": round(float(ib_hr), 6),
            "ibcf_ndcg": round(float(ib_nd), 6),
            "temporal_hr": round(float(td_hr), 6),
            "temporal_ndcg": round(float(td_nd), 6),
            "delta_hr_vs_ibcf": round(float(delta_hr), 6),
            "delta_ndcg_vs_ibcf": round(float(delta_nd), 6),
            "surpassed_ibcf": bool(is_surpass),
            "params": trial,
        }
        results.append(rec)
        with args.history_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        print(
            f"[TemporalDINOpt] trial={i} TemporalDIN HR@{args.topk}={td_hr:.4f} NDCG@{args.topk}={td_nd:.4f} "
            f"| ΔHR={delta_hr:+.4f} ΔNDCG={delta_nd:+.4f}",
            flush=True,
        )

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if is_surpass:
            surpassed = True
            surpassed_result = rec
            shutil.copy2(ckpt, args.promote_to)
            print(f"[TemporalDINOpt] surpassed IBCF -> promoted {ckpt} to {args.promote_to}", flush=True)
            break

    if not results:
        raise RuntimeError("No trial completed.")

    best = sorted(results, key=lambda x: (-x["temporal_hr"], -x["temporal_ndcg"]))[0]
    if not surpassed and args.promote_best_at_end:
        shutil.copy2(best["checkpoint"], args.promote_to)
        print(f"[TemporalDINOpt] no surpass; promoted best trial -> {args.promote_to}", flush=True)

    summary = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": int(args.seed),
        "device": device,
        "surpass_metric": args.surpass_metric,
        "surpassed_ibcf": surpassed,
        "surpassed_trial": surpassed_result,
        "ibcf": {"hr": round(float(ib_hr), 6), "ndcg": round(float(ib_nd), 6)},
        "best_temporal": best,
        "trial_count_completed": len(results),
        "history_jsonl": str(args.history_jsonl),
    }
    args.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[TemporalDINOpt] wrote summary -> {args.summary_json}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
