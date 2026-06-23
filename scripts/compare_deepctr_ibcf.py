from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from deepctr_torch.inputs import SparseFeat, VarLenSparseFeat, get_feature_names
from deepctr_torch.models import DIN

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recsys.config import TrainConfig
from recsys.hybrid_data import build_train_val_test, load_hybrid_corpus
from recsys.item_cf import _fit_sparse_cooccurrence, score_candidates_ibcf


def _pad(seq: list[int], max_len: int, value: int = 0) -> list[int]:
    if len(seq) >= max_len:
        return seq[-max_len:]
    return [value] * (max_len - len(seq)) + seq


def _hr_ndcg(target: int, ranked: list[int], k: int):
    top = ranked[:k]
    if target in top:
        r = top.index(target) + 1
        return 1.0, float(1.0 / np.log2(r + 1))
    return 0.0, 0.0


def _item_cat(corpus, item_idx: int) -> int:
    return int(corpus.item_feat[item_idx]["cat_idx"]) if item_idx > 0 else 0


def _item_tag(corpus, item_idx: int) -> int:
    return int(corpus.item_feat[item_idx]["tag_idx"]) if item_idx > 0 else 0


def _sample_eval_rows(rows, n_users: int, rng: random.Random):
    if n_users <= 0 or len(rows) <= n_users:
        return rows
    return rng.sample(rows, n_users)


def _build_candidate_cache(rows, n_items: int, num_neg: int, rng: random.Random):
    cache = []
    for uid, hist, tgt in rows:
        hist_items = [x[0] for x in hist]
        target_item, _target_ts = tgt
        seen = set(hist_items + [target_item])
        negs = []
        while len(negs) < num_neg:
            x = rng.randint(1, n_items)
            if x not in seen:
                negs.append(x)
        cache.append((uid, hist_items, [target_item] + negs))
    return cache


def _feature_columns_din(corpus, max_len: int):
    """Match scripts/train_deepctr_din_120k.py (no tag fields)."""
    return [
        SparseFeat("user_id", vocabulary_size=corpus.n_users + 1, embedding_dim=16),
        SparseFeat("item_id", vocabulary_size=corpus.n_items + 1, embedding_dim=16),
        SparseFeat("category_id", vocabulary_size=corpus.n_cats + 1, embedding_dim=8),
        VarLenSparseFeat(
            SparseFeat("hist_item_id", vocabulary_size=corpus.n_items + 1, embedding_dim=16, embedding_name="item_id"),
            maxlen=max_len,
            length_name="seq_length",
        ),
        VarLenSparseFeat(
            SparseFeat(
                "hist_category_id",
                vocabulary_size=corpus.n_cats + 1,
                embedding_dim=8,
                embedding_name="category_id",
            ),
            maxlen=max_len,
            length_name="seq_length",
        ),
    ]


def _build_deepctr_model(corpus, max_len: int, ckpt: Path, device: str):
    dnn_feature_columns = _feature_columns_din(corpus, max_len)
    model = DIN(
        dnn_feature_columns=dnn_feature_columns,
        history_feature_list=["item_id", "category_id"],
        dnn_hidden_units=(256, 128, 64),
        dnn_activation="relu",
        att_hidden_size=(64, 16),
        dnn_dropout=0.2,
        device=device,
    )
    try:
        state = torch.load(ckpt, map_location=device, weights_only=False)
    except TypeError:
        state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, get_feature_names(dnn_feature_columns)


def _predict_deepctr_scores(model, feature_names, corpus, uid: int, hist_items: list[int], cands: list[int], max_len: int):
    h_items = _pad(hist_items, max_len)
    h_cats = _pad([_item_cat(corpus, it) for it in hist_items], max_len)
    h_tags = _pad([_item_tag(corpus, it) for it in hist_items], max_len)
    sl = min(len(hist_items), max_len)
    x = {
        "user_id": np.asarray([uid] * len(cands), dtype="int64").reshape(-1, 1),
        "item_id": np.asarray(cands, dtype="int64").reshape(-1, 1),
        "category_id": np.asarray([_item_cat(corpus, it) for it in cands], dtype="int64").reshape(-1, 1),
        "tag_id": np.asarray([_item_tag(corpus, it) for it in cands], dtype="int64").reshape(-1, 1),
        "hist_item_id": np.asarray([h_items] * len(cands), dtype="int64"),
        "hist_category_id": np.asarray([h_cats] * len(cands), dtype="int64"),
        "hist_tag_id": np.asarray([h_tags] * len(cands), dtype="int64"),
        "seq_length": np.asarray([sl] * len(cands), dtype="int64").reshape(-1, 1),
    }
    x = {k: x[k] for k in feature_names}
    pred = model.predict(x, batch_size=4096)
    return np.asarray(pred).reshape(-1)


def main():
    parser = argparse.ArgumentParser(description="Compare DeepCTR DIN vs IBCF on MicroLens (1 pos + N neg, shuffled)")
    parser.add_argument("--subsample-users", type=int, default=2000)
    parser.add_argument("--num-neg-eval", type=int, default=100)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--maxlen",
        type=int,
        default=0,
        help="Behavior sequence cap; 0 = auto (same rule as train_deepctr_*_120k: mean train hist length clipped to [10,100]).",
    )
    parser.add_argument("--deepctr-ckpt", type=Path, default=Path("checkpoints/deepctr_din_120k.pt"))
    parser.add_argument("--json-out", type=Path, default=None, help="Write one metrics record as JSON for aggregation.")
    args = parser.parse_args()

    cfg = TrainConfig()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    corpus = load_hybrid_corpus(cfg)
    train_rows, _val_rows, test_rows = build_train_val_test(corpus)
    if args.maxlen > 0:
        max_len = args.maxlen
    else:
        avg_len = float(np.mean([len(h) for _u, h, _t in train_rows])) if train_rows else 10.0
        max_len = max(10, min(100, int(round(avg_len))))
    print(f"[DeepCTRvsIBCF] max_len={max_len} dataset=MicroLens-100k", flush=True)

    tr = _sample_eval_rows(test_rows, args.subsample_users, rng)
    cache = _build_candidate_cache(tr, corpus.n_items, args.num_neg_eval, rng)

    train_hists = [[x[0] for x in hist] for _uid, hist, _tgt in train_rows]
    co, deg = _fit_sparse_cooccurrence(train_hists)
    model, feature_names = _build_deepctr_model(corpus, max_len, args.deepctr_ckpt, device)

    hit_ib, nd_ib = 0.0, 0.0
    hit_dc, nd_dc = 0.0, 0.0
    for uid, hist_items, cands_all in cache:
        target = cands_all[0]
        cands = list(cands_all)
        rng.shuffle(cands)
        s_ib = score_candidates_ibcf(hist_items, cands, co, deg)
        r_ib = [cands[i] for i in np.argsort(-s_ib).tolist()]
        h, n = _hr_ndcg(target, r_ib, args.topk)
        hit_ib += h
        nd_ib += n

        s_dc = _predict_deepctr_scores(model, feature_names, corpus, uid, hist_items, cands, max_len)
        r_dc = [cands[i] for i in np.argsort(-s_dc).tolist()]
        h, n = _hr_ndcg(target, r_dc, args.topk)
        hit_dc += h
        nd_dc += n

    n_users = max(1, len(cache))
    print(f"[DeepCTRvsIBCF] protocol=one_pos_plus_{args.num_neg_eval}_sampled_negs users={len(cache)} topk={args.topk}", flush=True)
    print(f"[DeepCTRvsIBCF][IBCF] HR@{args.topk}={hit_ib/n_users:.4f} NDCG@{args.topk}={nd_ib/n_users:.4f}", flush=True)
    print(
        f"[DeepCTRvsIBCF][DeepCTR-DIN] HR@{args.topk}={hit_dc/n_users:.4f} NDCG@{args.topk}={nd_dc/n_users:.4f}",
        flush=True,
    )

    if args.json_out is not None:
        rec = {
            "dataset": "MicroLens-100k",
            "protocol": f"one_pos_plus_{args.num_neg_eval}_uniform_negs_shuffled",
            "eval_users": n_users,
            "max_len": max_len,
            "topk": args.topk,
            "seed": args.seed,
            "model_type": "din",
            "checkpoint": str(args.deepctr_ckpt),
            "IBCF": {"HR": round(hit_ib / n_users, 6), "NDCG": round(nd_ib / n_users, 6)},
            "DeepCTR": {"HR": round(hit_dc / n_users, 6), "NDCG": round(nd_dc / n_users, 6)},
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[DeepCTRvsIBCF] wrote {args.json_out}", flush=True)


if __name__ == "__main__":
    main()

