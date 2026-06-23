from __future__ import annotations

import argparse
import os
import random
import sys
import inspect
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from deepctr_torch.callbacks import EarlyStopping
from deepctr_torch.inputs import SparseFeat, VarLenSparseFeat, get_feature_names
from deepctr_torch.models import DIN

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recsys.config import TrainConfig
from recsys.hybrid_data import build_train_val_test, load_hybrid_corpus
from recsys.item_cf import _fit_sparse_cooccurrence


def _bce_logits_loss(y_pred, y_true, reduction: str = "mean"):
    y_true = y_true.float()
    y_pred = y_pred.float()
    return F.binary_cross_entropy_with_logits(y_pred, y_true, reduction=reduction)


def _pad(seq: list[int], max_len: int, value: int = 0) -> list[int]:
    if len(seq) >= max_len:
        return seq[-max_len:]
    return [value] * (max_len - len(seq)) + seq


def _ibcf_candidates(hist_items: list[int], co, topk: int) -> list[int]:
    seen = set(hist_items)
    pool = []
    for it in set(hist_items):
        for j in co.get(int(it), {}).keys():
            if j not in seen:
                pool.append(int(j))
    if not pool:
        return []
    uniq = list(dict.fromkeys(pool))
    return uniq[:topk]


def _build_feature_columns(corpus, max_len: int):
    dnn_feature_columns = [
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
    return dnn_feature_columns


def _item_cat(corpus, item_idx: int) -> int:
    return int(corpus.item_feat[item_idx]["cat_idx"]) if item_idx > 0 else 0


def _build_xy(rows, corpus, max_len: int, rng: random.Random, co, n_easy: int = 4, n_hard: int = 2):
    x = {
        "user_id": [],
        "item_id": [],
        "category_id": [],
        "hist_item_id": [],
        "hist_category_id": [],
        "seq_length": [],
    }
    y = []
    for uid, hist, tgt in rows:
        hist_items = [x[0] for x in hist]
        pos_item, _ts = tgt
        seen = set(hist_items + [pos_item])
        h_items = _pad(hist_items, max_len)
        h_cats = _pad([_item_cat(corpus, it) for it in hist_items], max_len)
        sl = min(len(hist_items), max_len)

        def add_sample(item_idx: int, label: float):
            x["user_id"].append(int(uid))
            x["item_id"].append(int(item_idx))
            x["category_id"].append(_item_cat(corpus, int(item_idx)))
            x["hist_item_id"].append(h_items)
            x["hist_category_id"].append(h_cats)
            x["seq_length"].append(sl)
            y.append(float(label))

        add_sample(pos_item, 1.0)

        hard_pool = [z for z in _ibcf_candidates(hist_items, co, 100) if z not in seen]
        for _ in range(n_hard):
            if hard_pool:
                add_sample(rng.choice(hard_pool), 0.0)
            else:
                ni = rng.randint(1, corpus.n_items)
                while ni in seen:
                    ni = rng.randint(1, corpus.n_items)
                add_sample(ni, 0.0)
        for _ in range(n_easy):
            ni = rng.randint(1, corpus.n_items)
            while ni in seen:
                ni = rng.randint(1, corpus.n_items)
            add_sample(ni, 0.0)

    for k in ("user_id", "item_id", "category_id", "seq_length"):
        x[k] = np.asarray(x[k], dtype="int64").reshape(-1, 1)
    x["hist_item_id"] = np.asarray(x["hist_item_id"], dtype="int64")
    x["hist_category_id"] = np.asarray(x["hist_category_id"], dtype="int64")
    y = np.asarray(y, dtype="float32")
    return x, y


def _load_dssm_item_emb(model: DIN, corpus, device: str):
    ckpt_paths = [Path("checkpoints/two_tower_dssm.pt"), Path("checkpoints/two_tower_weights.pt")]
    for p in ckpt_paths:
        if not p.is_file():
            continue
        st = torch.load(p, map_location=device)
        w = st.get("item_id_emb.weight")
        if isinstance(w, torch.Tensor) and w.shape[0] == corpus.n_items + 1:
            emb = model.embedding_dict["item_id"] if "item_id" in model.embedding_dict else None
            if emb is not None and emb.weight.shape == w.shape:
                with torch.no_grad():
                    emb.weight.copy_(w.to(emb.weight.device, dtype=emb.weight.dtype))
                print(f"[deepctr_din] loaded item embedding from {p}", flush=True)
                return str(p)
    print("[deepctr_din] DSSM item embedding not found, random init", flush=True)
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Train DeepCTR-Torch DIN on MicroLens-100k (120k samples default). "
        "Defaults tuned for stronger ranking vs IBCF: more hard negatives + longer training."
    )
    parser.add_argument("--train-samples", type=int, default=120000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--subsample-users", type=int, default=2000)
    parser.add_argument("--n-hard", type=int, default=4, help="IBCF-style hard negatives per pos (was 2)")
    parser.add_argument("--n-easy", type=int, default=2, help="Uniform random negatives per pos")
    parser.add_argument("--pos-weight", type=float, default=2.5, help="Upweight positive in BCE")
    parser.add_argument("--activation", type=str, default="relu")
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Adam LR; try 5e-4 if val loss unstable",
    )
    parser.add_argument(
        "--checkpoint-out",
        type=Path,
        default=Path("checkpoints/deepctr_din_120k.pt"),
        help="Where to save state_dict (train multiple variants then pick_best_din_100k.py)",
    )
    args = parser.parse_args()

    cfg = TrainConfig()
    cfg.eval_subsample_users = args.subsample_users
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    corpus = load_hybrid_corpus(cfg)
    train_rows, val_rows, _test_rows = build_train_val_test(corpus)
    if len(train_rows) > args.train_samples:
        train_rows = rng.sample(train_rows, args.train_samples)
    avg_len = float(np.mean([len(h) for _u, h, _t in train_rows])) if train_rows else float(cfg.max_len)
    max_len = max(10, min(100, int(round(avg_len))))
    print(f"[deepctr_din] train_rows={len(train_rows)} avg_hist_len={avg_len:.2f} max_len={max_len}", flush=True)

    train_hists = [[x[0] for x in h] for _u, h, _t in train_rows]
    co, _deg = _fit_sparse_cooccurrence(train_hists)
    xv, yv = _build_xy(val_rows[:2000], corpus, max_len, rng, co, n_easy=args.n_easy, n_hard=args.n_hard)
    xt, yt = _build_xy(train_rows, corpus, max_len, rng, co, n_easy=args.n_easy, n_hard=args.n_hard)

    dnn_feature_columns = _build_feature_columns(corpus, max_len)
    feature_names = get_feature_names(dnn_feature_columns)
    xt = {k: xt[k] for k in feature_names}
    xv = {k: xv[k] for k in feature_names}

    model = DIN(
        dnn_feature_columns=dnn_feature_columns,
        history_feature_list=["item_id", "category_id"],
        dnn_hidden_units=(256, 128, 64),
        dnn_activation=args.activation,
        att_hidden_size=(64, 16),
        dnn_dropout=0.2,
        device=device,
    )
    _load_dssm_item_emb(model, corpus, device)
    model.compile(
        optimizer=torch.optim.Adam(model.parameters(), lr=float(args.lr)),
        loss=_bce_logits_loss,
        metrics=["binary_crossentropy", "auc"],
    )
    es = EarlyStopping(monitor="val_binary_crossentropy", mode="min", patience=2, verbose=1)
    sw = np.where(yt > 0.5, float(args.pos_weight), 1.0).astype("float32")
    fit_sig = inspect.signature(model.fit)
    fit_kwargs = dict(
        batch_size=args.batch_size,
        epochs=args.epochs,
        verbose=2,
        validation_data=(xv, yv),
        callbacks=[es],
    )
    if "sample_weight" in fit_sig.parameters:
        fit_kwargs["sample_weight"] = sw
    try:
        model.fit(xt, yt, **fit_kwargs)
    except AssertionError as e:
        print(f"[deepctr_din] dice activation assertion: {e}; fallback to relu", flush=True)
        model = DIN(
            dnn_feature_columns=dnn_feature_columns,
            history_feature_list=["item_id", "category_id"],
            dnn_hidden_units=(256, 128, 64),
            dnn_activation="relu",
            att_hidden_size=(64, 16),
            dnn_dropout=0.2,
            device=device,
        )
        _load_dssm_item_emb(model, corpus, device)
        model.compile(
            optimizer=torch.optim.Adam(model.parameters(), lr=float(args.lr)),
            loss=_bce_logits_loss,
            metrics=["binary_crossentropy", "auc"],
        )
        fit_sig = inspect.signature(model.fit)
        fit_kwargs = dict(
            batch_size=args.batch_size,
            epochs=args.epochs,
            verbose=2,
            validation_data=(xv, yv),
            callbacks=[es],
        )
        if "sample_weight" in fit_sig.parameters:
            fit_kwargs["sample_weight"] = sw
        model.fit(xt, yt, **fit_kwargs)
    out = Path(args.checkpoint_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    print(f"[deepctr_din] saved -> {out}", flush=True)


if __name__ == "__main__":
    main()

