"""DeepCTR-Torch DIN 对候选列表打分（与 train_deepctr_din_120k / compare_deepctr_ibcf 结构一致）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from deepctr_torch.inputs import SparseFeat, VarLenSparseFeat, get_feature_names
from deepctr_torch.models import DIN

from recsys.hybrid_data import HybridCorpus


def _pad(seq: list[int], max_len: int, value: int = 0) -> list[int]:
    if len(seq) >= max_len:
        return seq[-max_len:]
    return [value] * (max_len - len(seq)) + seq


def _item_cat(corpus: HybridCorpus, item_idx: int) -> int:
    return int(corpus.item_feat[item_idx]["cat_idx"]) if item_idx > 0 else 0


def din_feature_columns(corpus: HybridCorpus, max_len: int):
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


def load_deepctr_din(
    corpus: HybridCorpus,
    max_len: int,
    ckpt: Path,
    device: str,
):
    cols = din_feature_columns(corpus, max_len)
    model = DIN(
        dnn_feature_columns=cols,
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
    return model, get_feature_names(cols)


def score_candidates_din(
    model: DIN,
    feature_names: list[str],
    corpus: HybridCorpus,
    uid: int,
    hist_items: list[int],
    candidates: list[int],
    max_len: int,
    predict_batch_size: int = 4096,
) -> np.ndarray:
    """返回与 candidates 顺序一致的预估分（越高越优先）。"""
    if not candidates:
        return np.array([], dtype=np.float32)
    h_items = _pad(hist_items, max_len)
    h_cats = _pad([_item_cat(corpus, it) for it in hist_items], max_len)
    sl = min(len(hist_items), max_len)
    x = {
        "user_id": np.asarray([uid] * len(candidates), dtype="int64").reshape(-1, 1),
        "item_id": np.asarray(candidates, dtype="int64").reshape(-1, 1),
        "category_id": np.asarray([_item_cat(corpus, it) for it in candidates], dtype="int64").reshape(-1, 1),
        "hist_item_id": np.asarray([h_items] * len(candidates), dtype="int64"),
        "hist_category_id": np.asarray([h_cats] * len(candidates), dtype="int64"),
        "seq_length": np.asarray([sl] * len(candidates), dtype="int64").reshape(-1, 1),
    }
    x = {k: x[k] for k in feature_names}
    pred = model.predict(x, batch_size=predict_batch_size)
    return np.asarray(pred, dtype=np.float32).reshape(-1)


def rerank_by_din(
    model: DIN,
    feature_names: list[str],
    corpus: HybridCorpus,
    uid: int,
    hist_items: list[int],
    candidates: list[int],
    max_len: int,
    topk: int | None = None,
    predict_batch_size: int = 4096,
) -> tuple[list[int], list[float]]:
    s = score_candidates_din(
        model,
        feature_names,
        corpus,
        uid,
        hist_items,
        candidates,
        max_len,
        predict_batch_size=predict_batch_size,
    )
    order = np.argsort(-s)
    ranked = [int(candidates[i]) for i in order]
    scores = [float(s[i]) for i in order]
    if topk is not None:
        ranked = ranked[:topk]
        scores = scores[:topk]
    return ranked, scores


def infer_din_max_len(train_row_hist_lens: list[int]) -> int:
    if not train_row_hist_lens:
        return 10
    avg_len = float(np.mean(train_row_hist_lens))
    return max(10, min(100, int(round(avg_len))))
