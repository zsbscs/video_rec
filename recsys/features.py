from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from deepctr_torch.inputs import DenseFeat, SparseFeat, VarLenSparseFeat, get_feature_names

from recsys.config import TrainConfig
from recsys.dataset import EncodedCorpus


@dataclass
class InputBuilder:
    max_len: int
    item_feat_map: dict
    default_feat: dict

    def pad_or_truncate(self, seq: list[int]) -> list[int]:
        if len(seq) >= self.max_len:
            return seq[-self.max_len :]
        return [0] * (self.max_len - len(seq)) + seq

    def build_input_from_rows(self, rows: list[tuple[int, list[int], int, int]]):
        x = {
            "user_id": [],
            "item_id": [],
            "item_cat": [],
            "item_like_log": [],
            "item_view_log": [],
            "title_len": [],
            "hist_item_id": [],
            "seq_length": [],
        }
        y = []
        for uid, hist, item, label in rows:
            f = self.item_feat_map.get(item, self.default_feat)
            x["user_id"].append(uid)
            x["item_id"].append(item)
            x["item_cat"].append(f["item_cat"])
            x["item_like_log"].append(f["item_like_log"])
            x["item_view_log"].append(f["item_view_log"])
            x["title_len"].append(f["title_len"])
            x["hist_item_id"].append(self.pad_or_truncate(hist))
            x["seq_length"].append(min(len(hist), self.max_len))
            y.append(label)

        x["user_id"] = np.array(x["user_id"], dtype="int64")
        x["item_id"] = np.array(x["item_id"], dtype="int64")
        x["item_cat"] = np.array(x["item_cat"], dtype="int64")
        x["item_like_log"] = np.array(x["item_like_log"], dtype="float32")
        x["item_view_log"] = np.array(x["item_view_log"], dtype="float32")
        x["title_len"] = np.array(x["title_len"], dtype="float32")
        x["hist_item_id"] = np.array(x["hist_item_id"], dtype="int64")
        x["seq_length"] = np.array(x["seq_length"], dtype="int64")
        y_arr = np.array(y, dtype="float32")
        return x, y_arr


def make_feature_columns(cfg: TrainConfig, corpus: EncodedCorpus):
    n_users = len(corpus.user2idx) + 1
    n_items = corpus.num_items + 1
    n_tags = len(corpus.tag2idx) + 1
    feature_columns = [
        SparseFeat("user_id", vocabulary_size=n_users, embedding_dim=16),
        SparseFeat("item_id", vocabulary_size=n_items, embedding_dim=16),
        SparseFeat("item_cat", vocabulary_size=n_tags, embedding_dim=8),
        DenseFeat("item_like_log", 1),
        DenseFeat("item_view_log", 1),
        DenseFeat("title_len", 1),
        VarLenSparseFeat(
            SparseFeat("hist_item_id", vocabulary_size=n_items, embedding_dim=16, embedding_name="item_id"),
            maxlen=cfg.max_len,
            length_name="seq_length",
        ),
    ]
    _ = get_feature_names(feature_columns)
    return feature_columns
