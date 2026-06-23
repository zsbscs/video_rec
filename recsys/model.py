from __future__ import annotations

from deepctr_torch.models import DIN

from recsys.features import make_feature_columns
from recsys.config import TrainConfig
from recsys.dataset import EncodedCorpus


def resolve_device() -> str:
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def build_din(cfg: TrainConfig, corpus: EncodedCorpus):
    feature_columns = make_feature_columns(cfg, corpus)
    device = resolve_device()
    model = DIN(
        dnn_feature_columns=feature_columns,
        history_feature_list=["item_id"],
        device=device,
    )
    model.compile("adam", "binary_crossentropy", metrics=["auc", "binary_crossentropy"])
    return model, feature_columns
