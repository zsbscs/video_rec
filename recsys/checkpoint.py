from __future__ import annotations

import os
from pathlib import Path

from recsys.config import TrainConfig
from recsys.model import resolve_device


def weights_path(cfg: TrainConfig) -> Path:
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    return cfg.checkpoint_dir / cfg.weights_filename


def two_tower_weights_path(cfg: TrainConfig) -> Path:
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    return cfg.checkpoint_dir / cfg.two_tower_weights_filename


def two_tower_checkpoint_path_for_load(cfg: TrainConfig) -> Path:
    """训练产物默认路径；部署时可设环境变量 ``TWO_TOWER_CKPT`` 指向其它 .pt 文件。"""
    raw = os.environ.get("TWO_TOWER_CKPT", "").strip()
    if raw:
        p = Path(raw).expanduser()
        if p.is_file():
            return p
        print(f"[checkpoint] TWO_TOWER_CKPT not found ({p}), using default two_tower_weights_path", flush=True)
    return two_tower_weights_path(cfg)


def temporal_din_weights_path(cfg: TrainConfig) -> Path:
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    return cfg.checkpoint_dir / cfg.temporal_din_weights_filename


def temporal_din_checkpoint_path_for_load(cfg: TrainConfig) -> Path:
    """默认 ``temporal_din_weights.pt``；部署或离线评估可设 ``TEMPORAL_DIN_CKPT``。"""
    raw = os.environ.get("TEMPORAL_DIN_CKPT", "").strip()
    if raw:
        p = Path(raw).expanduser()
        if p.is_file():
            return p
        print(f"[checkpoint] TEMPORAL_DIN_CKPT not found ({p}), using default temporal_din_weights_path", flush=True)
    return temporal_din_weights_path(cfg)


def save_din_weights(model, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Saved model weights to {path}", flush=True)


def load_din_weights(model, path: Path) -> None:
    import torch

    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Train first with do_train=True, or check weights_filename / checkpoint_dir."
        )
    device = resolve_device()
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(path, map_location=device)
    model.load_state_dict(state, strict=True)
    print(f"Loaded model weights from {path}", flush=True)
