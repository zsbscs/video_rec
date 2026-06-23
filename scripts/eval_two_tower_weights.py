"""加载指定双塔 checkpoint，在 val/test 上输出 recall@K（全库检索协议，与训练期诊断一致）。

项目根目录:
  python scripts/eval_two_tower_weights.py
  python scripts/eval_two_tower_weights.py --checkpoint checkpoints/my_two_tower.pt
  python scripts/eval_two_tower_weights.py --checkpoint checkpoints/my_two_tower.pt --ks 100,500,1000
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recsys.checkpoint import two_tower_checkpoint_path_for_load, two_tower_weights_path
from recsys.config import TrainConfig
from recsys.hybrid_data import build_train_val_test, load_hybrid_corpus
from recsys.two_tower import TwoTower, _recall_at_ks


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Two-Tower checkpoint (recall@K)")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="",
        metavar="PATH",
        help="权重 .pt；默认先用环境变量 TWO_TOWER_CKPT，再用 checkpoints/two_tower_weights.pt",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--subsample-users",
        type=int,
        default=0,
        metavar="N",
        help="val/test 各最多抽样用户数；0 表示用配置 eval_subsample_users",
    )
    parser.add_argument("--ks", type=str, default="100,500,1000", help="逗号分隔的 K 列表")
    args = parser.parse_args()

    cfg = TrainConfig()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ckpt: Path
    if args.checkpoint.strip():
        ckpt = Path(args.checkpoint.strip()).expanduser()
        if not ckpt.is_file():
            raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    else:
        ckpt = two_tower_checkpoint_path_for_load(cfg)
        if not ckpt.is_file():
            raise FileNotFoundError(
                f"no weights at {ckpt}; train first or pass --checkpoint / set TWO_TOWER_CKPT"
            )

    ks = [int(x.strip()) for x in args.ks.split(",") if x.strip()]
    if not ks:
        ks = [100, 500, 1000]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    corpus = load_hybrid_corpus(cfg)
    _train_rows, val_rows, test_rows = build_train_val_test(corpus)

    cap = args.subsample_users if args.subsample_users > 0 else cfg.eval_subsample_users
    vr = val_rows if len(val_rows) <= cap else random.sample(val_rows, cap)
    tr = test_rows if len(test_rows) <= cap else random.sample(test_rows, cap)

    model = TwoTower(cfg, corpus).to(device)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()

    rv = _recall_at_ks(model, vr, device, ks)
    rt = _recall_at_ks(model, tr, device, ks)
    out = {
        "checkpoint": str(ckpt.resolve()),
        "device": device,
        "val_users": len(vr),
        "test_users": len(tr),
        "val": rv,
        "test": rt,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
