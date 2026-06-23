"""Item-based CF 基线评估（与 DIN 相同划分与 HR@K / NDCG@K 协议）。

示例:
  python scripts/evaluate_ibcf.py
  python scripts/evaluate_ibcf.py --full-eval
  python scripts/evaluate_ibcf.py --subsample-users 2000
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="IBCF 基线评估")
    parser.add_argument(
        "--subsample-users",
        type=int,
        default=None,
        metavar="N",
        help="val/test 各抽样用户数（默认使用 TrainConfig.eval_subsample_users）",
    )
    parser.add_argument(
        "--full-eval",
        action="store_true",
        help="全量用户评估",
    )
    args = parser.parse_args()

    from recsys.config import TrainConfig
    from recsys.item_cf import run_ibcf_baseline

    cfg = TrainConfig()
    cfg.run_full_eval = args.full_eval
    if args.subsample_users is not None:
        cfg.eval_subsample_users = args.subsample_users

    _, metrics = run_ibcf_baseline(cfg)
    print(f"[IBCF] metrics: {metrics}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
