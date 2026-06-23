"""从项目根目录 `video_rec` 下运行（请先 cd 到项目根目录）。

训练并保存:
  <你的 rec_env 里的 python> scripts/train_din.py

仅评估（需已有 checkpoints/din_weights.pt）:
  <你的 rec_env 里的 python> scripts/train_din.py --eval-only

说明: Windows 上若直接打 `python` 可能指向「应用商店占位」或系统 Python，
此时常表现为瞬间结束、无任何输出；请用 Anaconda 环境中真实的 python.exe 全路径，
例如:
  & D:/tool/anaconda/envs/rec_env/python.exe scripts/train_din.py --eval-only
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
    print(f"[train_din] cwd={os.getcwd()}", flush=True)
    print(f"[train_din] python={sys.executable}", flush=True)
    print(f"[train_din] argv={sys.argv}", flush=True)

    parser = argparse.ArgumentParser(description="DIN 训练或仅评估")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="不训练，从 checkpoint 加载权重后做 demo 与指标评估",
    )
    parser.add_argument(
        "--subsample-users",
        type=int,
        default=None,
        metavar="N",
        help="评估时随机抽样用户数（默认 TrainConfig.eval_subsample_users）",
    )
    parser.add_argument(
        "--full-eval",
        action="store_true",
        help="对全部 val/test 用户评估（很慢）",
    )
    args = parser.parse_args()

    from recsys.checkpoint import weights_path
    from recsys.config import TrainConfig
    from recsys.pipeline import run_pipeline

    cfg = TrainConfig(do_train=not args.eval_only)
    if args.subsample_users is not None:
        cfg.eval_subsample_users = args.subsample_users
    if args.full_eval:
        cfg.run_full_eval = True

    if args.eval_only:
        wp = weights_path(cfg)
        if not wp.is_file():
            raise FileNotFoundError(
                f"缺少权重: {wp} 不存在。请先训练: 去掉 --eval-only 运行本脚本。"
            )

    run_pipeline(cfg)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
