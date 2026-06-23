"""离线评估入口：Hybrid与/或 DIN。

默认抽样500 个 val/test 用户（可改）。无 checkpoint 时会先训练再评估。

示例（项目根目录）:
  D:\\tool\\anaconda\\envs\\rec_env\\python.exe scripts/evaluate.py --backend hybrid
  D:\\tool\\anaconda\\envs\\rec_env\\python.exe scripts/evaluate.py --backend din --eval-only --subsample-users 300
  D:\\tool\\anaconda\\envs\\rec_env\\python.exe scripts/evaluate.py --backend ibcf --subsample-users 2000
  D:\\tool\\anaconda\\envs\\rec_env\\python.exe scripts/evaluate.py --backend both --subsample-users 1000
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
    parser = argparse.ArgumentParser(description="Hybrid / DIN 离线评估")
    parser.add_argument(
        "--backend",
        choices=["hybrid", "din", "ibcf", "both"],
        default="hybrid",
        help="评估哪条管线（默认 hybrid）；ibcf=物品协同过滤基线",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="仅加载已有权重；若缺权重则报错（不训练）",
    )
    parser.add_argument(
        "--subsample-users",
        type=int,
        default=500,
        metavar="N",
        help="val/test 各随机抽样用户数（full-eval 时忽略）",
    )
    parser.add_argument(
        "--full-eval",
        action="store_true",
        help="全量用户评估（很慢）",
    )
    parser.add_argument(
        "--no-hybrid-csv",
        action="store_true",
        help="Hybrid 评估不写 outputs/hybrid_topk_*.csv",
    )
    parser.add_argument(
        "--verbose-users",
        action="store_true",
        help="Hybrid eval prints per-user target/topK rows",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="需要训练时，Two-Tower / Temporal-DIN / DIN 用较少 epoch（各 1）以尽快出指标",
    )
    args = parser.parse_args()

    from recsys.checkpoint import temporal_din_weights_path, two_tower_weights_path, weights_path
    from recsys.config import TrainConfig
    from recsys.hybrid_pipeline import run_hybrid_pipeline
    from recsys.pipeline import run_pipeline

    def base_cfg() -> TrainConfig:
        c = TrainConfig()
        c.eval_subsample_users = args.subsample_users
        c.run_full_eval = args.full_eval
        c.save_topk_results = not args.no_hybrid_csv
        c.hybrid_eval_verbose = args.verbose_users
        if args.quick:
            c.two_tower_epochs = 1
            c.din_epochs = 1
            c.epochs = 1
        return c

    if args.backend in ("din", "both"):
        cfg = base_cfg()
        cfg.do_train = not args.eval_only
        if args.eval_only and not weights_path(cfg).is_file():
            raise FileNotFoundError(f"DIN 权重不存在: {weights_path(cfg)}，请先训练或去掉 --eval-only")
        print("========== DIN ==========", flush=True)
        _, _, _, m = run_pipeline(cfg)
        print(f"DIN metrics: {m}", flush=True)

    if args.backend == "ibcf":
        cfg = base_cfg()
        print("========== IBCF (item-based CF baseline) ==========", flush=True)
        from recsys.item_cf import run_ibcf_baseline

        _, m = run_ibcf_baseline(cfg)
        print(f"IBCF metrics: {m}", flush=True)

    if args.backend in ("hybrid", "both"):
        cfg = base_cfg()
        cfg.do_train = not args.eval_only
        if args.eval_only:
            tt = two_tower_weights_path(cfg)
            td = temporal_din_weights_path(cfg)
            if not tt.is_file() or not td.is_file():
                raise FileNotFoundError(
                    f"Hybrid 权重不存在: {tt} / {td}，请先训练或去掉 --eval-only"
                )
        print("========== Hybrid ==========", flush=True)
        _, _, _, m = run_hybrid_pipeline(cfg)
        print(f"Hybrid metrics: {m}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
