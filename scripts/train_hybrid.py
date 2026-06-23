"""Two-Tower 召回 + Temporal-DIN 精排.

示例:
  训练并保存:
    & D:/tool/anaconda/envs/rec_env/python.exe scripts/train_hybrid.py
  仅评估:
    & D:/tool/anaconda/envs/rec_env/python.exe scripts/train_hybrid.py --eval-only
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


def main():
    parser = argparse.ArgumentParser(description="Hybrid retrieval+ranking pipeline")
    parser.add_argument("--eval-only", action="store_true", help="加载 two_tower + temporal_din 权重做评估")
    parser.add_argument(
        "--subsample-users",
        type=int,
        default=None,
        metavar="N",
        help="评估时随机抽样用户数（默认用 TrainConfig.eval_subsample_users）",
    )
    parser.add_argument(
        "--full-eval",
        action="store_true",
        help="对全部 val/test 用户评估（很慢）",
    )
    parser.add_argument(
        "--no-save-csv",
        action="store_true",
        help="不写 outputs/hybrid_topk_*.csv",
    )
    parser.add_argument(
        "--two-tower-neg-mode",
        type=str,
        default=None,
        metavar="MODE",
        help="双塔显式负例: popularity | uniform | hard_tag | in_batch_only（默认 TrainConfig）",
    )
    parser.add_argument(
        "--quiet-hybrid-eval",
        action="store_true",
        help="Hybrid 评估不逐用户打印",
    )
    parser.add_argument(
        "--faiss-index",
        type=Path,
        default=None,
        metavar="PATH",
        help="预建双塔物品 Faiss 索引（见 scripts/build_two_tower_faiss_index.py），在线召回只搜引",
    )
    args = parser.parse_args()
    print(
        f"[train_hybrid] full_eval={args.full_eval} eval_only={args.eval_only} "
        f"subsample_users={args.subsample_users}",
        flush=True,
    )

    from recsys.checkpoint import temporal_din_weights_path, two_tower_weights_path
    from recsys.config import TrainConfig
    from recsys.hybrid_pipeline import run_hybrid_pipeline

    cfg = TrainConfig(do_train=not args.eval_only)
    if args.subsample_users is not None:
        cfg.eval_subsample_users = args.subsample_users
    if args.full_eval:
        cfg.run_full_eval = True
    if args.no_save_csv:
        cfg.save_topk_results = False
    if args.two_tower_neg_mode is not None:
        cfg.two_tower_neg_mode = args.two_tower_neg_mode
    if args.quiet_hybrid_eval:
        cfg.hybrid_eval_verbose = False
    if args.faiss_index is not None:
        cfg.match_faiss_index_path = args.faiss_index

    if args.eval_only:
        tt = two_tower_weights_path(cfg)
        td = temporal_din_weights_path(cfg)
        if not tt.is_file() or not td.is_file():
            raise FileNotFoundError(
                f"缺少权重: {tt} 或 {td} 不存在。请先训练:去掉 --eval-only 运行本脚本。"
            )

    run_hybrid_pipeline(cfg)


if __name__ == "__main__":
    print(f"[train_hybrid] boot python={sys.executable}", flush=True)
    print(f"[train_hybrid] cwd={os.getcwd()}", flush=True)
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
