"""在 MicroLens-100k 上对比多个 DeepCTR DIN 权重，按 HR@10（1+100 均匀负例协议）选最优。

用法（项目根目录）:
  # 先训练若干变体
  python scripts/train_deepctr_din_120k.py --checkpoint-out checkpoints/din_A.pt
  python scripts/train_deepctr_din_120k.py --n-hard 6 --epochs 14 --lr 5e-4 --checkpoint-out checkpoints/din_B.pt

  # 评估并晋升最优到 deepctr_din_120k.pt（供 deploy / hybrid 使用）
  python scripts/pick_best_din_100k.py --ckpts checkpoints/din_A.pt checkpoints/din_B.pt checkpoints/deepctr_din_120k.pt --promote

不写 --promote 则只输出 leaderboard JSON，不覆盖文件。
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Pick best DIN checkpoint on MicroLens-100k (HR@10)")
    parser.add_argument(
        "--ckpts",
        type=Path,
        nargs="+",
        required=True,
        help="One or more .pt files from train_deepctr_din_120k.py",
    )
    parser.add_argument("--subsample-users", type=int, default=2000)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--promote",
        action="store_true",
        help="Copy winner to checkpoints/deepctr_din_120k.pt",
    )
    parser.add_argument(
        "--promote-to",
        type=Path,
        default=ROOT / "checkpoints" / "deepctr_din_120k.pt",
        help="Destination when --promote",
    )
    parser.add_argument(
        "--leaderboard-out",
        type=Path,
        default=ROOT / "outputs" / "din_100k_leaderboard.json",
    )
    args = parser.parse_args()

    py = sys.executable
    rows = []
    for ckpt in args.ckpts:
        ckpt = ckpt.resolve()
        if not ckpt.is_file():
            print(f"[pick_best] skip missing: {ckpt}", flush=True)
            continue
        with tempfile.TemporaryDirectory() as td:
            jf = Path(td) / "metrics.json"
            cmd = [
                py,
                str(ROOT / "scripts" / "compare_deepctr_ibcf.py"),
                "--deepctr-ckpt",
                str(ckpt),
                "--subsample-users",
                str(args.subsample_users),
                "--topk",
                str(args.topk),
                "--seed",
                str(args.seed),
                "--json-out",
                str(jf),
            ]
            print(f"[pick_best] eval {ckpt.name}", flush=True)
            r = subprocess.run(cmd, cwd=str(ROOT))
            if r.returncode != 0 or not jf.is_file():
                print(f"[pick_best] eval failed for {ckpt}", flush=True)
                continue
            m = json.loads(jf.read_text(encoding="utf-8"))
            rows.append(
                {
                    "checkpoint": str(ckpt),
                    "HR@10": m["DeepCTR"]["HR"],
                    "NDCG@10": m["DeepCTR"]["NDCG"],
                    "IBCF_HR@10": m["IBCF"]["HR"],
                }
            )

    if not rows:
        print("[pick_best] no results", flush=True)
        raise SystemExit(2)

    rows.sort(key=lambda x: (-x["HR@10"], -x["NDCG@10"]))
    winner = rows[0]
    args.leaderboard_out.parent.mkdir(parents=True, exist_ok=True)
    out_doc = {
        "metric": "DeepCTR HR@10 (higher better)",
        "subsample_users": args.subsample_users,
        "ranked": rows,
        "winner": winner,
    }
    args.leaderboard_out.write_text(json.dumps(out_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[pick_best] leaderboard -> {args.leaderboard_out}", flush=True)
    print(
        f"[pick_best] winner HR@10={winner['HR@10']:.4f} NDCG@10={winner['NDCG@10']:.4f}\n         {winner['checkpoint']}",
        flush=True,
    )

    if args.promote:
        dst = Path(args.promote_to)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(winner["checkpoint"], dst)
        print(f"[pick_best] promoted -> {dst}", flush=True)


if __name__ == "__main__":
    main()
