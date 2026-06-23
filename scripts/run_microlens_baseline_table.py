from __future__ import annotations

"""Run MicroLens-100k baseline comparison (IBCF vs DeepCTR DIN) and save JSON + CSV + Markdown.

Requires checkpoint from:
  python scripts/train_deepctr_din_120k.py

Usage:
  python scripts/run_microlens_baseline_table.py
  python scripts/run_microlens_baseline_table.py --subsample-users 500
"""

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run_compare(py: str, ckpt: Path, subsample: int, topk: int, json_out: Path) -> None:
    cmd = [
        py,
        str(ROOT / "scripts/compare_deepctr_ibcf.py"),
        "--deepctr-ckpt",
        str(ROOT / ckpt),
        "--subsample-users",
        str(subsample),
        "--topk",
        str(topk),
        "--json-out",
        str(json_out),
    ]
    print(f"[microlens_table] run: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate MicroLens DIN vs IBCF into outputs/")
    parser.add_argument("--subsample-users", type=int, default=2000)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--python", type=str, default=sys.executable, help="Python for compare_deepctr_ibcf.")
    args = parser.parse_args()

    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    partial_dir = out_dir / f"microlens_compare_{stamp}"
    partial_dir.mkdir(parents=True, exist_ok=True)

    ibcf_metrics: dict | None = None
    deep_rows: list[dict] = []

    jdin = partial_dir / "din.json"
    try:
        _run_compare(args.python, Path("checkpoints/deepctr_din_120k.pt"), args.subsample_users, args.topk, jdin)
        d = json.loads(jdin.read_text(encoding="utf-8"))
        ibcf_metrics = d["IBCF"]
        deep_rows.append(
            {
                "method": "DIN (DeepCTR)",
                "HR@K": d["DeepCTR"]["HR"],
                "NDCG@K": d["DeepCTR"]["NDCG"],
            }
        )
    except (subprocess.CalledProcessError, FileNotFoundError, KeyError, OSError) as e:
        print(f"[microlens_table] DIN run failed: {e}", flush=True)

    final_rows: list[dict] = []
    if ibcf_metrics is not None:
        final_rows.append(
            {
                "method": "IBCF",
                "HR@K": ibcf_metrics["HR"],
                "NDCG@K": ibcf_metrics["NDCG"],
                "vs_IBCF_HR_delta": 0.0,
            }
        )
        ib_hr = float(ibcf_metrics["HR"])
        for r in deep_rows:
            hr = float(r["HR@K"])
            r["vs_IBCF_HR_delta"] = round(hr - ib_hr, 6)
            final_rows.append(r)

    bundle = {
        "generated_utc": stamp,
        "dataset": "MicroLens-100k (hybrid_data corpus)",
        "protocol": "test users subsampled; 1 target + 100 uniform negatives; candidates shuffled; HR/NDCG@K",
        "subsample_users": args.subsample_users,
        "topk": args.topk,
        "table": final_rows,
        "partial_json_dir": str(partial_dir),
    }
    json_path = out_dir / "microlens_baseline_comparison.json"
    json_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out_dir / "microlens_baseline_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "HR@K", "NDCG@K", "vs_IBCF_HR_delta"])
        w.writeheader()
        for r in final_rows:
            w.writerow(r)

    k = args.topk
    md_lines = [
        f"# MicroLens-100k 对比 ({stamp})",
        "",
        f"- 评测用户数（抽样）: {args.subsample_users}",
        f"- 协议: 1 正 + 100 均匀负例，候选打乱后排序",
        "",
        f"| 方法 | HR@{k} | NDCG@{k} | ΔHR vs IBCF |",
        "|---|---:|---:|---:|",
    ]
    for r in final_rows:
        md_lines.append(
            f"| {r['method']} | {r['HR@K']:.6f} | {r['NDCG@K']:.6f} | {r.get('vs_IBCF_HR_delta', 0):+.6f} |"
        )
    md_path = out_dir / "microlens_baseline_comparison.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"[microlens_table] wrote {json_path}", flush=True)
    print(f"[microlens_table] wrote {csv_path}", flush=True)
    print(f"[microlens_table] wrote {md_path}", flush=True)


if __name__ == "__main__":
    main()
