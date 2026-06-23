"""解压 MicroLens 视频封面 zip 到 dataset/covers/，供部署与可视化使用。

将 `MicroLens-100k_covers.zip` 放在 dataset/ 下后执行（项目根目录）:
  python scripts/prepare_microlens_covers.py
  python scripts/prepare_microlens_covers.py --zip path/to/MicroLens-100k_covers.zip
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Unzip MicroLens-100k covers into dataset/covers/")
    parser.add_argument(
        "--zip",
        type=Path,
        default=root / "dataset" / "MicroLens-100k_covers.zip",
        help="Path to MicroLens-100k_covers.zip",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=root / "dataset" / "MicroLens-100k_covers",
        help="Extract directory (默认 dataset/MicroLens-100k_covers，与部署探测路径一致)",
    )
    args = parser.parse_args()

    if not args.zip.is_file():
        print(f"[covers] missing zip: {args.zip}", flush=True)
        print("[covers] Download or place MicroLens-100k_covers.zip under dataset/ then re-run.", flush=True)
        raise SystemExit(1)

    args.out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip, "r") as zf:
        zf.extractall(args.out)
    n = sum(1 for _ in args.out.rglob("*") if _.is_file())
    print(f"[covers] extracted -> {args.out} ({n} files)", flush=True)


if __name__ == "__main__":
    main()
