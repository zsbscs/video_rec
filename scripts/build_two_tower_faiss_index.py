"""离线索引：双塔物品塔 -> 全库 Item Embedding -> Faiss（优先 HNSW+内积）。

训练好 Two-Tower 后运行一次（项目根目录）:
  pip install faiss-cpu
  python scripts/build_two_tower_faiss_index.py --output checkpoints/two_tower_items.faiss

在线召回：在 TrainConfig 中设置
  match_faiss_index_path = Path("checkpoints/two_tower_items.faiss")
之后 recall_candidates 将 **只搜该索引**，不再每用户前向全库 item 塔。

论文三阶段对应:
  1) 本脚本 = 离线索引（物品塔 + Faiss/HNSW）
  2) 用户塔 + Faiss.search = 在线检索（见 recsys.two_tower.recall_candidates）
  3) 本仓库 Hybrid 精排为 Temporal-DIN；若写作「DIN 精排」需自行接 DeepCTR DIN 对 Top-K 候选打分。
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
    import numpy as np
    import torch

    from recsys.checkpoint import load_din_weights, two_tower_weights_path
    from recsys.config import TrainConfig
    from recsys.faiss_item_index import build_faiss_index_from_embeddings, save_index_bundle
    from recsys.hybrid_data import load_hybrid_corpus
    from recsys.two_tower import TwoTower

    parser = argparse.ArgumentParser(description="Build Faiss index from Two-Tower item tower")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "checkpoints" / "two_tower_items.faiss",
        help="输出 .faiss 路径（同目录写 .meta.json）",
    )
    parser.add_argument("--batch-size", type=int, default=4096, help="物品向量 batch")
    parser.add_argument("--no-hnsw", action="store_true", help="仅用 IndexFlatIP")
    parser.add_argument("--hnsw-m", type=int, default=32, metavar="M", help="HNSW M（仅 HNSW 时）")
    args = parser.parse_args()

    cfg = TrainConfig()
    tt_ckpt = two_tower_weights_path(cfg)
    if not tt_ckpt.is_file():
        raise FileNotFoundError(f"缺少双塔权重: {tt_ckpt}，请先训练 Hybrid / Two-Tower。")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[build_faiss] device={device} ckpt={tt_ckpt}", flush=True)

    corpus = load_hybrid_corpus(cfg)
    model = TwoTower(cfg, corpus).to(device)
    load_din_weights(model, tt_ckpt)
    model.eval()

    n = model.corpus.n_items
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(1, n + 1, args.batch_size):
            end = min(start + args.batch_size - 1, n)
            ids = torch.arange(start, end + 1, device=device, dtype=torch.long)
            e = model.item_tower(ids).float().cpu().numpy()
            if bool(getattr(cfg, "two_tower_l2_normalize", True)):
                e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)
            chunks.append(e)
    mat = np.vstack(chunks) if chunks else np.zeros((0, 1), dtype=np.float32)
    print(f"[build_faiss] embeddings shape={mat.shape}", flush=True)

    index = build_faiss_index_from_embeddings(
        mat,
        use_hnsw=not args.no_hnsw,
        hnsw_m=args.hnsw_m,
    )
    meta = {
        "n_items": n,
        "dim": int(mat.shape[1]) if mat.size else 0,
        "metric": "inner_product",
        "hnsw_m": args.hnsw_m if not args.no_hnsw else None,
        "index_type": "HNSW" if not args.no_hnsw else "FlatIP",
        "two_tower_ckpt": str(tt_ckpt),
    }
    save_index_bundle(index, args.output, meta)
    print(f"[build_faiss] wrote {args.output} + .meta.json", flush=True)
    print(
        f"[build_faiss] 请在 TrainConfig 设置 match_faiss_index_path = Path(r\"{args.output}\")",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
