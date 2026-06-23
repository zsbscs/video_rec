"""双塔物品向量离线索引（Faiss），供在线召回只搜索引、避免每用户重算全库 item 塔。

论文表述示例：将全量候选经物品塔映射至向量空间，构建 HNSW（内积）索引；在线阶段用用户塔向量检索 Top-K。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

_INDEX_CACHE: dict[str, Any] = {}
def _load_faiss():
    try:
        import faiss  # type: ignore

        return faiss
    except ImportError as exc:
        raise ImportError("需要安装 faiss，例如: pip install faiss-cpu") from exc


def get_faiss_index(index_path: str):
    """懒加载并缓存 Faiss 索引（CPU）。"""
    path = str(Path(index_path).resolve())
    if path not in _INDEX_CACHE:
        faiss = _load_faiss()
        _INDEX_CACHE[path] = faiss.read_index(path)
    return _INDEX_CACHE[path]


def clear_faiss_index_cache() -> None:
    _INDEX_CACHE.clear()


def search_prebuilt_index(index_path: str, user_vec: np.ndarray, topk: int) -> np.ndarray:
    """user_vec: (dim,) float32；返回行下标 0..n-1（与 item id = 下标+1 一致）。"""
    index = get_faiss_index(index_path)
    u = np.asarray(user_vec, dtype=np.float32).reshape(1, -1)
    dim = int(getattr(index, "d", 0) or load_meta(Path(index_path)).get("dim", 0))
    if dim and u.shape[1] != dim:
        raise ValueError(f"user dim {u.shape[1]} != index dim {dim}")
    k = min(int(topk), int(index.ntotal))
    if k <= 0:
        return np.array([], dtype=np.int64)
    scores, I = index.search(u, k)
    return I[0].astype(np.int64)


def build_faiss_index_from_embeddings(
    embs: np.ndarray,
    *,
    use_hnsw: bool = True,
    hnsw_m: int = 32,
) -> Any:
    """embs: (n_items, dim) float32，行顺序对应 item id 1..n。"""
    faiss = _load_faiss()
    embs = np.ascontiguousarray(embs.astype(np.float32, copy=False))
    d = int(embs.shape[1])
    n = int(embs.shape[0])
    if use_hnsw and n > 0:
        try:
            desc = f"HNSW{int(hnsw_m)}"
            index = faiss.index_factory(d, desc, faiss.METRIC_INNER_PRODUCT)
            index.add(embs)
            return index
        except Exception:
            pass
    index = faiss.IndexFlatIP(d)
    if n > 0:
        index.add(embs)
    return index


def save_index_bundle(index: Any, path: Path, meta: dict[str, Any]) -> None:
    faiss = _load_faiss()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))
    meta_path = path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_meta(path: Path) -> dict[str, Any]:
    meta_path = Path(path).with_suffix(".meta.json")
    if not meta_path.is_file():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))
