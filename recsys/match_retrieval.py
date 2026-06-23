"""DSSM / 双塔召回阶段的向量检索（与 MatchTrainer 训练阶段解耦）。

默认 ``brute``：全量 item 向量与用户向量做内积，取 Top-K，**不依赖 Annoy / FAISS**。
可选 ``annoy``：懒加载 ``torch_rechub.utils.match.Annoy``（需 ``pip install annoy``）。
可选 ``faiss``：``faiss.IndexFlatIP``（需 ``pip install faiss-cpu`` 等）。

说明：PyPI 上部分版本的 ``torch-rechub`` 在 **import** ``torch_rechub.utils.match`` 时可能强依赖
``annoy``；因此本模块仅在 backend为 ``annoy`` 时才去 import该子模块。

若你使用的 fork / 新版提供 ``MatchPredictor`` 且支持 ``use_annoy=False``，可在上层自行替换为
该 API；此处保持与具体类名解耦，避免绑定未发布的接口。
"""

from __future__ import annotations

import numpy as np


def dssm_retrieve_topk(
    user_vec: np.ndarray,
    item_mat: np.ndarray,
    topk: int,
    *,
    backend: str = "brute",
    annoy_n_trees: int = 10,
    annoy_search_k: int = -1,
) -> np.ndarray:
    """返回得分最高的 **行下标** ``0 .. n_items-1``（与内部 item id = 下标+1 对齐）。"""
    if topk <= 0:
        return np.array([], dtype=np.int64)

    u = np.asarray(user_vec, dtype=np.float32).reshape(-1)
    x = np.asarray(item_mat, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != u.shape[0]:
        raise ValueError(f"item_mat expected (n, {u.shape[0]}), got {x.shape}")

    b = backend.lower().strip()
    n = x.shape[0]
    k = min(topk, n)

    if b == "brute":
        scores = x @ u
        return np.argsort(-scores)[:k]

    if b == "annoy":
        try:
            from torch_rechub.utils.match import Annoy
        except ImportError as exc:
            raise ImportError(
                "backend='annoy' 需要可导入 torch_rechub.utils.match 且已安装 annoy（pip install annoy）"
            ) from exc
        idx = Annoy(metric="angular", n_trees=annoy_n_trees, search_k=annoy_search_k)
        idx.fit(x)
        nns, _dist = idx.query(u, k)
        return np.asarray(nns, dtype=np.int64)

    if b == "faiss":
        try:
            import faiss  # type: ignore
        except ImportError as exc:
            raise ImportError("backend='faiss' 需要安装 faiss（如 pip install faiss-cpu）") from exc
        index = faiss.IndexFlatIP(int(x.shape[1]))
        index.add(x.astype("float32", copy=False))
        _d, I = index.search(u.reshape(1, -1).astype("float32", copy=False), k)
        return I[0].astype(np.int64)

    raise ValueError(f"未知 match_retrieval_backend={backend!r}，可选: brute, annoy, faiss")
