"""双塔（Two-Tower）召回 + 精排：优先 DeepCTR DIN，其次内置 Temporal-DIN。

在线召回仅使用 Two-Tower，不再与 IBCF 融合。"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from recsys.checkpoint import (
    load_din_weights,
    temporal_din_checkpoint_path_for_load,
    two_tower_checkpoint_path_for_load,
)
from recsys.config import TrainConfig
from recsys.deepctr_din_rerank import infer_din_max_len, load_deepctr_din, rerank_by_din
from recsys.faiss_item_index import search_prebuilt_index
from recsys.hybrid_data import HybridCorpus, build_train_val_test, load_hybrid_corpus
from recsys.match_retrieval import dssm_retrieve_topk
from recsys.temporal_din import TemporalDIN, rerank_with_temporal_din
from recsys.two_tower import TwoTower


@dataclass
class ItemCard:
    raw_item_id: int
    title: str
    internal_item_id: int


class RecommendEngine:
    def __init__(self, cfg: TrainConfig | None = None, device: str | None = None):
        self.cfg = cfg or TrainConfig()
        if os.environ.get("TEMPORAL_DIN_USE_TT_FEATURES", "").strip().lower() in ("1", "true", "yes", "on"):
            self.cfg.temporal_din_use_tt_features = True
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.corpus: HybridCorpus = load_hybrid_corpus(self.cfg)

        train_rows, _, _ = build_train_val_test(self.corpus)
        hist_lens = [len(h) for _u, h, _t in train_rows]
        self._din_max_len = infer_din_max_len(hist_lens)
        self.tt = TwoTower(self.cfg, self.corpus).to(self.device)
        self.two_tower_ckpt_path = two_tower_checkpoint_path_for_load(self.cfg)
        load_din_weights(self.tt, self.two_tower_ckpt_path)
        self.tt.eval()
        # Cache full item tower once: avoids recomputing item vectors on every request.
        with torch.no_grad():
            all_items = torch.arange(1, self.corpus.n_items + 1, device=self.device, dtype=torch.long)
            self._item_vec_mat = self.tt.item_tower(all_items).float().cpu().numpy().astype(np.float32, copy=False)

        self.rerank_backend: str | None = None
        self.deepctr_model = None
        self.deepctr_feature_names: list[str] | None = None
        self.temporal_din: TemporalDIN | None = None
        self._raw_user_ids = [int(self.corpus.idx2user[u]) for u in self.corpus.user_events.keys()]
        self._rec_cache_max = max(0, int(os.environ.get("RECOMMEND_CACHE_SIZE", "512")))
        self._rec_cache: OrderedDict[
            tuple[int, int, int, bool, str | None],
            tuple[list[ItemCard], list[float] | None],
        ] = OrderedDict()
        self._rec_cache_lock = threading.Lock()

        ckpt_deepctr = Path(os.environ.get("DEEPCTR_DIN_CKPT", "")).expanduser()
        if not str(ckpt_deepctr):
            ckpt_deepctr = self.cfg.checkpoint_dir / "deepctr_din_120k.pt"
        ckpt_temporal = temporal_din_checkpoint_path_for_load(self.cfg)
        # Prefer TemporalDIN by default to keep runtime behavior aligned with this repository's
        # built-in reranker experiments; explicit env var can still override this.
        pref = os.environ.get("RECOMMEND_RERANK_BACKEND", "temporal_din").strip().lower() or "temporal_din"

        self.rerank_backend_pref: str = pref
        self.temporal_din_fusion_alpha: float = float(
            np.clip(
                float(os.environ.get("TEMPORAL_DIN_FUSION_ALPHA", str(self.cfg.hybrid_rerank_fusion_alpha))),
                0.0,
                1.0,
            )
        )
        self.deepctr_din_ckpt_path: str | None = str(ckpt_deepctr.resolve()) if ckpt_deepctr.is_file() else None
        self.temporal_din_ckpt_path: str | None = str(ckpt_temporal.resolve()) if ckpt_temporal.is_file() else None
        self.active_rerank_ckpt: str | None = None

        def _load_deepctr() -> bool:
            if not ckpt_deepctr.is_file():
                return False
            self.deepctr_model, self.deepctr_feature_names = load_deepctr_din(
                self.corpus,
                self._din_max_len,
                ckpt_deepctr,
                self.device,
            )
            self.rerank_backend = "deepctr_din"
            self.active_rerank_ckpt = str(ckpt_deepctr.resolve())
            return True

        def _load_temporal() -> bool:
            if not ckpt_temporal.is_file():
                return False
            self.temporal_din = TemporalDIN(self.cfg, self.corpus).to(self.device)
            load_din_weights(self.temporal_din, ckpt_temporal)
            self.temporal_din.eval()
            self.rerank_backend = "temporal_din"
            self.active_rerank_ckpt = str(ckpt_temporal.resolve())
            return True

        loaded = False
        if pref in ("temporal_din", "temporal"):
            loaded = _load_temporal()
            if not loaded:
                loaded = _load_deepctr()
        elif pref in ("deepctr_din", "deepctr"):
            loaded = _load_deepctr()
            if not loaded:
                loaded = _load_temporal()
        else:
            if _load_deepctr():
                loaded = True
            elif _load_temporal():
                loaded = True

        if not loaded:
            self.temporal_din = None
            self.rerank_backend = None
            self.active_rerank_ckpt = None

    @property
    def has_reranker(self) -> bool:
        return self.rerank_backend is not None

    def rerank_backend_label(self) -> str:
        return self.rerank_backend or "none"

    def _card(self, internal_id: int) -> ItemCard:
        raw = int(self.corpus.idx2item[internal_id])
        title = str(self.corpus.item_feat.get(internal_id, {}).get("title", "N/A"))
        return ItemCard(raw_item_id=raw, title=title, internal_item_id=internal_id)

    def random_raw_user_ids(self, n: int = 20) -> list[int]:
        import random

        if not self._raw_user_ids:
            return []
        return random.sample(self._raw_user_ids, min(n, len(self._raw_user_ids)))

    def user_history_cards(self, raw_user_id: int, max_items: int = 30) -> tuple[int, list[ItemCard]]:
        uid = self.corpus.user2idx.get(int(raw_user_id))
        if uid is None:
            raise KeyError(f"unknown user raw_id={raw_user_id}")
        seq = self.corpus.user_events.get(uid, [])
        tail = seq[-max_items:] if len(seq) > max_items else seq
        cards = [self._card(int(it)) for it, _ts in tail]
        return uid, cards

    def _recall_two_tower_fast(self, uid: int, hist_items: list[int], topn: int) -> list[int]:
        """Fast online recall using cached item vectors / optional prebuilt FAISS index."""
        if topn <= 0:
            return []
        with torch.no_grad():
            h = hist_items[-self.cfg.max_len :]
            if len(h) < self.cfg.max_len:
                h = [0] * (self.cfg.max_len - len(h)) + h
            h_t = torch.tensor([h], dtype=torch.long, device=self.device)
            u_t = torch.tensor([uid], dtype=torch.long, device=self.device)
            uv = self.tt.user_tower(u_t, h_t).squeeze(0).float().cpu().numpy().astype(np.float32, copy=False)

        fp = getattr(self.cfg, "match_faiss_index_path", None)
        if fp is not None and Path(fp).is_file():
            order = search_prebuilt_index(str(fp), uv, topn + 128)
            rec = (order.astype(np.int64) + 1).tolist()
        else:
            backend = str(getattr(self.cfg, "match_retrieval_backend", "brute"))
            n_trees = int(getattr(self.cfg, "match_annoy_n_trees", 10))
            # Over-fetch before seen-filter to reduce tail truncation.
            fetch_k = min(self.corpus.n_items, int(topn + max(128, len(hist_items) * 2)))
            order = dssm_retrieve_topk(
                uv,
                self._item_vec_mat,
                fetch_k,
                backend=backend,
                annoy_n_trees=n_trees,
            )
            rec = (order.astype(np.int64) + 1).tolist()
        seen = set(hist_items)
        return [x for x in rec if x not in seen][:topn]

    @staticmethod
    def _zscore(scores: np.ndarray) -> np.ndarray:
        arr = np.asarray(scores, dtype=np.float32)
        std = float(arr.std())
        if std < 1e-8:
            return np.zeros_like(arr, dtype=np.float32)
        return (arr - float(arr.mean())) / std

    def _rank_temporal_din_fused(
        self,
        cand: list[int],
        din_scores: np.ndarray,
        *,
        topk: int,
    ) -> tuple[list[int], list[float]]:
        if not cand:
            return [], []
        a = float(self.temporal_din_fusion_alpha)
        tt_prior = np.asarray([1.0 / float(i + 1) for i in range(len(cand))], dtype=np.float32)
        fused = a * self._zscore(tt_prior) + (1.0 - a) * self._zscore(np.asarray(din_scores).reshape(-1))
        order = np.argsort(-fused)
        k = min(int(topk), len(cand))
        ranked = [int(cand[i]) for i in order[:k].tolist()]
        scores = [float(fused[i]) for i in order[:k].tolist()]
        return ranked, scores

    def _cache_get(
        self, key: tuple[int, int, int, bool, str | None]
    ) -> tuple[list[ItemCard], list[float] | None] | None:
        if self._rec_cache_max <= 0:
            return None
        with self._rec_cache_lock:
            val = self._rec_cache.pop(key, None)
            if val is None:
                return None
            self._rec_cache[key] = val
            return val

    def _cache_set(
        self,
        key: tuple[int, int, int, bool, str | None],
        val: tuple[list[ItemCard], list[float] | None],
    ) -> None:
        if self._rec_cache_max <= 0:
            return
        with self._rec_cache_lock:
            if key in self._rec_cache:
                self._rec_cache.pop(key, None)
            self._rec_cache[key] = val
            while len(self._rec_cache) > self._rec_cache_max:
                self._rec_cache.popitem(last=False)

    def recommend(
        self,
        raw_user_id: int,
        *,
        topk: int = 10,
        recall_topn: int | None = None,
        use_rerank: bool = True,
        use_fused_recall: bool | None = None,
    ) -> tuple[list[ItemCard], list[float] | None]:
        # use_fused_recall 保留参数以兼容旧调用方；在线召回固定为 Two-Tower。
        _ = use_fused_recall
        uid = self.corpus.user2idx.get(int(raw_user_id))
        if uid is None:
            raise KeyError(f"unknown user raw_id={raw_user_id}")
        seq = self.corpus.user_events.get(uid, [])
        if len(seq) < 2:
            raise ValueError("user history too short (need >= 2 interactions)")

        hist_items = [int(x[0]) for x in seq]
        hist_ts = [int(x[1]) for x in seq]
        current_ts = int(hist_ts[-1])
        rt = int(recall_topn or self.cfg.recall_topn)
        ckey = (
            int(raw_user_id),
            int(topk),
            rt,
            bool(use_rerank),
            self.rerank_backend,
        )
        cached = self._cache_get(ckey)
        if cached is not None:
            return cached
        rec = self._recall_two_tower_fast(uid, hist_items, rt)

        scores: list[float] | None = None
        order_internal: list[int]

        if use_rerank and rec and self.rerank_backend == "deepctr_din":
            assert self.deepctr_model is not None and self.deepctr_feature_names is not None
            ranked, scores = rerank_by_din(
                self.deepctr_model,
                self.deepctr_feature_names,
                self.corpus,
                uid,
                hist_items,
                rec[:rt],
                self._din_max_len,
                topk=topk,
                predict_batch_size=int(getattr(self.cfg, "predict_batch_size", 4096)),
            )
            order_internal = ranked
        elif use_rerank and rec and self.rerank_backend == "temporal_din" and self.temporal_din is not None:
            cand = rec[:rt]
            ranked, s = rerank_with_temporal_din(
                self.temporal_din,
                hist_items,
                hist_ts,
                cand,
                current_ts,
                self.cfg.max_len,
                self.device,
            )
            if self.temporal_din_fusion_alpha > 0.0:
                order_internal, scores = self._rank_temporal_din_fused(cand, np.asarray(s).reshape(-1), topk=topk)
            else:
                order = np.argsort(-np.asarray(s).reshape(-1))
                scores = [float(np.asarray(s).reshape(-1)[order[i]]) for i in range(min(topk, len(order)))]
                order_internal = ranked[:topk]
                scores = scores[: len(order_internal)]
        else:
            order_internal = rec[:topk]
            scores = None

        cards = [self._card(i) for i in order_internal]
        out = (cards, scores)
        self._cache_set(ckey, out)
        return out
