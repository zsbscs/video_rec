from __future__ import annotations

import copy
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pack_padded_sequence

from recsys.config import TrainConfig
from recsys.faiss_item_index import search_prebuilt_index
from recsys.hybrid_data import HybridCorpus
from recsys.match_retrieval import dssm_retrieve_topk


def _pad(seq: list[int], max_len: int) -> list[int]:
    if len(seq) >= max_len:
        return seq[-max_len:]
    return [0] * (max_len - len(seq)) + seq


class TwoTowerDataset(Dataset):
    def __init__(self, rows, max_len: int):
        self.rows = rows
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        uid, hist_items, pos_items, aux_pos = self.rows[idx]
        last_item = int(hist_items[-1]) if hist_items else 0
        p = [int(x) for x in pos_items[:3]]
        while len(p) < 3:
            p.append(0)
        return {
            "user_id": torch.tensor(uid, dtype=torch.long),
            "hist_item_id": torch.tensor(_pad(hist_items, self.max_len), dtype=torch.long),
            "last_item_id": torch.tensor(last_item, dtype=torch.long),
            "item_id": torch.tensor(int(p[0]), dtype=torch.long),
            "pos_items": torch.tensor(p, dtype=torch.long),
            "aux_pos": torch.tensor(int(aux_pos), dtype=torch.long),
        }


class TwoTower(nn.Module):
    def __init__(self, cfg: TrainConfig, corpus: HybridCorpus):
        super().__init__()
        self.cfg = cfg
        self.corpus = corpus
        self.max_len = cfg.max_len
        self.use_l2_norm = bool(getattr(cfg, "two_tower_l2_normalize", True))
        self.encoder = str(getattr(cfg, "two_tower_user_encoder", "gru")).lower()
        d = int(cfg.embedding_dim)
        h = int(getattr(cfg, "two_tower_gru_hidden_dim", d))

        self.item_id_emb = nn.Embedding(corpus.n_items + 1, d, padding_idx=0)
        self.user_id_emb = nn.Embedding(corpus.n_users + 1, d, padding_idx=0)
        self.cat_emb = nn.Embedding(corpus.n_cats + 1, d, padding_idx=0)
        self.tag_emb = nn.Embedding(corpus.n_tags + 1, d, padding_idx=0)
        self.item_dense_proj = nn.Linear(2, d)
        self.item_feature_mlp = nn.Sequential(
            nn.Linear(d * 4, max(64, d * 2)),
            nn.ReLU(),
            nn.Linear(max(64, d * 2), d),
        )

        if self.encoder == "gru":
            self.user_gru = nn.GRU(input_size=d, hidden_size=h, batch_first=True)
            seq_out_dim = h
        else:
            seq_out_dim = d

        self.user_mlp = nn.Sequential(
            nn.Linear(d + d + seq_out_dim, max(64, d * 2)),
            nn.ReLU(),
            nn.Linear(max(64, d * 2), d),
        )
        self.item_mlp = nn.Sequential(
            nn.Linear(d, max(64, d * 2)),
            nn.ReLU(),
            nn.Linear(max(64, d * 2), d),
        )
        self.temperature = float(getattr(cfg, "two_tower_temperature", 0.07))
        self._build_item_buffers()

    def _build_item_buffers(self) -> None:
        n = self.corpus.n_items + 1
        cat = torch.zeros(n, dtype=torch.long)
        tag = torch.zeros(n, dtype=torch.long)
        like = torch.zeros(n, dtype=torch.float32)
        view = torch.zeros(n, dtype=torch.float32)
        for i in range(1, n):
            f = self.corpus.item_feat[i]
            cat[i] = int(f["cat_idx"])
            tag[i] = int(f["tag_idx"])
            like[i] = float(f["like_log"])
            view[i] = float(f["view_log"])
        like_mean = like[1:].mean()
        like_std = like[1:].std().clamp(min=1e-6)
        view_mean = view[1:].mean()
        view_std = view[1:].std().clamp(min=1e-6)
        like[1:] = (like[1:] - like_mean) / like_std
        view[1:] = (view[1:] - view_mean) / view_std
        self.register_buffer("item_cat_table", cat)
        self.register_buffer("item_tag_table", tag)
        self.register_buffer("item_like_table", like)
        self.register_buffer("item_view_table", view)

    def _item_fields(self, item_idx: torch.Tensor):
        cat = self.item_cat_table[item_idx]
        tag = self.item_tag_table[item_idx]
        dense = torch.stack([self.item_like_table[item_idx], self.item_view_table[item_idx]], dim=-1)
        return cat, tag, dense

    def _fuse_item_features(self, item_idx: torch.Tensor):
        item_emb = self.item_id_emb(item_idx)
        cat, tag, dense = self._item_fields(item_idx)
        cat_emb = self.cat_emb(cat)
        tag_emb = self.tag_emb(tag)
        dense_emb = self.item_dense_proj(dense)
        return self.item_feature_mlp(torch.cat([item_emb, cat_emb, tag_emb, dense_emb], dim=-1))

    def user_tower(self, uid: torch.Tensor, hist_items: torch.Tensor):
        hist_emb = self._fuse_item_features(hist_items)
        hist_mask = hist_items != 0
        if self.encoder == "gru":
            # ``_pad`` left-pads histories. Compact the real tokens before GRU so
            # short histories are not biased by leading padding transitions.
            bsz, seq_len, dim = hist_emb.shape
            lengths = hist_mask.sum(dim=1).clamp(min=1).long()
            pos = torch.arange(seq_len, device=hist_items.device).unsqueeze(0).expand(bsz, seq_len)
            start = (seq_len - lengths).unsqueeze(1)
            src_pos = (start + pos).clamp(max=seq_len - 1)
            compact = hist_emb.gather(1, src_pos.unsqueeze(-1).expand(-1, -1, dim))
            compact = compact * (pos < lengths.unsqueeze(1)).unsqueeze(-1)
            packed = pack_padded_sequence(
                compact,
                lengths.detach().cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            _, h_n = self.user_gru(packed)
            seq_repr = h_n.squeeze(0)
        else:
            mask = hist_mask.float().unsqueeze(-1)
            denom = mask.sum(dim=1).clamp(min=1.0)
            seq_repr = (hist_emb * mask).sum(dim=1) / denom
        # Enrich the "last-item" signal with side features (cat/tag/dense),
        # while keeping tensor shape unchanged for checkpoint compatibility.
        last_item = hist_items[:, -1]
        last_emb = self._fuse_item_features(last_item)
        user_emb = self.user_id_emb(uid)
        u = self.user_mlp(torch.cat([user_emb, last_emb, seq_repr], dim=-1))
        if self.use_l2_norm:
            u = F.normalize(u, p=2, dim=-1)
        return u

    def item_tower(self, item_idx: torch.Tensor):
        fused = self._fuse_item_features(item_idx)
        v = self.item_mlp(fused)
        if self.use_l2_norm:
            v = F.normalize(v, p=2, dim=-1)
        return v


def _infonce_loss(
    user_vec: torch.Tensor,
    item_vec: torch.Tensor,
    temperature: float,
    item_ids: torch.Tensor | None = None,
    pos_items: torch.Tensor | None = None,
) -> torch.Tensor:
    logits = (user_vec @ item_vec.t()) / max(1e-6, temperature)
    if item_ids is None:
        target = torch.arange(logits.size(0), device=logits.device)
        return F.cross_entropy(logits, target)

    # Repeated targets inside a shuffled batch are false negatives for vanilla
    # diagonal InfoNCE. Treat every matching item id in the batch as positive.
    if pos_items is None:
        pos_mask = item_ids.unsqueeze(0).eq(item_ids.unsqueeze(1))
    else:
        pos_mask = pos_items.unsqueeze(1).eq(item_ids.view(1, -1, 1)).any(dim=-1)
    denom = torch.logsumexp(logits, dim=1)
    pos_logits = logits.masked_fill(~pos_mask, -torch.inf)
    numer = torch.logsumexp(pos_logits, dim=1)
    return -(numer - denom).mean()


def _dssm_sampled_softmax_loss(
    u: torch.Tensor,
    pos_v: torch.Tensor,
    neg_v: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    pos = (u * pos_v).sum(dim=-1, keepdim=True) / max(1e-6, temperature)
    neg = (u.unsqueeze(1) * neg_v).sum(dim=-1) / max(1e-6, temperature)
    logits = torch.cat([pos, neg], dim=1)
    target = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, target)


def _build_item_freq_array(corpus: HybridCorpus) -> np.ndarray:
    w = np.zeros(corpus.n_items + 1, dtype=np.float64)
    w[0] = 1e-6
    for _uid, seq in corpus.user_events.items():
        for it, _ts in seq:
            ii = int(it)
            if 0 < ii <= corpus.n_items:
                w[ii] += 1.0
    w = np.maximum(w, 1.0)
    return w


def _build_tag_item_lists(corpus: HybridCorpus) -> dict[int, list[int]]:
    d: dict[int, list[int]] = defaultdict(list)
    for i in range(1, corpus.n_items + 1):
        t = int(corpus.item_feat[i]["tag_idx"])
        d[t].append(i)
    return dict(d)


def _build_cat_item_lists(corpus: HybridCorpus) -> dict[int, list[int]]:
    d: dict[int, list[int]] = defaultdict(list)
    for i in range(1, corpus.n_items + 1):
        c = int(corpus.item_feat[i]["cat_idx"])
        d[c].append(i)
    return dict(d)


def _item_tag_cat_arrays(corpus: HybridCorpus) -> tuple[np.ndarray, np.ndarray]:
    tag = np.zeros(corpus.n_items + 1, dtype=np.int64)
    cat = np.zeros(corpus.n_items + 1, dtype=np.int64)
    for i in range(1, corpus.n_items + 1):
        tag[i] = int(corpus.item_feat[i]["tag_idx"])
        cat[i] = int(corpus.item_feat[i]["cat_idx"])
    return tag, cat


def _popularity_choice(
    seen: set[int],
    n_items: int,
    pop_items: np.ndarray,
    pop_probs: np.ndarray,
    rng: np.random.Generator,
) -> int:
    if pop_items.size == 0:
        return int(rng.integers(1, n_items + 1))
    for x in rng.choice(pop_items, size=min(128, max(8, len(seen) + 8)), replace=True, p=pop_probs):
        ix = int(x)
        if ix not in seen:
            return ix
    return int(rng.integers(1, n_items + 1))


def _build_popularity_sampler(weights: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    pop_items = np.arange(1, weights.shape[0], dtype=np.int64)
    w = np.maximum(weights[1:].astype(np.float64), 1.0) ** float(alpha)
    tot = float(w.sum())
    if tot <= 0:
        probs = np.full(pop_items.shape[0], 1.0 / max(1, pop_items.shape[0]), dtype=np.float64)
    else:
        probs = w / tot
    return pop_items, probs


def _sample_popularity_many(
    seen: set[int],
    n_items: int,
    pop_items: np.ndarray,
    pop_probs: np.ndarray,
    rng: np.random.Generator,
    need: int,
) -> list[int]:
    picked: list[int] = []
    if need <= 0:
        return picked
    draws = max(need * 4, 32)
    for _ in range(4):
        if pop_items.size == 0:
            cand = rng.integers(1, n_items + 1, size=draws)
        else:
            cand = rng.choice(pop_items, size=draws, replace=True, p=pop_probs)
        for x in cand:
            ix = int(x)
            if ix in seen or ix in picked:
                continue
            picked.append(ix)
            if len(picked) >= need:
                return picked
        draws *= 2
    while len(picked) < need:
        ix = _popularity_choice(seen.union(picked), n_items, pop_items, pop_probs, rng)
        if ix not in seen and ix not in picked:
            picked.append(ix)
    return picked


def _sample_uniform_many(seen: set[int], n_items: int, rng: np.random.Generator, need: int) -> list[int]:
    picked: list[int] = []
    if need <= 0:
        return picked
    draws = max(need * 4, 32)
    for _ in range(4):
        cand = rng.integers(1, n_items + 1, size=draws)
        for x in cand:
            ix = int(x)
            if ix in seen or ix in picked:
                continue
            picked.append(ix)
            if len(picked) >= need:
                return picked
        draws *= 2
    while len(picked) < need:
        ix = int(rng.integers(1, n_items + 1))
        if ix not in seen and ix not in picked:
            picked.append(ix)
    return picked


def _build_ibcf_topk(corpus: HybridCorpus, topk: int = 10, max_user_items: int = 30) -> dict[int, list[int]]:
    co: dict[int, Counter] = defaultdict(Counter)
    deg: Counter = Counter()
    for _uid, seq in corpus.user_events.items():
        train_seq = [x[0] for x in seq[:-2]][-max(1, int(max_user_items)) :]
        uniq = list(set(train_seq))
        for i in uniq:
            deg[i] += 1
        for i in uniq:
            for j in uniq:
                if i != j:
                    co[i][j] += 1
    out: dict[int, list[int]] = {}
    for i, ctr in co.items():
        scored = []
        di = max(1, deg[i])
        for j, cij in ctr.items():
            dj = max(1, deg[j])
            s = float(cij) / float((di * dj) ** 0.5)
            scored.append((s, j))
        scored.sort(reverse=True)
        out[i] = [j for _s, j in scored[:topk]]
    return out


def _build_realign_train_samples(corpus: HybridCorpus, cfg: TrainConfig, ibcf_topk: dict[int, list[int]]):
    min_hist = max(1, int(getattr(cfg, "two_tower_sliding_min_hist", 3)))
    stride = max(1, int(getattr(cfg, "two_tower_sliding_stride", 2)))
    out = []
    rng = random.Random(cfg.seed + 123)
    for uid, seq in corpus.user_events.items():
        train_seq = [x[0] for x in seq[:-2]]
        n = len(train_seq)
        for t in range(1, n):
            hist = train_seq[:t]
            if len(hist) < min_hist:
                continue
            pos = train_seq[t : min(n, t + 3)]
            if not pos:
                continue
            main = pos[0]
            aux_cands = [x for x in ibcf_topk.get(main, []) if x not in set(hist) and x not in set(pos)]
            aux = int(rng.choice(aux_cands)) if aux_cands else 0
            out.append((uid, hist, pos, aux))
            if bool(getattr(cfg, "two_tower_sliding_window_aug", True)):
                for keep in range(len(hist) - stride, min_hist - 1, -stride):
                    sub_hist = hist[-keep:]
                    out.append((uid, sub_hist, pos, aux))
    return out


def _sample_mixed_negs(
    bsz: int,
    k_total: int,
    pos_items: torch.Tensor,
    hist_items: torch.Tensor,
    ibcf_topk: dict[int, list[int]],
    n_items: int,
    rng: np.random.Generator,
    neg_mode: str,
    pop_items: np.ndarray,
    pop_probs: np.ndarray,
    tag_to_items: dict[int, list[int]] | None,
    cat_to_items: dict[int, list[int]] | None,
    mixed_tag_hard_ratio: float,
    item_tag_arr: np.ndarray,
    item_cat_arr: np.ndarray,
    hard_recent_items: int,
) -> np.ndarray:
    """易负例 + 难负例（IBCF / 同 tag / 同 category）；``two_tower_neg_mode`` 控制易负例分布与难例来源。"""
    mode = str(neg_mode).lower().strip()
    k_rand = max(1, int(round(k_total * 0.55)))
    k_hard = k_total - k_rand
    use_pop_easy = mode in ("popularity", "mixed", "hard_tag", "hard_category")
    if mode == "uniform" or mode == "in_batch_only":
        use_pop_easy = False
    pos_np = pos_items.detach().cpu().numpy()
    hist_np = hist_items.detach().cpu().numpy()
    out = np.zeros((bsz, k_total), dtype=np.int64)
    mthr = float(mixed_tag_hard_ratio)
    for b in range(bsz):
        seen = {int(x) for x in hist_np[b] if x != 0}
        seen.update(int(x) for x in pos_np[b] if x != 0)
        main_pos = int(pos_np[b, 0]) if pos_np[b, 0] > 0 else 0
        hard_pool: list[int] = []
        recent_hist = [int(x) for x in hist_np[b] if int(x) != 0]
        hard_sources = recent_hist[-max(1, int(hard_recent_items)) :]
        if main_pos > 0:
            hard_sources.append(main_pos)
        for h in hard_sources:
            hard_pool.extend(ibcf_topk.get(int(h), []))
        hard_pool = [x for x in hard_pool if x not in seen]
        rng.shuffle(hard_pool)

        if mode == "hard_tag" and tag_to_items and main_pos > 0:
            tg = int(item_tag_arr[main_pos])
            tag_pool = [x for x in tag_to_items.get(tg, []) if x not in seen]
            rng.shuffle(tag_pool)
            hard_pool = tag_pool + hard_pool
        elif mode == "hard_category" and cat_to_items and main_pos > 0:
            cg = int(item_cat_arr[main_pos])
            cat_pool = [x for x in cat_to_items.get(cg, []) if x not in seen]
            rng.shuffle(cat_pool)
            hard_pool = cat_pool + hard_pool
        elif mode == "mixed" and tag_to_items and main_pos > 0:
            tg = int(item_tag_arr[main_pos])
            tag_pool = [x for x in tag_to_items.get(tg, []) if x not in seen]
            rng.shuffle(tag_pool)
            n_tag = int(round(k_hard * mthr))
            head_tag = tag_pool[: max(0, n_tag)]
            rest_ibcf = [x for x in hard_pool if x not in set(head_tag)]
            hard_pool = head_tag + rest_ibcf

        if use_pop_easy:
            picked = _sample_popularity_many(seen, n_items, pop_items, pop_probs, rng, k_rand)
        else:
            picked = _sample_uniform_many(seen, n_items, rng, k_rand)
        seen.update(picked)

        i = 0
        while len(picked) < k_total and i < len(hard_pool):
            x = int(hard_pool[i])
            i += 1
            if x not in seen:
                picked.append(x)
                seen.add(x)
        need = k_total - len(picked)
        if need > 0:
            if use_pop_easy or mode in ("mixed", "popularity", "hard_tag", "hard_category"):
                tail = _sample_popularity_many(seen, n_items, pop_items, pop_probs, rng, need)
            else:
                tail = _sample_uniform_many(seen, n_items, rng, need)
            picked.extend(tail)
            seen.update(tail)
        out[b] = np.array(picked[:k_total], dtype=np.int64)
    return out


def _multilabel_infonce_with_aux(
    u: torch.Tensor,
    iv_batch: torch.Tensor,
    item_ids_batch: torch.Tensor,
    pos_items: torch.Tensor,
    aux_pos: torch.Tensor,
    iv_neg: torch.Tensor,
    tau: float,
    aux_w: float = 0.2,
) -> torch.Tensor:
    logits_in = (u @ iv_batch.t()) / max(1e-6, tau)  # [B,B]
    logits_neg = (u.unsqueeze(1) * iv_neg).sum(dim=-1) / max(1e-6, tau)  # [B,K]
    all_logits = torch.cat([logits_in, logits_neg], dim=1)
    denom = torch.logsumexp(all_logits, dim=1)
    B = u.size(0)
    losses = []
    for i in range(B):
        pos_set = set(int(x) for x in pos_items[i].tolist() if int(x) > 0)
        if len(pos_set) == 0:
            pos_set.add(int(item_ids_batch[i].item()))
        aux = int(aux_pos[i].item())
        pos_idx = [j for j in range(B) if int(item_ids_batch[j].item()) in pos_set]
        if not pos_idx:
            pos_idx = [i]
        pos_logits = logits_in[i, pos_idx]
        num_main = torch.logsumexp(pos_logits, dim=0)
        if aux > 0:
            aux_idx = [j for j in range(B) if int(item_ids_batch[j].item()) == aux]
            if aux_idx:
                aux_logit = torch.logsumexp(logits_in[i, aux_idx], dim=0)
                num = torch.logsumexp(torch.stack([num_main, aux_logit + float(np.log(aux_w))]), dim=0)
            else:
                num = num_main
        else:
            num = num_main
        losses.append(-(num - denom[i]))
    return torch.stack(losses).mean()


def _build_dssm_train_samples(train_rows, future_positives: int = 3):
    by_user_step: dict[tuple[int, int], int] = {}
    for uid, hist, tgt in train_rows:
        target_item, _ = tgt
        by_user_step[(int(uid), len(hist))] = int(target_item)

    out = []
    for uid, hist, tgt in train_rows:
        hist_items = [x[0] for x in hist]
        target_item, _ = tgt
        if not hist_items:
            continue
        pos = [int(target_item)]
        for off in range(1, max(1, int(future_positives))):
            nxt = by_user_step.get((int(uid), len(hist) + off))
            if nxt is not None:
                pos.append(int(nxt))
        out.append((int(uid), hist_items, pos[:3], 0))
    return out


@torch.no_grad()
def _recall_at_ks(model: TwoTower, rows, device: str, ks: list[int]) -> dict[str, float]:
    if not rows:
        return {f"recall_at_{k}": 0.0 for k in ks}
    all_items = torch.arange(1, model.corpus.n_items + 1, device=device, dtype=torch.long)
    iv = model.item_tower(all_items).float().cpu().numpy()
    topn = max(ks)
    hits = {k: 0.0 for k in ks}
    for uid, hist, tgt in rows:
        hist_items = [x[0] for x in hist]
        target_item, _ = tgt
        h = torch.tensor([_pad(hist_items, model.max_len)], dtype=torch.long, device=device)
        u = torch.tensor([uid], dtype=torch.long, device=device)
        uv = model.user_tower(u, h).squeeze(0).float().cpu().numpy()
        order = dssm_retrieve_topk(uv, iv, topn, backend="brute")
        rec = (order.astype(np.int64) + 1).tolist()
        rec = [x for x in rec if x not in set(hist_items)]
        for k in ks:
            if target_item in rec[:k]:
                hits[k] += 1.0
    n = float(len(rows))
    return {f"recall_at_{k}": hits[k] / n for k in ks}


def train_two_tower(
    cfg: TrainConfig,
    corpus: HybridCorpus,
    train_rows,
    device: str,
    val_rows=None,
    test_rows=None,
):
    mode = str(getattr(cfg, "two_tower_train_mode", "dssm")).lower()
    ibcf_k = int(getattr(cfg, "two_tower_ibcf_hard_pool_topk", 50))
    ibcf_max_user_items = int(getattr(cfg, "two_tower_ibcf_max_user_items", 30))
    item_freq = _build_item_freq_array(corpus)
    tag_to_items = _build_tag_item_lists(corpus)
    cat_to_items = _build_cat_item_lists(corpus)
    item_tag_arr, item_cat_arr = _item_tag_cat_arrays(corpus)
    neg_mode = str(getattr(cfg, "two_tower_neg_mode", "mixed"))
    if mode == "dssm" and neg_mode == "in_batch_only":
        ibcf_topk = {}
        print("[TwoTower] skip IBCF graph for in_batch_only training", flush=True)
    else:
        print(
            f"[TwoTower] building IBCF hard-negative graph topk={ibcf_k} max_user_items={ibcf_max_user_items}",
            flush=True,
        )
        ibcf_start = time.time()
        ibcf_topk = _build_ibcf_topk(corpus, topk=max(5, ibcf_k), max_user_items=ibcf_max_user_items)
        print(f"[TwoTower] IBCF graph ready items={len(ibcf_topk)} elapsed={time.time() - ibcf_start:.1f}s", flush=True)
    pop_alpha = float(getattr(cfg, "two_tower_neg_pop_alpha", 0.75))
    pop_items, pop_probs = _build_popularity_sampler(item_freq, pop_alpha)
    mixed_tag_r = float(getattr(cfg, "two_tower_mixed_tag_hard_ratio", 0.4))
    hard_recent_items = int(getattr(cfg, "two_tower_hard_recent_items", 8))
    if mode == "dssm":
        future_pos = int(getattr(cfg, "two_tower_future_positives", 3))
        train_rows = _build_dssm_train_samples(train_rows, future_positives=future_pos)
    else:
        train_rows = _build_realign_train_samples(corpus, cfg, ibcf_topk)
    model = TwoTower(cfg, corpus).to(device)
    ds = TwoTowerDataset(train_rows, cfg.max_len)
    nw = max(0, int(getattr(cfg, "two_tower_dataloader_num_workers", 0)))
    pin = bool(getattr(cfg, "two_tower_dataloader_pin_memory", True)) and str(device).startswith("cuda")
    dl_kw: dict = {"batch_size": cfg.batch_size, "shuffle": True, "pin_memory": pin}
    if nw > 0:
        dl_kw["num_workers"] = nw
        dl_kw["persistent_workers"] = True
    dl = DataLoader(ds, **dl_kw)
    lr = float(getattr(cfg, "two_tower_lr", 1e-3))
    wd = float(getattr(cfg, "two_tower_weight_decay", 1e-5))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    every = max(0, int(getattr(cfg, "train_progress_batches", 0) or 0))
    tag = "TwoTower-DSSM" if mode == "dssm" else "TwoTower-Custom"
    best_score = -1.0
    best_epoch = 0
    best_state = None
    print(
        f"[{tag}] train_rows_aug={len(train_rows)} batch_size={cfg.batch_size} lr={lr} wd={wd} "
        f"future_pos={getattr(cfg, 'two_tower_future_positives', 1)}",
        flush=True,
    )

    for ep in range(cfg.two_tower_epochs):
        random.seed(cfg.seed + ep)
        model.train()
        tot = 0.0
        n_batches = len(dl)
        ep_start = time.time()
        if every:
            print(f"[{tag}] epoch {ep + 1}/{cfg.two_tower_epochs} | batches={n_batches} | temp={model.temperature:.3f}", flush=True)
        for bi, x_dict in enumerate(dl, start=1):
            x_dict = {k: v.to(device) for k, v in x_dict.items()}
            uv = model.user_tower(x_dict["user_id"], x_dict["hist_item_id"])
            iv = model.item_tower(x_dict["item_id"])
            if mode == "dssm":
                loss_in = _infonce_loss(uv, iv, model.temperature, x_dict["item_id"], x_dict["pos_items"])
                w_in = float(getattr(cfg, "two_tower_inbatch_loss_weight", 1.0))
                w_s = float(getattr(cfg, "two_tower_sampled_loss_weight", 0.5))
                if neg_mode == "in_batch_only" or w_s <= 0:
                    loss = w_in * loss_in
                else:
                    k_total = max(4, int(getattr(cfg, "two_tower_sampled_negs", 32)))
                    neg_np = _sample_mixed_negs(
                        uv.size(0),
                        k_total,
                        x_dict["pos_items"],
                        x_dict["hist_item_id"],
                        ibcf_topk,
                        corpus.n_items,
                        np.random.default_rng(cfg.seed + ep * 1000 + bi),
                        neg_mode,
                        pop_items,
                        pop_probs,
                        tag_to_items,
                        cat_to_items,
                        mixed_tag_r,
                        item_tag_arr,
                        item_cat_arr,
                        hard_recent_items,
                    )
                    neg_ids = torch.as_tensor(neg_np.reshape(-1), device=device, dtype=torch.long)
                    iv_neg = model.item_tower(neg_ids).view(uv.size(0), k_total, -1)
                    loss_s = _dssm_sampled_softmax_loss(uv, iv, iv_neg, model.temperature)
                    loss = w_in * loss_in + w_s * loss_s
            else:
                k_total = max(1, int(getattr(cfg, "two_tower_bpr_negs", 8)))
                neg_np = _sample_mixed_negs(
                    uv.size(0),
                    k_total,
                    x_dict["pos_items"],
                    x_dict["hist_item_id"],
                    ibcf_topk,
                    corpus.n_items,
                    np.random.default_rng(cfg.seed + ep * 1000 + bi),
                    neg_mode,
                    pop_items,
                    pop_probs,
                    tag_to_items,
                    cat_to_items,
                    mixed_tag_r,
                    item_tag_arr,
                    item_cat_arr,
                    hard_recent_items,
                )
                neg_ids = torch.as_tensor(neg_np.reshape(-1), device=device, dtype=torch.long)
                iv_neg = model.item_tower(neg_ids).view(uv.size(0), k_total, -1)
                loss = _multilabel_infonce_with_aux(
                    uv,
                    iv,
                    x_dict["item_id"],
                    x_dict["pos_items"],
                    x_dict["aux_pos"],
                    iv_neg,
                    model.temperature,
                    aux_w=0.2,
                )

            opt.zero_grad()
            loss.backward()
            opt.step()
            bs = x_dict["user_id"].size(0)
            tot += loss.item() * bs
            if every and (bi % every == 0 or bi == n_batches):
                pct = 100.0 * bi / max(1, n_batches)
                elapsed = time.time() - ep_start
                sec_per_batch = elapsed / max(1, bi)
                eta = sec_per_batch * max(0, n_batches - bi)
                print(
                    f"[{tag}] epoch {ep + 1} batch {bi}/{n_batches} ({pct:.0f}%) "
                    f"loss={loss.item():.4f} elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m",
                    flush=True,
                )

        print(f"[{tag}] epoch {ep + 1}/{cfg.two_tower_epochs} loss={tot/len(ds):.4f}", flush=True)
        model.eval()
        ks = [100, 500, 1000]
        eval_each = bool(getattr(cfg, "two_tower_eval_each_epoch", True))
        if eval_each and val_rows is not None and test_rows is not None:
            rv = _recall_at_ks(model, val_rows, device, ks)
            rt = _recall_at_ks(model, test_rows, device, ks)
            print(f"[{tag}][epoch {ep + 1}] val={rv} test={rt}", flush=True)
            score = float(rv.get("recall_at_1000", 0.0))
            if score > best_score:
                best_score = score
                best_epoch = ep + 1
                best_state = copy.deepcopy(model.state_dict())
                print(f"[{tag}] new best epoch={best_epoch} val_recall@1000={best_score:.4f}", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
        print(f"[{tag}] restored best epoch={best_epoch} val_recall@1000={best_score:.4f}", flush=True)
    return model


@torch.no_grad()
def recall_candidates(
    model: TwoTower,
    uid: int,
    hist_items: list[int],
    topn: int,
    device: str,
    cfg: TrainConfig | None = None,
):
    model.eval()
    h = torch.tensor([_pad(hist_items, model.max_len)], dtype=torch.long, device=device)
    u = torch.tensor([uid], dtype=torch.long, device=device)
    uv = model.user_tower(u, h).squeeze(0).float().cpu().numpy()

    faiss_path = None
    if cfg is not None:
        fp = getattr(cfg, "match_faiss_index_path", None)
        if fp is not None and Path(fp).is_file():
            faiss_path = Path(fp)

    if faiss_path is not None:
        order = search_prebuilt_index(str(faiss_path), uv, topn)
        return (order.astype(np.int64) + 1).tolist()

    # Cache full item embedding matrix per model version to avoid recomputing
    # on every user request/eval sample.
    first_param = next(model.parameters(), None)
    version_token = int(getattr(first_param, "_version", 0)) if first_param is not None else 0
    cache_key = (str(device), model.corpus.n_items, version_token)
    cache = getattr(model, "_recall_item_matrix_cache", None)
    if not isinstance(cache, dict) or cache.get("key") != cache_key:
        all_items = torch.arange(1, model.corpus.n_items + 1, device=device, dtype=torch.long)
        iv = model.item_tower(all_items).float().cpu().numpy()
        # Keep only latest cache to avoid memory growth across epochs.
        setattr(model, "_recall_item_matrix_cache", {"key": cache_key, "iv": iv})
    else:
        iv = cache["iv"]

    backend = "brute"
    n_trees = 10
    if cfg is not None:
        backend = getattr(cfg, "match_retrieval_backend", "brute")
        n_trees = int(getattr(cfg, "match_annoy_n_trees", 10))
    order = dssm_retrieve_topk(uv, iv, topn, backend=backend, annoy_n_trees=n_trees)
    return (order.astype(np.int64) + 1).tolist()
