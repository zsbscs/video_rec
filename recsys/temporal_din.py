from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from recsys.checkpoint import load_din_weights, two_tower_checkpoint_path_for_load
from recsys.config import TrainConfig
from recsys.hybrid_data import HybridCorpus
from recsys.item_cf import _fit_sparse_cooccurrence, score_candidates_ibcf
from recsys.two_tower import TwoTower, recall_candidates


def _pad(seq: list[int], max_len: int, value: int = 0) -> list[int]:
    if len(seq) >= max_len:
        return seq[-max_len:]
    return [value] * (max_len - len(seq)) + seq


def _build_popularity_sampler(train_rows, n_items: int, alpha: float):
    freq = np.ones(n_items + 1, dtype=np.float64)
    for _uid, hist, tgt in train_rows:
        for x in hist:
            freq[int(x[0])] += 1.0
        freq[int(tgt[0])] += 1.0
    items = np.arange(1, n_items + 1, dtype=np.int64)
    probs = np.power(freq[1:], float(alpha))
    probs = probs / probs.sum()
    return items, probs


def _build_ibcf_topk(corpus: HybridCorpus, topk: int):
    histories = []
    for _uid, seq in corpus.user_events.items():
        items = [int(x[0]) for x in seq[:-2]] if len(seq) > 2 else []
        if items:
            histories.append(items)
    co, deg = _fit_sparse_cooccurrence(histories)
    out: dict[int, list[int]] = {}
    for i, row in co.items():
        cands = [int(x) for x in row.keys()]
        if not cands:
            continue
        s = score_candidates_ibcf([int(i)], cands, co, deg)
        order = np.argsort(-s)
        out[int(i)] = [cands[j] for j in order[: max(1, int(topk))]]
    return out


class TemporalDINDataset(Dataset):
    def __init__(self, rows, corpus: HybridCorpus, cfg: TrainConfig, rng: random.Random):
        self.rows = rows
        self.corpus = corpus
        self.cfg = cfg
        self.rng = rng
        self.np_rng = np.random.default_rng(int(rng.randint(1, 10**9)))
        self.k_neg = max(1, int(getattr(cfg, "temporal_din_num_neg_train", 1)))
        self.neg_mode = str(getattr(cfg, "temporal_din_neg_mode", "mixed")).lower()
        self.hard_ratio = float(getattr(cfg, "temporal_din_neg_hard_ratio", 0.6))
        pop_alpha = float(getattr(cfg, "temporal_din_neg_pop_alpha", 0.75))
        ibcf_k = int(getattr(cfg, "temporal_din_neg_ibcf_topk", 50))
        self.pop_items, self.pop_probs = _build_popularity_sampler(rows, corpus.n_items, pop_alpha)
        self.ibcf_topk = _build_ibcf_topk(corpus, topk=ibcf_k)

    def __len__(self):
        return len(self.rows)

    def _sample_uniform_one(self, seen: set[int]) -> int:
        for _ in range(128):
            x = int(self.rng.randint(1, self.corpus.n_items))
            if x not in seen:
                return x
        return 0

    def _sample_pop_one(self, seen: set[int]) -> int:
        for _ in range(128):
            x = int(self.np_rng.choice(self.pop_items, p=self.pop_probs))
            if x not in seen:
                return x
        return 0

    def _sample_hard_one(self, seen: set[int], target_item: int, hist_items: list[int]) -> int:
        pool = []
        sources = [target_item] + hist_items[-8:]
        for s in sources:
            pool.extend(self.ibcf_topk.get(int(s), []))
        self.rng.shuffle(pool)
        for x in pool:
            xx = int(x)
            if xx not in seen:
                return xx
        return 0

    def __getitem__(self, idx):
        _uid, hist, tgt = self.rows[idx]
        hist_items = [int(x[0]) for x in hist]
        hist_ts = [int(x[1]) for x in hist]
        tgt_item, tgt_ts = int(tgt[0]), int(tgt[1])
        seen = set(hist_items + [tgt_item])
        neg_items: list[int] = []
        tries = 0
        while len(neg_items) < self.k_neg and tries < self.k_neg * 64:
            tries += 1
            choose_hard = self.neg_mode in ("hard_ibcf", "mixed") and self.rng.random() < self.hard_ratio
            if self.neg_mode == "uniform":
                x = self._sample_uniform_one(seen)
            elif self.neg_mode == "popularity":
                x = self._sample_pop_one(seen)
            elif choose_hard:
                x = self._sample_hard_one(seen, tgt_item, hist_items)
            else:
                x = self._sample_pop_one(seen)
            if x <= 0:
                x = self._sample_uniform_one(seen)
            if x > 0 and x not in seen:
                neg_items.append(x)
                seen.add(x)
        while len(neg_items) < self.k_neg:
            x = self._sample_uniform_one(seen)
            if x <= 0:
                break
            neg_items.append(x)
            seen.add(x)
        if not neg_items:
            x = self._sample_uniform_one(seen)
            if x <= 0:
                for cand in range(1, self.corpus.n_items + 1):
                    if cand not in seen:
                        x = cand
                        break
            # Degenerate case: item universe has no valid negative (e.g. n_items==1).
            # Use padding item as sentinel instead of leaking a false negative.
            if x <= 0:
                x = 0
            neg_items = [int(x)]
        if len(neg_items) < self.k_neg:
            neg_items.extend([neg_items[-1]] * (self.k_neg - len(neg_items)))
        # Use query-time deltas (relative to latest observed event), consistent
        # with eval/serving where target timestamp is unknown.
        query_ts = int(hist_ts[-1]) if hist_ts else int(tgt_ts)
        return (
            torch.tensor(_pad(hist_items, self.cfg.max_len), dtype=torch.long),
            torch.tensor(_pad([(query_ts - t) // 1000 for t in hist_ts], self.cfg.max_len), dtype=torch.float32),
            torch.tensor(tgt_item, dtype=torch.long),
            torch.tensor(neg_items[: self.k_neg], dtype=torch.long),
        )


class TemporalDIN(nn.Module):
    def __init__(self, cfg: TrainConfig, corpus: HybridCorpus):
        super().__init__()
        self.cfg = cfg
        self.corpus = corpus
        self.max_len = cfg.max_len
        d = cfg.embedding_dim
        item_h = int(getattr(cfg, "temporal_din_item_feature_hidden", 0) or 0)
        if item_h <= 0:
            item_h = max(64, d * 2)
        attn_h = int(getattr(cfg, "temporal_din_attn_hidden", 128))
        pred_h1 = int(getattr(cfg, "temporal_din_pred_hidden1", 128))
        pred_h2 = int(getattr(cfg, "temporal_din_pred_hidden2", 64))
        drop = float(getattr(cfg, "temporal_din_dropout", 0.1))
        self.item_emb = nn.Embedding(corpus.n_items + 1, d, padding_idx=0)
        self.cat_emb = nn.Embedding(corpus.n_cats + 1, d, padding_idx=0)
        self.tag_emb = nn.Embedding(corpus.n_tags + 1, d, padding_idx=0)
        self.item_dense_proj = nn.Linear(2, d)
        self.item_feature_mlp = nn.Sequential(
            nn.Linear(d * 4, item_h),
            nn.ReLU(),
            nn.LayerNorm(item_h),
            nn.Linear(item_h, d),
        )
        self.pos_emb = nn.Embedding(cfg.max_len, d)
        self.time_alpha = nn.Parameter(torch.tensor(0.2))
        self.time_proj = nn.Linear(1, d)
        self.attn_mlp = nn.Sequential(nn.Linear(d * 4, attn_h), nn.ReLU(), nn.Linear(attn_h, 1))
        self.pred = nn.Sequential(
            nn.Linear(d * 5, pred_h1),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(pred_h1, pred_h2),
            nn.ReLU(),
            nn.Linear(pred_h2, 1),
        )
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

    def _item_repr(self, item_idx: torch.Tensor):
        item = self.item_emb(item_idx)
        cat, tag, dense = self._item_fields(item_idx)
        dense_emb = self.item_dense_proj(dense)
        return self.item_feature_mlp(torch.cat([item, self.cat_emb(cat), self.tag_emb(tag), dense_emb], dim=-1))

    def forward(self, hist_items, time_delta_sec, target_item):
        h = self._item_repr(hist_items)
        seq_len = hist_items.size(1)
        pos = torch.arange(seq_len, device=hist_items.device).view(1, -1)
        h = h + self.pos_emb(pos)
        t_vec = self._item_repr(target_item)
        t = t_vec.unsqueeze(1).expand_as(h)
        feat = torch.cat([h, t, h - t, h * t], dim=-1)
        attn = self.attn_mlp(feat).squeeze(-1)
        mask_bool = hist_items != 0
        mask = mask_bool.float()
        valid_cnt = mask.sum(dim=1, keepdim=True)
        all_pad = valid_cnt == 0
        # Temporal correction: longer interval -> lower attention
        time_penalty = torch.log1p(time_delta_sec.clamp(min=0.0)) * torch.nn.functional.softplus(self.time_alpha)
        attn = attn - time_penalty
        attn = attn.masked_fill(mask == 0, -1e9)
        w = torch.softmax(attn, dim=1)
        # Keep padded positions strictly zero and avoid NaN on all-padding rows.
        w = w * mask
        w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-9)
        u = torch.bmm(w.unsqueeze(1), h).squeeze(1)
        u = torch.where(all_pad, torch.zeros_like(u), u)
        # ``_pad`` uses left-padding; locate the last non-padding token index.
        pos_idx = torch.arange(seq_len, device=hist_items.device).unsqueeze(0).expand_as(hist_items)
        last_pos = torch.where(mask_bool, pos_idx, torch.zeros_like(pos_idx)).max(dim=1).values
        last_idx = hist_items.gather(1, last_pos.unsqueeze(1)).squeeze(1)
        last = self._item_repr(last_idx)
        last = torch.where(all_pad, torch.zeros_like(last), last)
        time_summary = torch.log1p(time_delta_sec.clamp(min=0.0)).masked_fill(mask == 0, 0.0)
        time_summary = time_summary.sum(dim=1, keepdim=True) / valid_cnt.clamp(min=1.0)
        time_emb = self.time_proj(time_summary)
        x = torch.cat([u, t_vec, u - t_vec, u * t_vec, last + time_emb], dim=-1)
        return self.pred(x).squeeze(-1)


def _hr_ndcg(target: int, ranked: list[int], k: int) -> tuple[float, float]:
    topk = ranked[:k]
    if target not in topk:
        return 0.0, 0.0
    rank = topk.index(target) + 1
    return 1.0, 1.0 / float(np.log2(rank + 1))


@torch.no_grad()
def _eval_sampled(
    model: "TemporalDIN",
    rows,
    n_items: int,
    max_len: int,
    device: str,
    rng: random.Random,
    topk: int,
    n_neg: int = 100,
) -> tuple[float, float]:
    if not rows:
        return 0.0, 0.0
    hit = 0.0
    ndcg = 0.0
    for uid, hist, tgt in rows:
        hist_items = [x[0] for x in hist]
        hist_ts = [x[1] for x in hist]
        target_item, target_ts = tgt
        # Use query-time from observed history to avoid leaking target timestamp.
        current_ts = int(hist_ts[-1]) if hist_ts else int(target_ts)
        seen = set(hist_items)
        seen.add(target_item)
        cands = [target_item]
        tries = 0
        while len(cands) < n_neg + 1 and tries < (n_neg + 1) * 30:
            tries += 1
            x = rng.randint(1, n_items)
            if x in seen or x in cands:
                continue
            cands.append(int(x))
        ranked, _ = rerank_with_temporal_din(model, hist_items, hist_ts, cands, current_ts, max_len, device)
        h, n = _hr_ndcg(target_item, ranked, topk)
        hit += h
        ndcg += n
    denom = max(1, len(rows))
    return hit / denom, ndcg / denom


@torch.no_grad()
def _eval_recall_rerank(
    model: "TemporalDIN",
    tt_model: TwoTower,
    rows,
    cfg: TrainConfig,
    device: str,
    topk: int,
    recall_topn: int,
    inject_target: bool,
) -> tuple[float, float]:
    if not rows:
        return 0.0, 0.0
    hit = 0.0
    ndcg = 0.0
    for uid, hist, tgt in rows:
        hist_items = [int(x[0]) for x in hist]
        hist_ts = [int(x[1]) for x in hist]
        target_item, target_ts = int(tgt[0]), int(tgt[1])
        # Use query-time from observed history to avoid leaking target timestamp.
        current_ts = int(hist_ts[-1]) if hist_ts else int(target_ts)
        rec = recall_candidates(tt_model, int(uid), hist_items, int(recall_topn), device, cfg)
        rec = [int(x) for x in rec if int(x) not in set(hist_items)]
        if inject_target and target_item not in rec:
            rec = [target_item] + rec
        cand = rec[: max(topk, int(recall_topn))]
        if not cand:
            cand = [target_item]
        ranked, _ = rerank_with_temporal_din(model, hist_items, hist_ts, cand, current_ts, cfg.max_len, device)
        h, n = _hr_ndcg(target_item, ranked, topk)
        hit += h
        ndcg += n
    denom = max(1, len(rows))
    return hit / denom, ndcg / denom


def train_temporal_din(
    cfg: TrainConfig,
    corpus: HybridCorpus,
    train_rows,
    device: str,
    rng: random.Random,
    val_rows=None,
    test_rows=None,
    resume_from=None,
):
    model = TemporalDIN(cfg, corpus).to(device)
    if resume_from is not None:
        load_din_weights(model, resume_from)
        print(f"[TemporalDIN] resume training from {resume_from}", flush=True)
    ds = TemporalDINDataset(train_rows, corpus, cfg, rng)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)
    lr = float(getattr(cfg, "din_lr", 1e-3))
    wd = float(getattr(cfg, "din_weight_decay", 1e-5))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    pos_w = float(getattr(cfg, "temporal_din_loss_pos_weight", 1.0))
    if abs(pos_w - 1.0) > 1e-8:
        bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))
    else:
        bce = nn.BCEWithLogitsLoss()
    every = max(0, int(getattr(cfg, "train_progress_batches", 0) or 0))
    n_batches = len(dl)
    best_score = -1.0
    best_epoch = 0
    best_state = None
    eval_protocol = str(getattr(cfg, "temporal_din_eval_protocol", "sampled")).lower().strip()
    eval_num_neg = int(getattr(cfg, "temporal_din_eval_num_neg", 100))
    eval_recall_topn = int(getattr(cfg, "temporal_din_eval_recall_topn", getattr(cfg, "recall_topn", 500)))
    eval_target_inject = bool(getattr(cfg, "temporal_din_eval_target_inject", True))
    tt_eval_model: TwoTower | None = None
    if val_rows is not None and eval_protocol == "recall_rerank":
        try:
            tt_eval_model = TwoTower(cfg, corpus).to(device)
            load_din_weights(tt_eval_model, two_tower_checkpoint_path_for_load(cfg))
            tt_eval_model.eval()
        except FileNotFoundError:
            print("[TemporalDIN] recall_rerank eval requested but TwoTower checkpoint missing; fallback to sampled eval", flush=True)
            eval_protocol = "sampled"

    for ep in range(cfg.din_epochs):
        model.train()
        total = 0.0
        n_inst = 0
        ep_start = time.time()
        if every:
            print(
                f"[TemporalDIN] epoch {ep + 1}/{cfg.din_epochs} | batches={n_batches} "
                f"| lr={lr} wd={wd} | progress every {every} batch(es)",
                flush=True,
            )
        for bi, (hist, dt, pos, neg_items) in enumerate(dl, start=1):
            hist = hist.to(device)
            dt = dt.to(device)
            pos = pos.to(device)
            neg_items = neg_items.to(device)
            bs = hist.size(0)
            k_neg = neg_items.size(1)
            hist2 = hist.unsqueeze(1).expand(bs, k_neg + 1, hist.size(1)).reshape(-1, hist.size(1))
            dt2 = dt.unsqueeze(1).expand(bs, k_neg + 1, dt.size(1)).reshape(-1, dt.size(1))
            item2 = torch.cat([pos.unsqueeze(1), neg_items], dim=1).reshape(-1)
            y = torch.cat(
                [
                    torch.ones((bs, 1), dtype=torch.float32, device=device),
                    torch.zeros((bs, k_neg), dtype=torch.float32, device=device),
                ],
                dim=1,
            ).reshape(-1)
            p = model(hist2, dt2, item2)
            loss = bce(p, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            n_here = int(y.numel())
            total += loss.item() * n_here
            n_inst += n_here
            if every and (bi % every == 0 or bi == n_batches):
                pct = 100.0 * bi / max(1, n_batches)
                elapsed = time.time() - ep_start
                eta = elapsed / max(1, bi) * max(0, n_batches - bi)
                print(
                    f"[TemporalDIN] epoch {ep + 1}/{cfg.din_epochs} "
                    f"batch {bi}/{n_batches} ({pct:.0f}%) loss_step={loss.item():.4f} "
                    f"elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m",
                    flush=True,
                )
        print(f"[TemporalDIN] epoch {ep+1}/{cfg.din_epochs} loss={total/max(1, n_inst):.4f}", flush=True)
        if val_rows is not None:
            model.eval()
            if eval_protocol == "recall_rerank" and tt_eval_model is not None:
                hr_v, nd_v = _eval_recall_rerank(
                    model,
                    tt_eval_model,
                    val_rows,
                    cfg,
                    device,
                    cfg.topk,
                    eval_recall_topn,
                    eval_target_inject,
                )
                msg = (
                    f"[TemporalDIN][epoch {ep+1}] val_hr@{cfg.topk}(recall_rerank)={hr_v:.4f} "
                    f"val_ndcg@{cfg.topk}={nd_v:.4f}"
                )
            else:
                eval_rng = random.Random(int(cfg.seed) + ep + 9000)
                hr_v, nd_v = _eval_sampled(
                    model,
                    val_rows,
                    corpus.n_items,
                    cfg.max_len,
                    device,
                    eval_rng,
                    cfg.topk,
                    eval_num_neg,
                )
                msg = (
                    f"[TemporalDIN][epoch {ep+1}] val_hr@{cfg.topk}(1+{eval_num_neg})={hr_v:.4f} "
                    f"val_ndcg@{cfg.topk}={nd_v:.4f}"
                )
            if test_rows is not None:
                if eval_protocol == "recall_rerank" and tt_eval_model is not None:
                    hr_t, nd_t = _eval_recall_rerank(
                        model,
                        tt_eval_model,
                        test_rows,
                        cfg,
                        device,
                        cfg.topk,
                        eval_recall_topn,
                        eval_target_inject,
                    )
                else:
                    hr_t, nd_t = _eval_sampled(
                        model,
                        test_rows,
                        corpus.n_items,
                        cfg.max_len,
                        device,
                        random.Random(int(cfg.seed) + ep + 19000),
                        cfg.topk,
                        eval_num_neg,
                    )
                msg += f" test_hr@{cfg.topk}={hr_t:.4f} test_ndcg@{cfg.topk}={nd_t:.4f}"
            print(msg, flush=True)
            score = nd_v
            if score > best_score:
                best_score = score
                best_epoch = ep + 1
                best_state = copy.deepcopy(model.state_dict())
                print(f"[TemporalDIN] new best epoch={best_epoch} val_ndcg@{cfg.topk}={best_score:.4f}", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
        print(f"[TemporalDIN] restored best epoch={best_epoch} val_ndcg@{cfg.topk}={best_score:.4f}", flush=True)
    return model


@torch.no_grad()
def rerank_with_temporal_din(model: TemporalDIN, hist_items, hist_ts, candidates, current_ts, max_len, device):
    model.eval()
    if not candidates:
        return [], np.asarray([], dtype=np.float32)
    h = torch.tensor([_pad(hist_items, max_len)] * len(candidates), dtype=torch.long, device=device)
    dt = [(current_ts - t) // 1000 for t in hist_ts]
    dt = torch.tensor([_pad(dt, max_len)] * len(candidates), dtype=torch.float32, device=device)
    c = torch.tensor(candidates, dtype=torch.long, device=device)
    s = model(h, dt, c).cpu().numpy()
    order = np.argsort(-s)
    return [candidates[i] for i in order], s
