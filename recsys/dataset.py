from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from recsys.config import TrainConfig


def parse_hist(x: Any) -> list[int]:
    return [int(i) for i in str(x).strip().split() if i]


@dataclass
class EncodedCorpus:
    user_sequences: dict[int, list[int]]
    item2idx: dict[int, int]
    idx2item: dict[int, int]
    user2idx: dict[int, int]
    tag2idx: dict[str, int]
    item_feat_map: dict[int, dict[str, Any]]
    default_feat: dict[str, Any]
    num_items: int
    title_df: pd.DataFrame


@dataclass
class SplitRows:
    train: list[tuple[int, list[int], int, int]]
    val: list[tuple[int, list[int], int]]
    test: list[tuple[int, list[int], int]]


def load_tables(cfg: TrainConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = cfg.dataset_dir
    pairs_df = pd.read_csv(d / "MicroLens-100k_pairs.tsv", sep="\t", header=None, names=["user_id", "hist"])
    likes_views_df = pd.read_csv(
        d / "MicroLens-100k_likes_and_views.txt", sep="\t", header=None, names=["item_id", "likes", "views"]
    )
    title_df = pd.read_csv(d / "MicroLens-100k_title_en.csv", header=None, names=["item_id", "title"])
    tags_df = pd.read_csv(d / "tags_to_summary.csv", header=None, names=["item_id", "tag"])
    return pairs_df, likes_views_df, title_df, tags_df


def build_user_sequences(pairs_df: pd.DataFrame) -> dict[int, list[int]]:
    user_sequences: dict[int, list[int]] = {}
    for _, r in pairs_df.iterrows():
        uid = int(r["user_id"])
        seq = parse_hist(r["hist"])
        if len(seq) >= 3:
            user_sequences[uid] = seq
    return user_sequences


def build_encoded_corpus(cfg: TrainConfig, pairs_df: pd.DataFrame, likes_views_df, title_df, tags_df) -> EncodedCorpus:
    user_sequences = build_user_sequences(pairs_df)

    item_feat = likes_views_df.merge(title_df, on="item_id", how="outer").merge(tags_df, on="item_id", how="outer")
    item_feat["likes"] = item_feat["likes"].fillna(0)
    item_feat["views"] = item_feat["views"].fillna(0)
    item_feat["title"] = item_feat["title"].fillna("")
    item_feat["tag"] = item_feat["tag"].fillna("unknown")
    item_feat["title_len"] = item_feat["title"].astype(str).str.len().astype("float32")
    item_feat["item_like_log"] = np.log1p(item_feat["likes"].astype("float32"))
    item_feat["item_view_log"] = np.log1p(item_feat["views"].astype("float32"))

    all_items = sorted({it for seq in user_sequences.values() for it in seq})
    item2idx = {it: i + 1 for i, it in enumerate(all_items)}
    idx2item = {v: k for k, v in item2idx.items()}
    all_users = sorted(user_sequences.keys())
    user2idx = {u: i + 1 for i, u in enumerate(all_users)}
    all_tags = sorted(item_feat["tag"].astype(str).unique().tolist())
    tag2idx = {t: i + 1 for i, t in enumerate(all_tags)}

    item_feat_map: dict[int, dict[str, Any]] = {}
    for _, r in item_feat.iterrows():
        raw_item = int(r["item_id"])
        if raw_item in item2idx:
            item_feat_map[item2idx[raw_item]] = {
                "item_cat": tag2idx.get(str(r["tag"]), 0),
                "item_like_log": float(r["item_like_log"]),
                "item_view_log": float(r["item_view_log"]),
                "title_len": float(r["title_len"]),
                "title": str(r["title"]),
            }

    default_feat = {
        "item_cat": 0,
        "item_like_log": 0.0,
        "item_view_log": 0.0,
        "title_len": 0.0,
        "title": "N/A",
    }

    return EncodedCorpus(
        user_sequences=user_sequences,
        item2idx=item2idx,
        idx2item=idx2item,
        user2idx=user2idx,
        tag2idx=tag2idx,
        item_feat_map=item_feat_map,
        default_feat=default_feat,
        num_items=len(item2idx),
        title_df=title_df,
    )


def sample_negative_uniform(seen_set: set[int], num_items: int, rng: random.Random) -> int:
    while True:
        x = rng.randint(1, num_items)
        if x not in seen_set:
            return x


def _item_click_counts(corpus: EncodedCorpus) -> np.ndarray:
    counts = np.ones(corpus.num_items + 1, dtype=np.float64)
    for seq_raw in corpus.user_sequences.values():
        for raw in seq_raw:
            ix = corpus.item2idx.get(raw)
            if ix is not None:
                counts[ix] += 1.0
    return counts


def _popularity_weights(corpus: EncodedCorpus, alpha: float) -> np.ndarray:
    counts = _item_click_counts(corpus)
    w = np.power(counts, alpha)
    w[0] = 0.0
    return w


def _items_by_tag(corpus: EncodedCorpus) -> dict[int, list[int]]:
    buckets: dict[int, list[int]] = defaultdict(list)
    for item_idx, feats in corpus.item_feat_map.items():
        buckets[int(feats["item_cat"])].append(item_idx)
    for lst in buckets.values():
        lst.sort()
    return dict(buckets)


def sample_negative_popularity(
    seen_set: set[int],
    num_items: int,
    rng: random.Random,
    weights: np.ndarray,
    max_trials: int,
) -> int:
    plist = list(range(1, num_items + 1))
    w = weights[1 : num_items + 1].astype(np.float64, copy=False)
    s = float(w.sum())
    if s <= 0:
        return sample_negative_uniform(seen_set, num_items, rng)
    for _ in range(max_trials):
        cand = int(rng.choices(plist, weights=w, k=1)[0])
        if cand not in seen_set:
            return cand
    return sample_negative_uniform(seen_set, num_items, rng)


def sample_negative_hard_tag(
    pos_idx: int,
    seen_set: set[int],
    tag_to_items: dict[int, list[int]],
    pos_cat: int,
    rng: random.Random,
) -> int | None:
    pool = tag_to_items.get(pos_cat)
    if not pool:
        return None
    candidates = [j for j in pool if j not in seen_set and j != pos_idx]
    if not candidates:
        return None
    return int(rng.choice(candidates))


def sample_train_negative(
    cfg: TrainConfig,
    pos_idx: int,
    seen_set: set[int],
    corpus: EncodedCorpus,
    rng: random.Random,
    pop_weights: np.ndarray,
    tag_to_items: dict[int, list[int]],
    pos_cat: int,
) -> int:
    mode = cfg.neg_sampling_mode
    max_trials = max(1, cfg.neg_sample_max_trials)

    if mode == "uniform":
        return sample_negative_uniform(seen_set, corpus.num_items, rng)

    if mode == "popularity":
        return sample_negative_popularity(
            seen_set, corpus.num_items, rng, pop_weights, max_trials
        )

    if mode == "hard_tag":
        neg = sample_negative_hard_tag(pos_idx, seen_set, tag_to_items, pos_cat, rng)
        if neg is not None:
            return neg
        return sample_negative_popularity(
            seen_set, corpus.num_items, rng, pop_weights, max_trials
        )

    if mode == "mixed":
        if rng.random() < cfg.neg_mixed_hard_ratio:
            neg = sample_negative_hard_tag(pos_idx, seen_set, tag_to_items, pos_cat, rng)
            if neg is not None:
                return neg
        return sample_negative_popularity(
            seen_set, corpus.num_items, rng, pop_weights, max_trials
        )

    return sample_negative_uniform(seen_set, corpus.num_items, rng)


def build_split_rows(cfg: TrainConfig, corpus: EncodedCorpus, rng: random.Random) -> SplitRows:
    train_rows: list[tuple[int, list[int], int, int]] = []
    val_rows: list[tuple[int, list[int], int]] = []
    test_rows: list[tuple[int, list[int], int]] = []

    pop_weights = _popularity_weights(corpus, cfg.neg_pop_alpha)
    tag_to_items = _items_by_tag(corpus)

    for uid_raw, seq_raw in corpus.user_sequences.items():
        uid = corpus.user2idx[uid_raw]
        seq = [corpus.item2idx[i] for i in seq_raw if i in corpus.item2idx]
        if len(seq) < 3:
            continue
        train_seq = seq[:-2]
        val_pos = seq[-2]
        test_pos = seq[-1]
        seen = set(seq)

        for i in range(1, len(train_seq)):
            hist = train_seq[:i]
            pos = train_seq[i]
            train_rows.append((uid, hist, pos, 1))
            pos_cat = int(corpus.item_feat_map.get(pos, corpus.default_feat)["item_cat"])
            for _ in range(cfg.num_neg_train):
                neg = sample_train_negative(
                    cfg, pos, seen, corpus, rng, pop_weights, tag_to_items, pos_cat
                )
                train_rows.append((uid, hist, neg, 0))

        val_rows.append((uid, seq[:-2], val_pos))
        test_rows.append((uid, seq[:-1], test_pos))

    return SplitRows(train=train_rows, val=val_rows, test=test_rows)
