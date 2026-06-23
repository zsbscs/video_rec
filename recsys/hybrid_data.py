from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.config import TrainConfig


@dataclass
class HybridCorpus:
    user2idx: dict[int, int]
    idx2user: dict[int, int]
    item2idx: dict[int, int]
    idx2item: dict[int, int]
    cat2idx: dict[str, int]
    tag2idx: dict[str, int]
    item_feat: dict[int, dict[str, float | int | str]]
    user_events: dict[int, list[tuple[int, int]]]
    n_users: int
    n_items: int
    n_cats: int
    n_tags: int


def _extract_tag(title: str) -> str:
    m = re.search(r"#([A-Za-z0-9_]+)", str(title))
    return m.group(1).lower() if m else "nohash"


def _load_microlens_hybrid_corpus(d: Path, cfg: TrainConfig) -> HybridCorpus:
    inter = pd.read_csv(d / "MicroLens-100k_pairs.csv")
    lv = pd.read_csv(d / "MicroLens-100k_likes_and_views.txt", sep="\t", header=None, names=["item_id", "likes", "views"])
    title = pd.read_csv(d / "MicroLens-100k_title_en.csv", header=None, names=["item_id", "title"])
    cat = pd.read_csv(d / "tags_to_summary.csv", header=None, names=["item_id", "category"])

    inter = inter.sort_values(["user", "timestamp"])

    users = sorted(inter["user"].unique().tolist())
    items = sorted(inter["item"].unique().tolist())
    user2idx = {u: i + 1 for i, u in enumerate(users)}
    idx2user = {v: k for k, v in user2idx.items()}
    item2idx = {it: i + 1 for i, it in enumerate(items)}
    idx2item = {v: k for k, v in item2idx.items()}

    meta = lv.merge(title, on="item_id", how="left").merge(cat, on="item_id", how="left")
    meta["likes"] = meta["likes"].fillna(0)
    meta["views"] = meta["views"].fillna(0)
    meta["title"] = meta["title"].fillna("")
    meta["category"] = meta["category"].fillna("unknown")
    meta["tag"] = meta["title"].map(_extract_tag)
    meta["like_log"] = np.log1p(meta["likes"].astype("float32"))
    meta["view_log"] = np.log1p(meta["views"].astype("float32"))

    cats = sorted(meta["category"].astype(str).unique().tolist())
    cat2idx = {c: i + 1 for i, c in enumerate(cats)}
    # Keep frequent tags first; lexicographic truncation tends to drop useful head tags.
    tag_counts = meta["tag"].astype(str).value_counts()
    topk = max(1, int(cfg.tag_vocab_size) - 1)
    tags = tag_counts.index.tolist()[:topk]
    tag2idx = {t: i + 1 for i, t in enumerate(tags)}

    item_feat: dict[int, dict[str, float | int | str]] = {}
    for _, r in meta.iterrows():
        raw = int(r["item_id"])
        if raw not in item2idx:
            continue
        idx = item2idx[raw]
        tg = str(r["tag"])
        item_feat[idx] = {
            "cat_idx": int(cat2idx.get(str(r["category"]), 0)),
            "tag_idx": int(tag2idx.get(tg, 0)),
            "like_log": float(r["like_log"]),
            "view_log": float(r["view_log"]),
            "title": str(r["title"]),
        }

    default = {"cat_idx": 0, "tag_idx": 0, "like_log": 0.0, "view_log": 0.0, "title": "N/A"}
    for i in range(1, len(item2idx) + 1):
        if i not in item_feat:
            item_feat[i] = default

    user_events: dict[int, list[tuple[int, int]]] = {}
    for u, g in inter.groupby("user"):
        uid = user2idx[int(u)]
        seq = []
        for _, r in g.iterrows():
            it = item2idx.get(int(r["item"]))
            if it is not None:
                seq.append((it, int(r["timestamp"])))
        if len(seq) >= 3:
            user_events[uid] = seq

    return HybridCorpus(
        user2idx=user2idx,
        idx2user=idx2user,
        item2idx=item2idx,
        idx2item=idx2item,
        cat2idx=cat2idx,
        tag2idx=tag2idx,
        item_feat=item_feat,
        user_events=user_events,
        n_users=len(user2idx),
        n_items=len(item2idx),
        n_cats=len(cat2idx),
        n_tags=len(tag2idx),
    )


def _parse_feat_to_categories(x) -> list[str]:
    if isinstance(x, (list, tuple)):
        return [str(v) for v in x]
    s = str(x).strip()
    if not s:
        return []
    try:
        arr = ast.literal_eval(s)
        if isinstance(arr, (list, tuple)):
            return [str(v) for v in arr]
    except Exception:
        pass
    return [s]


def _load_kuairec_hybrid_corpus(d: Path, cfg: TrainConfig) -> HybridCorpus:
    max_rows_raw = getattr(cfg, "kuairec_max_inter_rows", 0)
    max_rows = int(max_rows_raw) if max_rows_raw is not None else 0
    read_kw = {"nrows": max_rows} if max_rows > 0 else {}
    inter = pd.read_csv(
        d / "small_matrix.csv",
        usecols=["user_id", "video_id", "timestamp"],
        **read_kw,
    )
    item_cats = pd.read_csv(d / "item_categories.csv")
    item_daily = pd.read_csv(
        d / "item_daily_features.csv",
        usecols=["video_id", "video_tag_name", "like_cnt", "play_cnt"],
    )

    inter = inter.rename(columns={"user_id": "user", "video_id": "item"})
    if "timestamp" in inter.columns:
        inter["timestamp"] = pd.to_numeric(inter["timestamp"], errors="coerce")
        inter["timestamp"] = inter["timestamp"].replace([np.inf, -np.inf], np.nan)
        inter = inter.dropna(subset=["timestamp"])
        inter["timestamp"] = inter["timestamp"].round().astype("int64")
    else:
        # Fallback for datasets lacking timestamp.
        inter = inter.reset_index(drop=True)
        inter["timestamp"] = inter.index.astype("int64")
    inter = inter.sort_values(["user", "timestamp"])

    users = sorted(inter["user"].unique().tolist())
    items = sorted(inter["item"].unique().tolist())
    user2idx = {u: i + 1 for i, u in enumerate(users)}
    idx2user = {v: k for k, v in user2idx.items()}
    item2idx = {it: i + 1 for i, it in enumerate(items)}
    idx2item = {v: k for k, v in item2idx.items()}

    item_cats = item_cats.rename(columns={"video_id": "item_id"})
    item_cats["item_id"] = pd.to_numeric(item_cats["item_id"], errors="coerce")
    item_cats = item_cats.dropna(subset=["item_id"])
    item_cats["item_id"] = item_cats["item_id"].astype("int64")
    item_cats["categories"] = item_cats["feat"].map(_parse_feat_to_categories)
    item_cats["category"] = item_cats["categories"].map(lambda x: x[0] if x else "unknown")

    daily = item_daily.rename(columns={"video_id": "item_id"})
    daily["item_id"] = pd.to_numeric(daily["item_id"], errors="coerce")
    daily = daily.dropna(subset=["item_id"])
    daily["item_id"] = daily["item_id"].astype("int64")
    if "video_tag_name" not in daily.columns:
        daily["video_tag_name"] = ""
    daily = daily.groupby("item_id", as_index=False).agg(
        likes=("like_cnt", "sum"),
        views=("play_cnt", "sum"),
        tag_name=("video_tag_name", "first"),
    )
    daily["likes"] = daily["likes"].fillna(0.0)
    daily["views"] = daily["views"].fillna(0.0)
    daily["tag_name"] = daily["tag_name"].fillna("").astype(str)
    daily["like_log"] = np.log1p(daily["likes"].astype("float32"))
    daily["view_log"] = np.log1p(daily["views"].astype("float32"))

    meta = daily.merge(item_cats[["item_id", "category"]], on="item_id", how="left")
    meta["title"] = ""
    meta["tag"] = meta["tag_name"].where(meta["tag_name"].str.len() > 0, "nohash")
    meta["category"] = meta["category"].fillna("unknown")

    cats = sorted(meta["category"].astype(str).unique().tolist())
    cat2idx = {c: i + 1 for i, c in enumerate(cats)}
    tag_counts = meta["tag"].astype(str).value_counts()
    topk = max(1, int(cfg.tag_vocab_size) - 1)
    tags = tag_counts.index.tolist()[:topk]
    tag2idx = {t: i + 1 for i, t in enumerate(tags)}

    item_feat: dict[int, dict[str, float | int | str]] = {}
    for _, r in meta.iterrows():
        raw = int(r["item_id"])
        if raw not in item2idx:
            continue
        idx = item2idx[raw]
        tg = str(r["tag"])
        item_feat[idx] = {
            "cat_idx": int(cat2idx.get(str(r["category"]), 0)),
            "tag_idx": int(tag2idx.get(tg, 0)),
            "like_log": float(r["like_log"]),
            "view_log": float(r["view_log"]),
            "title": str(r["title"]),
        }

    default = {"cat_idx": 0, "tag_idx": 0, "like_log": 0.0, "view_log": 0.0, "title": "N/A"}
    for i in range(1, len(item2idx) + 1):
        if i not in item_feat:
            item_feat[i] = default

    user_events: dict[int, list[tuple[int, int]]] = {}
    for u, g in inter.groupby("user"):
        uid = user2idx[int(u)]
        seq = []
        for _, r in g.iterrows():
            it = item2idx.get(int(r["item"]))
            if it is not None:
                seq.append((it, int(r["timestamp"])))
        if len(seq) >= 3:
            user_events[uid] = seq

    return HybridCorpus(
        user2idx=user2idx,
        idx2user=idx2user,
        item2idx=item2idx,
        idx2item=idx2item,
        cat2idx=cat2idx,
        tag2idx=tag2idx,
        item_feat=item_feat,
        user_events=user_events,
        n_users=len(user2idx),
        n_items=len(item2idx),
        n_cats=len(cat2idx),
        n_tags=len(tag2idx),
    )


def load_hybrid_corpus(cfg: TrainConfig, dataset_source: str = "microlens") -> HybridCorpus:
    d = cfg.dataset_dir
    source = str(dataset_source).lower().strip()
    if source in ("kuairec", "kuai", "kuai_rec"):
        return _load_kuairec_hybrid_corpus(d, cfg)
    return _load_microlens_hybrid_corpus(d, cfg)


def build_train_val_test(corpus: HybridCorpus):
    train = []  # uid, hist_items, hist_ts, target_item, target_ts
    val = []
    test = []
    for uid, seq in corpus.user_events.items():
        train_seq = seq[:-2]
        val.append((uid, seq[:-2], seq[-2]))
        test.append((uid, seq[:-1], seq[-1]))
        for i in range(1, len(train_seq)):
            hist = train_seq[:i]
            target = train_seq[i]
            train.append((uid, hist, target))
    return train, val, test
