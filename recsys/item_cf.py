"""Item-based collaborative filtering baseline (co-occurrence cosine similarity)."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import replace

import numpy as np

from recsys.config import TrainConfig
from recsys.dataset import EncodedCorpus


def _fit_sparse_cooccurrence(
    user_histories: list[list[int]],
) -> tuple[dict[int, dict[int, int]], dict[int, int]]:
    """Binary co-occurrence: for each user, all unordered pairs of distinct items increment co[i][j]."""
    co: dict[int, dict[int, int]] = defaultdict(dict)
    deg: dict[int, int] = defaultdict(int)

    for items in user_histories:
        uniq = list({int(i) for i in items if i > 0})
        if not uniq:
            continue
        for i in uniq:
            deg[i] += 1
        for a in uniq:
            row = co[a]
            for b in uniq:
                if b != a:
                    row[b] = row.get(b, 0) + 1

    return co, deg


def _sim(co: dict[int, dict[int, int]], deg: dict[int, int], i: int, j: int) -> float:
    if i == j:
        return 0.0
    di, dj = deg.get(i, 0), deg.get(j, 0)
    if di <= 0 or dj <= 0:
        return 0.0
    c = co.get(i, {}).get(j, 0)
    if c <= 0:
        return 0.0
    return float(c) / float((di * dj) ** 0.5)


def score_candidates_ibcf(
    hist: list[int],
    cands: list[int],
    co: dict[int, dict[int, int]],
    deg: dict[int, int],
) -> np.ndarray:
    """Score each candidate by sum_{i in hist} sim(i, cand)."""
    hset = {int(i) for i in hist if i > 0}
    scores = np.zeros(len(cands), dtype=np.float64)
    for ci, j in enumerate(cands):
        jj = int(j)
        s = 0.0
        for i in hset:
            s += _sim(co, deg, i, jj)
        scores[ci] = s
    return scores


def evaluate_ibcf_ranking(
    corpus: EncodedCorpus,
    cfg: TrainConfig,
    rows: list[tuple[int, list[int], int]],
    split_name: str,
    rng: random.Random,
    *,
    train_histories_for_matrix: list[list[int]],
):
    """Same protocol as DIN evaluate_ranking: 1 pos + num_neg_eval random negatives, HR@K / NDCG@K."""
    co, deg = _fit_sparse_cooccurrence(train_histories_for_matrix)
    num_neg = cfg.num_neg_eval
    topk = cfg.topk
    num_items = corpus.num_items
    hit, ndcg = 0.0, 0.0
    n = len(rows)
    processed = 0
    batch_users = cfg.eval_batch_users
    print_every = cfg.eval_print_every

    while processed < n:
        chunk = rows[processed : processed + batch_users]
        for uid, hist, pos in chunk:
            seen = set(hist + [pos])
            negs: list[int] = []
            while len(negs) < num_neg:
                x = rng.randint(1, num_items)
                if x != pos and x not in seen:
                    negs.append(x)
            cands = [pos] + negs
            s = score_candidates_ibcf(hist, cands, co, deg)
            order = np.argsort(-s)
            ranked = [cands[j] for j in order[:topk]]
            if pos in ranked:
                hit += 1
                rank = ranked.index(pos) + 1
                ndcg += 1.0 / np.log2(rank + 1)

        processed += len(chunk)
        if print_every and (processed % print_every == 0 or processed == n):
            print(f"  [{split_name}] {processed}/{n} users", flush=True)

    hr = hit / n
    nd = ndcg / n
    print(f"{split_name} HR@{topk}: {hr:.4f}, NDCG@{topk}: {nd:.4f}", flush=True)
    return hr, nd


def run_ibcf_baseline(cfg: TrainConfig | None = None):
    """IBCF 与 DIN 相同数据划分；val 用 seq[:-2] 建共现，test 用 seq[:-1] 建共现。"""
    base = cfg or TrainConfig()
    # 不消费 DIN 训练行；num_neg_train=0 避免 build_split_rows 构造大量负样本（否则与 DIN 同配置会极慢）
    cfg = replace(base, num_neg_train=0)
    rng = random.Random(cfg.seed)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    from recsys.dataset import build_encoded_corpus, build_split_rows, load_tables

    pairs_df, likes_views_df, title_df, tags_df = load_tables(cfg)
    corpus = build_encoded_corpus(cfg, pairs_df, likes_views_df, title_df, tags_df)
    splits = build_split_rows(cfg, corpus, rng)

    print(f"[IBCF] users={len(corpus.user2idx)}, items={corpus.num_items}, tags={len(corpus.tag2idx)}")
    print(f"[IBCF] train row pairs={len(splits.train)}, val_users={len(splits.val)}, test_users={len(splits.test)}")

    # Histories for co-occurrence (encoded item idx), aligned with split protocol in dataset.build_split_rows
    val_train_hist: list[list[int]] = []
    test_train_hist: list[list[int]] = []
    for _uid_raw, seq_raw in corpus.user_sequences.items():
        seq = [corpus.item2idx[i] for i in seq_raw if i in corpus.item2idx]
        if len(seq) < 3:
            continue
        train_seq = seq[:-2]
        val_train_hist.append(train_seq)
        test_train_hist.append(seq[:-1])

    metrics: dict[str, float] = {}

    if cfg.run_full_eval:
        hr_v, nd_v = evaluate_ibcf_ranking(
            corpus,
            cfg,
            splits.val,
            "Val",
            rng,
            train_histories_for_matrix=val_train_hist,
        )
        hr_t, nd_t = evaluate_ibcf_ranking(
            corpus,
            cfg,
            splits.test,
            "Test",
            rng,
            train_histories_for_matrix=test_train_hist,
        )
        metrics = {"val_hr": hr_v, "val_ndcg": nd_v, "test_hr": hr_t, "test_ndcg": nd_t}
        val_eval_n, test_eval_n = len(splits.val), len(splits.test)
    else:
        vr = (
            splits.val
            if len(splits.val) <= cfg.eval_subsample_users
            else random.sample(splits.val, cfg.eval_subsample_users)
        )
        tr = (
            splits.test
            if len(splits.test) <= cfg.eval_subsample_users
            else random.sample(splits.test, cfg.eval_subsample_users)
        )
        print(
            f"\n[IBCF] RUN_FULL_EVAL=False: metrics on random {len(vr)} val / {len(tr)} test users "
            f"(set run_full_eval=True for full set).\n",
            flush=True,
        )
        hr_v, nd_v = evaluate_ibcf_ranking(
            corpus,
            cfg,
            vr,
            "Val(sample)",
            rng,
            train_histories_for_matrix=val_train_hist,
        )
        hr_t, nd_t = evaluate_ibcf_ranking(
            corpus,
            cfg,
            tr,
            "Test(sample)",
            rng,
            train_histories_for_matrix=test_train_hist,
        )
        metrics = {"val_hr": hr_v, "val_ndcg": nd_v, "test_hr": hr_t, "test_ndcg": nd_t}
        val_eval_n, test_eval_n = len(vr), len(tr)

    from recsys.metrics_log import log_metrics_stage

    log_metrics_stage(
        cfg,
        pipeline="ibcf",
        stage="ibcf_ranking_eval",
        metrics={k: float(v) for k, v in metrics.items()},
        eval_context={
            "val_users": val_eval_n,
            "test_users": test_eval_n,
            "run_full_eval": cfg.run_full_eval,
            "topk": cfg.topk,
            "num_neg_eval": cfg.num_neg_eval,
            "protocol": "one_pos_plus_sampled_negs_ranking",
            "similarity": "cooccurrence_cosine",
        },
    )

    return corpus, metrics
