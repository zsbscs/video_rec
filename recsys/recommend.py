from __future__ import annotations

import random

import numpy as np

from recsys.config import TrainConfig
from recsys.dataset import EncodedCorpus
from recsys.evaluate import score_candidates
from recsys.features import InputBuilder


def recommend_topk(
    model,
    corpus: EncodedCorpus,
    build_input: InputBuilder,
    cfg: TrainConfig,
    raw_user_id: int,
    k: int,
    rng: random.Random,
    verbose: bool = True,
) -> list[int]:
    uid = corpus.user2idx[raw_user_id]
    seq = [corpus.item2idx[i] for i in corpus.user_sequences[raw_user_id] if i in corpus.item2idx]
    hist = seq[:-1]
    seen = set(seq)
    unseen = [i for i in range(1, corpus.num_items + 1) if i not in seen]
    pool = cfg.recall_pool_size
    if len(unseen) <= pool:
        cands = unseen
    else:
        cands = rng.sample(unseen, pool)
    if verbose:
        print(f"  user {raw_user_id}: scoring {len(cands)} candidates (pool_size={pool}) ...", flush=True)
    scores = score_candidates(model, build_input, uid, hist, cands, cfg.predict_batch_size)
    order = np.argsort(-scores)[:k]
    top_idx = [cands[i] for i in order]
    return [corpus.idx2item[i] for i in top_idx]


def demo_random_users(
    model,
    corpus: EncodedCorpus,
    build_input: InputBuilder,
    cfg: TrainConfig,
    rng: random.Random,
):
    n = cfg.demo_user_count
    users = rng.sample(sorted(corpus.user_sequences.keys()), n)
    title_map = {int(r.item_id): str(r.title) for _, r in corpus.title_df.iterrows()}
    print(
        f"\nRandom {n} users — Top-{cfg.topk} (approx. from {cfg.recall_pool_size} random unseen items)\n",
        flush=True,
    )
    for uid in users:
        print(f"--- User {uid} ---", flush=True)
        recs = recommend_topk(model, corpus, build_input, cfg, uid, cfg.topk, rng, verbose=True)
        for i, item in enumerate(recs, 1):
            print(f"  {i:2d}. item={item}, title={title_map.get(item, 'N/A')}")
        print()
