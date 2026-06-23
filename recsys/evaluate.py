from __future__ import annotations

import random

import numpy as np

from recsys.config import TrainConfig
from recsys.dataset import EncodedCorpus
from recsys.features import InputBuilder


def score_candidates(model, build_input: InputBuilder, uid: int, hist: list[int], cands: list[int], batch_size: int):
    rows = [(uid, hist, c, 0) for c in cands]
    x, _ = build_input.build_input_from_rows(rows)
    return model.predict(x, batch_size=batch_size).reshape(-1)


def evaluate_ranking(
    model,
    corpus: EncodedCorpus,
    build_input: InputBuilder,
    cfg: TrainConfig,
    rows: list[tuple[int, list[int], int]],
    split_name: str,
    rng: random.Random,
):
    num_neg = cfg.num_neg_eval
    topk = cfg.topk
    num_cands = 1 + num_neg
    num_items = corpus.num_items
    hit, ndcg = 0.0, 0.0
    n = len(rows)
    processed = 0
    batch_users = cfg.eval_batch_users
    print_every = cfg.eval_print_every

    while processed < n:
        chunk = rows[processed : processed + batch_users]
        all_rows = []
        metas = []
        for uid, hist, pos in chunk:
            seen = set(hist + [pos])
            negs = []
            while len(negs) < num_neg:
                x = rng.randint(1, num_items)
                if x != pos and x not in seen:
                    negs.append(x)
            cands = [pos] + negs
            for c in cands:
                all_rows.append((uid, hist, c, 0))
            metas.append((pos, cands))

        xb, _ = build_input.build_input_from_rows(all_rows)
        scores = model.predict(xb, batch_size=cfg.predict_batch_size).reshape(-1)
        scores = scores.reshape(len(chunk), num_cands)

        for i, (pos, cands) in enumerate(metas):
            s = scores[i]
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
