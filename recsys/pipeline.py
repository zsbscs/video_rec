from __future__ import annotations

import random

from recsys.config import TrainConfig
from recsys.dataset import build_encoded_corpus, build_split_rows, load_tables
from recsys.features import InputBuilder
from recsys.model import build_din
from recsys.checkpoint import load_din_weights, save_din_weights, weights_path
from recsys.evaluate import evaluate_ranking
from recsys.metrics_log import log_metrics_stage
from recsys.recommend import demo_random_users


def run_pipeline(cfg: TrainConfig | None = None):
    cfg = cfg or TrainConfig()
    rng = random.Random(cfg.seed)
    random.seed(cfg.seed)

    import numpy as np

    np.random.seed(cfg.seed)

    pairs_df, likes_views_df, title_df, tags_df = load_tables(cfg)
    corpus = build_encoded_corpus(cfg, pairs_df, likes_views_df, title_df, tags_df)
    splits = build_split_rows(cfg, corpus, rng)

    print(f"users={len(corpus.user2idx)}, items={corpus.num_items}, tags={len(corpus.tag2idx)}")
    print(f"train={len(splits.train)}, val_users={len(splits.val)}, test_users={len(splits.test)}")

    build_input = InputBuilder(cfg.max_len, corpus.item_feat_map, corpus.default_feat)
    train_x, train_y = build_input.build_input_from_rows(splits.train)

    model, _ = build_din(cfg, corpus)
    ckpt = weights_path(cfg)

    if cfg.do_train:
        model.fit(
            train_x,
            train_y,
            batch_size=cfg.batch_size,
            epochs=cfg.epochs,
            verbose=2,
            validation_split=0.1,
        )
        save_din_weights(model, ckpt)
    else:
        load_din_weights(model, ckpt)

    demo_random_users(model, corpus, build_input, cfg, rng)

    metrics = {}
    if cfg.run_full_eval:
        hr_v, nd_v = evaluate_ranking(model, corpus, build_input, cfg, splits.val, "Val", rng)
        hr_t, nd_t = evaluate_ranking(model, corpus, build_input, cfg, splits.test, "Test", rng)
        metrics = {
            "val_hr": hr_v,
            "val_ndcg": nd_v,
            "test_hr": hr_t,
            "test_ndcg": nd_t,
        }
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
            f"\nRUN_FULL_EVAL=False: metrics on random {len(vr)} val / {len(tr)} test users "
            f"(set run_full_eval=True for full 100k, very slow).\n",
            flush=True,
        )
        hr_v, nd_v = evaluate_ranking(model, corpus, build_input, cfg, vr, "Val(sample)", rng)
        hr_t, nd_t = evaluate_ranking(model, corpus, build_input, cfg, tr, "Test(sample)", rng)
        metrics = {
            "val_hr": hr_v,
            "val_ndcg": nd_v,
            "test_hr": hr_t,
            "test_ndcg": nd_t,
        }

    val_eval_n = len(splits.val) if cfg.run_full_eval else len(vr)
    test_eval_n = len(splits.test) if cfg.run_full_eval else len(tr)
    log_metrics_stage(
        cfg,
        pipeline="din",
        stage="din_ranking_eval",
        metrics={k: float(v) for k, v in metrics.items()},
        eval_context={
            "val_users": val_eval_n,
            "test_users": test_eval_n,
            "run_full_eval": cfg.run_full_eval,
            "topk": cfg.topk,
            "num_neg_eval": cfg.num_neg_eval,
            "protocol": "one_pos_plus_sampled_negs_ranking",
        },
    )

    return model, corpus, build_input, metrics


if __name__ == "__main__":
    run_pipeline()
