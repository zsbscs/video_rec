"""Hybrid（Two-Tower 召回 + Temporal-DIN 精排）可读推荐演示。

打印：最近若干条浏览标题、测试集上的「下一真实点击」、模型 Top-K 及是否命中。

示例（项目根目录）:
  python scripts/demo_hybrid_recommend.py --quick --num-users 5
  python scripts/demo_hybrid_recommend.py --eval-only --num-users 8

说明: 演示路径**不**把 ground-truth 强行塞进召回列表（与 `hybrid_pipeline` 里指标评估不同），
便于直观看召回是否覆盖真实下一跳。
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _title(corpus, item_idx: int) -> str:
    t = corpus.item_feat.get(item_idx, {}).get("title", "N/A")
    s = str(t).replace("\n", " ").strip()
    return s[:120] + ("…" if len(s) > 120 else "")


def main() -> None:
    print(f"[demo_hybrid] cwd={os.getcwd()}", flush=True)
    print(f"[demo_hybrid] python={sys.executable}", flush=True)

    parser = argparse.ArgumentParser(description="Hybrid 推荐可读演示")
    parser.add_argument("--eval-only", action="store_true", help="仅加载 checkpoints，不训练")
    parser.add_argument("--num-users", type=int, default=5, help="抽样展示用户数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="训练时 two_tower / temporal_din 各1 个 epoch，便于先试跑",
    )
    parser.add_argument("--hist-tail", type=int, default=5, help="每人展示最近几条历史标题")
    args = parser.parse_args()

    import numpy as np
    import torch

    from recsys.checkpoint import (
        load_din_weights,
        temporal_din_weights_path,
        two_tower_weights_path,
    )
    from recsys.config import TrainConfig
    from recsys.hybrid_data import build_train_val_test, load_hybrid_corpus
    from recsys.temporal_din import TemporalDIN, rerank_with_temporal_din, train_temporal_din
    from recsys.two_tower import TwoTower, recall_candidates, train_two_tower

    cfg = TrainConfig(do_train=not args.eval_only)
    if args.quick and cfg.do_train:
        cfg.two_tower_epochs = 1
        cfg.din_epochs = 1

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[demo_hybrid] device={device}", flush=True)

    corpus = load_hybrid_corpus(cfg)
    train_rows, _val_rows, test_rows = build_train_val_test(corpus)
    print(
        f"[demo_hybrid] users={corpus.n_users}, items={corpus.n_items}, "
        f"train_rows={len(train_rows)}, test_rows={len(test_rows)}",
        flush=True,
    )

    tt_ckpt = two_tower_weights_path(cfg)
    din_ckpt = temporal_din_weights_path(cfg)

    if cfg.do_train:
        tt_model = train_two_tower(cfg, corpus, train_rows, device)
        torch.save(tt_model.state_dict(), tt_ckpt)
        print(f"Saved TwoTower -> {tt_ckpt}", flush=True)
        din_model = train_temporal_din(cfg, corpus, train_rows, device, rng)
        torch.save(din_model.state_dict(), din_ckpt)
        print(f"Saved TemporalDIN -> {din_ckpt}", flush=True)
    else:
        tt_model = TwoTower(cfg, corpus).to(device)
        load_din_weights(tt_model, tt_ckpt)
        din_model = TemporalDIN(cfg, corpus).to(device)
        load_din_weights(din_model, din_ckpt)

    n = min(args.num_users, len(test_rows))
    sample = random.sample(test_rows, n)
    print(f"\n========== Hybrid Top-{cfg.topk}（共 {n} 位用户，测试集下一跳）==========\n", flush=True)

    hits = 0
    in_recall = 0
    for i, (uid, hist, tgt) in enumerate(sample, 1):
        hist_items = [x[0] for x in hist]
        hist_ts = [x[1] for x in hist]
        target_item, target_ts = tgt
        current_ts = int(hist_ts[-1]) if hist_ts else int(target_ts)
        raw_user = corpus.idx2user[uid]
        raw_target = corpus.idx2item[target_item]

        rec = recall_candidates(tt_model, uid, hist_items, cfg.recall_topn, device, cfg)
        rec = [x for x in rec if x not in set(hist_items)]
        tgt_in_rec = target_item in rec
        if tgt_in_rec:
            in_recall += 1

        ranked, _ = rerank_with_temporal_din(
            din_model,
            hist_items,
            hist_ts,
            rec[: cfg.recall_topn],
            current_ts,
            cfg.max_len,
            device,
        )
        top_idx = ranked[: cfg.topk]
        raw_topk = [corpus.idx2item[x] for x in top_idx]
        hit = target_item in top_idx
        if hit:
            hits += 1

        tail = hist[-args.hist_tail :]
        print(f"--- [{i}/{n}] 用户 raw_id={raw_user} ---", flush=True)
        print("  最近浏览（item_id / 标题）:", flush=True)
        for it, _ts in tail:
            print(f"    {corpus.idx2item[it]:6d}  {_title(corpus, it)}", flush=True)
        print(f"  下一真实点击: {raw_target}  {_title(corpus, target_item)}", flush=True)
        print(f"  是否在召回 Top-{cfg.recall_topn}（去重后）: {tgt_in_rec}", flush=True)
        print(f"  模型 Top-{cfg.topk}（精排后 raw_id）:", flush=True)
        for rank, rid in enumerate(raw_topk, 1):
            ii = corpus.item2idx.get(rid, 0)
            mark = "  <-- 命中" if ii == target_item else ""
            print(f"    {rank:2d}. {rid:6d}  {_title(corpus, ii)}{mark}", flush=True)
        print(flush=True)

    print(
        f"小样本统计（n={n}，无 target 注入）: "
        f"召回含真实下一跳 {in_recall}/{n}, Top-{cfg.topk} 命中 {hits}/{n}",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
