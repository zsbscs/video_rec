from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recsys.checkpoint import two_tower_weights_path
from recsys.config import TrainConfig
from recsys.hybrid_data import build_train_val_test, load_hybrid_corpus
from recsys.item_cf import _fit_sparse_cooccurrence, score_candidates_ibcf
from recsys.two_tower import TwoTower, recall_candidates


def _build_ibcf(corpus):
    train_hists = []
    for _uid, seq in corpus.user_events.items():
        train_hists.append([x[0] for x in seq[:-2]])
    return _fit_sparse_cooccurrence(train_hists)


def _ibcf_topn(hist_items: list[int], co, deg, topn: int) -> list[int]:
    seen = set(hist_items)
    pool = []
    for it in set(hist_items):
        for j in co.get(int(it), {}).keys():
            if j not in seen:
                pool.append(int(j))
    if not pool:
        return []
    uniq = list(set(pool))
    s = score_candidates_ibcf(hist_items, uniq, co, deg)
    order = np.argsort(-s)
    return [uniq[i] for i in order[:topn]]


def _fused_rank(tt: list[int], ib: list[int], topn: int, alpha: float) -> list[int]:
    rt = {x: i + 1 for i, x in enumerate(tt)}
    ri = {x: i + 1 for i, x in enumerate(ib)}
    merged = list(dict.fromkeys(tt + ib))
    if not merged:
        return []
    scored = []
    for x in merged:
        st = 1.0 / float(rt[x]) if x in rt else 0.0
        si = 1.0 / float(ri[x]) if x in ri else 0.0
        scored.append((alpha * st + (1.0 - alpha) * si, x))
    scored.sort(reverse=True)
    return [x for _s, x in scored[:topn]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TwoTower + IBCF recall fusion")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subsample-users", type=int, default=2000)
    parser.add_argument("--topn", type=int, default=1000)
    parser.add_argument("--alpha-list", type=str, default="0.3,0.5,0.7")
    parser.add_argument(
        "--two-tower-ckpt",
        type=str,
        default="",
        metavar="PATH",
        help="双塔权重路径；默认 checkpoints/two_tower_weights.pt（与 TrainConfig 一致）",
    )
    args = parser.parse_args()

    cfg = TrainConfig()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    corpus = load_hybrid_corpus(cfg)
    _train_rows, _val_rows, test_rows = build_train_val_test(corpus)
    tr = test_rows if len(test_rows) <= args.subsample_users else random.sample(test_rows, args.subsample_users)

    tt_pt = Path(args.two_tower_ckpt.strip()).expanduser() if args.two_tower_ckpt.strip() else two_tower_weights_path(cfg)
    if not tt_pt.is_file():
        raise FileNotFoundError(f"TwoTower checkpoint not found: {tt_pt}")

    model = TwoTower(cfg, corpus).to(device)
    state = torch.load(tt_pt, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()

    co, deg = _build_ibcf(corpus)
    alphas = [float(x.strip()) for x in args.alpha_list.split(",") if x.strip()]

    tt_hit = 0.0
    ib_hit = 0.0
    f_hit = {a: 0.0 for a in alphas}
    n = len(tr)
    for uid, hist, tgt in tr:
        hist_items = [x[0] for x in hist]
        target_item, _ = tgt
        tt = recall_candidates(model, uid, hist_items, args.topn, device, cfg)
        tt = [x for x in tt if x not in set(hist_items)][: args.topn]
        ib = _ibcf_topn(hist_items, co, deg, args.topn)
        if target_item in tt:
            tt_hit += 1.0
        if target_item in ib:
            ib_hit += 1.0
        for a in alphas:
            fr = _fused_rank(tt, ib, args.topn, a)
            if target_item in fr:
                f_hit[a] += 1.0

    print({"users": n, "two_tower_recall": tt_hit / max(1, n), "ibcf_recall": ib_hit / max(1, n)}, flush=True)
    for a in alphas:
        print({"alpha": a, "fusion_recall": f_hit[a] / max(1, n)}, flush=True)


if __name__ == "__main__":
    main()

