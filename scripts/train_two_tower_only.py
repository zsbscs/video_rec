"""仅训练双塔（DSSM），保存 checkpoints/two_tower_weights.pt，不训练 Temporal-DIN。

用于快速得到物品塔权重后跑离线索引:
  python scripts/build_two_tower_faiss_index.py

项目根目录执行:
  python scripts/train_two_tower_only.py
  python scripts/train_two_tower_only.py --quick
  python scripts/train_two_tower_only.py --epochs 5 --two-tower-neg-mode hard_tag
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    import random

    import numpy as np
    import torch

    from recsys.checkpoint import two_tower_weights_path
    from recsys.config import TrainConfig
    from recsys.hybrid_data import build_train_val_test, load_hybrid_corpus
    from recsys.two_tower import recall_candidates, train_two_tower

    parser = argparse.ArgumentParser(description="Train Two-Tower (DSSM) only")
    parser.add_argument("--quick", action="store_true", help="two_tower_epochs=1")
    parser.add_argument("--dataset-source", type=str, default="microlens", help="microlens | kuairec")
    parser.add_argument("--dataset-dir", type=str, default="", metavar="DIR", help="override dataset root/data directory")
    parser.add_argument("--kuairec-max-rows", type=int, default=0, metavar="N", help="仅对 KuaiRec: 读取 small_matrix 前 N 行")
    parser.add_argument("--epochs", type=int, default=None, metavar="N", help="覆盖 two_tower_epochs")
    parser.add_argument("--seed", type=int, default=None, help="覆盖 TrainConfig.seed")
    parser.add_argument(
        "--two-tower-neg-mode",
        type=str,
        default=None,
        metavar="MODE",
        help="popularity | uniform | hard_tag | hard_category",
    )
    parser.add_argument("--bpr-negs", type=int, default=None, metavar="K", help="每个正样本的 BPR 负样本数")
    parser.add_argument("--encoder", type=str, default=None, metavar="ENC", help="用户序列编码器: gru | mean")
    parser.add_argument("--gru-hidden-dim", type=int, default=None, metavar="H", help="GRU hidden dim")
    parser.add_argument("--lr", type=float, default=None, metavar="LR", help="two_tower 学习率")
    parser.add_argument("--batch-size", type=int, default=None, metavar="B", help="训练 batch size")
    parser.add_argument("--weight-decay", type=float, default=None, metavar="WD", help="Adam weight decay")
    parser.add_argument("--sampled-negs", type=int, default=None, metavar="K", help="DSSM sampled softmax explicit negatives")
    parser.add_argument("--inbatch-loss-weight", type=float, default=None, metavar="W", help="DSSM in-batch InfoNCE loss weight")
    parser.add_argument("--sampled-loss-weight", type=float, default=None, metavar="W", help="DSSM sampled softmax loss weight")
    parser.add_argument("--temperature", type=float, default=None, metavar="T", help="DSSM contrastive temperature")
    parser.add_argument("--future-positives", type=int, default=None, metavar="N", help="number of next items treated as positives")
    parser.add_argument("--progress-batches", type=int, default=None, metavar="N", help="print train progress every N batches")
    parser.add_argument("--train-samples", type=int, default=None, metavar="N", help="限制训练样本数用于对比实验")
    parser.add_argument("--no-sliding-aug", action="store_true", help="关闭双塔滑动窗口增强，便于快速对比")
    parser.add_argument("--train-mode", type=str, default=None, metavar="MODE", help="custom | dssm")
    parser.add_argument("--recall-topn", type=int, default=1000, metavar="N", help="召回诊断的 topN")
    parser.add_argument("--target-recall1000", type=float, default=0.40, help="目标 test recall@1000")
    parser.add_argument("--no-save", action="store_true", help="run training/eval without overwriting checkpoint")
    parser.add_argument(
        "--checkpoint-out",
        type=str,
        default="",
        metavar="PATH",
        help="保存 two-tower checkpoint 的路径（默认 checkpoints/two_tower_weights.pt）",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        metavar="N",
        help="DataLoader worker 数（默认用配置 two_tower_dataloader_num_workers，常为 0）",
    )
    parser.add_argument(
        "--no-eval-each-epoch",
        action="store_true",
        help="跳过每 epoch 末全库 recall 诊断（大幅提速；脚本结束仍会做一次 recall@N）",
    )
    args = parser.parse_args()

    cfg = TrainConfig()
    if args.seed is not None:
        cfg.seed = args.seed
    if args.quick:
        cfg.two_tower_epochs = 1
    if args.epochs is not None:
        cfg.two_tower_epochs = args.epochs
    if args.two_tower_neg_mode is not None:
        cfg.two_tower_neg_mode = args.two_tower_neg_mode
    if args.bpr_negs is not None:
        cfg.two_tower_bpr_negs = args.bpr_negs
    if args.encoder is not None:
        cfg.two_tower_user_encoder = args.encoder
    if args.gru_hidden_dim is not None:
        cfg.two_tower_gru_hidden_dim = args.gru_hidden_dim
    if args.lr is not None:
        cfg.two_tower_lr = args.lr
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.weight_decay is not None:
        cfg.two_tower_weight_decay = args.weight_decay
    if args.sampled_negs is not None:
        cfg.two_tower_sampled_negs = args.sampled_negs
    if args.inbatch_loss_weight is not None:
        cfg.two_tower_inbatch_loss_weight = args.inbatch_loss_weight
    if args.sampled_loss_weight is not None:
        cfg.two_tower_sampled_loss_weight = args.sampled_loss_weight
    if args.temperature is not None:
        cfg.two_tower_temperature = args.temperature
    if args.future_positives is not None:
        cfg.two_tower_future_positives = args.future_positives
    if args.progress_batches is not None:
        cfg.train_progress_batches = args.progress_batches
    if args.no_sliding_aug:
        cfg.two_tower_sliding_window_aug = False
    if args.train_mode is not None:
        cfg.two_tower_train_mode = args.train_mode
    if args.num_workers is not None:
        cfg.two_tower_dataloader_num_workers = args.num_workers
    if args.no_eval_each_epoch:
        cfg.two_tower_eval_each_epoch = False
    if args.dataset_dir.strip():
        cfg.dataset_dir = Path(args.dataset_dir.strip()).expanduser()
    if int(args.kuairec_max_rows) > 0:
        cfg.kuairec_max_inter_rows = int(args.kuairec_max_rows)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train_two_tower_only] python={sys.executable}", flush=True)
    mode = str(getattr(cfg, "two_tower_train_mode", "custom"))
    print(f"[train_two_tower_only] device={device} epochs={cfg.two_tower_epochs} neg={cfg.two_tower_neg_mode} mode={mode}", flush=True)

    corpus = load_hybrid_corpus(cfg, dataset_source=args.dataset_source)
    train_rows, val_rows, test_rows = build_train_val_test(corpus)
    if args.train_samples is not None and len(train_rows) > args.train_samples:
        train_rows = random.sample(train_rows, args.train_samples)
    print(f"[train_two_tower_only] train_rows={len(train_rows)}", flush=True)

    vr = val_rows if len(val_rows) <= cfg.eval_subsample_users else random.sample(val_rows, cfg.eval_subsample_users)
    tr = test_rows if len(test_rows) <= cfg.eval_subsample_users else random.sample(test_rows, cfg.eval_subsample_users)
    model = train_two_tower(cfg, corpus, train_rows, device, val_rows=vr, test_rows=tr)
    out = Path(args.checkpoint_out.strip()).expanduser() if args.checkpoint_out.strip() else two_tower_weights_path(cfg)
    if args.no_save:
        print(f"[train_two_tower_only] no-save enabled, checkpoint not overwritten: {out}", flush=True)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out)
        print(f"[train_two_tower_only] saved -> {out}", flush=True)

    def recall_at_n(rows, topn: int) -> float:
        hit = 0.0
        n = len(rows)
        for uid, hist, tgt in rows:
            hist_items = [x[0] for x in hist]
            target_item, _ = tgt
            rec = recall_candidates(model, uid, hist_items, topn, device, cfg)
            rec = [x for x in rec if x not in set(hist_items)]
            if target_item in rec[:topn]:
                hit += 1.0
        return hit / max(1, n)

    rv = recall_at_n(vr, args.recall_topn)
    rt = recall_at_n(tr, args.recall_topn)
    print(
        f"[train_two_tower_only] Recall@{args.recall_topn}: val={rv:.4f} test={rt:.4f} "
        f"(target_test={args.target_recall1000:.4f})",
        flush=True,
    )
    if args.recall_topn == 1000 and rt < args.target_recall1000:
        print(
            "[train_two_tower_only] target not reached, keep iterating in recall module before ranking.",
            flush=True,
        )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
