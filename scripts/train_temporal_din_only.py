"""仅训练内置 TemporalDIN，写入 checkpoints/temporal_din_weights.pt（可通过 --checkpoint-out 覆盖）。

模型要点（与 recsys/temporal_din.py 一致）：
  - target / 历史物品均为融合向量：item_id + category + tag + likes/views（全库统计量标准化）
  - 历史序列加 position embedding；注意力侧含时间衰减
  - 打分：拼接 u, target, u-target, u*target, last_item + time_summary（经线性投射）
  - 每个 batch 将正、负样本沿 batch 维合并为一次 forward；Adam + weight decay + grad clip
  - 每 epoch 在 val 上做 sampled（1+100 负样本，默认 inject）评估，按 val NDCG@10 保存并恢复 best epoch

工程部署：训练完成后服务默认仍可能优先加载 DeepCTR；若要用本权重精排，请设置环境变量
  RECOMMEND_RERANK_BACKEND=temporal_din
可选 TEMPORAL_DIN_CKPT 指向自定义 .pt。

项目根目录:
  python scripts/train_temporal_din_only.py
  python scripts/train_temporal_din_only.py --epochs 5 --checkpoint-out checkpoints/my_temporal_din.pt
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


def main() -> None:
    import numpy as np
    import torch

    from recsys.checkpoint import temporal_din_weights_path
    from recsys.config import TrainConfig
    from recsys.hybrid_data import build_train_val_test, load_hybrid_corpus
    from recsys.temporal_din import train_temporal_din

    parser = argparse.ArgumentParser(description="Train optimized TemporalDIN only")
    parser.add_argument("--dataset-source", type=str, default="microlens", help="microlens | kuairec")
    parser.add_argument("--dataset-dir", type=str, default="", metavar="DIR", help="override dataset root/data directory")
    parser.add_argument("--kuairec-max-rows", type=int, default=0, metavar="N", help="仅对 KuaiRec: 读取 small_matrix 前 N 行")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--train-samples", type=int, default=None)
    parser.add_argument("--eval-users", type=int, default=None)
    parser.add_argument("--progress-batches", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--embedding-dim", type=int, default=None)
    parser.add_argument("--max-len", type=int, default=None)
    parser.add_argument("--attn-hidden", type=int, default=None)
    parser.add_argument("--pred-hidden1", type=int, default=None)
    parser.add_argument("--pred-hidden2", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--num-neg-train", type=int, default=None, help="每个正样本配 K 个训练负样本")
    parser.add_argument(
        "--neg-mode",
        type=str,
        default=None,
        help="uniform | popularity | hard_ibcf | mixed",
    )
    parser.add_argument("--neg-hard-ratio", type=float, default=None, help="mixed/hard_ibcf 时难负样本占比")
    parser.add_argument("--neg-ibcf-topk", type=int, default=None, help="IBCF 难负样本池 topk")
    parser.add_argument("--neg-pop-alpha", type=float, default=None, help="流行度负采样幂指数")
    parser.add_argument("--loss-pos-weight", type=float, default=None, help="BCE 正样本权重")
    parser.add_argument(
        "--eval-protocol",
        type=str,
        default=None,
        help="sampled | recall_rerank",
    )
    parser.add_argument("--eval-num-neg", type=int, default=None, help="sampled 协议负样本数")
    parser.add_argument("--eval-recall-topn", type=int, default=None, help="recall_rerank 协议召回候选数")
    parser.add_argument("--eval-target-inject", action="store_true", help="recall_rerank 评估注入 target（默认注入）")
    parser.add_argument("--no-eval-target-inject", action="store_true", help="recall_rerank 评估不注入 target")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument(
        "--checkpoint-out",
        type=str,
        default="",
        metavar="PATH",
        help="保存 state_dict 的路径（默认 checkpoints/temporal_din_weights.pt）",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default="",
        metavar="PATH",
        help="从已有 checkpoint 继续训练（默认不续训）",
    )
    args = parser.parse_args()

    cfg = TrainConfig()
    if args.seed is not None:
        cfg.seed = args.seed
    if args.epochs is not None:
        cfg.din_epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.eval_users is not None:
        cfg.eval_subsample_users = args.eval_users
    if args.progress_batches is not None:
        cfg.train_progress_batches = args.progress_batches
    if args.lr is not None:
        cfg.din_lr = args.lr
    if args.weight_decay is not None:
        cfg.din_weight_decay = args.weight_decay
    if args.embedding_dim is not None:
        cfg.embedding_dim = args.embedding_dim
    if args.max_len is not None:
        cfg.max_len = args.max_len
    if args.attn_hidden is not None:
        cfg.temporal_din_attn_hidden = args.attn_hidden
    if args.pred_hidden1 is not None:
        cfg.temporal_din_pred_hidden1 = args.pred_hidden1
    if args.pred_hidden2 is not None:
        cfg.temporal_din_pred_hidden2 = args.pred_hidden2
    if args.dropout is not None:
        cfg.temporal_din_dropout = args.dropout
    if args.num_neg_train is not None:
        cfg.temporal_din_num_neg_train = args.num_neg_train
    if args.neg_mode is not None:
        cfg.temporal_din_neg_mode = args.neg_mode
    if args.neg_hard_ratio is not None:
        cfg.temporal_din_neg_hard_ratio = args.neg_hard_ratio
    if args.neg_ibcf_topk is not None:
        cfg.temporal_din_neg_ibcf_topk = args.neg_ibcf_topk
    if args.neg_pop_alpha is not None:
        cfg.temporal_din_neg_pop_alpha = args.neg_pop_alpha
    if args.loss_pos_weight is not None:
        cfg.temporal_din_loss_pos_weight = args.loss_pos_weight
    if args.eval_protocol is not None:
        cfg.temporal_din_eval_protocol = args.eval_protocol
    if args.eval_num_neg is not None:
        cfg.temporal_din_eval_num_neg = args.eval_num_neg
    if args.eval_recall_topn is not None:
        cfg.temporal_din_eval_recall_topn = args.eval_recall_topn
    if args.eval_target_inject:
        cfg.temporal_din_eval_target_inject = True
    if args.no_eval_target_inject:
        cfg.temporal_din_eval_target_inject = False
    if args.dataset_dir.strip():
        cfg.dataset_dir = Path(args.dataset_dir.strip()).expanduser()
    if int(args.kuairec_max_rows) > 0:
        cfg.kuairec_max_inter_rows = int(args.kuairec_max_rows)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"[train_temporal_din_only] python={sys.executable} device={device} "
        f"epochs={cfg.din_epochs} batch_size={cfg.batch_size} "
        f"emb={cfg.embedding_dim} max_len={cfg.max_len} "
        f"negK={cfg.temporal_din_num_neg_train} neg_mode={cfg.temporal_din_neg_mode} "
        f"eval={cfg.temporal_din_eval_protocol} eval_recall_topn={cfg.temporal_din_eval_recall_topn} "
        f"eval_target_inject={cfg.temporal_din_eval_target_inject}",
        flush=True,
    )

    corpus = load_hybrid_corpus(cfg, dataset_source=args.dataset_source)
    train_rows, val_rows, test_rows = build_train_val_test(corpus)
    if args.train_samples is not None and len(train_rows) > args.train_samples:
        train_rows = rng.sample(train_rows, args.train_samples)
    vr = val_rows if len(val_rows) <= cfg.eval_subsample_users else rng.sample(val_rows, cfg.eval_subsample_users)
    tr = test_rows if len(test_rows) <= cfg.eval_subsample_users else rng.sample(test_rows, cfg.eval_subsample_users)
    print(
        f"[train_temporal_din_only] train_rows={len(train_rows)} val_eval={len(vr)} test_eval={len(tr)}",
        flush=True,
    )

    resume_from = Path(args.resume_from.strip()).expanduser() if args.resume_from.strip() else None
    model = train_temporal_din(
        cfg,
        corpus,
        train_rows,
        device,
        rng,
        val_rows=vr,
        test_rows=tr,
        resume_from=resume_from,
    )
    out = Path(args.checkpoint_out.strip()).expanduser() if args.checkpoint_out.strip() else temporal_din_weights_path(cfg)
    if args.no_save:
        print(f"[train_temporal_din_only] no-save enabled, checkpoint not overwritten: {out}", flush=True)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out)
        print(f"[train_temporal_din_only] saved -> {out}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
