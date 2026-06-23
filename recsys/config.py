from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TrainConfig:
    seed: int = 42
    max_len: int = 50
    epochs: int = 3
    batch_size: int = 1024
    num_neg_train: int = 1
    # uniform: 原均匀随机; popularity: 按全局点击频率加权; hard_tag: 与正样本同 tag 的未交互 item;
    # mixed: 以 neg_mixed_hard_ratio 概率尝试 hard_tag，否则 popularity（失败则 popularity）
    neg_sampling_mode: str = "popularity"
    neg_pop_alpha: float = 0.75
    neg_mixed_hard_ratio: float = 0.5
    neg_sample_max_trials: int = 50
    num_neg_eval: int = 100
    topk: int = 10
    run_full_eval: bool = False
    eval_subsample_users: int = 2000
    eval_batch_users: int = 64
    eval_print_every: int = 2000
    recall_pool_size: int = 8192
    predict_batch_size: int = 4096
    demo_user_count: int = 10
    do_train: bool = True
    checkpoint_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "checkpoints"
    )
    weights_filename: str = "din_weights.pt"
    two_tower_weights_filename: str = "two_tower_weights.pt"
    temporal_din_weights_filename: str = "temporal_din_weights.pt"
    # 默认用 DSSM（batch InfoNCE + 显式负例），召回通常优于仅 custom 多标签对比
    two_tower_train_mode: str = "dssm"
    two_tower_epochs: int = 6
    # 双塔：除 batch 内 CE 外，对每条样本再抽 K 个显式负例做 sampled softmax（非「仅从 batch 对角」）
    # popularity | uniform | mixed（推荐：流行度易负例 + IBCF/同 tag 难负例）| hard_tag | hard_category | in_batch_only
    two_tower_neg_mode: str = "mixed"
    two_tower_sampled_negs: int = 24
    # 共现构图用于难负例时的 Top-K 邻居数（越大难例越多，构图稍慢）
    two_tower_ibcf_hard_pool_topk: int = 20
    two_tower_ibcf_max_user_items: int = 30
    two_tower_hard_recent_items: int = 8
    two_tower_neg_pop_alpha: float = 0.75
    two_tower_seen_filter: bool = True
    two_tower_inbatch_loss_weight: float = 1.0
    two_tower_sampled_loss_weight: float = 0.75
    two_tower_future_positives: int = 3
    two_tower_neg_max_trials: int = 30
    # mixed 模式下，难负例槽位中「同 hashtag 物品」占比（其余为 IBCF 共现）
    two_tower_mixed_tag_hard_ratio: float = 0.4
    # 双塔 user/item 向量是否做 L2 归一化（训练与召回一致，IP≈cosine）
    two_tower_l2_normalize: bool = True
    # 双塔 BPR: 每个正样本采样多少个负样本（用于 pairwise loss）
    two_tower_bpr_negs: int = 24
    two_tower_user_encoder: str = "gru"  # gru | mean
    two_tower_gru_hidden_dim: int = 64
    two_tower_temperature: float = 0.07
    two_tower_lr: float = 1e-3
    two_tower_weight_decay: float = 1e-5
    two_tower_sliding_window_aug: bool = True
    two_tower_sliding_min_hist: int = 3
    two_tower_sliding_stride: int = 2
    # DataLoader：>0 可显著减轻 CPU 喂数瓶颈（Windows 下若多进程报错可保持 0）
    two_tower_dataloader_num_workers: int = 0
    two_tower_dataloader_pin_memory: bool = True
    # 每 epoch 末做一次全库 recall@K 诊断（很慢）；关闭则只训最后一轮权重，结束后脚本仍可单独 eval
    two_tower_eval_each_epoch: bool = True
    # 训练时每隔多少个 batch 打印一行进度（双塔 / Temporal-DIN）；0=仅每 epoch 结束打印
    train_progress_batches: int = 5
    # 若 >0，则当召回诊断 test recall@1000 低于该阈值时，停止后续排序训练与评估
    hybrid_min_test_recall_at_1000: float = 0.0
    din_epochs: int = 3
    din_lr: float = 1e-3
    din_weight_decay: float = 1e-5
    # TemporalDIN training negatives
    temporal_din_num_neg_train: int = 8
    temporal_din_neg_mode: str = "mixed"  # uniform | popularity | hard_ibcf | mixed
    temporal_din_neg_hard_ratio: float = 0.6
    temporal_din_neg_ibcf_topk: int = 50
    temporal_din_neg_pop_alpha: float = 0.75
    temporal_din_loss_pos_weight: float = 1.0
    # TemporalDIN eval protocol
    temporal_din_eval_protocol: str = "sampled"  # sampled | recall_rerank
    temporal_din_eval_num_neg: int = 100
    temporal_din_eval_recall_topn: int = 500
    temporal_din_eval_target_inject: bool = False
    # Hybrid end-to-end eval: whether to inject target into recall candidates when missed.
    hybrid_eval_target_inject: bool = False
    # Hybrid end-to-end ranking: fuse TwoTower recall order prior with TemporalDIN logits.
    hybrid_rerank_fusion_alpha: float = 0.25
    embedding_dim: int = 64
    # TemporalDIN structure knobs (0=auto for item_feature_hidden)
    temporal_din_item_feature_hidden: int = 0
    temporal_din_attn_hidden: int = 128
    temporal_din_pred_hidden1: int = 128
    temporal_din_pred_hidden2: int = 64
    temporal_din_dropout: float = 0.1
    recall_topn: int = 500
    tag_vocab_size: int = 5000
    save_topk_results: bool = True
    # Hybrid 评估时是否逐用户打印（大批量评估建议 False）
    hybrid_eval_verbose: bool = False
    # 各阶段指标追加写入 output_dir / metrics_stages_filename（JSON Lines）
    log_metrics_stages: bool = True
    metrics_stages_filename: str = "metrics_stages.jsonl"
    output_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "outputs"
    )
    dataset_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "dataset"
    )
    # Hybrid DSSM 召回：brute=全量内积 Top-K（默认，无需 Annoy）；annoy / faiss 见 recsys/match_retrieval.py
    match_retrieval_backend: str = "brute"
    match_annoy_n_trees: int = 10
    # 若指向 scripts/build_two_tower_faiss_index.py 生成的索引，则在线召回 **只搜该索引**（不再每用户算全库 item 塔）
    match_faiss_index_path: Path | None = None
    # 仅建索引时使用：True=优先 HNSW+内积，失败则 IndexFlatIP
    match_faiss_use_hnsw: bool = True
    match_faiss_hnsw_m: int = 32
