"""MicroLens-100K dataset composition figure (JPG).

Reads CSV/TSV under cfg.dataset_dir (no full HybridCorpus load) for speed.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from recsys.config import TrainConfig

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _extract_tag(title: str) -> str:
    m = re.search(r"#([A-Za-z0-9_]+)", str(title))
    return m.group(1).lower() if m else "nohash"


def collect_stats(dataset_dir: Path, tag_vocab_size: int) -> dict:
    inter = pd.read_csv(dataset_dir / "MicroLens-100k_pairs.csv")
    inter = inter.sort_values(["user", "timestamp"])
    n_inter = len(inter)
    n_users_raw = int(inter["user"].nunique())
    n_items_raw = int(inter["item"].nunique())

    per_user = inter.groupby("user").size()
    valid_mask = per_user >= 3
    n_users = int(valid_mask.sum())
    train_points = int((per_user[valid_mask] - 3).clip(lower=0).sum())
    n_val = n_users
    n_test = n_users

    lv = pd.read_csv(
        dataset_dir / "MicroLens-100k_likes_and_views.txt",
        sep="\t",
        header=None,
        names=["item_id", "likes", "views"],
    )
    title = pd.read_csv(dataset_dir / "MicroLens-100k_title_en.csv", header=None, names=["item_id", "title"])
    cat = pd.read_csv(dataset_dir / "tags_to_summary.csv", header=None, names=["item_id", "category"])
    meta = lv.merge(title, on="item_id", how="left").merge(cat, on="item_id", how="left")
    meta["category"] = meta["category"].fillna("unknown")
    meta["tag"] = meta["title"].map(_extract_tag)
    n_cats = int(meta["category"].astype(str).nunique())
    tag_counts = meta["tag"].astype(str).value_counts()
    topk = max(1, int(tag_vocab_size) - 1)
    n_tags_vocab = int(min(len(tag_counts), topk))

    files = {
        "交互序列": "MicroLens-100k_pairs.csv",
        "热度统计": "MicroLens-100k_likes_and_views.txt",
        "英文标题": "MicroLens-100k_title_en.csv",
        "类目摘要": "tags_to_summary.csv",
        "评论语料": "MicroLens-100k_comment_en.txt",
    }
    present = {k: (dataset_dir / v).is_file() for k, v in files.items()}

    return {
        "n_inter": n_inter,
        "n_users": n_users,
        "n_users_raw": n_users_raw,
        "n_items": n_items_raw,
        "train_points": train_points,
        "n_val": n_val,
        "n_test": n_test,
        "n_cats": n_cats,
        "n_tags_vocab": n_tags_vocab,
        "tag_vocab_size": int(tag_vocab_size),
        "files": files,
        "present": present,
    }


def main() -> None:
    cfg = TrainConfig()
    d = Path(cfg.dataset_dir)
    st = collect_stats(d, cfg.tag_vocab_size)

    out_path = os.path.join(os.path.dirname(__file__), "dataset_composition.jpg")

    fig = plt.figure(figsize=(12.5, 8.2), dpi=170, facecolor="#f8fafc")
    gs = GridSpec(3, 2, figure=fig, height_ratios=[0.9, 1.25, 1.0], width_ratios=[1.12, 1.0], hspace=0.42, wspace=0.28)

    ax_flow = fig.add_subplot(gs[0, :])
    ax_stats = fig.add_subplot(gs[1, 0])
    ax_feat = fig.add_subplot(gs[1, 1])
    ax_split = fig.add_subplot(gs[2, :])
    for ax in (ax_flow, ax_stats, ax_feat, ax_split):
        ax.set_facecolor("#fafafa")

    # ---- Flow: files -> corpus ----
    ax_flow.set_xlim(0, 14)
    ax_flow.set_ylim(0, 3.2)
    ax_flow.axis("off")
    ax_flow.set_title("多源数据融合 → HybridCorpus（recsys/hybrid_data.py）", fontsize=13, fontweight="bold", pad=6, color="#0f172a")

    boxes = [
        (0.2, 1.35, 2.5, 1.1, "交互日志\npairs.csv", "#dbeafe", "#1d4ed8"),
        (3.1, 1.35, 2.4, 1.1, "likes / views", "#fef3c7", "#b45309"),
        (5.9, 1.35, 2.4, 1.1, "title_en", "#e0e7ff", "#4338ca"),
        (8.6, 1.35, 2.4, 1.1, "tags_to_summary", "#dcfce7", "#15803d"),
        (11.2, 1.35, 2.5, 1.1, "comment_en\n(展示/详情)", "#fae8ff", "#a21caf"),
    ]
    for x, y, w, h, txt, fc, ec in boxes:
        ax_flow.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor=fc, edgecolor=ec, linewidth=1.2))
        ax_flow.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=9.5, fontweight="600", color="#0f172a")

    merge_y = 0.55
    ax_flow.add_patch(FancyBboxPatch((4.2, merge_y), 5.6, 0.62, boxstyle="round,pad=0.02", facecolor="white", edgecolor="#64748b", linewidth=1.4))
    ax_flow.text(7.0, merge_y + 0.31, "按 item_id 对齐 · 时间排序序列 · 序列长度≥3 用户", ha="center", va="center", fontsize=10, color="#334155")
    for cx in [1.45, 4.3, 7.1, 9.8, 12.45]:
        arr = FancyArrowPatch((cx, 1.32), (7.0, merge_y + 0.65), arrowstyle="-|>", mutation_scale=14, color="#64748b", lw=1.2)
        ax_flow.add_patch(arr)

    # ---- KPI cards (bar-like numeric emphasis) ----
    ax_stats.axis("off")
    ax_stats.set_title("实体与交互规模", fontsize=12, fontweight="bold", loc="left", color="#0f172a")
    metrics = [
        ("用户数", f"{st['n_users']:,}", "去重 user，序列≥3"),
        ("物品数", f"{st['n_items']:,}", "去重 item"),
        ("交互记录", f"{st['n_inter']:,}", "user-item-time 行"),
        ("类目数", f"{st['n_cats']}", "tags_to_summary 类别"),
        ("Hashtag 词表", f"{st['n_tags_vocab']}", f"标题#标签截断至 tag_vocab_size−1"),
    ]
    y0 = 0.88
    for i, (lab, val, sub) in enumerate(metrics):
        y = y0 - i * 0.175
        ax_stats.add_patch(FancyBboxPatch((0.02, y - 0.14), 0.96, 0.15, transform=ax_stats.transAxes, boxstyle="round,pad=0.01", facecolor="white", edgecolor="#e2e8f0", linewidth=1))
        ax_stats.text(0.05, y - 0.02, lab, transform=ax_stats.transAxes, fontsize=10, color="#64748b", va="top")
        ax_stats.text(0.95, y - 0.02, val, transform=ax_stats.transAxes, fontsize=13, fontweight="bold", color="#0f172a", ha="right", va="top")
        ax_stats.text(0.05, y - 0.11, sub, transform=ax_stats.transAxes, fontsize=8.2, color="#94a3b8", va="top")

    # ---- Item-side features ----
    ax_feat.axis("off")
    ax_feat.set_title("物品侧特征字段（入模）", fontsize=12, fontweight="bold", loc="left", color="#0f172a")
    feats = [
        ("item_id → Embedding", "离散 ID"),
        ("category", f"{st['n_cats']} 类 one-hot 索引"),
        ("#hashtag", f"词表 Top-{st['n_tags_vocab']}"),
        ("likes / views", "log1p + 标准化"),
        ("title 文本", "TemporalDIN 侧特征 / 展示"),
    ]
    y0 = 0.9
    for i, (a, b) in enumerate(feats):
        y = y0 - i * 0.16
        ax_feat.text(0.04, y, f"• {a}", transform=ax_feat.transAxes, fontsize=10, fontweight="600", color="#1e293b", va="top")
        ax_feat.text(0.06, y - 0.055, b, transform=ax_feat.transAxes, fontsize=8.8, color="#64748b", va="top")

    # ---- Train / val / test split bar ----
    ax_split.set_title("时序划分与训练监督点（每用户一条长序列）", fontsize=12, fontweight="bold", loc="left", color="#0f172a", pad=10)
    names = ["训练监督点\n(序列内滑动)", "验证集\n(预测倒数第2个)", "测试集\n(预测倒数第1个)"]
    vals = [st["train_points"], st["n_val"], st["n_test"]]
    colors = ["#3b82f6", "#f59e0b", "#10b981"]
    x = np.arange(len(names))
    bars = ax_split.bar(x, vals, color=colors, edgecolor="#1e293b", linewidth=0.9, width=0.55, alpha=0.92)
    ax_split.set_xticks(x)
    ax_split.set_xticklabels(names, fontsize=10)
    ax_split.set_ylabel("样本条数", fontsize=11)
    ymax = max(vals) * 1.12
    ax_split.set_ylim(0, ymax)
    ax_split.grid(axis="y", linestyle="--", alpha=0.35)
    ax_split.spines["top"].set_visible(False)
    ax_split.spines["right"].set_visible(False)
    for b, v in zip(bars, vals):
        ax_split.annotate(
            f"{v:,}",
            xy=(b.get_x() + b.get_width() / 2, b.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=11,
            fontweight="bold",
            color="#0f172a",
        )
    ax_split.text(
        0.5,
        -0.12,
        "划分逻辑：train_seq = seq[:-2]；验证 hist=seq[:-2], target=seq[-2]；测试 hist=seq[:-1], target=seq[-1]（hybrid_data.build_train_val_test）",
        transform=ax_split.transAxes,
        ha="center",
        fontsize=9,
        color="#64748b",
    )

    fig.suptitle("MicroLens-100K 数据集构成", fontsize=15, fontweight="bold", y=0.98, color="#0f172a")
    fig.text(0.5, 0.945, f"数据目录: {d}", ha="center", fontsize=9, color="#64748b")

    fig.subplots_adjust(left=0.06, right=0.96, top=0.9, bottom=0.1, hspace=0.45, wspace=0.3)
    fig.savefig(out_path, format="jpeg", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor(), pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
