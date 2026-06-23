"""Rich bar chart: positive vs negative input construction (TrainConfig defaults).

Enhancements: split axes (train vs eval scales), per-scenario detail strip, ratios,
sampling knobs from config, subtle panel styling.
"""
from __future__ import annotations

import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects as pe
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch, Patch

from recsys.config import TrainConfig

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _badge(ax, x, y, text, fc="#fffbeb", ec="#d97706"):
    ax.annotate(
        text,
        xy=(x, y),
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color="#78350f",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=fc, edgecolor=ec, linewidth=1),
    )


def main() -> None:
    cfg = TrainConfig()
    din_pos, din_neg = 1, int(cfg.num_neg_train)
    td_pos, td_neg = 1, int(getattr(cfg, "temporal_din_num_neg_train", 8))
    ev_pos, ev_neg = 1, int(cfg.num_neg_eval)
    td_hard = float(getattr(cfg, "temporal_din_neg_hard_ratio", 0.6))
    td_mode = str(getattr(cfg, "temporal_din_neg_mode", "mixed"))
    din_neg_mode = str(cfg.neg_sampling_mode)
    din_mixed = float(cfg.neg_mixed_hard_ratio)
    din_pop_a = float(cfg.neg_pop_alpha)

    out_path = os.path.join(os.path.dirname(__file__), "input_pos_neg_bar.jpg")

    fig = plt.figure(figsize=(12, 7.4), dpi=175, facecolor="#f1f5f9")
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.15, 1.15, 0.95], width_ratios=[1.05, 0.82], hspace=0.36, wspace=0.28)
    ax_train = fig.add_subplot(gs[0, 0])
    ax_train2 = fig.add_subplot(gs[1, 0])
    ax_eval = fig.add_subplot(gs[0:2, 1])
    ax_note = fig.add_subplot(gs[2, :])
    ax_note.axis("off")

    pos_c = "#1d4ed8"
    pos_edge = "#172554"
    neg_c = "#64748b"
    neg_edge = "#334155"
    neg_c2 = "#94a3b8"  # stacked second segment

    # ---- Train upper: DIN ----
    labels_din = ["DIN\n训练行"]
    xd = np.array([0.0])
    wd = 0.42
    ax_train.axvspan(-0.65, 0.65, color="#dbeafe", alpha=0.55, zorder=0)
    bars_din_pos = ax_train.bar(xd - wd / 2, [din_pos], wd, label="正样本", color=pos_c, edgecolor=pos_edge, linewidth=1.1, zorder=2, hatch="")
    bars_din_neg = ax_train.bar(xd + wd / 2, [din_neg], wd, label="负样本", color=neg_c, edgecolor=neg_edge, linewidth=1.1, zorder=2, hatch="//")
    ax_train.set_xticks(xd)
    ax_train.set_xticklabels(labels_din, fontsize=11, fontweight="600", color="#1e3a8a")
    ymax_d = max(din_pos, din_neg) * 1.55
    ax_train.set_ylim(0, max(ymax_d, 2.2))
    ax_train.set_ylabel("条数", fontsize=11, color="#334155")
    ax_train.set_title("点击级训练数据（dataset.build_split_rows）", fontsize=12, fontweight="bold", pad=8, color="#0f172a")
    ax_train.grid(axis="y", linestyle="--", alpha=0.4, zorder=1)
    ax_train.spines["top"].set_visible(False)
    ax_train.spines["right"].set_visible(False)
    for r, v in zip(list(bars_din_pos) + list(bars_din_neg), [din_pos, din_neg]):
        ax_train.annotate(
            str(v),
            xy=(r.get_x() + r.get_width() / 2, r.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=11,
            fontweight="bold",
            path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
        )
    if din_neg > 0:
        _badge(ax_train, 0, max(din_pos, din_neg) * 1.12, f"负/正 = {din_neg}:{din_pos}")

    # ---- Train lower: TemporalDIN with stacked neg (hard vs easy) ----
    xt = np.array([0.0])
    wt = 0.42
    n_hard = max(0, min(td_neg, int(round(td_neg * td_hard))))
    n_easy = td_neg - n_hard
    ax_train2.axvspan(-0.65, 0.65, color="#ecfdf5", alpha=0.7, zorder=0)
    bars_td_p = ax_train2.bar(xt - wt / 2, [td_pos], wt, color=pos_c, edgecolor=pos_edge, linewidth=1.1, zorder=2)
    bars_td_h = ax_train2.bar(xt + wt / 2, [n_hard], wt, bottom=0, color="#475569", edgecolor=neg_edge, linewidth=1.1, zorder=2, label="难负例", hatch="xx")
    bars_td_e = ax_train2.bar(xt + wt / 2, [n_easy], wt, bottom=n_hard, color=neg_c2, edgecolor=neg_edge, linewidth=1.1, zorder=2, label="易负例", hatch="..")
    ax_train2.set_xticks(xt)
    ax_train2.set_xticklabels(["TemporalDIN\n张量样本"], fontsize=11, fontweight="600", color="#14532d")
    ax_train2.set_ylim(0, td_neg * 1.45)
    ax_train2.set_ylabel("物品数", fontsize=11, color="#334155")
    ax_train2.set_title("序列级训练（单条 forward：1 目标 + K 负 + 可选难例比例）", fontsize=12, fontweight="bold", pad=8, color="#0f172a")
    ax_train2.grid(axis="y", linestyle="--", alpha=0.4, zorder=1)
    ax_train2.spines["top"].set_visible(False)
    ax_train2.spines["right"].set_visible(False)
    r_p = list(bars_td_p)[0]
    ax_train2.annotate(
        str(td_pos),
        xy=(r_p.get_x() + r_p.get_width() / 2, r_p.get_height()),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        fontsize=11,
        fontweight="bold",
        path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
    )
    r_n = list(bars_td_h)[0] if n_hard > 0 else (list(bars_td_e)[0] if n_easy > 0 else None)
    if r_n is not None:
        ax_train2.annotate(
            f"{td_neg}\n({n_hard}难+{n_easy}易)",
            xy=(r_n.get_x() + r_n.get_width() / 2, td_neg),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold",
            color="#0f172a",
            path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
        )
    ax_train2.legend(loc="upper right", fontsize=9, framealpha=0.92)

    leg_el = [
        Patch(facecolor=pos_c, edgecolor=pos_edge, label="正样本"),
        Patch(facecolor=neg_c, edgecolor=neg_edge, label="负样本", hatch="//"),
    ]
    ax_train.legend(handles=leg_el, loc="upper right", fontsize=9, framealpha=0.92)

    # ---- Eval panel ----
    xe = np.array([0.0])
    we = 0.5
    ax_eval.axvspan(-0.75, 0.75, color="#fff7ed", alpha=0.85, zorder=0)
    bars_ev_p = ax_eval.bar(xe - we / 2, [ev_pos], we, color="#b45309", edgecolor="#78350f", linewidth=1.1, zorder=2, label="正（目标物品）")
    bars_ev_n = ax_eval.bar(xe + we / 2, [ev_neg], we, color="#78716c", edgecolor="#44403c", linewidth=1.1, zorder=2, hatch="///", label="负（随机未交互）")
    ax_eval.set_xticks(xe)
    ax_eval.set_xticklabels(["排序评估\n候选池"], fontsize=11, fontweight="600", color="#9a3412")
    ax_eval.set_ylim(0, ev_neg * 1.18)
    ax_eval.set_ylabel("候选个数", fontsize=11, color="#334155")
    ax_eval.set_title("离线指标协议（HR@K / NDCG@K）", fontsize=12, fontweight="bold", pad=8, color="#0f172a")
    ax_eval.grid(axis="y", linestyle="--", alpha=0.4, zorder=1)
    ax_eval.spines["top"].set_visible(False)
    ax_eval.spines["right"].set_visible(False)
    for r, v in zip(list(bars_ev_p) + list(bars_ev_n), [ev_pos, ev_neg]):
        ax_eval.annotate(
            str(v),
            xy=(r.get_x() + r.get_width() / 2, r.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=11,
            fontweight="bold",
            path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
        )
    _badge(ax_eval, 0, ev_neg * 1.02, f"候选极不均衡 1 : {ev_neg}")
    ax_eval.legend(loc="upper right", fontsize=9, framealpha=0.92)

    # ---- Bottom detail strip ----
    fig.suptitle(
        "输入数据 · 正 / 负样本构造一览（默认 TrainConfig）",
        fontsize=15,
        fontweight="bold",
        y=0.98,
        color="#0f172a",
    )
    fig.text(
        0.5,
        0.935,
        "左：训练阶段控制负例规模，便于梯度稳定；右：评估阶段扩大随机负例以逼近排序难度",
        ha="center",
        fontsize=10,
        color="#475569",
        style="italic",
    )

    notes = [
        (
            "DIN / 点击行",
            f"num_neg_train = {din_neg}\n"
            f"neg_sampling_mode = {din_neg_mode}\n"
            f"neg_mixed_hard_ratio = {din_mixed}\n"
            f"neg_pop_alpha = {din_pop_a}",
        ),
        (
            "TemporalDIN",
            f"temporal_din_num_neg_train = {td_neg}\n"
            f"temporal_din_neg_mode = {td_mode}\n"
            f"temporal_din_neg_hard_ratio = {td_hard}\n"
            f"难例：IBCF 池 · 易例：流行度等",
        ),
        (
            "评估候选",
            f"num_neg_eval = {ev_neg}\n"
            f"与正样本打乱后排序\n"
            f"同 recsys/evaluate.py 协议",
        ),
    ]
    nbox = len(notes)
    for i, (title, body) in enumerate(notes):
        x0 = 0.04 + i * (0.92 / nbox) + 0.01
        w0 = 0.92 / nbox - 0.02
        p = FancyBboxPatch(
            (x0, 0.12),
            w0,
            0.78,
            boxstyle="round,pad=0.02,rounding_size=0.02",
            transform=ax_note.transAxes,
            facecolor="white",
            edgecolor="#cbd5e1",
            linewidth=1.2,
            alpha=0.98,
        )
        ax_note.add_patch(p)
        ax_note.text(x0 + w0 / 2, 0.78, title, transform=ax_note.transAxes, ha="center", va="top", fontsize=10, fontweight="bold", color="#0f172a")
        ax_note.text(x0 + w0 / 2, 0.62, body, transform=ax_note.transAxes, ha="center", va="top", fontsize=8.8, color="#475569", linespacing=1.45)

    ax_note.text(
        0.5,
        0.02,
        "重生成：python figures/generate_pos_neg_bar_jpg.py  （修改 config 后数值与说明会自动同步）",
        transform=ax_note.transAxes,
        ha="center",
        fontsize=8,
        color="#94a3b8",
    )

    fig.subplots_adjust(left=0.06, right=0.98, top=0.9, bottom=0.05, hspace=0.4, wspace=0.28)
    fig.savefig(out_path, format="jpeg", dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor(), pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
