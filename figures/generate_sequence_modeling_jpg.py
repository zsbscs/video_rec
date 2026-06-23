"""Generate paper-style JPG: sequence modeling from historical interactions.

Aligned with recsys/temporal_din.py: padded item sequence, position embedding,
time-delta modulated attention over history w.r.t. target, weighted pooling + MLP.
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# CJK for paper figures on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Chinese labels for thesis; switch to English by setting USE_CN = False
USE_CN = True
L = {
    "title": "基于历史交互的序列建模" if USE_CN else "Sequence modeling from historical interactions",
    "sub": "（物品序列 + 位置编码 + 时间感知注意力 → 用户兴趣表征 → 打分）"
    if USE_CN
    else "(item sequence + position + temporal attention → user representation → score)",
    "hist": "历史交互序列" if USE_CN else "Interaction history",
    "pad": "截断/左填充至 L" if USE_CN else "Truncate / left-pad to L",
    "emb": "物品表征 h_k" if USE_CN else "Item repr. h_k",
    "pos": "+ 位置编码" if USE_CN else "+ position emb.",
    "tgt": "候选目标物品 t" if USE_CN else "Target item t",
    "attn": "注意力（相对 t：拼接 h,t,h−t,h·t）" if USE_CN else "Attention w.r.t. t (h,t,h−t,h⊙t)",
    "time": "时间间隔衰减" if USE_CN else "Time-gap penalty",
    "pool": "加权求和 → 兴趣向量 u" if USE_CN else "Weighted sum → interest u",
    "mlp": "MLP 相关性得分" if USE_CN else "MLP relevance score",
}


def main() -> None:
    root = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(root, "hist_interaction_sequence_modeling.jpg")

    fig, ax = plt.subplots(1, 1, figsize=(10.5, 5.2), dpi=150)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(7, 6.55, L["title"], ha="center", va="center", fontsize=16, fontweight="bold", color="#1a1a1a")
    ax.text(7, 6.15, L["sub"], ha="center", va="center", fontsize=10, color="#444444")

    def box(xy, w, h, text, fc="#f5f7fa", ec="#334155", fs=9.5):
        p = FancyBboxPatch(
            xy, w, h, boxstyle="round,pad=0.03,rounding_size=0.12",
            linewidth=1.2, edgecolor=ec, facecolor=fc, mutation_aspect=1,
        )
        ax.add_patch(p)
        ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs, color="#111")

    # Row 1: history items as sequence
    y0 = 4.85
    ax.text(0.35, y0 + 0.55, L["hist"], ha="left", va="center", fontsize=11, fontweight="bold", color="#0f172a")
    slots = ["i_1", "i_2", "...", "i_{L-1}", "i_L"]
    xs = [0.6, 2.0, 3.4, 4.8, 6.2]
    for x, lab in zip(xs, slots):
        box((x, y0), 1.15, 0.55, f"${lab}$", fc="#e0e7ff", ec="#3730a3")
        if x < xs[-1]:
            arr = FancyArrowPatch((x + 1.2, y0 + 0.28), (x + 1.35, y0 + 0.28), arrowstyle="-|>", mutation_scale=10, color="#475569", lw=1.2)
            ax.add_patch(arr)

    arr1 = FancyArrowPatch((3.9, y0), (3.9, 4.35), arrowstyle="-|>", mutation_scale=12, color="#475569", lw=1.3)
    ax.add_patch(arr1)
    ax.text(4.15, 4.55, L["pad"], ha="left", va="center", fontsize=9, color="#64748b")

    # Padded sequence bar
    box((0.5, 3.35), 6.8, 0.65, L["emb"] + "\n" + L["pos"], fc="#ecfdf5", ec="#047857", fs=9)
    ax.text(7.55, 3.68, "+", fontsize=18, color="#334155", ha="center", va="center")
    box((8.0, 3.35), 2.2, 0.65, L["tgt"], fc="#fff7ed", ec="#c2410c", fs=9.5)

    arr2 = FancyArrowPatch((7.15, 3.68), (7.45, 3.68), arrowstyle="-|>", mutation_scale=11, color="#475569", lw=1.2)
    ax.add_patch(arr2)

    arr3 = FancyArrowPatch((5.0, 3.35), (5.0, 2.85), arrowstyle="-|>", mutation_scale=12, color="#475569", lw=1.3)
    ax.add_patch(arr3)

    box((1.8, 1.95), 6.4, 0.75, L["attn"] + "\n" + L["time"], fc="#f8fafc", ec="#1e40af", fs=9)

    arr4 = FancyArrowPatch((5.0, 1.95), (5.0, 1.55), arrowstyle="-|>", mutation_scale=12, color="#475569", lw=1.3)
    ax.add_patch(arr4)

    box((2.5, 0.75), 5.0, 0.62, L["pool"] + "  →  " + L["mlp"], fc="#fef3c7", ec="#b45309", fs=10)

    plt.tight_layout()
    fig.savefig(
        out_path,
        format="jpeg",
        dpi=220,
        bbox_inches="tight",
        facecolor="white",
        edgecolor="none",
        pil_kwargs={"quality": 95},
    )
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
