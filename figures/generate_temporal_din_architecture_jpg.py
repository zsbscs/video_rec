"""TemporalDIN architecture figure: compact academic style (JPG + SVG).

Notation-focused; dimensions from TrainConfig. See recsys/temporal_din.py.
"""
from __future__ import annotations

import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from recsys.config import TrainConfig


def _setup_academic_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Times", "Nimbus Roman"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "font.size": 9,
        }
    )


def _band(ax, y0: float, h: float, title: str, body: str, body_fs: float = 9.0) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (0.04, y0),
            0.92,
            h,
            transform=ax.transAxes,
            boxstyle="square,pad=0.008",
            facecolor="white",
            edgecolor="#1a1a1a",
            linewidth=0.75,
            clip_on=False,
        )
    )
    ax.text(0.06, y0 + h - 0.012, title, transform=ax.transAxes, ha="left", va="top", fontsize=9, fontweight="bold", color="#000")
    ax.text(0.5, y0 + h * 0.48, body, transform=ax.transAxes, ha="center", va="center", fontsize=body_fs, color="#111")


def main() -> None:
    _setup_academic_style()
    cfg = TrainConfig()
    d = int(cfg.embedding_dim)
    L = int(cfg.max_len)
    item_h = int(getattr(cfg, "temporal_din_item_feature_hidden", 0) or 0)
    if item_h <= 0:
        item_h = max(64, d * 2)
    attn_h = int(getattr(cfg, "temporal_din_attn_hidden", 128))
    p1 = int(getattr(cfg, "temporal_din_pred_hidden1", 128))
    p2 = int(getattr(cfg, "temporal_din_pred_hidden2", 64))
    drop = float(getattr(cfg, "temporal_din_dropout", 0.1))

    out_jpg = os.path.join(os.path.dirname(__file__), "temporal_din_architecture.jpg")
    out_svg = os.path.join(os.path.dirname(__file__), "temporal_din_architecture.svg")

    fig_w, fig_h = 7.15, 7.35
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=220, facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.97,
        r"TemporalDIN",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=13,
        fontweight="bold",
    )
    ax.text(
        0.5,
        0.925,
        rf"$d={d},\; L={L},\; \mathrm{{MLP}}_\phi: 4d\to{item_h}\to d,\;\; \mathrm{{MLP}}_g: 4d\to{attn_h}\to 1,\;\; f_\theta: 5d\to{p1}\to{p2}\to 1\;\;(\mathrm{{drop}}={drop})$",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.2,
        color="#333",
    )

    # Explicit vertical stack (transAxes, bottom-up box coords)
    specs = [
        (
            0.805,
            0.108,
            "Inputs",
            rf"$H\in\mathbb{{Z}}^{{B\times L}},\quad \Delta\in\mathbb{{R}}_+^{{B\times L}},\quad v\in\mathbb{{Z}}^B$",
            9.0,
        ),
        (
            0.682,
            0.108,
            r"Shared encoder $\phi$",
            rf"$\mathbf{{h}}^{{\mathrm{{item}}}}(u)=\mathrm{{LN}}\!\left(\mathbf{{W}}_2\,\sigma\!\left(\mathbf{{W}}_1[\mathbf{{e}}_{{id}}\Vert\mathbf{{e}}_{{\mathrm{{cat}}}}\Vert\mathbf{{e}}_{{\mathrm{{tag}}}}\Vert\mathbf{{W}}_d\tilde{{\mathbf{{x}}}}_{{\mathrm{{lv}}}}]\right)\right)$",
            8.4,
        ),
        (
            0.559,
            0.108,
            "Sequence conditioning",
            rf"$\mathbf{{h}}_\ell=\mathbf{{h}}^{{\mathrm{{item}}}}(H_\ell)+\mathbf{{p}}_\ell,\quad \mathbf{{t}}_\ell=\mathbf{{h}}^{{\mathrm{{item}}}}(v)\;\;(\mathrm{{broadcast}})$",
            8.8,
        ),
        (
            0.428,
            0.122,
            r"Attention $g$ + decay",
            rf"$s_\ell=g([\mathbf{{h}}_\ell\Vert\mathbf{{t}}_\ell\Vert\mathbf{{h}}_\ell{{-}}\mathbf{{t}}_\ell\Vert\mathbf{{h}}_\ell{{\odot}}\mathbf{{t}}_\ell])-\mathrm{{softplus}}(\alpha)\ln(1+\Delta_\ell),\quad \mathbf{{\alpha}}=\mathrm{{softmax}}(\mathbf{{s}}),\quad \mathbf{{u}}=\sum_\ell\alpha_\ell\mathbf{{h}}_\ell$",
            8.0,
        ),
        (
            0.292,
            0.108,
            "Recency summary",
            rf"$\mathbf{{h}}^{{\mathrm{{last}}}}=\mathbf{{h}}^{{\mathrm{{item}}}}(H_{{L'}}),\quad \bar{{\tau}}=\frac{{1}}{{|\mathcal{{L}}|}}\sum_{{\ell\in\mathcal{{L}}}}\ln(1+\Delta_\ell),\quad \mathbf{{e}}_\tau=\psi(\bar{{\tau}})$",
            8.5,
        ),
        (
            0.158,
            0.118,
            r"Classifier $f_\theta$",
            rf"$\mathbf{{z}}=[\mathbf{{u}}\Vert\mathbf{{h}}^{{\mathrm{{item}}}}(v)\Vert\mathbf{{u}}{{-}}\mathbf{{h}}^{{\mathrm{{item}}}}(v)\Vert\mathbf{{u}}{{\odot}}\mathbf{{h}}^{{\mathrm{{item}}}}(v)\Vert\mathbf{{h}}^{{\mathrm{{last}}}}+\mathbf{{e}}_\tau],\quad \hat{{y}}=f_\theta(\mathbf{{z}})$",
            8.2,
        ),
    ]
    for y0, h, title, body, bfs in specs:
        _band(ax, y0, h, title, body, body_fs=bfs)

    ax.text(
        0.5,
        0.022,
        "recsys/temporal_din.py · Inference: shared (H, \u0394); only v varies per candidate.",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.4,
        color="#444",
        style="italic",
    )

    fig.subplots_adjust(left=0.04, right=0.96, top=0.98, bottom=0.08)
    fig.savefig(out_jpg, format="jpeg", dpi=240, bbox_inches="tight", facecolor="white", pil_kwargs={"quality": 96})
    fig.savefig(out_svg, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_jpg}\nWrote {out_svg}")


if __name__ == "__main__":
    main()
