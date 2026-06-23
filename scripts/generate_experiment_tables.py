from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "paper_tables"
OUT.mkdir(parents=True, exist_ok=True)


def setup_font() -> None:
    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
    ]
    for path in candidates:
        if Path(path).is_file():
            font_manager.fontManager.addfont(path)
            prop = font_manager.FontProperties(fname=path)
            plt.rcParams["font.family"] = prop.get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def draw_table(name: str, title: str, columns: list[str], rows: list[list[str]], width: float = 9.5, show_title: bool = False) -> None:
    n_rows = len(rows) + 1
    height = max(1.25, 0.27 * n_rows + (0.5 if show_title else 0.03))
    fig, ax = plt.subplots(figsize=(width, height))
    ax.axis("off")
    if show_title:
        ax.set_title(title, fontsize=15, fontweight="bold", pad=12)

    table = ax.table(
        cellText=rows,
        colLabels=columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
        bbox=[0.005, 0.005, 0.99, 0.99],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1, 0.9)

    for (r, c), cell in table.get_celld().items():
        cell.visible_edges = ""
        cell.set_edgecolor("#222222")
        cell.set_linewidth(0.0)
        if r == 0:
            cell.visible_edges = "TB"
            cell.set_linewidth(1.15)
            cell.set_facecolor("#FFFFFF")
            cell.set_text_props(fontweight="bold")
        else:
            cell.set_facecolor("#FFFFFF")
            if r == len(rows):
                cell.visible_edges = "B"
                cell.set_linewidth(1.15)

    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_font()

    draw_table(
        "table6_关键参数设置.png",
        "表6-1 关键参数设置",
        ["参数", "取值"],
        [
            ["测试用户数", "2000"],
            ["随机种子", "42"],
            ["推荐列表长度 topk", "10"],
            ["端到端默认召回池 recall_topn", "500"],
            ["召回评估 K", "50、100、200、500、1000"],
            ["运行设备", "CUDA"],
            ["视频数量", "19738"],
        ],
        width=8.2,
    )

    draw_table(
        "table6_tier1_recall.png",
        "表6-2 Tier1 召回层结果",
        ["指标", "Two-Tower", "IBCF"],
        [
            ["Recall@50", "0.1385", "0.0520"],
            ["Recall@100", "0.2000", "0.0905"],
            ["Recall@200", "0.2855", "0.1435"],
            ["Recall@500", "0.4220", "0.2340"],
            ["Recall@1000", "0.5495", "0.3050"],
        ],
        width=8.0,
    )

    draw_table(
        "table6_tier2_shared_candidates.png",
        "表6-3 Tier2 共享候选池排序结果",
        ["模型", "HR@10", "NDCG@10"],
        [
            ["IBCF", "0.0150", "0.0081"],
            ["Two-Tower", "0.0565", "0.0265"],
            ["Fusion", "0.0345", "0.0185"],
            ["Temporal-DIN", "0.0720", "0.0374"],
        ],
        width=8.0,
    )

    draw_table(
        "table6_tier3_e2e.png",
        "表6-4 Tier3 端到端结果",
        ["方法", "HR@10", "NDCG@10"],
        [
            ["TT-only", "0.0565", "0.0265"],
            ["TT->DIN", "0.0405", "0.0209"],
            ["TT+DIN 融合（alpha=0.3）", "0.0635", "0.0299"],
        ],
        width=8.5,
    )

    draw_table(
        "table6_tier3_conditional.png",
        "表6-5 召回命中用户子集上的 Conditional 指标",
        ["方法", "Cond-HR@10", "Cond-NDCG@10"],
        [
            ["TT-only", "0.1339", "0.0627"],
            ["TT->DIN", "0.0960", "0.0495"],
            ["TT+DIN 融合（alpha=0.3）", "0.1505", "0.0709"],
        ],
        width=9.0,
    )

    draw_table(
        "table6_alpha_sweep.png",
        "表6-6 TT+DIN 融合系数消融实验",
        ["alpha", "HR@10", "NDCG@10", "Cond-HR@10", "Cond-NDCG@10"],
        [
            ["0.2", "0.0585", "0.0290", "0.1386", "0.0687"],
            ["0.3", "0.0635", "0.0299", "0.1505", "0.0709"],
            ["0.4", "0.0635", "0.0296", "0.1505", "0.0701"],
            ["0.5", "0.0610", "0.0283", "0.1445", "0.0672"],
            ["0.6", "0.0580", "0.0273", "0.1374", "0.0646"],
            ["0.7", "0.0580", "0.0271", "0.1374", "0.0641"],
            ["0.8", "0.0570", "0.0267", "0.1351", "0.0633"],
        ],
        width=10.2,
    )

    draw_table(
        "table6_recall_topn_ablation.png",
        "表6-7 召回池大小消融实验",
        [
            "recall_topn",
            "Raw Recall@N",
            "TT-only HR@10",
            "TT->DIN HR@10",
            "TT+DIN HR@10",
            "TT+DIN NDCG@10",
            "TT+DIN Cond-HR@10",
            "TT+DIN Cond-NDCG@10",
        ],
        [
            ["200", "0.2855", "0.0565", "0.0500", "0.0640", "0.0306", "0.2242", "0.1073"],
            ["500", "0.4220", "0.0565", "0.0405", "0.0635", "0.0299", "0.1505", "0.0709"],
            ["1000", "0.5500", "0.0565", "0.0345", "0.0635", "0.0296", "0.1155", "0.0539"],
        ],
        width=15.5,
    )

    print(OUT)


if __name__ == "__main__":
    main()
