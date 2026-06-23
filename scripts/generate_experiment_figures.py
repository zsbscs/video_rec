from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "paper_figures"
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


def load_json(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=220, bbox_inches="tight")
    plt.close()


def plot_recall_curve(main: dict) -> None:
    ks = main["tier1"]["ks"]
    tt = [main["tier1"]["two_tower"][f"recall_at_{k}"] for k in ks]
    ib = [main["tier1"]["ibcf"][f"recall_at_{k}"] for k in ks]

    plt.figure(figsize=(8.2, 5.2))
    plt.plot(ks, tt, marker="o", linewidth=2.3, label="Two-Tower")
    plt.plot(ks, ib, marker="s", linewidth=2.3, label="IBCF")
    plt.xlabel("K")
    plt.ylabel("Recall@K")
    plt.title("召回层 Recall@K 对比")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend()
    savefig("fig6_recall_at_k.png")


def plot_alpha(alpha_payload: dict) -> None:
    rows = alpha_payload["sweep"]
    xs = [r["alpha"] for r in rows]
    hr = [r["hr"] for r in rows]
    ndcg = [r["ndcg"] for r in rows]
    chr_ = [r["cond_hr"] for r in rows]
    cndcg = [r["cond_ndcg"] for r in rows]

    plt.figure(figsize=(8.4, 5.4))
    plt.plot(xs, hr, marker="o", linewidth=2.1, label="HR@10")
    plt.plot(xs, ndcg, marker="s", linewidth=2.1, label="NDCG@10")
    plt.plot(xs, chr_, marker="^", linewidth=2.1, label="Cond-HR@10")
    plt.plot(xs, cndcg, marker="D", linewidth=2.1, label="Cond-NDCG@10")
    plt.axvline(alpha_payload["best"]["alpha"], color="#777777", linestyle="--", linewidth=1.4)
    plt.xlabel("融合系数 alpha")
    plt.ylabel("指标值")
    plt.title("TT+DIN 融合系数消融实验")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend(ncol=2)
    savefig("fig6_alpha_tuning.png")


def tier3_summary(path: str, recall_topn: int) -> dict:
    p = load_json(path)
    t3 = p["tier3"]
    return {
        "recall_topn": recall_topn,
        "raw_recall": t3[f"raw_recall_at_{recall_topn}"],
        "tt_only_hr": t3["hr_at_10"]["tt_only"],
        "tt_din_hr": t3["hr_at_10"]["tt_then_din"],
        "fusion_hr": t3["hr_at_10"]["tt_din_fusion"],
        "tt_only_ndcg": t3["ndcg_at_10"]["tt_only"],
        "tt_din_ndcg": t3["ndcg_at_10"]["tt_then_din"],
        "fusion_ndcg": t3["ndcg_at_10"]["tt_din_fusion"],
        "fusion_cond_hr": t3["conditional_on_raw_recall_hr_at_10"]["tt_din_fusion"],
        "fusion_cond_ndcg": t3["conditional_on_raw_recall_ndcg_at_10"]["tt_din_fusion"],
    }


def plot_recall_topn_ablation() -> list[dict]:
    rows = [
        tier3_summary("outputs/recall_topn_ablation_20260509/three_tier_paper_20260509_102510.json", 200),
        tier3_summary("outputs/three_tier_paper_20260509_090225.json", 500),
        tier3_summary("outputs/recall_topn_ablation_20260509/three_tier_paper_20260509_102919.json", 1000),
    ]
    xs = [r["recall_topn"] for r in rows]

    plt.figure(figsize=(8.4, 5.4))
    plt.plot(xs, [r["raw_recall"] for r in rows], marker="o", linewidth=2.2, label="Raw Recall@N")
    plt.plot(xs, [r["fusion_hr"] for r in rows], marker="s", linewidth=2.2, label="TT+DIN HR@10")
    plt.plot(xs, [r["fusion_ndcg"] for r in rows], marker="^", linewidth=2.2, label="TT+DIN NDCG@10")
    plt.xlabel("Two-Tower 召回池大小 N")
    plt.ylabel("指标值")
    plt.title("召回池大小对端到端效果的影响")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend()
    savefig("fig6_recall_topn_ablation.png")

    (OUT / "recall_topn_ablation_summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return rows


def main() -> None:
    setup_font()
    main_payload = load_json("outputs/three_tier_paper_20260509_090225.json")
    alpha_payload = load_json("outputs/tier3_alpha_tune_20260509_085926.json")
    plot_recall_curve(main_payload)
    plot_alpha(alpha_payload)
    rows = plot_recall_topn_ablation()
    print(OUT)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
