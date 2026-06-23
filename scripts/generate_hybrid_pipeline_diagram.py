from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT = Path(__file__).resolve().parent.parent / "outputs" / "hybrid_recommendation_pipeline.png"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1900, 1180
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    font_path = "C:/Windows/Fonts/msyh.ttc"
    try:
        font_title = ImageFont.truetype(font_path, 36)
        font_head = ImageFont.truetype(font_path, 27)
        font = ImageFont.truetype(font_path, 23)
        font_small = ImageFont.truetype(font_path, 20)
    except Exception:
        font_title = font_head = font = font_small = ImageFont.load_default()

    colors = {
        "input": "#F7F7F7",
        "recall": "#E7F0FF",
        "fusion": "#EAF6EA",
        "rank": "#FFF2CC",
        "output": "#FCE4EC",
        "store": "#F3EAFB",
        "stroke": "#555555",
        "blue": "#4C78A8",
        "green": "#59A14F",
        "orange": "#B07D00",
        "pink": "#C2185B",
        "purple": "#7B61A8",
    }

    def box(x1, y1, x2, y2, text, fill, outline=None, font_use=None, radius=18):
        outline = outline or colors["stroke"]
        font_use = font_use or font
        draw.rounded_rectangle([x1, y1, x2, y2], radius=radius, fill=fill, outline=outline, width=2)
        lines = str(text).split("\n")
        line_h = 30
        total_h = line_h * len(lines)
        cy = (y1 + y2 - total_h) / 2 + 3
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font_use)
            tx = (x1 + x2 - (bbox[2] - bbox[0])) / 2
            draw.text((tx, cy), line, fill="#111111", font=font_use)
            cy += line_h

    def arrow(x1, y1, x2, y2, color="#333333", line_width=3):
        draw.line([x1, y1, x2, y2], fill=color, width=line_width)
        ang = math.atan2(y2 - y1, x2 - x1)
        ah, aw = 14, 8
        p1 = (x2 - ah * math.cos(ang) + aw * math.sin(ang), y2 - ah * math.sin(ang) - aw * math.cos(ang))
        p2 = (x2 - ah * math.cos(ang) - aw * math.sin(ang), y2 - ah * math.sin(ang) + aw * math.cos(ang))
        draw.polygon([(x2, y2), p1, p2], fill=color)

    title = "混合推荐流程设计示意图"
    tb = draw.textbbox((0, 0), title, font=font_title)
    draw.text(((width - (tb[2] - tb[0])) / 2, 35), title, fill="#111111", font=font_title)

    # Main flow
    box(80, 495, 300, 595, "用户请求\n用户ID / 历史行为", colors["input"], font_use=font_small)
    box(390, 250, 680, 350, "IBCF 召回通道\n共现相似视频", colors["recall"], colors["blue"], font_small)
    box(390, 645, 680, 745, "双塔召回通道\n用户向量匹配", colors["recall"], colors["blue"], font_small)
    box(770, 645, 1040, 745, "FAISS 向量检索\nTop-K 近邻视频", colors["store"], colors["purple"], font_small)
    box(1160, 445, 1435, 545, "候选融合与过滤\n去重 / 过滤已交互视频", colors["fusion"], colors["green"], font_small)
    box(1515, 445, 1795, 545, "Temporal-DIN 精排\n注意力 + 时间间隔", colors["rank"], colors["orange"], font_small)
    box(1515, 690, 1795, 790, "Top-K 推荐结果\n视频标题 / 封面 / 分数", colors["output"], colors["pink"], font_small)

    # Data/resources
    box(80, 165, 300, 250, "用户历史序列\n训练集行为", colors["input"], font_use=font_small)
    box(770, 820, 1040, 910, "离线视频向量库\n物品塔预计算", colors["store"], colors["purple"], font_small)
    box(1160, 740, 1435, 830, "候选视频特征\nID / 类别 / 标签 / 热度", colors["input"], font_use=font_small)

    # Arrows from request
    arrow(300, 545, 390, 300, colors["blue"])
    arrow(300, 545, 390, 695, colors["blue"])
    arrow(300, 205, 390, 300, colors["blue"])

    # Two tower to FAISS
    arrow(680, 695, 770, 695, colors["purple"])
    arrow(905, 820, 905, 745, colors["purple"])

    # Recall branches to fusion
    arrow(680, 300, 1160, 485, colors["green"])
    arrow(1040, 695, 1160, 505, colors["green"])

    # Fusion to rank and output
    arrow(1435, 495, 1515, 495, colors["orange"])
    arrow(1655, 545, 1655, 690, colors["pink"])
    arrow(1295, 740, 1515, 525, colors["orange"])

    # Labels
    draw.text((425, 145), "召回阶段：快速扩大候选覆盖", fill="#1E4E79", font=font_head)
    draw.text((1190, 360), "融合阶段", fill="#2F6B2F", font=font_head)
    draw.text((1538, 360), "排序与输出阶段", fill="#7A5200", font=font_head)

    # Stage background frames
    draw.rounded_rectangle([350, 120, 1080, 965], radius=24, outline="#C8D8EB", width=2)
    draw.rounded_rectangle([1125, 330, 1465, 875], radius=24, outline="#CDE8CD", width=2)
    draw.rounded_rectangle([1485, 330, 1825, 835], radius=24, outline="#E8D7A7", width=2)

    # Legend
    legend_y = 1040
    items = [
        ("输入/特征", colors["input"]),
        ("召回模块", colors["recall"]),
        ("融合过滤", colors["fusion"]),
        ("排序模块", colors["rank"]),
        ("向量索引", colors["store"]),
        ("推荐输出", colors["output"]),
    ]
    x = 230
    for label, col in items:
        draw.rounded_rectangle([x, legend_y, x + 34, legend_y + 24], radius=6, fill=col, outline="#777777")
        draw.text((x + 45, legend_y - 3), label, fill="#333333", font=font_small)
        x += 235

    img.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
