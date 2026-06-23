from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT = Path(__file__).resolve().parent.parent / "outputs" / "two_tower_model_diagram_cn.png"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1800, 1200
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    font_path = "C:/Windows/Fonts/msyh.ttc"
    try:
        font_title = ImageFont.truetype(font_path, 34)
        font_head = ImageFont.truetype(font_path, 28)
        font = ImageFont.truetype(font_path, 23)
        font_small = ImageFont.truetype(font_path, 20)
    except Exception:
        font_title = font_head = font = font_small = ImageFont.load_default()

    colors = {
        "input": "#F7F7F7",
        "embed": "#E7F0FF",
        "hidden": "#EAF6EA",
        "output": "#FFF2CC",
        "match": "#FCE4EC",
        "tower": "#F9FBFF",
        "stroke": "#555555",
        "blue": "#4C78A8",
        "green": "#59A14F",
        "orange": "#B07D00",
        "pink": "#C2185B",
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

    title = "双塔召回模型结构示意图"
    tb = draw.textbbox((0, 0), title, font=font_title)
    draw.text(((width - (tb[2] - tb[0])) / 2, 35), title, fill="#111111", font=font_title)

    left = (90, 115, 820, 990)
    right = (980, 115, 1710, 990)
    draw.rounded_rectangle(left, radius=28, fill=colors["tower"], outline="#8AA7C7", width=3)
    draw.rounded_rectangle(right, radius=28, fill=colors["tower"], outline="#8CBF8C", width=3)
    draw.text((left[0] + 265, left[1] + 25), "用户塔 User Tower", fill="#1E4E79", font=font_head)
    draw.text((right[0] + 265, right[1] + 25), "物品塔 Item Tower", fill="#2F6B2F", font=font_head)

    box(135, 820, 325, 890, "用户ID", colors["input"])
    box(360, 820, 550, 890, "历史视频\n序列", colors["input"])
    box(585, 820, 775, 890, "最近一次\n交互视频", colors["input"])
    box(135, 680, 325, 755, "用户ID\nEmbedding", colors["embed"], colors["blue"], font_small)
    box(360, 680, 550, 755, "历史序列编码\nGRU / Pooling", colors["embed"], colors["blue"], font_small)
    box(585, 680, 775, 755, "最近视频\n特征融合", colors["embed"], colors["blue"], font_small)
    box(230, 520, 680, 600, "特征拼接\n[用户ID表征, 序列表征, 最近视频表征]", colors["hidden"], colors["green"], font_small)
    box(300, 380, 610, 450, "用户表征 MLP", colors["hidden"], colors["green"])
    box(310, 245, 600, 315, "用户向量 u\nL2 Normalize", colors["output"], colors["orange"])

    for x in [230, 455, 680]:
        arrow(x, 820, x, 755)
    arrow(230, 680, 330, 600)
    arrow(455, 680, 455, 600)
    arrow(680, 680, 580, 600)
    arrow(455, 520, 455, 450)
    arrow(455, 380, 455, 315)

    box(1025, 820, 1175, 890, "视频ID", colors["input"])
    box(1205, 820, 1355, 890, "类别ID", colors["input"])
    box(1385, 820, 1535, 890, "标签ID", colors["input"])
    box(1560, 820, 1670, 890, "点赞数\n播放量", colors["input"], font_use=font_small)
    box(1025, 680, 1175, 755, "视频ID\nEmbedding", colors["embed"], colors["blue"], font_small)
    box(1205, 680, 1355, 755, "类别\nEmbedding", colors["embed"], colors["blue"], font_small)
    box(1385, 680, 1535, 755, "标签\nEmbedding", colors["embed"], colors["blue"], font_small)
    box(1560, 680, 1670, 755, "Linear\nProjection", colors["embed"], colors["blue"], font_small)
    box(1115, 520, 1585, 600, "特征拼接\n[视频ID, 类别, 标签, 统计特征]", colors["hidden"], colors["green"], font_small)
    box(1160, 385, 1540, 455, "视频特征融合 MLP", colors["hidden"], colors["green"])
    box(1190, 265, 1510, 335, "物品表征 MLP", colors["hidden"], colors["green"])
    box(1210, 145, 1490, 215, "视频向量 vi\nL2 Normalize", colors["output"], colors["orange"])

    for x in [1100, 1280, 1460, 1615]:
        arrow(x, 820, x, 755)
    arrow(1100, 680, 1210, 600)
    arrow(1280, 680, 1310, 600)
    arrow(1460, 680, 1450, 600)
    arrow(1615, 680, 1510, 600)
    arrow(1350, 520, 1350, 455)
    arrow(1350, 385, 1350, 335)
    arrow(1350, 265, 1350, 215)

    box(750, 95, 1050, 175, "向量匹配层\nsim(u,i)=u^T vi", colors["match"], colors["pink"], font_small)
    box(745, 235, 1055, 305, "Top-K 候选视频召回", colors["output"], colors["orange"])
    arrow(600, 280, 750, 145, colors["pink"], 3)
    arrow(1210, 180, 1050, 145, colors["pink"], 3)
    arrow(900, 175, 900, 235, colors["pink"], 3)

    legend_y = 1040
    items = [
        ("输入特征", colors["input"]),
        ("嵌入/映射层", colors["embed"]),
        ("融合/编码层", colors["hidden"]),
        ("输出向量/结果", colors["output"]),
        ("匹配层", colors["match"]),
    ]
    x = 300
    for label, col in items:
        draw.rounded_rectangle([x, legend_y, x + 34, legend_y + 24], radius=6, fill=col, outline="#777777")
        draw.text((x + 45, legend_y - 3), label, fill="#333333", font=font_small)
        x += 220

    img.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
