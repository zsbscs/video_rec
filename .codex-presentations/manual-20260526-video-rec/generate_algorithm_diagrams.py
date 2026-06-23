from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(r"D:\code\pytorch\video_rec")
ASSET_DIR = ROOT / ".codex-presentations" / "manual-20260526-video-rec" / "assets"
ASSET_DIR.mkdir(parents=True, exist_ok=True)

FONT = r"C:\Windows\Fonts\simhei.ttf"
FONT_BOLD = r"C:\Windows\Fonts\simhei.ttf"


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)


def multiline(draw, text, box, size=28, fill="#14213D", align="center", bold=False, spacing=8):
    x, y, w, h = box
    f = font(size, bold)
    lines = text.split("\n")
    heights = [draw.textbbox((0, 0), line, font=f)[3] for line in lines]
    total_h = sum(heights) + spacing * (len(lines) - 1)
    cy = y + (h - total_h) / 2
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=f)
        tw = bbox[2] - bbox[0]
        if align == "center":
            tx = x + (w - tw) / 2
        elif align == "right":
            tx = x + w - tw
        else:
            tx = x
        draw.text((tx, cy), line, font=f, fill=fill)
        cy += (bbox[3] - bbox[1]) + spacing


def rounded(draw, box, fill, outline="#CBD5E1", width=3, radius=18):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def arrow(draw, start, end, color="#2563EB", width=4):
    draw.line([start, end], fill=color, width=width)
    x1, y1 = start
    x2, y2 = end
    import math
    ang = math.atan2(y2 - y1, x2 - x1)
    head = 14
    pts = [
        (x2, y2),
        (x2 - head * math.cos(ang - 0.45), y2 - head * math.sin(ang - 0.45)),
        (x2 - head * math.cos(ang + 0.45), y2 - head * math.sin(ang + 0.45)),
    ]
    draw.polygon(pts, fill=color)


def title(draw, text):
    draw.text((42, 28), text, font=font(34, True), fill="#14213D")
    draw.line([(42, 78), (858, 78)], fill="#D8DEE9", width=3)


def ibcf():
    im = Image.new("RGB", (1000, 620), "#F8FAFC")
    d = ImageDraw.Draw(im)
    title(d, "IBCF 召回流程：基于共现关系生成候选")

    boxes = {
        "a": (55, 132, 260, 232),
        "b": (382, 110, 642, 210),
        "c": (382, 268, 642, 388),
        "d": (770, 110, 950, 210),
        "e": (770, 268, 950, 388),
        "f": (382, 464, 642, 560),
    }
    rounded(d, boxes["a"], "#EFF6FF", "#93C5FD")
    multiline(d, "用户历史序列\nv1, v3, v8", (55, 132, 205, 100), 25, bold=True)

    rounded(d, boxes["b"], "#ECFDF5", "#86EFAC")
    multiline(d, "统计共现矩阵\nC(i, j)", (382, 110, 260, 100), 25, bold=True)

    rounded(d, boxes["c"], "#F0F9FF", "#67E8F9")
    multiline(d, "归一化相似度\nsim(i,j) = Cij / √NiNj", (382, 268, 260, 120), 22, bold=True)

    rounded(d, boxes["d"], "#FFF7ED", "#FDBA74")
    multiline(d, "每个视频保留\nTop-K 相似视频", (770, 110, 180, 100), 23, bold=True)

    rounded(d, boxes["e"], "#FFF1F2", "#FDA4AF")
    multiline(d, "候选得分累加\n排除已看视频", (770, 268, 180, 120), 23, bold=True)

    rounded(d, boxes["f"], "#F5F3FF", "#C4B5FD")
    multiline(d, "输出推荐列表\nTop-K videos", (382, 464, 260, 96), 25, bold=True)

    arrow(d, (260, 182), (382, 160), "#2563EB")
    arrow(d, (512, 210), (512, 268), "#0891B2")
    arrow(d, (642, 160), (770, 160), "#16A34A")
    arrow(d, (860, 210), (860, 268), "#F59E0B")
    arrow(d, (770, 328), (642, 512), "#E11D48")
    arrow(d, (260, 182), (382, 512), "#2563EB")

    d.text((60, 290), "核心优势", font=font(22, True), fill="#2563EB")
    d.text((60, 326), "无需训练、在线查询快、可解释性强", font=font(20, True), fill="#475569")
    d.text((60, 372), "主要局限", font=font(22, True), fill="#E11D48")
    d.text((60, 408), "难处理新视频与兴趣快速漂移", font=font(20, True), fill="#475569")
    out = ASSET_DIR / "generated_ibcf_diagram.png"
    im.save(out)
    return out


def temporal_din():
    im = Image.new("RGB", (1000, 620), "#F8FAFC")
    d = ImageDraw.Draw(im)
    title(d, "Temporal-DIN 排序流程：候选感知注意力 + 时间衰减")

    rounded(d, (50, 132, 260, 270), "#EFF6FF", "#93C5FD")
    multiline(d, "历史视频序列\nv1, v2, ..., vt", (50, 132, 210, 76), 23, bold=True)
    d.text((86, 224), "对应时间差 Δt", font=font(21, True), fill="#2563EB")

    rounded(d, (50, 360, 260, 470), "#FFF7ED", "#FDBA74")
    multiline(d, "候选视频 q\nID / 类别 / 标签", (50, 360, 210, 110), 23, bold=True)

    rounded(d, (375, 128, 635, 242), "#ECFDF5", "#86EFAC")
    multiline(d, "Embedding 表示\n历史向量与候选向量", (375, 128, 260, 114), 23, bold=True)

    rounded(d, (375, 310, 635, 432), "#F0F9FF", "#67E8F9")
    multiline(d, "候选感知交互\n[h, q, h-q, h*q]", (375, 310, 260, 122), 22, bold=True)

    rounded(d, (735, 126, 945, 236), "#F5F3FF", "#C4B5FD")
    multiline(d, "注意力网络\n计算历史相关性", (735, 126, 210, 110), 23, bold=True)

    rounded(d, (735, 310, 945, 430), "#FFF1F2", "#FDA4AF")
    multiline(d, "时间衰减\n越近权重越高", (735, 310, 210, 120), 23, bold=True)

    rounded(d, (378, 494, 900, 568), "#FFFFFF", "#CBD5E1")
    multiline(d, "加权兴趣向量  →  MLP 打分  →  Top-K 重排序", (378, 494, 522, 74), 24, bold=True)

    arrow(d, (260, 198), (375, 178), "#2563EB")
    arrow(d, (260, 415), (375, 178), "#F59E0B")
    arrow(d, (505, 242), (505, 310), "#0891B2")
    arrow(d, (635, 370), (735, 180), "#16A34A")
    arrow(d, (840, 236), (840, 310), "#8B5CF6")
    arrow(d, (840, 430), (680, 494), "#E11D48")
    arrow(d, (505, 432), (505, 494), "#0891B2")

    d.text((64, 520), "候选感知：不同候选激活不同历史行为", font=font(18, True), fill="#475569")
    d.text((64, 550), "时间衰减：越近的交互影响越强", font=font(18, True), fill="#475569")
    out = ASSET_DIR / "generated_temporal_din_diagram.png"
    im.save(out)
    return out


if __name__ == "__main__":
    print(ibcf())
    print(temporal_din())
