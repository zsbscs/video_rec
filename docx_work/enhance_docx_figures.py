import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
IMG_DIR = ROOT / "enhanced_figures"

FONT = r"C:\Windows\Fonts\msyh.ttc"
BOLD_FONT = r"C:\Windows\Fonts\msyhbd.ttc"


def font(size, bold=False):
    return ImageFont.truetype(BOLD_FONT if bold else FONT, size)


def text_size(draw, text, fnt):
    box = draw.textbbox((0, 0), text, font=fnt)
    return box[2] - box[0], box[3] - box[1]


def wrapped_lines(draw, text, fnt, max_w):
    words = text.split(" ")
    lines = []
    cur = ""
    for word in words:
        cand = word if not cur else cur + " " + word
        if text_size(draw, cand, fnt)[0] <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def center_text(draw, box, text, fnt, fill=(30, 40, 50), max_lines=3):
    x1, y1, x2, y2 = box
    lines = []
    for part in text.split("\n"):
        lines.extend(wrapped_lines(draw, part, fnt, x2 - x1 - 28))
    lines = lines[:max_lines]
    heights = [text_size(draw, line, fnt)[1] for line in lines]
    total_h = sum(heights) + (len(lines) - 1) * 8
    y = y1 + (y2 - y1 - total_h) / 2
    for line, h in zip(lines, heights):
        w, _ = text_size(draw, line, fnt)
        draw.text((x1 + (x2 - x1 - w) / 2, y), line, font=fnt, fill=fill)
        y += h + 8


def rounded_box(draw, box, text, fill, outline, fnt, radius=18, width=3, text_fill=(30, 40, 50)):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)
    center_text(draw, box, text, fnt, text_fill)


def arrow(draw, start, end, fill=(45, 55, 70), width=5):
    draw.line([start, end], fill=fill, width=width)
    sx, sy = start
    ex, ey = end
    import math

    ang = math.atan2(ey - sy, ex - sx)
    head = 18
    spread = 0.55
    pts = [
        end,
        (ex - head * math.cos(ang - spread), ey - head * math.sin(ang - spread)),
        (ex - head * math.cos(ang + spread), ey - head * math.sin(ang + spread)),
    ]
    draw.polygon(pts, fill=fill)


def fig_4_3():
    w, h = 3800, 2260
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    title = "双塔召回模型结构示意图"
    tw, th = text_size(d, title, font(64, True))
    d.text(((w - tw) / 2, 60), title, font=font(64, True), fill=(30, 30, 35))

    user_panel = (180, 220, 1600, 1810)
    item_panel = (2000, 220, 3620, 1810)
    d.rounded_rectangle(user_panel, radius=40, fill=(248, 251, 255), outline=(80, 135, 190), width=5)
    d.rounded_rectangle(item_panel, radius=40, fill=(248, 253, 248), outline=(80, 155, 90), width=5)
    d.text((690, 285), "用户塔 User Tower", font=font(46, True), fill=(38, 88, 150))

    match = (1470, 235, 2130, 375)
    rounded_box(d, match, "向量匹配层\nsim(u,i)=u^T vi", (255, 232, 244), (202, 38, 105), font(32), radius=24, width=4)
    topk = (1470, 490, 2130, 610)
    rounded_box(d, topk, "Top-K 候选视频召回", (255, 246, 207), (205, 142, 20), font(36), radius=22, width=4)
    arrow(d, (1800, 375), (1800, 490), (205, 40, 95), 5)

    y = 1450
    user_layers = [
        ((270, y, 650, y + 140), "用户ID"),
        ((760, y, 1140, y + 140), "历史视频\n序列"),
        ((1245, y, 1625, y + 140), "最近一次\n交互视频"),
        ((270, 1210, 650, 1360), "用户ID\nEmbedding"),
        ((760, 1210, 1140, 1360), "历史序列编码\nGRU / Pooling"),
        ((1245, 1210, 1625, 1360), "最近视频\n特征融合"),
        ((480, 920, 1415, 1050), "特征拼接\n[用户ID表征, 序列表征, 最近视频表征]"),
        ((620, 620, 1250, 750), "用户表征 MLP"),
        ((650, 420, 1220, 555), "用户向量 u\nL2 Normalize"),
    ]
    for box, label in user_layers[:3]:
        rounded_box(d, box, label, (247, 247, 247), (85, 85, 85), font(31), radius=17, width=3)
    for box, label in user_layers[3:6]:
        rounded_box(d, box, label, (230, 241, 255), (67, 120, 190), font(29), radius=17, width=3)
    for box, label in user_layers[6:8]:
        rounded_box(d, box, label, (232, 248, 232), (70, 155, 78), font(31), radius=18, width=3)
    rounded_box(d, user_layers[8][0], user_layers[8][1], (255, 246, 207), (204, 143, 24), font(31), radius=18, width=3)
    for x in [460, 950, 1435]:
        arrow(d, (x, 1210), (x, 1360), (40, 45, 50), 5)
    arrow(d, (460, 1210), (635, 1050), (40, 45, 50), 5)
    arrow(d, (950, 1210), (950, 1050), (40, 45, 50), 5)
    arrow(d, (1435, 1210), (1260, 1050), (40, 45, 50), 5)
    arrow(d, (950, 920), (950, 750), (40, 45, 50), 5)
    arrow(d, (950, 620), (950, 555), (40, 45, 50), 5)
    arrow(d, (1220, 485), (1470, 305), (205, 40, 95), 5)

    item_layers = [
        ((2150, 1450, 2450, 1590), "视频ID"),
        ((2550, 1450, 2850, 1590), "类别ID"),
        ((2950, 1450, 3250, 1590), "标签ID"),
        ((3350, 1450, 3600, 1590), "点赞数\n播放量"),
        ((2150, 1210, 2450, 1360), "视频ID\nEmbedding"),
        ((2550, 1210, 2850, 1360), "类别\nEmbedding"),
        ((2950, 1210, 3250, 1360), "标签\nEmbedding"),
        ((3350, 1210, 3600, 1360), "Linear\nProjection"),
        ((2230, 920, 3500, 1050), "特征拼接\n[视频ID, 类别, 标签, 统计特征]"),
        ((2380, 670, 3340, 800), "视频特征融合 MLP"),
        ((2440, 470, 3280, 600), "物品表征 MLP"),
        ((2550, 285, 3170, 425), "视频向量 vi\nL2 Normalize"),
    ]
    for box, label in item_layers[:4]:
        rounded_box(d, box, label, (247, 247, 247), (85, 85, 85), font(30), radius=17, width=3)
    for box, label in item_layers[4:8]:
        rounded_box(d, box, label, (230, 241, 255), (67, 120, 190), font(29), radius=17, width=3)
    for box, label in item_layers[8:11]:
        rounded_box(d, box, label, (232, 248, 232), (70, 155, 78), font(31), radius=18, width=3)
    rounded_box(d, item_layers[11][0], item_layers[11][1], (255, 246, 207), (204, 143, 24), font(31), radius=18, width=3)
    d.text((2660, 225), "视频塔 Item Tower", font=font(46, True), fill=(38, 88, 150))
    for x in [2300, 2700, 3100, 3475]:
        arrow(d, (x, 1210), (x, 1360), (40, 45, 50), 5)
        arrow(d, (x, 1210), (x, 1050), (40, 45, 50), 5)
    arrow(d, (2865, 920), (2865, 800), (40, 45, 50), 5)
    arrow(d, (2865, 670), (2865, 600), (40, 45, 50), 5)
    arrow(d, (2865, 470), (2865, 425), (40, 45, 50), 5)
    arrow(d, (2550, 355), (2130, 305), (205, 40, 95), 5)

    legend = [
        ("输入特征", (247, 247, 247), (85, 85, 85)),
        ("嵌入/映射层", (230, 241, 255), (67, 120, 190)),
        ("融合/编码层", (232, 248, 232), (70, 155, 78)),
        ("输出向量/结果", (255, 246, 207), (204, 143, 24)),
        ("匹配层", (255, 232, 244), (202, 38, 105)),
    ]
    lx, ly = 650, 1940
    for label, fill, outline in legend:
        d.rounded_rectangle((lx, ly, lx + 70, ly + 38), radius=8, fill=fill, outline=outline, width=2)
        d.text((lx + 90, ly - 4), label, font=font(27), fill=(60, 60, 60))
        lx += 470
    return img


def fig_6_1():
    w, h = 3000, 2200
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    title = "系统分层架构图"
    tw, _ = text_size(d, title, font(60, True))
    d.text(((w - tw) / 2, 70), title, font=font(60, True), fill=(35, 35, 40))
    subtitle = "推荐系统展示层 - 服务层 - 召回层 - 重排层 - 数据层"
    tw, _ = text_size(d, subtitle, font(32))
    d.text(((w - tw) / 2, 150), subtitle, font=font(32), fill=(80, 90, 105))

    layers = [
        ("前端展示层", ["用户选择", "历史序列展示", "推荐卡片", "详情弹窗"], (224, 242, 255), (61, 128, 190)),
        ("FastAPI 服务层", ["接口路由", "参数校验", "结果组装", "异常处理"], (235, 248, 238), (65, 150, 85)),
        ("召回层", ["IBCF 共现召回", "双塔向量召回", "FAISS 近邻检索", "候选合并过滤"], (255, 248, 221), (202, 145, 38)),
        ("重排层", ["Temporal-DIN", "时间差特征", "兴趣演化建模", "Top-K 排序"], (255, 235, 242), (198, 64, 110)),
        ("数据与模型层", ["交互日志", "视频特征", "模型参数", "索引文件"], (241, 240, 255), (105, 95, 180)),
    ]
    top = 310
    box_h = 270
    gap = 75
    for i, (name, items, fill, outline) in enumerate(layers):
        y1 = top + i * (box_h + gap)
        y2 = y1 + box_h
        d.rounded_rectangle((260, y1, 2740, y2), radius=28, fill=fill, outline=outline, width=5)
        d.text((340, y1 + 40), name, font=font(42, True), fill=(35, 55, 75))
        x = 820
        for item in items:
            rounded_box(d, (x, y1 + 75, x + 420, y1 + 195), item, "white", outline, font(30), radius=18, width=3)
            x += 460
        if i < len(layers) - 1:
            arrow(d, (1500, y2 + 6), (1500, y2 + gap - 10), (80, 95, 120), 5)

    side_notes = [
        ((120, 405), "HTTP / JSON"),
        ((120, 1085), "候选集"),
        ((120, 1430), "重排分数"),
        ((120, 1775), "离线训练"),
    ]
    for pos, label in side_notes:
        d.text(pos, label, font=font(28), fill=(95, 105, 120))
    return img


def fig_6_2():
    w, h = 3600, 2120
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    title = "实时推荐请求时序图"
    tw, _ = text_size(d, title, font(56, True))
    d.text(((w - tw) / 2, 55), title, font=font(56, True), fill=(35, 35, 40))

    actors = [
        ("前端用户界面", 280),
        ("FastAPI 接口层", 1080),
        ("Redis / 内存\n用户行为存储", 1880),
        ("召回引擎\n双塔 + FAISS", 2680),
        ("重排引擎\nTemporal-DIN", 3300),
    ]
    top, bottom = 190, 1900
    for label, x in actors:
        rounded_box(d, (x - 190, top, x + 190, top + 120), label, (226, 244, 255), (70, 145, 220), font(29), radius=4, width=3)
        d.line((x, top + 120, x, bottom), fill=(90, 150, 230), width=4)
        rounded_box(d, (x - 190, bottom, x + 190, bottom + 120), label, (226, 244, 255), (70, 145, 220), font(29), radius=4, width=3)

    def msg(y, x1, x2, text, dashed=False):
        color = (40, 45, 55)
        if dashed:
            import math

            dx = 1 if x2 >= x1 else -1
            cur = x1
            seg = 24
            while (cur - x2) * dx < 0:
                nxt = cur + dx * seg
                if (nxt - x2) * dx > 0:
                    nxt = x2
                d.line((cur, y, nxt, y), fill=color, width=3)
                cur += dx * seg * 2
            arrow(d, (x2 - dx * 28, y), (x2, y), color, 3)
        else:
            arrow(d, (x1, y), (x2, y), color, 4)
        d.text(((x1 + x2) / 2 - text_size(d, text, font(27))[0] / 2, y - 42), text, font=font(27), fill=color)

    msg(440, 280, 1080, "GET /api/recommend(user_id, rerank=true)")
    msg(565, 1080, 1880, "获取用户历史点击 / 观看序列")
    msg(690, 1880, 1080, "返回视频ID交互列表", dashed=True)
    msg(815, 1080, 2680, "传入用户序列，发起向量检索")
    d.text((2450, 900), "生成用户Embedding + FAISS近邻搜索", font=font(27), fill=(40, 45, 55))
    msg(1065, 2680, 1080, "返回Top-N候选集（ID + 召回分数）", dashed=True)
    d.rounded_rectangle((1130, 1125, 1735, 1215), radius=0, fill=(246, 246, 246), outline=(150, 150, 150), width=2)
    d.text((1190, 1150), "可选重排逻辑（rerank=true）", font=font(25), fill=(75, 75, 75))
    d.rectangle((1080, 1080, 3420, 1605), fill=(245, 245, 245), outline=None)
    msg(1320, 1080, 3300, "传入候选集 + 用户历史序列")
    d.text((3135, 1405), "兴趣演化建模 + 预估点击率", font=font(27), fill=(40, 45, 55))
    msg(1570, 3300, 1080, "返回Temporal-DIN排序分数", dashed=True)
    d.text((880, 1680), "分数融合 + 截断Top-K最终结果", font=font(27), fill=(40, 45, 55))
    msg(1840, 1080, 280, "返回JSON（视频详情 + 排序分数）", dashed=True)
    return img


def main():
    IMG_DIR.mkdir(exist_ok=True)
    paths = [
        IMG_DIR / "图4-3_双塔模型示例图_高清.png",
        IMG_DIR / "图6-1_系统分层架构图_高清.png",
        IMG_DIR / "图6-2_实时推荐请求时序图_高清.png",
    ]
    fig_4_3().save(paths[0])
    fig_6_1().save(paths[1])
    fig_6_2().save(paths[2])
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
