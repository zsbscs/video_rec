const C = {
  ink: "#12314D",
  muted: "#5B6B7E",
  light: "#F3F7FA",
  panel: "#FFFFFF",
  blue: "#165C91",
  deepBlue: "#0B2F4A",
  paleBlue: "#E8F1F7",
  gold: "#C9A64A",
  cyan: "#0B8DA8",
  green: "#16A34A",
  amber: "#C58A14",
  rose: "#E11D48",
  line: "#D5E1EA",
};

const img = (name) => `D:/code/pytorch/video_rec/${name}`;
const CSU_LOGO = img(".codex-presentations/manual-20260526-video-rec/assets/csu/csu-emblem.png");

async function csuBrand(slide, ctx, x, y, size, dark = false) {
  await ctx.addImage(slide, { path: CSU_LOGO, x, y, w: size, h: size, fit: "contain" });
  ctx.addText(slide, {
    text: "中南大学",
    x: x + size + 12,
    y: y + 2,
    w: 150,
    h: 26,
    fontSize: 22,
    color: dark ? "#FFFFFF" : C.blue,
    bold: true,
    typeface: "Microsoft YaHei",
  });
  ctx.addText(slide, {
    text: "CENTRAL SOUTH UNIVERSITY",
    x: x + size + 12,
    y: y + 31,
    w: 220,
    h: 18,
    fontSize: 9.5,
    color: dark ? "#DCEBFA" : C.muted,
    bold: true,
    typeface: "Aptos",
  });
}

async function bg(slide, ctx, title, kicker = "毕业设计答辩") {
  ctx.addShape(slide, { x: 0, y: 0, w: ctx.W, h: ctx.H, fill: C.light });
  ctx.addShape(slide, { x: 0, y: 0, w: ctx.W, h: 12, fill: C.blue });
  ctx.addShape(slide, { x: 0, y: ctx.H - 18, w: ctx.W, h: 18, fill: C.deepBlue });
  ctx.addShape(slide, { x: 0, y: 12, w: 34, h: ctx.H - 30, fill: C.blue });
  ctx.addShape(slide, { x: 34, y: 12, w: 4, h: ctx.H - 30, fill: C.gold });
  await csuBrand(slide, ctx, 64, 24, 42);
  ctx.addText(slide, {
    text: kicker,
    x: 314,
    y: 32,
    w: 520,
    h: 24,
    fontSize: 15,
    color: C.blue,
    bold: true,
    typeface: "Microsoft YaHei",
  });
  ctx.addText(slide, {
    text: title,
    x: 64,
    y: 72,
    w: 900,
    h: 60,
    fontSize: 32,
    color: C.ink,
    bold: true,
    typeface: "Microsoft YaHei",
  });
  ctx.addText(slide, {
    text: String(ctx.slideNumber).padStart(2, "0"),
    x: 1148,
    y: 38,
    w: 64,
    h: 32,
    fontSize: 18,
    color: C.blue,
    bold: true,
    align: "right",
    typeface: "Aptos",
  });
  ctx.addText(slide, {
    text: "中南大学计算机学院 · 本科毕业设计答辩",
    x: 64,
    y: 700,
    w: 600,
    h: 18,
    fontSize: 11,
    color: "#DCEBFA",
    typeface: "Microsoft YaHei",
  });
}

function text(ctx, slide, t, x, y, w, h, size = 22, color = C.ink, bold = false, align = "left") {
  return ctx.addText(slide, {
    text: t,
    x,
    y,
    w,
    h,
    fontSize: size,
    color,
    bold,
    align,
    typeface: "Microsoft YaHei",
    insets: { left: 8, right: 8, top: 4, bottom: 4 },
  });
}

function box(ctx, slide, t, x, y, w, h, fill = C.panel, stroke = C.line, size = 20, color = C.ink) {
  ctx.addShape(slide, { x, y, w, h, fill, line: { fill: stroke, width: 1.2 } });
  text(ctx, slide, t, x + 14, y + 14, w - 28, h - 24, size, color, true, "center");
}

function bulletList(ctx, slide, items, x, y, w, gap = 48, size = 22) {
  items.forEach((item, i) => {
    const yy = y + i * gap;
    ctx.addShape(slide, { x, y: yy + 9, w: 10, h: 10, fill: C.blue, line: { fill: C.blue, width: 0 } });
    text(ctx, slide, item, x + 24, yy, w - 24, 36, size, C.ink, false);
  });
}

function metric(ctx, slide, label, value, note, x, y, w, color = C.blue) {
  ctx.addShape(slide, { x, y, w, h: 132, fill: C.panel, line: { fill: C.line, width: 1 } });
  ctx.addShape(slide, { x, y, w: 6, h: 132, fill: color, line: { fill: color, width: 0 } });
  text(ctx, slide, label, x + 20, y + 18, w - 40, 28, 17, C.muted, true);
  text(ctx, slide, value, x + 20, y + 48, w - 40, 46, 34, color, true);
  text(ctx, slide, note, x + 20, y + 98, w - 40, 28, 15, C.muted);
}

function bars(ctx, slide, rows, x, y, w, max, color) {
  rows.forEach((r, i) => {
    const yy = y + i * 48;
    text(ctx, slide, r.name, x, yy - 2, 145, 28, 17, C.ink, true);
    ctx.addShape(slide, { x: x + 150, y: yy + 5, w, h: 18, fill: "#E9EEF7", line: { fill: "#E9EEF7", width: 0 } });
    ctx.addShape(slide, { x: x + 150, y: yy + 5, w: (r.value / max) * w, h: 18, fill: r.color || color, line: { fill: r.color || color, width: 0 } });
    text(ctx, slide, r.value.toFixed(4), x + 165 + w, yy - 2, 90, 28, 17, C.muted, true);
  });
}

async function addImage(ctx, slide, path, x, y, w, h, fit = "contain") {
  await ctx.addImage(slide, { path, x, y, w, h, fit });
}

export async function makeSlide(presentation, ctx, n) {
  const slide = presentation.slides.add();
  if (n === 1) {
    ctx.addShape(slide, { x: 0, y: 0, w: ctx.W, h: ctx.H, fill: C.deepBlue });
    ctx.addShape(slide, { x: 0, y: 0, w: 650, h: ctx.H, fill: C.blue });
    ctx.addShape(slide, { x: 650, y: 0, w: 8, h: ctx.H, fill: C.gold });
    ctx.addShape(slide, { x: 78, y: 52, w: 76, h: 76, fill: "#FFFFFF", line: { fill: "#FFFFFF", width: 0 } });
    await csuBrand(slide, ctx, 88, 62, 62, true);
    text(ctx, slide, "基于历史交互的视频推荐算法的设计与应用", 92, 158, 560, 168, 40, "#FFFFFF", true);
    text(ctx, slide, "毕业设计答辩", 96, 334, 260, 42, 25, "#EAF4FC", true);
    text(ctx, slide, "学生：曾帅    指导教师：郁松\n计算机学院 · 软件工程2201班\n2026年6月", 96, 506, 560, 96, 22, "#E0F2FE");
    metric(ctx, slide, "系统主线", "召回 + 排序", "IBCF / Two-Tower / Temporal-DIN", 805, 390, 330, C.cyan);
  } else if (n === 2) {
    await bg(slide, ctx, "汇报结构");
    ["研究背景与目标", "数据与特征工程", "推荐算法设计", "实验结果分析", "系统实现与展示", "总结与展望"].forEach((t, i) => {
      const x = 108 + (i % 3) * 360;
      const y = 170 + Math.floor(i / 3) * 185;
      ctx.addShape(slide, { x, y, w: 270, h: 118, fill: C.panel, line: { fill: C.line, width: 1 } });
      text(ctx, slide, `0${i + 1}`, x + 24, y + 18, 55, 32, 22, C.blue, true);
      text(ctx, slide, t, x + 24, y + 58, 218, 38, 24, C.ink, true);
    });
  } else if (n === 3) {
    await bg(slide, ctx, "短视频推荐的核心问题：从行为序列中捕捉兴趣变化");
    metric(ctx, slide, "内容侧", "海量候选", "视频更新快、长尾明显", 78, 178, 300, C.blue);
    metric(ctx, slide, "用户侧", "隐式反馈", "观看、点击、点赞、跳过", 450, 178, 300, C.green);
    metric(ctx, slide, "模型侧", "实时匹配", "先召回，再精排", 822, 178, 300, C.amber);
    bulletList(ctx, slide, [
      "目标：利用用户历史交互与视频特征，构建完整的视频推荐流程。",
      "难点：数据稀疏、兴趣漂移、候选规模大、排序需兼顾准确率与效率。",
      "路线：以 ItemCF 为稳定基线，引入 Two-Tower 召回与 Temporal-DIN 精排。",
    ], 136, 420, 980, 54, 23);
  } else if (n === 4) {
    await bg(slide, ctx, "总体方案：多路召回覆盖候选，序列精排提升相关性");
    await addImage(ctx, slide, img("outputs/hybrid_recommendation_pipeline.png"), 70, 145, 1140, 500);
    text(ctx, slide, "从用户历史序列出发，经 IBCF 与双塔召回生成候选，再用 Temporal-DIN 对候选进行重排输出 Top-K。", 100, 650, 1080, 36, 20, C.muted, false, "center");
  } else if (n === 5) {
    await bg(slide, ctx, "数据与特征工程：把原始交互整理成可学习的序列样本");
    box(ctx, slide, "用户ID\n视频ID\n标签/类别", 80, 178, 210, 112, "#EEF6FF", C.blue);
    box(ctx, slide, "按时间排序\n构造历史序列", 355, 178, 220, 112, "#ECFDF5", C.green);
    box(ctx, slide, "负样本采样\n随机/热门/困难", 640, 178, 220, 112, "#FFF7ED", C.amber);
    box(ctx, slide, "训练/验证/测试\n按时间划分", 925, 178, 220, 112, "#FFF1F2", C.rose);
    text(ctx, slide, "→", 305, 207, 42, 40, 34, C.muted, true, "center");
    text(ctx, slide, "→", 590, 207, 42, 40, 34, C.muted, true, "center");
    text(ctx, slide, "→", 875, 207, 42, 40, 34, C.muted, true, "center");
    bulletList(ctx, slide, [
      "MicroLens 数据包含用户交互、标题、标签、点赞数、播放量与封面。",
      "离散特征进入 Embedding，连续特征做对数变换与归一化。",
      "每个样本围绕“历史行为 - 候选视频 - 反馈标签”生成。",
    ], 132, 408, 980, 54, 23);
  } else if (n === 6) {
    await bg(slide, ctx, "IBCF：稳定、可解释的召回基线");
    await addImage(ctx, slide, img(".codex-presentations/manual-20260526-video-rec/assets/generated_ibcf_diagram.png"), 68, 142, 585, 430);
    text(ctx, slide, "方法要点", 690, 160, 250, 36, 26, C.ink, true);
    bulletList(ctx, slide, [
      "根据用户共同观看关系构造视频共现矩阵。",
      "使用余弦归一化降低热门视频的共现偏置。",
      "在线阶段只需查相似视频表，推荐解释性强。",
      "局限：对新视频与兴趣漂移刻画不足。",
    ], 690, 222, 470, 58, 22);
  } else if (n === 7) {
    await bg(slide, ctx, "Two-Tower 召回：把用户与视频映射到同一向量空间");
    await addImage(ctx, slide, img("outputs/two_tower_model_diagram_cn.png"), 70, 140, 760, 470);
    metric(ctx, slide, "用户塔", "ID + 序列", "长期偏好与近期兴趣融合", 875, 165, 285, C.blue);
    metric(ctx, slide, "物品塔", "ID + 内容", "类别、标签、热度特征", 875, 325, 285, C.green);
    metric(ctx, slide, "检索", "FAISS Top-K", "加速候选召回", 875, 485, 285, C.amber);
  } else if (n === 8) {
    await bg(slide, ctx, "Temporal-DIN：候选感知注意力 + 时间衰减");
    await addImage(ctx, slide, img(".codex-presentations/manual-20260526-video-rec/assets/generated_temporal_din_diagram.png"), 60, 145, 710, 442);
    text(ctx, slide, "核心思想", 820, 160, 260, 36, 26, C.ink, true);
    bulletList(ctx, slide, [
      "不同候选视频会激活不同历史行为。",
      "注意力权重表示历史视频与候选视频的相关程度。",
      "加入时间间隔，削弱过早行为对当前兴趣的影响。",
      "最终对召回候选进行二分类打分并重排。",
    ], 820, 220, 390, 58, 21);
  } else if (n === 9) {
    await bg(slide, ctx, "实验设置：统一数据切分与评价口径");
    metric(ctx, slide, "Top-K", "10", "最终推荐列表长度", 92, 178, 260, C.blue);
    metric(ctx, slide, "Recall TopN", "500", "召回候选规模", 390, 178, 260, C.green);
    metric(ctx, slide, "测试用户", "2000", "离线评估样本", 688, 178, 260, C.amber);
    metric(ctx, slide, "设备", "CUDA", "GPU 训练与评估", 986, 178, 210, C.rose);
    bulletList(ctx, slide, [
      "指标：Recall@K 衡量召回覆盖，HR@10 衡量命中，NDCG@10 衡量排序位置。",
      "对比层次：召回层、共享候选排序层、端到端全链路因子实验。",
      "工程环境：Python、PyTorch、NumPy/Pandas/Scikit-learn、FAISS、FastAPI。",
    ], 126, 430, 1020, 54, 22);
  } else if (n === 10) {
    await bg(slide, ctx, "召回层结果：Two-Tower 在全局候选覆盖上明显优于 IBCF");
    await addImage(ctx, slide, img("outputs/paper_figures/fig6_recall_at_k.png"), 80, 145, 675, 470);
    metric(ctx, slide, "Recall@500", "0.4220", "Two-Tower", 825, 172, 270, C.blue);
    metric(ctx, slide, "Recall@500", "0.2340", "IBCF", 825, 332, 270, C.amber);
    text(ctx, slide, "结论：学习式召回能覆盖更多真实目标，但 Recall@500 仍只有约 42%，候选生成成为端到端效果上限。", 780, 525, 385, 90, 21, C.ink, true);
  } else if (n === 11) {
    await bg(slide, ctx, "排序层结果：Temporal-DIN 在共享候选池中取得最高 HR 与 NDCG");
    text(ctx, slide, "HR@10", 95, 150, 140, 32, 24, C.ink, true);
    bars(ctx, slide, [
      { name: "IBCF", value: 0.0150, color: C.amber },
      { name: "Two-Tower", value: 0.0565, color: C.blue },
      { name: "Fusion", value: 0.0345, color: C.green },
      { name: "Temporal-DIN", value: 0.0720, color: C.rose },
    ], 95, 205, 510, 0.08, C.blue);
    text(ctx, slide, "NDCG@10", 95, 430, 160, 32, 24, C.ink, true);
    bars(ctx, slide, [
      { name: "Two-Tower", value: 0.0265, color: C.blue },
      { name: "Temporal-DIN", value: 0.0374, color: C.rose },
    ], 95, 485, 510, 0.04, C.rose);
    metric(ctx, slide, "NDCG 提升", "+41.1%", "Temporal-DIN 相比 Two-Tower", 860, 220, 280, C.rose);
    text(ctx, slide, "注意力机制能更细粒度地利用历史序列；但排序收益依赖候选池质量，召回没有覆盖的目标无法被精排补救。", 790, 405, 410, 95, 22, C.ink, true);
  } else if (n === 12) {
    await bg(slide, ctx, "端到端分析：保留检索序先验的融合精排更稳");
    bars(ctx, slide, [
      { name: "TT-only", value: 0.0565, color: C.blue },
      { name: "TT→DIN", value: 0.0405, color: C.amber },
      { name: "TT+DIN 融合", value: 0.0635, color: C.green },
    ], 110, 175, 560, 0.07, C.green);
    metric(ctx, slide, "最佳端到端 HR@10", "0.0635", "TT + DIN 融合，alpha=0.3", 820, 160, 300, C.green);
    metric(ctx, slide, "最佳条件 NDCG@10", "0.0709", "仅在召回命中用户上统计", 820, 330, 300, C.blue);
    text(ctx, slide, "解释：直接用 DIN 替代检索序会降低效果，说明全局相似性先验仍然重要；融合策略在候选多样性与排序判别之间取得更好平衡。", 135, 550, 1000, 64, 22, C.ink, true);
  } else if (n === 13) {
    await bg(slide, ctx, "系统实现：离线模型训练与在线推荐服务闭环");
    box(ctx, slide, "离线训练\n数据处理 / 模型训练 / FAISS索引", 82, 178, 305, 130, "#EEF6FF", C.blue);
    box(ctx, slide, "服务接口\nFastAPI 推荐 / 历史 / 视频详情", 488, 178, 305, 130, "#ECFDF5", C.green);
    box(ctx, slide, "前端展示\n封面 / 标题 / 推荐分数", 894, 178, 305, 130, "#FFF7ED", C.amber);
    text(ctx, slide, "→", 412, 220, 48, 42, 36, C.muted, true, "center");
    text(ctx, slide, "→", 818, 220, 48, 42, 36, C.muted, true, "center");
    bulletList(ctx, slide, [
      "用户可以查看历史观看记录、视频详情与个性化推荐结果。",
      "系统将离线指标转化为可观察的推荐质量，验证算法应用可行性。",
      "工程链路覆盖数据、模型、检索、接口和展示，形成完整应用原型。",
    ], 130, 430, 1000, 54, 23);
  } else if (n === 14) {
    await bg(slide, ctx, "总结与展望");
    text(ctx, slide, "已完成工作", 95, 165, 250, 36, 26, C.ink, true);
    bulletList(ctx, slide, [
      "完成 MicroLens 数据预处理、序列构建与负样本生成。",
      "实现 IBCF、Two-Tower、Temporal-DIN 及融合排序流程。",
      "用 FAISS 与 FastAPI 搭建可演示的视频推荐应用原型。",
    ], 110, 225, 500, 54, 22);
    text(ctx, slide, "后续方向", 720, 165, 250, 36, 26, C.ink, true);
    bulletList(ctx, slide, [
      "提升召回覆盖率，引入多兴趣建模与更强负采样策略。",
      "增加视频多模态特征，如封面图、标题文本与音频信息。",
      "完善在线反馈闭环，支持 A/B 测试与实时兴趣更新。",
    ], 735, 225, 470, 54, 22);
    text(ctx, slide, "谢谢各位老师，请批评指正", 305, 610, 670, 54, 34, C.blue, true, "center");
  }
  return slide;
}
