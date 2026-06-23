# video_rec

基于历史交互的视频推荐系统。项目以 MicroLens 数据为主要实验数据，核心流程为 **Two-Tower 召回 + Temporal-DIN 精排**，并提供训练、评估和 FastAPI 推荐演示服务。

## 项目功能

- 使用用户历史交互序列预测下一次可能感兴趣的视频。
- 使用 Two-Tower / DSSM 学习用户向量和视频向量，完成候选召回。
- 使用 Temporal-DIN 融合视频 ID、类别、标签、点赞量、播放量、位置和时间信息进行精排。
- 提供 IBCF 基线、离线评估、Faiss 索引构建和 Web 推荐演示接口。

## 目录结构

```text
video_rec/
├── dataset/                 # 数据集文件
├── deploy/                  # FastAPI 服务与前端页面
├── recsys/                  # 推荐系统核心代码
├── scripts/                 # 训练、评估、实验脚本
├── README.md
├── requirements.txt
└── requirements-deploy.txt
```

## 环境准备

```powershell
cd D:\code\pytorch\video_rec
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

如需构建 Faiss 向量索引：

```powershell
pip install faiss-cpu
```

## 数据说明

默认读取 `dataset/` 目录下的 MicroLens 数据，主要文件包括：

```text
dataset/
├── MicroLens-100k_pairs.csv
├── MicroLens-100k_title_en.csv
├── MicroLens-100k_likes_and_views.txt
├── tags_to_summary.csv
└── MicroLens-100k_covers/
```

## 训练

快速训练 Two-Tower：

```powershell
python scripts/train_two_tower_only.py --quick
```

训练 Temporal-DIN：

```powershell
python scripts/train_temporal_din_only.py --epochs 3
```

运行混合推荐演示：

```powershell
python scripts/demo_hybrid_recommend.py --eval-only --num-users 5
```

## 评估

```powershell
python scripts/evaluate.py --backend hybrid --eval-only --subsample-users 500
python scripts/evaluate.py --backend ibcf --subsample-users 1000
```

## 启动推荐服务

```powershell
pip install -r requirements-deploy.txt
uvicorn deploy.app:app --host 0.0.0.0 --port 8000
```

访问：

```text
http://127.0.0.1:8000
http://127.0.0.1:8000/docs
```

常用接口：

```text
GET /api/health
GET /api/users/random?n=15
GET /api/user/{raw_user_id}/history
GET /api/recommend?user_id={raw_user_id}&topk=10
GET /api/item/{raw_item_id}/detail
```

## GitHub 上传建议

本仓库已保留代码和数据集，并通过 `.gitignore` 忽略缓存、模型权重和运行输出。提交前执行：

```powershell
git status
git add .
git commit -m "clean project for github"
git push
```
