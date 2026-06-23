"""
MicroLens 推荐服务：双塔召回 + DIN 精排 + 封面可视化。

精排后端（RECOMMEND_RERANK_BACKEND）:
  temporal_din（默认）    优先使用 checkpoints/temporal_din_weights.pt（或 TEMPORAL_DIN_CKPT）；缺失时再尝试 DeepCTR。
  auto                    若存在 deepctr_din_120k.pt（或 DEEPCTR_DIN_CKPT）则用 DeepCTR；否则用内置 TemporalDIN。
  temporal_din    强制使用 checkpoints/temporal_din_weights.pt（或 TEMPORAL_DIN_CKPT）；缺失时再尝试 DeepCTR。
  deepctr_din     强制 DeepCTR；缺失时再尝试 TemporalDIN。

内置 TemporalDIN（recsys/temporal_din.py）：item 融合 id+category+tag+likes/views（标准化）、
序列 position embedding、注意力后用户表征与 target 做 u/t/u-t/u*t 及 last+time_summary 拼接再 MLP；
训练时正负样本 batch 内合并一次 forward，含梯度裁剪与 weight decay，按 val NDCG@10 恢复 best。

项目根目录执行:
  pip install -r requirements-deploy.txt
  pip install deepctr-torch   # 仅在使用 DeepCTR 精排时需要
  uvicorn deploy.app:app --host 0.0.0.0 --port 8000

环境变量:
  VIDEO_REC_ROOT          项目根（默认自动推断）
  COVERS_DIR              封面目录
  TWO_TOWER_CKPT          双塔权重
  RECOMMEND_RERANK_BACKEND  auto | temporal_din | deepctr_din
  DEEPCTR_DIN_CKPT        DeepCTR 权重路径
  TEMPORAL_DIN_CKPT       内置 TemporalDIN 权重路径
"""

import os
import sys
from pathlib import Path
from typing import Any, List, Optional

_ROOT = Path(os.environ.get("VIDEO_REC_ROOT", Path(__file__).resolve().parent.parent))
os.chdir(_ROOT)
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from deploy.cover_resolver import CoverResolver
from deploy.item_detail_store import MicroLensItemDetailStore
from deploy.recommend_engine import RecommendEngine
from recsys.config import TrainConfig

_DEFAULT_CANDIDATE_DIRS = (
    _ROOT / "dataset" / "MicroLens-100k_covers",
    _ROOT / "dataset" / "covers",
)


def _resolve_covers_dir() -> Optional[Path]:
    env = os.environ.get("COVERS_DIR", "").strip()
    if env:
        p = Path(env)
        return p if p.is_dir() else None
    for p in _DEFAULT_CANDIDATE_DIRS:
        if p.is_dir():
            return p
    return None


covers_dir = _resolve_covers_dir()
resolver = CoverResolver(covers_dir)
cfg = TrainConfig()
detail_store = MicroLensItemDetailStore(cfg.dataset_dir)
engine: Optional[RecommendEngine] = None

app = FastAPI(title="MicroLens Rec Demo", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if covers_dir is not None:
    app.mount("/assets/covers", StaticFiles(directory=str(covers_dir)), name="covers")

static_dir = Path(__file__).resolve().parent / "static"
if static_dir.is_dir():
    app.mount("/ui", StaticFiles(directory=str(static_dir)), name="ui")


@app.on_event("startup")
def _startup() -> None:
    global engine
    engine = RecommendEngine(cfg)


def _enrich(cards: Any, scores: Optional[List[float]]):
    out = []
    for i, c in enumerate(cards):
        d = {
            "raw_item_id": c.raw_item_id,
            "title": c.title,
            "internal_item_id": c.internal_item_id,
            "cover_url": resolver.asset_url(c.raw_item_id),
        }
        if scores is not None and i < len(scores):
            d["score"] = scores[i]
        out.append(d)
    return out


@app.get("/")
def root_page():
    index = static_dir / "index.html"
    if index.is_file():
        return FileResponse(index)
    return {"message": "place deploy/static/index.html", "api": "/docs"}


@app.get("/api/health")
def health():
    er = engine.rerank_backend_label() if engine else "none"
    tt_ckpt = str(engine.two_tower_ckpt_path) if engine else None
    pref = getattr(engine, "rerank_backend_pref", None) if engine else None
    active = getattr(engine, "active_rerank_ckpt", None) if engine else None
    d_ckpt = getattr(engine, "deepctr_din_ckpt_path", None) if engine else None
    t_ckpt = getattr(engine, "temporal_din_ckpt_path", None) if engine else None
    return {
        "ok": True,
        "covers": resolver.stats(),
        "covers_dir": str(covers_dir) if covers_dir else None,
        "two_tower_ckpt": tt_ckpt,
        "has_reranker": engine.has_reranker if engine else False,
        "rerank_backend": er,
        "rerank_backend_pref": pref,
        "active_rerank_ckpt": active,
        "deepctr_din_ckpt_available": d_ckpt,
        "temporal_din_ckpt_available": t_ckpt,
        "din_max_len": engine._din_max_len if engine else None,
        "recall_source": "two_tower",
        "temporal_din_fusion_alpha": getattr(engine, "temporal_din_fusion_alpha", None) if engine else None,
        "dataset_dir": str(cfg.dataset_dir),
    }


@app.get("/api/item/{raw_item_id}/detail")
def item_detail(raw_item_id: int):
    """合并 comment_en / likes_views / tags_to_summary（及 title_en 缓存）；标题优先语料库 embedding。"""
    data = detail_store.get(raw_item_id)
    if engine is not None:
        idx = engine.corpus.item2idx.get(int(raw_item_id))
        if idx is not None:
            t = engine.corpus.item_feat.get(idx, {}).get("title")
            if t:
                data["title"] = str(t)
    cu = resolver.asset_url(int(raw_item_id))
    if cu:
        data["cover_url"] = cu
    return data


@app.get("/api/users/random")
def random_users(n: int = Query(15, ge=1, le=100)):
    if engine is None:
        raise HTTPException(503, "engine not ready")
    return {"user_ids": engine.random_raw_user_ids(n)}


@app.get("/api/user/{raw_user_id}/history")
def user_history(raw_user_id: int, max_items: int = Query(24, ge=1, le=200)):
    if engine is None:
        raise HTTPException(503, "engine not ready")
    try:
        uid, cards = engine.user_history_cards(raw_user_id, max_items=max_items)
    except KeyError as e:
        raise HTTPException(404, str(e)) from e
    return {
        "internal_user_id": uid,
        "raw_user_id": raw_user_id,
        "items": _enrich(cards, None),
    }


@app.get("/api/recommend")
def recommend(
    user_id: int = Query(..., description="MicroLens raw user id"),
    topk: int = Query(10, ge=1, le=50),
    recall_topn: Optional[int] = Query(default=None, ge=50, le=5000),
    use_rerank: bool = Query(True),
    use_fused_recall: Optional[bool] = Query(
        default=None,
        description="已废弃：在线召回固定为 Two-Tower，传参无效",
    ),
):
    if engine is None:
        raise HTTPException(503, "engine not ready")
    try:
        cards, scores = engine.recommend(
            user_id,
            topk=topk,
            recall_topn=recall_topn,
            use_rerank=use_rerank,
            use_fused_recall=use_fused_recall,
        )
    except KeyError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {
        "user_id": user_id,
        "topk": topk,
        "recall_source": "two_tower",
        "use_fused_recall": False,
        "items": _enrich(cards, scores),
    }
