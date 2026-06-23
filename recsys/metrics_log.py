from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from recsys.config import TrainConfig


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    return obj


def config_snapshot(cfg: TrainConfig) -> dict[str, Any]:
    return _json_safe(asdict(cfg))


def log_metrics_stage(
    cfg: TrainConfig,
    *,
    pipeline: str,
    stage: str,
    metrics: dict[str, float],
    eval_context: dict[str, Any] | None = None,
) -> Path | None:
    """追加一行 JSON 到 ``output_dir / metrics_stages_filename``。"""
    if not cfg.log_metrics_stages:
        return None
    name = cfg.metrics_stages_filename
    path = cfg.output_dir / name
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "pipeline": pipeline,
        "stage": stage,
        "metrics": metrics,
        "eval_context": eval_context or {},
        "config": config_snapshot(cfg),
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"[metrics_log] stage={stage} -> {path}", flush=True)
    return path
