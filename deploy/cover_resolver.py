"""将 MicroLens 原始 item_id 映射到解压后的封面相对路径（用于静态挂载 URL）。"""

from __future__ import annotations

from pathlib import Path


class CoverResolver:
    def __init__(self, covers_root: Path | None):
        self.root = Path(covers_root) if covers_root else None
        self.by_raw_id: dict[int, str] = {}
        if self.root and self.root.is_dir():
            exts = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
            for p in self.root.rglob("*"):
                if not p.is_file() or p.suffix.lower() not in exts:
                    continue
                try:
                    iid = int(p.stem)
                except ValueError:
                    continue
                rel = p.relative_to(self.root).as_posix()
                self.by_raw_id[iid] = rel

    def has_covers(self) -> bool:
        return bool(self.by_raw_id)

    def asset_url(self, raw_item_id: int) -> str | None:
        rel = self.by_raw_id.get(int(raw_item_id))
        if not rel:
            return None
        return f"/assets/covers/{rel}"

    def stats(self) -> dict:
        return {"covers_root": str(self.root) if self.root else None, "n_indexed": len(self.by_raw_id)}
