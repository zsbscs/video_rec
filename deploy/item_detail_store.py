"""聚合 MicroLens-100k 侧信息：点赞/播放量、类目摘要、英文评论（按需抽样）。"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path


class MicroLensItemDetailStore:
    def __init__(
        self,
        dataset_dir: Path,
        *,
        max_comments_per_item: int = 40,
        encoding: str = "utf-8",
    ):
        self.dataset_dir = Path(dataset_dir)
        self.max_comments = max_comments_per_item
        self._likes_views: dict[int, dict[str, int]] = {}
        self._category: dict[int, str] = {}
        self._titles: dict[int, str] = {}
        self._comments: dict[int, list[str]] = defaultdict(list)
        self._loaded = False
        self._encoding = encoding

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._load_likes_views()
        self._load_tags_summary()
        self._load_titles()
        self._load_comments()
        self._loaded = True

    def _load_likes_views(self) -> None:
        path = self.dataset_dir / "MicroLens-100k_likes_and_views.txt"
        if not path.is_file():
            return
        with path.open("r", encoding=self._encoding, errors="replace") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                try:
                    iid = int(parts[0])
                    likes = int(parts[1])
                    views = int(parts[2])
                except ValueError:
                    continue
                self._likes_views[iid] = {"likes": likes, "views": views}

    def _load_tags_summary(self) -> None:
        path = self.dataset_dir / "tags_to_summary.csv"
        if not path.is_file():
            return
        with path.open("r", encoding=self._encoding, errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line or "," not in line:
                    continue
                iid_s, _, rest = line.partition(",")
                try:
                    iid = int(iid_s.strip())
                except ValueError:
                    continue
                self._category[iid] = rest.strip()

    def _load_titles(self) -> None:
        path = self.dataset_dir / "MicroLens-100k_title_en.csv"
        if not path.is_file():
            return
        with path.open("r", encoding=self._encoding, errors="replace") as f:
            for line in f:
                line = line.rstrip("\n\r")
                if not line:
                    continue
                iid_s, sep, title = line.partition(",")
                if not sep:
                    continue
                try:
                    iid = int(iid_s.strip())
                except ValueError:
                    continue
                self._titles[iid] = title.lstrip()

    def _load_comments(self) -> None:
        path = self.dataset_dir / "MicroLens-100k_comment_en.txt"
        if not path.is_file():
            return
        mx = self.max_comments
        with path.open("r", encoding=self._encoding, errors="replace") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                try:
                    video_id = int(parts[1])
                except ValueError:
                    continue
                text = parts[2].strip()
                if not text:
                    continue
                bucket = self._comments[video_id]
                if len(bucket) >= mx:
                    continue
                bucket.append(text)

    def get(self, raw_item_id: int) -> dict:
        self.ensure_loaded()
        iid = int(raw_item_id)
        lv = self._likes_views.get(iid)
        out = {
            "raw_item_id": iid,
            "title": self._titles.get(iid, ""),
            "category_summary": self._category.get(iid, ""),
            "likes": lv["likes"] if lv else None,
            "views": lv["views"] if lv else None,
            "comments_en": list(self._comments.get(iid, [])),
            "comment_count_shown": len(self._comments.get(iid, [])),
            "notes": "comments capped per video for performance",
        }
        return out
