"""Persistent Knowledge Synthesis Vault for video study notes and cross-video review."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

from utils import slugify


class KnowledgeVault:
    """Manages structured Markdown study notes and topic indices across learned videos."""

    def __init__(self, base_dir: Path) -> None:
        self.vault_dir = base_dir / "knowledge_vault"
        self.notes_dir = self.vault_dir / "notes"
        self.index_path = self.vault_dir / "vault_index.json"
        self.notes_dir.mkdir(parents=True, exist_ok=True)

    def _load_index(self) -> list[dict[str, Any]]:
        if not self.index_path.exists():
            return []
        try:
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        except Exception:
            return []

    def _save_index(self, entries: list[dict[str, Any]]) -> None:
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(
            json.dumps(entries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def save_note(
        self,
        title: str,
        video_url: str,
        markdown_content: str,
        topic_tags: list[str] | None = None,
        summary: str = "",
        video_key: str = "",
    ) -> dict[str, Any]:
        """Saves or updates a structured video study note in the knowledge vault."""
        now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        date_prefix = dt.datetime.now().strftime("%Y%m%d")
        key_seed = video_key or video_url or title
        note_id = f"note_{hashlib.md5(key_seed.encode('utf-8')).hexdigest()[:10]}"
        tags = [t.strip() for t in (topic_tags or []) if t.strip()]

        entries = self._load_index()
        existing = next((e for e in entries if e.get("note_id") == note_id), None)

        if existing and Path(existing.get("file_path", "")).exists():
            note_path = Path(existing["file_path"])
        else:
            fname = f"{date_prefix}_{slugify(title, 42)}_{note_id[-6:]}.md"
            note_path = self.notes_dir / fname

        frontmatter_lines = [
            "---",
            f'note_id: "{note_id}"',
            f'title: "{title.replace(chr(34), chr(39))}"',
            f'video_url: "{video_url}"',
            f'video_key: "{video_key}"',
            f"tags: {json.dumps(tags, ensure_ascii=False)}",
            f'updated_at: "{now}"',
            "---",
            "",
        ]
        full_doc = "\n".join(frontmatter_lines) + markdown_content.strip() + "\n"
        note_path.write_text(full_doc, encoding="utf-8")

        record = {
            "note_id": note_id,
            "title": title,
            "video_url": video_url,
            "video_key": video_key,
            "tags": tags,
            "summary": summary or markdown_content[:240].replace("\n", " "),
            "file_path": str(note_path.resolve()),
            "updated_at": now,
        }
        entries = [e for e in entries if e.get("note_id") != note_id]
        entries.insert(0, record)
        self._save_index(entries)
        return record

    def get_note(self, note_id: str) -> dict[str, Any] | None:
        entries = self._load_index()
        entry = next((e for e in entries if e.get("note_id") == note_id), None)
        if not entry:
            return None
        fpath = Path(entry["file_path"])
        content = fpath.read_text(encoding="utf-8") if fpath.exists() else ""
        return {**entry, "content": content}

    def search_notes(
        self,
        query: str = "",
        tag: str = "",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        entries = self._load_index()
        tag_low = tag.strip().lower()
        keywords = [k.lower() for k in query.strip().split() if k.strip()]

        matched: list[tuple[int, dict[str, Any]]] = []
        for entry in entries:
            entry_tags = [str(t).lower() for t in (entry.get("tags") or [])]
            if tag_low and not any(tag_low in et for et in entry_tags):
                continue

            if not keywords:
                matched.append((1, entry))
                continue

            fpath = Path(entry.get("file_path", ""))
            body = fpath.read_text(encoding="utf-8", errors="ignore") if fpath.exists() else ""
            haystack = f"{entry.get('title', '')} {' '.join(entry_tags)} {entry.get('summary', '')} {body}".lower()
            score = sum(3 if kw in entry.get("title", "").lower() else 1 for kw in keywords if kw in haystack)
            if score > 0:
                matched.append((score, entry))

        matched.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in matched[: max(1, limit)]]
