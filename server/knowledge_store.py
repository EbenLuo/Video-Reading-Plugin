"""Persistent Knowledge Synthesis Vault for video study notes, revision history, and CJK-aware search."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from utils import slugify


def _tokenize_query(text: str) -> list[str]:
    """Extracts English/numeric identifiers plus CJK 2-grams so Chinese queries work without spaces."""
    low = (text or "").strip().lower()
    if not low:
        return []
    tokens: list[str] = []
    for part in re.findall(r"[a-z0-9_.-]+|[\u4e00-\u9fff]+", low):
        if re.fullmatch(r"[\u4e00-\u9fff]+", part):
            if len(part) <= 2:
                tokens.append(part)
            else:
                tokens.append(part)
                for i in range(len(part) - 1):
                    tokens.append(part[i : i + 2])
        else:
            tokens.append(part)
    # Deduplicate preserving order
    seen: set[str] = set()
    return [t for t in tokens if not (t in seen or seen.add(t))]


class KnowledgeVault:
    """Manages structured Markdown study notes, non-destructive revision backups, and topic search."""

    def __init__(self, base_dir: Path) -> None:
        self.vault_dir = base_dir / "knowledge_vault"
        self.notes_dir = self.vault_dir / "notes"
        self.history_dir = self.vault_dir / "history"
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
        """Saves or updates a structured video study note, archiving prior revisions before overwrite."""
        now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ts_compact = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        date_prefix = dt.datetime.now().strftime("%Y%m%d")
        key_seed = video_key or video_url or title
        note_id = f"note_{hashlib.md5(key_seed.encode('utf-8')).hexdigest()[:10]}"
        tags = [t.strip() for t in (topic_tags or []) if t.strip()]

        entries = self._load_index()
        existing = next((e for e in entries if e.get("note_id") == note_id), None)
        archived_revision = ""

        if existing and Path(existing.get("file_path", "")).exists():
            note_path = Path(existing["file_path"])
            # Preserve prior revision in history/ so updates never destroy older study notes silently
            self.history_dir.mkdir(parents=True, exist_ok=True)
            backup_path = self.history_dir / f"{note_id}_{ts_compact}.md"
            backup_path.write_text(note_path.read_text(encoding="utf-8"), encoding="utf-8")
            archived_revision = str(backup_path.resolve())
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
            "previous_revision_backup": archived_revision,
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
        q_raw = query.strip().lower()
        q_tokens = _tokenize_query(q_raw)

        matched: list[tuple[int, dict[str, Any]]] = []
        for entry in entries:
            entry_tags = [str(t).lower() for t in (entry.get("tags") or [])]
            if tag_low and not any(tag_low in et for et in entry_tags):
                continue

            if not q_tokens:
                matched.append((1, entry))
                continue

            fpath = Path(entry.get("file_path", ""))
            body = fpath.read_text(encoding="utf-8", errors="ignore") if fpath.exists() else ""
            title_low = str(entry.get("title", "")).lower()
            tags_joined = " ".join(entry_tags)
            haystack = f"{title_low} {tags_joined} {entry.get('summary', '')} {body}".lower()

            score = 0
            if q_raw and q_raw in haystack:
                score += 6
            for tok in q_tokens:
                if tok in title_low or tok in tags_joined:
                    score += 3
                elif tok in haystack:
                    score += 1
            if score > 0:
                matched.append((score, entry))

        matched.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in matched[: max(1, limit)]]
