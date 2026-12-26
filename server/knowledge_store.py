"""Persistent Knowledge Synthesis Vault for video study notes, revision history, and CJK-aware search."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from utils import parse_timestamp_str, slugify

_TS_LINK_RE = re.compile(
    r"\[`?(\d{1,2}:\d{2}(?::\d{2})?)(?:`?\s+[^\]\n]*)?`?\]\(((?:https?|file)://[^)\s]+?[?&#]t=(\d+)s?(?:[&#][^)\s]*)?)\)"
)
_RAW_WIN_DRIVE_LINK_RE = re.compile(r"\]\(([A-Za-z]:[/\\][^)\s\n]+)\)")
_WIN_DRIVE_OR_UNC_RE = re.compile(r"^(?:[A-Za-z]:[/\\]|\\\\)")


def _normalize_note_video_url(raw_url: str) -> str:
    """Normalizes local Windows/UNC/file paths into canonical `file:///...` URIs."""
    s = (raw_url or "").strip()
    if not s or s.lower().startswith(("http://", "https://", "file://")):
        return s
    is_win_path = bool(_WIN_DRIVE_OR_UNC_RE.match(s))
    try:
        p = Path(s).expanduser()
        if is_win_path or p.is_file():
            resolved_p = p.resolve() if p.exists() else Path(os.path.abspath(str(p)))
            return resolved_p.as_uri()
    except (OSError, ValueError):
        pass
    return s


def lint_study_note(markdown_content: str) -> list[str]:
    """Deterministic quality gate for study notes: verifies timestamp math, Mermaid map, Feynman quiz & action items."""
    warnings: list[str] = []
    text = markdown_content or ""

    # 1. Verify every clickable [MM:SS](...t=SEC) timestamp matches exact seconds (zero mental-math drift!)
    for m in _TS_LINK_RE.finditer(text):
        label, _url, sec_str = m.group(1), m.group(2), m.group(3)
        expected_sec = int(parse_timestamp_str(label))
        actual_sec = int(sec_str)
        if expected_sec != actual_sec:
            warnings.append(
                f"时间戳秒数不一致：`[{label}]` 应对应 `t={expected_sec}`，当前写成了 `t={actual_sec}`（偏差 {actual_sec - expected_sec:+d} 秒）。"
            )

    # 1b. Flag raw Windows drive-letter links (`](D:\video.mp4#t=12)`) that break clickable URI parsing
    raw_win_links = _RAW_WIN_DRIVE_LINK_RE.findall(text)
    if raw_win_links:
        warnings.append(
            f"检测到裸 Windows 本地磁盘路径链接（如 `{raw_win_links[0][:60]}`），请统一改用标准 `file:///...#t=SEC` URI 格式（如 `[05:24](file:///D:/path/video.mp4#t=324)`）。"
        )

    # 2. Mermaid knowledge structure diagram
    if "```mermaid" not in text.lower():
        warnings.append("缺少 Mermaid 知识拓扑/架构图（建议包含 `flowchart TD` 或 `flowchart LR`）。")

    # 3. Feynman self-test count (>= 3 top-level questions) & reference answer markers & review links
    feynman_hdr = re.search(r"^(#{2,4})[^\n]*费曼[^\n]*\n", text, flags=re.M)
    if not feynman_hdr:
        warnings.append("缺少「费曼自测题」章节。")
    else:
        hdr_level = len(feynman_hdr.group(1))
        rest = text[feynman_hdr.end() :]
        next_hdr = re.search(rf"^#{{1,{hdr_level}}}\s+", rest, flags=re.M)
        feynman_block = rest[: next_hdr.start()] if next_hdr else rest
        # Only count top-level numbered items (no leading whitespace) so indented answer sub-lists don't inflate count
        q_count = len(re.findall(r"^\d+\.\s+\S", feynman_block, flags=re.M))
        ans_count = len(re.findall(r"(?:参考要点|参考答案|解析要点)", feynman_block))
        ts_count = len(_TS_LINK_RE.findall(feynman_block))
        if q_count < 3:
            warnings.append(f"费曼自测题仅 {q_count} 道，建议补足至 3~5 道以覆盖核心考点。")
        if ans_count < max(1, q_count):
            warnings.append(f"费曼自测题共 {q_count} 道，但仅检测到 {ans_count} 处「参考要点」，请确保每题均附参考要点。")
        if ts_count == 0:
            warnings.append("费曼自测题未附原视频可点击回看时间戳链接（如 `[05:24](...&t=324)` 或 `[05:24](file:///...#t=324)`）。")

    # 4. Actionable Takeaways section
    if not re.search(r"(?:实践行动项|行动清单|Action Items)", text, flags=re.I):
        warnings.append("缺少「实践行动项（Action Items）」章节。")

    return warnings


def lint_study_note_advisories(markdown_content: str, *, verified_code_count: int = 0) -> list[str]:
    """Non-blocking v1.5+/v1.9 learning-depth advisories ('意外与坑点' + executable code verification)."""
    advisories: list[str] = []
    text = markdown_content or ""
    pe_hdr = re.search(r"^(#{2,4})[^\n]*(?:意外与坑点|Prediction Errors)[^\n]*\n", text, flags=re.M | re.I)
    if not pe_hdr:
        advisories.append("建议补充「意外与坑点（Prediction Errors）」章节，记录 ≥2 条精读过程中“原以为 → 实际 → 原因/启示”的认知偏差与时间戳。")
    else:
        hdr_level = len(pe_hdr.group(1))
        rest = text[pe_hdr.end() :]
        next_hdr = re.search(rf"^#{{1,{hdr_level}}}\s+", rest, flags=re.M)
        block = rest[: next_hdr.start()] if next_hdr else rest
        items = re.findall(r"^(?:[-*]|\d+\.)\s+\S", block, flags=re.M)
        ts_count = len(_TS_LINK_RE.findall(block))
        if len(items) < 2:
            advisories.append(f"「意外与坑点」当前仅 {len(items)} 条，建议至少沉淀 2 条高价值认知偏差或反例坑点。")
        if ts_count == 0:
            advisories.append("「意外与坑点」章节建议附上可点击原视频时间戳链接以便复盘核验。")

    # v1.9 advisory: if note embeds runnable Python/SQL/JS code blocks without verification record/status
    has_runnable_code = bool(re.search(r"```(?:python|py|sql|sqlite|javascript|js)\b", text, flags=re.I))
    has_verif_mention = bool(
        re.search(r"(?:verify_video_code|代码验证|沙箱验证|离线草案|PASS_MOCK_STUB|UNAVAILABLE_RUNTIME|PASS_NUMERIC)", text, flags=re.I)
    )
    if has_runnable_code and verified_code_count == 0 and not has_verif_mention:
        advisories.append(
            "笔记包含可执行代码块（Python/SQL/JS），建议用 `verify_video_code` 在本地沙箱校验语法与视频输出对拍（缺少外部 SDK 时诚实标注离线草案），避免抄录笔误。"
        )
    return advisories


_TECH_CLAIM_TOK_RE = re.compile(r"\b(?:[A-Za-z_][A-Za-z0-9_]{3,}|[0-9]+(?:\.[0-9]+)?)\b")
_CLAIM_STOP_EN = {
    "http", "https", "file", "www", "youtube", "bilibili", "watch", "video", "true", "false",
    "none", "this", "that", "with", "from", "into", "when", "then", "than", "also",
    "note", "code", "step", "line", "frame", "time", "error", "pass", "fail", "test",
}


def lint_study_note_evidence(
    markdown_content: str,
    session: dict[str, Any] | None,
    *,
    window_sec: float = 20.0,
) -> tuple[list[str], list[str]]:
    """Content-level evidence gate (v2.2): verifies cited `[MM:SS](...t=SEC)` claims against actual session
    duration, transcript cues, and layout OCR frames within `+-window_sec`.

    Returns `(hard_warnings, evidence_advisories)`:
    - `hard_warnings`: fabricated out-of-bounds timestamps (`t > duration_sec + 5`).
    - `evidence_advisories`: lines citing specific code/numeric identifiers that have zero lexical overlap
      with either transcript or screen OCR within `+-window_sec`.
    """
    if not session or not (markdown_content or "").strip():
        return [], []

    dur = float((session.get("metadata") or {}).get("duration_sec") or 0.0)
    cues = session.get("cues") or []
    ocr_items = ((session.get("ocr_index") or {}).get("items")) or []
    hard_warnings: list[str] = []
    advisories: list[str] = []
    checked_lines = 0

    for line in (markdown_content or "").splitlines():
        matches = list(_TS_LINK_RE.finditer(line))
        if not matches:
            continue
        # Strip URLs from the line before extracting technical claim tokens
        claim_text = _TS_LINK_RE.sub(" ", line)
        claim_text = re.sub(r"(?:https?|file)://\S+", " ", claim_text)
        raw_toks = _TECH_CLAIM_TOK_RE.findall(claim_text)
        tech_toks = []
        for tk in raw_toks:
            low = tk.lower()
            if low in _CLAIM_STOP_EN:
                continue
            # Keep snake_case/CamelCase identifiers or numeric literals (high-signal factual claims)
            if "_" in tk or any(c.isupper() for c in tk[1:]) or any(c.isdigit() for c in tk):
                if low not in tech_toks:
                    tech_toks.append(low)

        for m in matches:
            label, _url, sec_str = m.group(1), m.group(2), m.group(3)
            sec = int(sec_str)
            if dur > 0.0 and sec > dur + 5.0:
                hard_warnings.append(
                    f"时间戳越界：`[{label}]` (`t={sec}s`) 超出视频总时长 `{int(round(dur))}s`，请核实是否为笔误或编造。"
                )
                continue

            if len(tech_toks) >= 2 and (cues or ocr_items) and checked_lines < 25:
                checked_lines += 1
                lo, hi = sec - window_sec, sec + window_sec
                nearby_parts: list[str] = []
                for c in cues:
                    cs = float(c.get("start") or 0.0)
                    ce = float(c.get("end") or cs)
                    if ce >= lo and cs <= hi:
                        nearby_parts.append(str(c.get("text") or ""))
                for it in ocr_items:
                    ts_o = float(it.get("timestamp") or 0.0)
                    if lo <= ts_o <= hi:
                        nearby_parts.append(str(it.get("text") or ""))
                nearby_blob = " ".join(nearby_parts).lower()
                if nearby_blob and not any(tk in nearby_blob for tk in tech_toks):
                    sample = ", ".join(f"`{t}`" for t in tech_toks[:3])
                    advisories.append(
                        f"证据核验提醒：`[{label}]` 附近 ±{int(window_sec)}s 的逐字稿与画面 OCR 中均未检测到 {sample}，建议核对时间戳或抽帧复验。"
                    )

    return hard_warnings, advisories[:8]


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
        norm_video_url = _normalize_note_video_url(video_url)
        key_seed = video_key or norm_video_url or title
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
            f"note_id: {json.dumps(note_id, ensure_ascii=False)}",
            f"title: {json.dumps(title, ensure_ascii=False)}",
            f"video_url: {json.dumps(norm_video_url, ensure_ascii=False)}",
            f"video_key: {json.dumps(video_key, ensure_ascii=False)}",
            f"tags: {json.dumps(tags, ensure_ascii=False)}",
            f"updated_at: {json.dumps(now, ensure_ascii=False)}",
            "---",
            "",
        ]
        full_doc = "\n".join(frontmatter_lines) + markdown_content.strip() + "\n"
        note_path.write_text(full_doc, encoding="utf-8")

        record = {
            "note_id": note_id,
            "title": title,
            "video_url": norm_video_url,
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
