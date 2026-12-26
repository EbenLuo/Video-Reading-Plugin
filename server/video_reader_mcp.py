#!/usr/bin/env python3
"""MCP Server for Video Reading & Knowledge Synthesis (YouTube & Bilibili)."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

# Ensure sibling modules in server/ are importable regardless of working directory
SERVER_DIR = Path(__file__).resolve().parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

try:
    from mcp.server import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]

from attention import (
    build_activity_sparkline,
    build_attention_hints,
    format_attention_hints_markdown,
    recommended_attention_budget,
    render_interleaved_segment,
)
from code_verifier import format_verification_markdown, verify_code_snippet
from cognitive_loop import (
    build_cognitive_attention_hints,
    build_cognitive_summary,
    format_cognitive_summary_markdown,
)
from knowledge_store import (
    KnowledgeVault,
    lint_study_note,
    lint_study_note_advisories,
    lint_study_note_evidence,
)
from l3_action_store import (
    action_events_path,
    backfill_legacy_tier1_hotspots,
    format_segment_l3_foveation_markdown,
    is_l3_event_type,
    search_action_events_local,
    seed_action_events_from_tier1,
    upsert_tier2_verified_event,
)
from l3_bridge import classify_video_routing, get_l3_client
from motion_synthesis import build_motion_composite, stitch_scroll_panorama
from ocr_index import (
    build_clean_deck_ocr_index,
    query_screen_state,
    query_visual_events,
    search_ocr_index,
    search_ocr_records,
)
from world_model import (
    build_hierarchical_chapter_index,
    format_hierarchical_index_markdown,
    format_world_model_markdown,
)
from providers import compute_local_subtitles_sig, fetch_video_metadata, search_bilibili, search_youtube
from region_diff import (
    compute_structured_region_diff,
    format_region_diff_markdown,
    track_cursor_in_burst,
)
from transcript_engine import (
    build_video_segments,
    detect_audio_anchors,
    ensure_audio_file,
    extract_full_transcript,
)
from utils import (
    ResolvedVideoTarget,
    build_timestamp_url,
    format_timestamp,
    logger,
    parse_timestamp_str,
    resolve_video_target,
)
from visual_engine import (
    _probe_local_video_info,
    build_motion_burst_sheets,
    ensure_video_stream,
    extract_precision_frames,
    extract_video_clip,
    extract_visuals_for_video,
    scan_visual_timeline,
)
from visual_search import search_visual_semantic

_ORIG_EXTRACT_VISUALS_FOR_VIDEO = extract_visuals_for_video


def _resolve_data_dir(cli_arg: str | None = None) -> Path:
    raw = (cli_arg or os.environ.get("VIDEO_READER_DATA_DIR") or "").strip()
    candidates: list[Path] = []
    if raw and not raw.startswith("${"):
        candidates.append(Path(raw).expanduser())
    candidates.append(Path.home() / ".video-reading-plugin" / "data")
    candidates.append(Path(tempfile.gettempdir()) / "video-reading-plugin" / "data")

    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            return candidate.resolve()
        except OSError:
            continue
    return candidates[-1]


DATA_DIR: Path | None = None


def get_data_dir() -> Path:
    global DATA_DIR
    if DATA_DIR is None:
        DATA_DIR = _resolve_data_dir()
    return DATA_DIR

mcp = MCPServer(
    "video-reading-server",
    instructions=(
        "Full-video reading, active dynamic foveation, and knowledge synthesis tools for YouTube, Bilibili, "
        "and local video files (`D:/path/video.mp4` or `file:///...`). "
        "Always read 100% of a video's segments via prepare_full_video + read_video_segment, inspect visual "
        "storyboards/keyframes and proactive L3 dynamic Attention Hints (`zoom_mode='l3_track'`), and use "
        "clickable `[MM:SS](url_or_file_uri#t=SEC)` deep links before archiving notes via save_study_note."
    ),
)


def _sanitize_video_key(video_key: str) -> str:
    vk = (video_key or "").strip()
    if not vk or ".." in vk or "/" in vk or "\\" in vk or ":" in vk or "\x00" in vk:
        raise ValueError(f"Invalid video_key: {video_key!r}")
    cache_root = (get_data_dir() / "cache").resolve()
    cand = (cache_root / vk).resolve()
    if cand == cache_root or not cand.is_relative_to(cache_root):
        raise ValueError(f"Unsafe video_key outside cache root: {video_key!r}")
    return vk


def _session_dir(video_key: str) -> Path:
    vk = _sanitize_video_key(video_key)
    d = get_data_dir() / "cache" / vk
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_cached_session(video_key: str) -> dict[str, Any] | None:
    try:
        vk = _sanitize_video_key(video_key)
    except ValueError:
        return None
    sfile = get_data_dir() / "cache" / vk / "session.json"
    if not sfile.exists():
        return None
    try:
        return json.loads(sfile.read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_default_cookie_file() -> str:
    """Reads optional persistent cookie_file from `${PLUGIN_DATA}/config.json`."""
    cfg_path = get_data_dir() / "config.json"
    if not cfg_path.exists():
        return ""
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        val = str(cfg.get("cookie_file") or "").strip()
        return val if val and Path(val).expanduser().exists() else ""
    except Exception:
        return ""


def _resolve_cookie_file(cookie_file: str = "") -> str:
    explicit = (cookie_file or "").strip()
    return explicit if explicit else _load_default_cookie_file()


def _load_default_cookies_from_browser() -> str:
    """Reads optional persistent cookies_from_browser name from `${PLUGIN_DATA}/config.json`."""
    cfg_path = get_data_dir() / "config.json"
    if not cfg_path.exists():
        return ""
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        return str(cfg.get("cookies_from_browser") or "").strip()
    except Exception:
        return ""


def _resolve_cookies_from_browser(cookies_from_browser: str = "", session: dict[str, Any] | None = None) -> str:
    explicit = (cookies_from_browser or "").strip()
    if explicit:
        return explicit
    if session:
        sess_val = str(session.get("cookies_from_browser") or "").strip()
        if sess_val:
            return sess_val
    return _load_default_cookies_from_browser()


def _format_metadata_access_error(action_title: str, target: Any, exc: Exception) -> str:
    """Formats platform auth/anti-bot or network errors into crisp actionable Markdown instead of crashing MCP."""
    err_str = str(exc)
    low = err_str.lower()
    cfg_path = get_data_dir() / "config.json"
    is_gate = any(
        tok in low
        for tok in ("sign in", "not a bot", "confirm you", "login", "cookies", "412", "captcha", "verify")
    )
    if isinstance(exc, FileNotFoundError) or "本地视频文件不存在" in err_str:
        hint = "未在本地磁盘找到指定的视频文件，请检查本地路径、盘符挂载状态或文件扩展名是否正确（已零网络快速返回）。"
    elif is_gate:
        plat = getattr(target, "platform", "")
        plat_label = "Bilibili" if plat == "bilibili" else ("YouTube" if plat == "youtube" else "目标视频平台")
        bili_tip = (
            "\n  - 若暂不配置 YouTube Cookie，也可先调用 `search_videos(..., platform=\"bilibili\")` 检索 Bilibili 同主题/搬运资源。"
            if plat == "youtube"
            else ""
        )
        hint = (
            f"检测到 {plat_label} 在当前网络出口触发了登录/反机器人校验（常见于代理或高频匿名请求）。"
            "本插件严格遵守平台规范，**不会绕过**任何验证；如确需访问该视频，请采用平台支持的本人登录态方案：\n"
            f"  - 在本机浏览器正常登录 {plat_label} 后，导出 Netscape 格式 `cookies.txt`，通过参数 `cookie_file` 传入，或写入 `{cfg_path}`（内容示例：`{{\"cookie_file\": \"D:/path/to/cookies.txt\"}}`）持久化生效；\n"
            "  - 或传入 `cookies_from_browser=\"firefox\"`（Windows 下 Chrome/Edge 运行时常锁住 Cookie 数据库，优先推荐导出 `cookies.txt`）。"
            f"{bili_tip}"
        )
    elif any(tok in low for tok in ("timed out", "timeout", "connection", "proxy", "getaddrinfo", "ssl")):
        hint = "网络连接超时或代理握手失败，请检查当前网络/代理连通性后重试。"
    else:
        hint = "请检查视频链接/ID 是否有效、视频是否为私密或地区受限，或稍后重试。"

    return (
        f"# {action_title}未能完成：`{target.canonical_url}`\n"
        f"- **平台**: `{target.platform}`  |  **缓存标识 (`video_key`)**: `{target.video_key}`\n"
        f"- **错误详情**: {err_str}\n"
        f"- **处理建议**: {hint}"
    )


@mcp.tool()
def search_videos(
    query: str,
    platform: str = "both",
    max_results: int = 6,
) -> str:
    """在 Bilibili、YouTube 或双平台独立搜索视频，用于发现教程、公开课与知识分享。

    Args:
        query: 搜索关键词（如 "Transformer 架构精讲"、"CS229 机器学习"）
        platform: 搜索平台，可选 "both"（默认双平台）、"bilibili" 或 "youtube"
        max_results: 每个平台返回的最大条数（1~15，默认 6）
    """
    plat = (platform or "both").strip().lower()
    limit = max(1, min(int(max_results), 15))
    sections: list[str] = [f"# 视频搜索结果：`{query}`\n"]

    if plat in ("both", "bilibili", "bili", "b站"):
        bili_items = search_bilibili(query, max_results=limit)
        sections.append(f"## Bilibili 搜索结果（共 {len(bili_items)} 条）")
        if not bili_items:
            sections.append("- 未检索到 Bilibili 结果（可尝试更换关键词）。")
        for idx, item in enumerate(bili_items, start=1):
            views = item.get("views")
            views_str = f"{views:,}" if isinstance(views, int) else str(views or "N/A")
            sections.append(
                f"{idx}. **{item['title']}**\n"
                f"   - 链接: {item['url']}  |  BV号: `{item['video_id']}`\n"
                f"   - UP主: {item['author']}  |  时长: `{item['duration']}`  |  播放: {views_str}\n"
                f"   - 简介: {item.get('description') or '无'}"
            )
        sections.append("")

    if plat in ("both", "youtube", "yt"):
        yt_items = search_youtube(query, max_results=limit)
        sections.append(f"## YouTube 搜索结果（共 {len(yt_items)} 条）")
        if not yt_items:
            sections.append("- 未检索到 YouTube 结果。")
        for idx, item in enumerate(yt_items, start=1):
            views = item.get("views")
            views_str = f"{views:,}" if isinstance(views, int) else str(views or "N/A")
            sections.append(
                f"{idx}. **{item['title']}**\n"
                f"   - 链接: {item['url']}  |  ID: `{item['video_id']}`\n"
                f"   - 频道: {item['author']}  |  时长: `{item['duration']}`  |  播放: {views_str}\n"
                f"   - 简介: {item.get('description') or '无'}"
            )

    return "\n".join(sections).strip()


@mcp.tool()
def get_video_overview(
    url_or_id: str,
    part: int = 1,
    cookies_from_browser: str = "",
    cookie_file: str = "",
) -> str:
    """获取视频元数据、B站分P合集目录、章节时间轴与可用字幕列表（支持 YouTube、Bilibili 及本地视频文件，极速零下载预览）。

    Args:
        url_or_id: 视频链接、b23.tv/youtu.be 短链、BV 号 / YouTube ID，或本地视频文件路径 / `file:///...` URI（支持 `.mp4/.mov/.mkv/.webm/.avi/.m4v`）
        part: Bilibili 多P视频的分P序号（从 1 开始，默认 1）
        cookies_from_browser: 可选，从浏览器读取登录态以获取会员/AI字幕（如 "edge", "chrome", "firefox"）
        cookie_file: 可选，Netscape 格式 cookies.txt 文件路径
    """
    target = resolve_video_target(url_or_id, part=part)
    effective_cookie_file = _resolve_cookie_file(cookie_file)
    effective_browser = _resolve_cookies_from_browser(cookies_from_browser)
    try:
        meta = fetch_video_metadata(
            target,
            cookies_from_browser=effective_browser,
            cookie_file=effective_cookie_file,
        )
    except Exception as exc:
        logger.warning("get_video_overview failed for %s: %s", target.canonical_url, exc)
        return _format_metadata_access_error("视频概览获取", target, exc)

    is_local_meta = meta.get("platform") == "local" or target.platform == "local"
    raw_canon = str(meta.get("canonical_url") or target.canonical_url)
    display_canon = Path(raw_canon).resolve().as_uri() if is_local_meta and raw_canon else raw_canon

    lines = [
        f"# 视频概览：{meta.get('title')}",
        f"- **平台**: `{meta.get('platform')}`  |  **缓存标识 (`video_key`)**: `{meta.get('video_key')}`",
        f"- **标准链接**: {display_canon}",
    ]
    if is_local_meta and raw_canon:
        lines.append(f"- **本地路径**: `{raw_canon}`")
    lines.extend(
        [
            f"- **作者 / 频道**: {meta.get('author') or '未知'}",
            f"- **当前分P时长**: `{meta.get('duration')}` ({int(meta.get('duration_sec') or 0)} 秒)",
        ]
    )

    stats = meta.get("stats") or {}
    stat_parts = [f"{k}: {v:,}" if isinstance(v, int) else f"{k}: {v}" for k, v in stats.items() if v is not None]
    if stat_parts:
        lines.append(f"- **互动数据**: {' | '.join(stat_parts)}")

    subs = meta.get("available_subtitles") or []
    if subs:
        sub_str = ", ".join(f"{s.get('lang')} ({s.get('source')})" for s in subs[:12])
        lines.append(f"- **可用字幕轨**: {sub_str}")
    else:
        lines.append("- **可用字幕轨**: 未检测到公开外挂字幕（调用 `prepare_full_video` 时将自动启用离线 Whisper 语音转写兜底）")

    pages = meta.get("pages") or []
    if len(pages) > 1:
        lines.append(f"\n## 分P目录（共 {len(pages)} P，当前选中 P{target.part}）")
        for p in pages[:50]:
            marker = "👉 " if p["part"] == target.part else "   "
            lines.append(f"- {marker}**P{p['part']}**: {p['title']} (`{p['duration']}`)")
        if len(pages) > 50:
            lines.append(f"- ... 其余 {len(pages) - 50} 个分P已省略")

    chapters = meta.get("chapters") or []
    if chapters:
        lines.append(f"\n## 章节时间轴（共 {len(chapters)} 章）")
        for ch in chapters:
            lines.append(f"- `{ch['start_label']} - {ch['end_label']}` **{ch['title']}**")

    desc = (meta.get("description") or "").strip()
    if desc:
        lines.append(f"\n## 视频简介\n{desc[:1500]}")

    return "\n".join(lines)


def _recommended_keyframe_budget(total_duration: float, requested: int) -> int:
    """Auto-scales keyframe budget by video duration when `requested <= 0`; honors explicit positive overrides."""
    req = int(requested or 0)
    if req > 0:
        return max(6, min(req, 90))
    dur = max(0.0, float(total_duration or 0.0))
    if dur <= 900.0:
        return 30
    if dur <= 2100.0:
        return 42
    if dur <= 4500.0:
        return 54
    return 66


_SESSION_IO_LOCK = threading.Lock()
_L3_VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".flv", ".m4v", ".ts"}
_L3_AUDIO_EXTS = {".m4a", ".m4s", ".mp3", ".opus", ".ogg", ".wav", ".aac", ".flac", ".weba"}
_PARTIAL_SUFFIXES = (".part", ".ytdl", ".tmp", ".temp")


def _save_session_atomic(sdir: Path, session: dict[str, Any]) -> None:
    """Atomically persists `session.json` via temp-file + os.replace under lock."""
    target_path = sdir / "session.json"
    payload = json.dumps(session, ensure_ascii=False, indent=2)
    with _SESSION_IO_LOCK:
        tmp_path = sdir / f"session.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, target_path)
        except OSError:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass


def _is_complete_media_file(p: Path, valid_exts: set[str]) -> bool:
    name_low = p.name.lower()
    if any(name_low.endswith(suf) for suf in _PARTIAL_SUFFIXES):
        return False
    if p.suffix.lower() not in valid_exts:
        return False
    try:
        return p.is_file() and p.stat().st_size > 0
    except OSError:
        return False


def _video_has_audio_stream(vpath: Path) -> bool | None:
    """Fast (<30ms) ffmpeg probe checking whether a cached MP4/MKV already contains an audio track."""
    try:
        import imageio_ffmpeg

        ff = imageio_ffmpeg.get_ffmpeg_exe()
        proc = subprocess.run(
            [ff, "-hide_banner", "-i", str(vpath)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5.0,
            check=False,
        )
        stderr_txt = proc.stderr.decode("utf-8", errors="ignore")
        if "Stream #" in stderr_txt:
            return "Audio:" in stderr_txt
    except Exception:
        pass
    return None


def _maybe_ensure_l3_audio(
    target: ResolvedVideoTarget | None,
    sdir: Path,
    vpath: Path | None,
    apath: Path | None,
    *,
    cookies_from_browser: str = "",
    cookie_file: str = "",
) -> Path | None:
    """Best-effort lightweight audio download when cached video is a silent DASH video-only stream."""
    if apath is not None or vpath is None or target is None:
        return apath
    if target.platform not in ("youtube", "bilibili"):
        return None
    if not str(target.canonical_url or "").startswith(("http://", "https://")):
        return None
    if not vpath.name.lower().startswith("video_"):
        return None
    has_aud = _video_has_audio_stream(vpath)
    if has_aud is not False:
        return None
    try:
        return ensure_audio_file(
            target,
            sdir / "media",
            cookies_from_browser=cookies_from_browser,
            cookie_file=cookie_file,
        )
    except Exception as exc:
        logger.debug("Best-effort L3 audio fetch skipped/failed for %s: %s", target.video_key, exc)
        return None


def _find_session_media_paths(
    sdir: Path,
    *,
    session: dict[str, Any] | None = None,
    target: ResolvedVideoTarget | None = None,
) -> tuple[Path | None, Path | None]:
    """Finds locally cached complete video/audio files under `<session>/media/` (or direct `platform=='local'` source)."""
    mdir = sdir / "media"
    vid: Path | None = None
    aud: Path | None = None
    if mdir.is_dir():
        for pat in ("video_720p.*", "video_1080p.*", "video.*", "*.mp4", "*.mov", "*.mkv", "*.webm"):
            found = sorted(
                p
                for p in mdir.glob(pat)
                if _is_complete_media_file(p, _L3_VIDEO_EXTS) and not p.name.lower().startswith("audio")
            )
            if found:
                vid = found[0]
                break
        for pat in ("audio.*", "*_audio.*", "*.m4a", "*.m4s", "*.mp3", "*.opus", "*.wav"):
            found = sorted(
                p
                for p in mdir.glob(pat)
                if _is_complete_media_file(p, _L3_AUDIO_EXTS) and p != vid and "video" not in p.name.lower()
            )
            if found:
                aud = found[0]
                break

    # Direct local media resolution when `target.platform == "local"` (zero file copy in `<session>/media/`)
    if vid is None:
        sess_obj = session
        if sess_obj is None and (sdir / "session.json").is_file():
            try:
                sess_obj = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
            except Exception:
                sess_obj = None
        sess_target = (sess_obj or {}).get("target") or {}
        sess_meta = (sess_obj or {}).get("metadata") or {}
        plat = (
            (target.platform if target is not None else "")
            or str((sess_obj or {}).get("platform") or sess_target.get("platform") or sess_meta.get("platform") or "")
        )
        canon = (
            (target.canonical_url if target is not None else "")
            or str(
                (sess_obj or {}).get("canonical_url")
                or sess_target.get("canonical_url")
                or sess_meta.get("canonical_url")
                or ""
            )
        )
        if plat == "local" and canon:
            local_p = Path(canon)
            if local_p.is_file():
                vid = local_p.resolve()
                if aud is None:
                    has_aud = sess_meta.get("has_audio")
                    if has_aud is None:
                        has_aud = _video_has_audio_stream(vid)
                    if has_aud:
                        aud = vid

    return vid, aud


def _target_from_session(session: dict[str, Any]) -> ResolvedVideoTarget:
    """Reconstructs `ResolvedVideoTarget` safely from a cached session without re-probing unmounted or `#`-named local paths."""
    t_info = session.get("target") or {}
    s_meta = session.get("metadata") or {}
    plat = str(t_info.get("platform") or s_meta.get("platform") or "").strip()
    canon = str(t_info.get("canonical_url") or s_meta.get("canonical_url") or "").strip()
    vid = str(t_info.get("video_id") or s_meta.get("video_id") or session.get("video_key") or "").strip()
    part = int(t_info.get("part") or s_meta.get("part") or 1)
    vkey = str(session.get("video_key") or "").strip()
    if plat == "local":
        return ResolvedVideoTarget(
            platform="local",
            canonical_url=canon,
            video_id=vid,
            part=part,
            video_key=vkey,
        )
    if canon:
        resolved = resolve_video_target(canon, part=part)
        if vkey and resolved.video_key != vkey:
            resolved.video_key = vkey
        return resolved
    return ResolvedVideoTarget(
        platform=plat or "generic",
        canonical_url=canon,
        video_id=vid,
        part=part,
        video_key=vkey,
    )


def _is_local_cache_stale(target: ResolvedVideoTarget, cached_session: dict[str, Any] | None) -> bool:
    """Returns True when a cached `platform=='local'` session's video file or sibling `.srt/.vtt` changed on disk."""
    if target.platform != "local" or not cached_session:
        return False
    p = Path(target.canonical_url)
    if not p.is_file():
        return False
    prev_stat = ((cached_session.get("metadata") or {}).get("source_stat")) or {}
    if (
        not isinstance(prev_stat, dict)
        or "size" not in prev_stat
        or "mtime_ns" not in prev_stat
        or "subtitles_sig" not in prev_stat
    ):
        return True
    try:
        cur_st = p.stat()
    except OSError:
        return False
    if int(prev_stat.get("size", -1)) != int(cur_st.st_size) or int(prev_stat.get("mtime_ns", -1)) != int(cur_st.st_mtime_ns):
        return True
    return prev_stat.get("subtitles_sig") != compute_local_subtitles_sig(p)


def _save_json_atomic(target_path: Path, obj: dict[str, Any]) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = target_path.parent / f"{target_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        tmp_p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_p, target_path)
    except OSError:
        tmp_p.unlink(missing_ok=True)


def _ensure_l3_tier1(
    vk: str,
    session: dict[str, Any],
    sdir: Path,
    *,
    target: ResolvedVideoTarget | None = None,
    cookies_from_browser: str = "",
    cookie_file: str = "",
    force_refresh: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Loads, CPU-upgrades (`v2.4 -> v2.5` in `<5ms`), or builds cached L3 Tier-1 index via Python 3.12 GPU worker."""
    l3_dir = sdir / "l3"
    t1_path = l3_dir / "l3_tier1.json"
    dur = float((session.get("metadata") or {}).get("duration_sec") or 0.0)
    legacy_t1: dict[str, Any] | None = None
    if (not force_refresh) and t1_path.is_file():
        try:
            t1_cached = json.loads(t1_path.read_text(encoding="utf-8"))
            if isinstance(t1_cached, dict):
                if isinstance(t1_cached.get("action_hotspots"), list):
                    seed_action_events_from_tier1(sdir, vk, t1_cached, force_replace_tier1=False)
                    return t1_cached, ""
                # Real pre-v2.5 (`v2.4.0`) `l3_tier1.json` already has `camera_motion.shots` + `audio_summary`/`semantic_summary`:
                # upgrade `action_hotspots` in `< 5 ms` on CPU without wasting ~60s re-running full GPU `tier1_index`!
                is_complete_v24 = isinstance((t1_cached.get("camera_motion") or {}).get("shots"), list) and (
                    "audio_summary" in t1_cached or "semantic_summary" in t1_cached
                )
                if is_complete_v24:
                    t1_cached["action_hotspots"] = backfill_legacy_tier1_hotspots(
                        t1_cached, speech_cues=session.get("cues"), duration_sec=dur
                    )
                    _save_json_atomic(t1_path, t1_cached)
                    seed_action_events_from_tier1(sdir, vk, t1_cached, force_replace_tier1=False)
                    return t1_cached, ""
                legacy_t1 = t1_cached
        except Exception:
            legacy_t1 = None

    def _fallback_to_legacy() -> tuple[dict[str, Any], str]:
        assert legacy_t1 is not None
        legacy_t1["action_hotspots"] = backfill_legacy_tier1_hotspots(
            legacy_t1, speech_cues=session.get("cues"), duration_sec=dur
        )
        _save_json_atomic(t1_path, legacy_t1)
        seed_action_events_from_tier1(sdir, vk, legacy_t1, force_replace_tier1=False)
        return legacy_t1, ""

    vpath, apath = _find_session_media_paths(sdir, session=session, target=target)
    if vpath is None:
        if legacy_t1 is not None:
            return _fallback_to_legacy()
        return None, "本地缓存目录暂无完整视频流文件（仅抽取了雪碧图或无本地媒体），已保持路线 A 轻量模式。"

    client = get_l3_client(get_data_dir())
    if not client.is_available():
        if legacy_t1 is not None:
            return _fallback_to_legacy()
        return None, "未检测到已启用的 Python 3.12 L3 GPU Worker（可运行 `install.ps1 -EnableL3` 或设置 `L3_PYTHON_EXE`），已自动回退至路线 A。"

    # For subtitled YouTube/Bilibili videos cached as video-only DASH, fetch lightweight audio best-effort
    apath = _maybe_ensure_l3_audio(
        target,
        sdir,
        vpath,
        apath,
        cookies_from_browser=cookies_from_browser,
        cookie_file=cookie_file,
    )

    # Keep Tier-1 whole-video indexing fast on very long videos by adapting FPS cleanly
    cam_fps = 2.0 if dur <= 1200.0 else 1.0
    sem_fps = 1.0 if dur <= 1200.0 else 0.5
    resp = client.call(
        "tier1_index",
        {
            "video_path": str(vpath),
            "audio_path": str(apath) if apath else None,
            "out_dir": str(l3_dir),
            "speech_cues": session.get("cues") or None,
            "camera_fps": cam_fps,
            "semantic_fps": sem_fps,
            "siglip_batch_size": 32,
            "run_siglip": True,
            "run_audio": True,
        },
        timeout_sec=300.0,
    )
    if not resp.get("ok"):
        if legacy_t1 is not None:
            return _fallback_to_legacy()
        return None, f"L3 Tier-1 索引调用失败（{resp.get('error', 'unknown')}），已回退路线 A。"

    t1 = resp.get("result") or {}
    seed_action_events_from_tier1(sdir, vk, t1, force_replace_tier1=force_refresh)
    session["l3_tier1_ref"] = {
        "dir": str(l3_dir),
        "tier1_json": str(t1_path),
        "action_events_json": str(action_events_path(sdir)),
        "action_hotspot_count": len(t1.get("action_hotspots") or []),
        "semantic_npz": (t1.get("semantic_summary") or {}).get("npz_path"),
        "audio_npz": t1.get("audio_npz_path"),
        "dominant_mode": (t1.get("camera_motion") or {}).get("dominant_mode"),
        "audio_event_count": (t1.get("audio_summary") or {}).get("event_count", 0),
    }
    _save_session_atomic(sdir, session)
    return t1, ""


def _format_l3_tier1_markdown(t1: dict[str, Any], target: ResolvedVideoTarget, route_info: dict[str, Any]) -> str:
    cam = t1.get("camera_motion") or {}
    aud = t1.get("audio_summary") or {}
    sem = t1.get("semantic_summary") or {}
    tel = t1.get("telemetry") or {}
    lines = [
        "\n## L3 通用动态视觉与声学画像（Python 3.12 GPU Worker）",
        f"- **智能路由**: `{route_info.get('route')}`（原因: `{route_info.get('reason')}`）",
        f"- **相机运镜主模式**: `{cam.get('dominant_mode', 'unknown')}` | 镜头切分数: `{cam.get('shot_count', 0)}` | "
        f"SigLIP2 语义帧: `{sem.get('indexed_frames', 0)}` | 非语音声学事件: `{aud.get('event_count', 0)}` 条",
        f"- **L3 遥测**: 总耗时 `{tel.get('total_elapsed_sec', 0)}s` | 峰值显存 `{tel.get('effective_vram_peak_mb', 0)} MB`",
    ]
    hotspots = t1.get("action_hotspots") or []
    if hotspots:
        top_hs = sorted(hotspots, key=lambda h: -float(h.get("score", 0.0)))[:4]
        hs_bits: list[str] = []
        for h in top_hs:
            hst = float(h.get("start_sec", 0.0))
            hen = float(h.get("end_sec", hst))
            hpk = float(h.get("peak_sec", 0.5 * (hst + hen)))
            hlk = build_timestamp_url(target, hpk)
            z_ts = str(h.get("recommended_zoom_timestamps") or f"{format_timestamp(hst)}-{format_timestamp(hen)}")
            z_md = str(h.get("recommended_zoom_mode") or "l3_track")
            why_short = str(h.get("why_zh") or h.get("kind") or "动态焦点")
            if len(why_short) > 45:
                why_short = why_short[:44] + "…"
            hs_bits.append(
                f"[`{format_timestamp(hpk)}`]({hlk}) `{h.get('kind', 'l3_action')}` ({why_short}) "
                f"→ `zoom_timestamps=\"{z_ts}\", zoom_mode=\"{z_md}\"`"
            )
        lines.append(f"- **L3 动态导视焦点（共 {len(hotspots)} 处，Top-{len(top_hs)}）**: " + "；".join(hs_bits))
    events = aud.get("events") or []
    if events:
        top_ev = sorted(events, key=lambda e: -float(e.get("peak_prob", 0.0)))[:6]
        ev_bits = []
        for e in top_ev:
            t_pk = float(e.get("peak_sec", e.get("start_sec", 0.0)))
            lk = build_timestamp_url(target, t_pk)
            ev_bits.append(f"[`{format_timestamp(t_pk)}`]({lk}) {e.get('label_zh', e.get('group'))} (`{e.get('top_label')}`, p={e.get('peak_prob')})")
        lines.append("- **高置信声学事件**: " + "；".join(ev_bits))
    clicks = aud.get("onset_visual_clicks") or []
    if clicks:
        c_bits = [f"[`{format_timestamp(float(c['t']))}`]({build_timestamp_url(target, float(c['t']))})" for c in clicks[:6]]
        lines.append(f"- **声画同步瞬态/点击事件（{len(clicks)} 处）**: " + ", ".join(c_bits))
    lines.append(
        "> 提示：可用 `search_in_video(..., audio_query=\"爆炸/笑声/掌声/键盘\", use_l3=\"on\")` 搜声学/跨模态事件，"
        "或用 `read_video_segment(..., zoom_timestamps=\"MM:SS-MM:SS\", zoom_mode=\"l3_track\", track_entities=\"person, ball\")` 启动 Tier-2 实体与长程点追踪。"
    )
    return "\n".join(lines)


_L3_AUTO_ENTITY_TOKENS = {"auto", "auto_discover", "prompt_free"}


def _parse_explicit_track_entities(raw: str) -> list[str]:
    """Extracts explicit non-auto entity prompts (returns `[]` for empty, punctuation-only, or `"auto"`)."""
    toks = [t.strip() for t in (raw or "").replace(";", ",").replace("，", ",").split(",") if t.strip()]
    explicit = [t for t in toks if t.lower() not in _L3_AUTO_ENTITY_TOKENS]
    if not explicit:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for t in explicit:
        low = t.lower()
        if low not in seen:
            seen.add(low)
            out.append(t)
    return out


def _format_l3_tier2_markdown(t2: dict[str, Any], target: ResolvedVideoTarget) -> str:
    def _safe_f(v: Any, default: float = 0.0) -> float:
        if v is None or isinstance(v, bool):
            return default
        try:
            fv = float(v)
        except (TypeError, ValueError, OverflowError):
            return default
        return fv if math.isfinite(fv) else default

    win = t2.get("window") or {}
    st = _safe_f(win.get("start_sec"), 0.0)
    en = _safe_f(win.get("end_sec"), st)
    cam = t2.get("camera_motion") or {}
    flow = t2.get("dense_flow") or {}
    ents = t2.get("entities_tracking") or {}
    pts = t2.get("point_tracking") or {}
    bundle = t2.get("clip_bundle") or {}
    tel = t2.get("telemetry") or {}

    is_bundle_only = bool(bundle) and (not cam) and (not flow) and (not ents) and (not pts)
    header_title = "L3 Tier-2 深度动态追踪与原生切片包"
    meta_parts: list[str] = []
    if cam.get("dominant_mode"):
        meta_parts.append(f"**相机模式**: `{cam.get('dominant_mode')}`")
    meta_parts.append(f"**耗时**: `{tel.get('total_elapsed_sec', 0)}s`")
    if not is_bundle_only:
        meta_parts.append(f"**峰值显存**: `{tel.get('max_stage_vram_mb', 0)} MB`")
    lines = [
        f"\n## {header_title}（[`{format_timestamp(st)} → {format_timestamp(en)}`]({build_timestamp_url(target, st)})）",
        "- " + " | ".join(meta_parts),
    ]
    if bundle:
        if bundle.get("clip_path"):
            c_info = bundle.get("clip_info") or {}
            sc_int = (bundle.get("sidecar") or {}).get("clip_integrity") or {}
            has_aud = c_info.get("has_audio") if "has_audio" in c_info else sc_int.get("has_audio", True)
            aud_tag = "带音轨" if has_aud else "无音轨"
            lines.append(f"- **原生 MP4 切片（{aud_tag}）**: `{bundle['clip_path']}`")
        if bundle.get("slowmo_path"):
            lines.append(f"- **0.25x 慢放伴随切片（突破 VLM 1fps 盲区）**: `{bundle['slowmo_path']}`")
        if bundle.get("contact_sheet_path"):
            lines.append(f"- **全跨度联系表（Contact Sheet，请用 `read_file` 查看）**: `{bundle['contact_sheet_path']}`")
        if bundle.get("sidecar_path"):
            lines.append(f"- **结构化 Sidecar JSON**: `{bundle['sidecar_path']}`")
    if flow and flow.get("pair_count"):
        pk_t = _safe_f(flow.get("peak_residual_t"), st)
        lines.append(
            f"- **相机解耦密集光流（`{flow.get('backend')}`）**: 相机位移均值 `{flow.get('mean_camera_flow_px')}px` → "
            f"前景残差均值 `{flow.get('mean_residual_flow_px')}px`（峰值 `{flow.get('peak_residual_flow_px')}px` @ [{format_timestamp(pk_t)}]({build_timestamp_url(target, pk_t)})）"
        )
        if flow.get("overlay_path"):
            lines.append(f"  - 光流热力叠加图: `{flow['overlay_path']}`")
    if ents and (ents.get("entities") is not None or ents.get("backend")):
        d_mode = str(ents.get("discovery_mode") or "explicit_prompt")
        d_mode_zh = (
            "无提示自动实体发现"
            if d_mode == "prompt_free_auto"
            else ("混合自动+词表追踪" if d_mode == "hybrid_auto" else "开放词表指定追踪")
        )
        all_ents = [e for e in (ents.get("entities") or []) if isinstance(e, dict)]
        if not all_ents:
            lines.append(f"- **{d_mode_zh}（`{ents.get('backend', 'none')}`）**: 本窗口未发现可稳定追踪的目标实体（0 个）。")
        else:
            reid_cnt = int(_safe_f(ents.get("cross_cut_reid_count"), 0.0))
            hand_cnt = int(_safe_f(ents.get("hand_interacted_count"), 0.0))
            shot_cnt = int(_safe_f(ents.get("shot_count"), 1.0)) or 1
            det_be = str(ents.get("detector_backend") or "")
            hoi_be = str(ents.get("hoi_backend") or "")
            depth_be = str(ents.get("depth_backend") or "")
            extra_bits = [f"共 {ents.get('entity_count', len(all_ents))} 个实体", f"跨遮挡重现 `{ents.get('total_occlusion_reentries', 0)}` 次"]
            if det_be and det_be != "none":
                extra_bits.append(f"检测 `{det_be}`")
            if hoi_be and hoi_be != "none":
                extra_bits.append(f"HOI `{hoi_be}`")
            if depth_be and depth_be not in ("none", "skipped_cpu"):
                extra_bits.append(f"2.5D深度 `{depth_be}`")
            if shot_cnt >= 2 or reid_cnt > 0:
                extra_bits.append(f"跨切镜 Re-ID 保号 `{reid_cnt}` 次（`{shot_cnt}` 镜头，`{ents.get('reid_backend', 'n/a')}`）")
            if hand_cnt > 0:
                extra_bits.append(f"手部交互目标 `{hand_cnt}` 个")
            lines.append(f"- **{d_mode_zh}与跨镜头追踪（`{ents.get('backend')}`，{'，'.join(extra_bits)}）**:")
            # Prioritize high-salience entities (hand-touched -> cross-cut Re-ID -> visibility) so truncation never hides key hits!
            ranked_ents = sorted(
                all_ents,
                key=lambda e: (
                    1 if e.get("hand_touched") else 0,
                    len(e.get("cross_cut_reid_events") or []),
                    len(e.get("occlusion_events") or []),
                    _safe_f(e.get("visible_ratio"), 0.0),
                ),
                reverse=True,
            )
            for e in ranked_ents[:6]:
                occ = e.get("occlusion_events") or []
                reid_evs = e.get("cross_cut_reid_events") or []
                src = str(e.get("discovery_source") or "")
                src_tag = f" | 来源 `{src}`" if src else ""
                hand_tag = " | 🖐 **被手触碰/操作**" if e.get("hand_touched") else ""
                shots_p = e.get("shot_ids_present") or []
                shot_tag = f" | 出现镜头 `{'→'.join(f'S{s}' for s in shots_p)}`" if len(shots_p) >= 2 else ""
                occ_note = ""
                if occ:
                    o0 = occ[0] if isinstance(occ[0], dict) else {}
                    dis_t = _safe_f(o0.get("disappeared_t"), st)
                    reap_t = _safe_f(o0.get("reappeared_t"), dis_t)
                    occ_note = (
                        f" | **跨遮挡重现 {len(occ)} 次**（[{format_timestamp(dis_t)}]({build_timestamp_url(target, dis_t)})"
                        f"→[{format_timestamp(reap_t)}]({build_timestamp_url(target, reap_t)})）"
                    )
                reid_note = ""
                if reid_evs:
                    ev_bits = []
                    for ev in reid_evs[:3]:
                        if not isinstance(ev, dict):
                            continue
                        cut_t = _safe_f(ev.get("cut_t"), st)
                        ev_bits.append(
                            f"`S{ev.get('from_shot', '?')}→S{ev.get('to_shot', '?')}` @ "
                            f"[{format_timestamp(cut_t)}]({build_timestamp_url(target, cut_t)}) `sim={ev.get('similarity')}`"
                        )
                    if ev_bits:
                        reid_note = f" | **跨切镜保号 {len(reid_evs)} 次**（{'；'.join(ev_bits)}）"
                dir3d = str(e.get("direction_3d") or "").strip()
                raw_z = e.get("z_disp_norm")
                z_dz: float | None = None
                if raw_z is not None and not isinstance(raw_z, bool):
                    try:
                        z_val = float(raw_z)
                        if math.isfinite(z_val):
                            z_dz = z_val
                    except (TypeError, ValueError, OverflowError):
                        z_dz = None
                z_suffix = f" (`ΔZ={z_dz:+.2f}`)" if z_dz is not None else ""
                if dir3d == "approaching":
                    depth_tag = f" | 3D纵深 **逼近镜头**{z_suffix}"
                elif dir3d == "receding":
                    depth_tag = f" | 3D纵深 **远离镜头**{z_suffix}"
                elif dir3d == "camera_zoom_only":
                    depth_tag = " | 3D纵深 `仅镜头变焦（非真实逼近/远离）`"
                else:
                    depth_tag = ""
                vis_pct = int(round(_safe_f(e.get("visible_ratio"), 0.0) * 100))
                area_pct = round(_safe_f(e.get("mean_area_pct"), 0.0), 2)
                lines.append(
                    f"  - **#{e.get('obj_id', '?')} `{e.get('label', 'object')}`**: 可见率 `{vis_pct}%` | "
                    f"方向 `{e.get('direction', 'stationary')}`{depth_tag} | 平均面积 `{area_pct}%`{src_tag}{hand_tag}{shot_tag}{occ_note}{reid_note}"
                )
            if len(all_ents) > 6:
                lines.append(f"  - *（其余 {len(all_ents) - 6} 个较低显著度实体已省略，完整列表见 `sidecar.json` / `l3_tier2.json`）*")
            if ents.get("overlay_path"):
                lines.append(f"  - 实体掩码核验拼图: `{ents['overlay_path']}`")
    if pts and pts.get("track_count"):
        lines.append(
            f"- **CoTracker3 长程点追踪（`{pts.get('backend')}`）**: 活跃轨迹 `{pts.get('active_track_count')}/{pts.get('track_count')}` | "
            f"遮挡重现 `{pts.get('occlusion_reentry_tracks')}` 条 | 相机补偿主方向 `{pts.get('dominant_direction')}` | "
            f"平直度 `{pts.get('mean_straightness')}` | 峰值速度 `{pts.get('peak_speed_px_per_sec')} px/s`"
        )
        if pts.get("overlay_path"):
            lines.append(f"  - 长程点轨迹叠加图: `{pts['overlay_path']}`")
    return "\n".join(lines)


@mcp.tool()
def prepare_full_video(
    url_or_id: str,
    part: int = 1,
    include_visuals: bool = True,
    max_keyframes: int = 0,
    preferred_langs: str = "zh,en",
    enable_asr_fallback: bool = True,
    whisper_model: str = "auto",
    force_refresh: bool = False,
    cookies_from_browser: str = "",
    cookie_file: str = "",
    l3_mode: str = "auto",
    goal: str = "",
) -> str:
    """一键完整预处理整个视频：提取 00:00 至片尾全量逐字稿（无字幕自动离线语音转写）+ 场景变化关键帧、分层时空索引与 3x3 故事板拼图。

    完成此步骤后：
    1. 请使用 `read_file` 查看返回的 `storyboards` 故事板图片，直观掌握视频 PPT、代码、架构图和板书；
    2. 按分层时空导航依次调用 `read_video_segment` 完整阅读全部段落（1..N），确保不遗漏视频任何章节；
    3. 如需放大任意秒数的清晰代码/公式/手绘定稿帧、前后区域 Diff 或导出原生短视频切片，使用 `read_video_segment(..., zoom_timestamps=..., zoom_mode=...)`。

    Args:
        url_or_id: 视频链接、短链、BV 号 / YouTube 视频 ID，或本地视频文件路径 / `file:///...` URI（原生零拷贝支持 `.mp4/.mov/.mkv/.webm/.avi/.m4v` 及同目录 `.srt/.vtt` / 内嵌文本字幕）
        part: Bilibili 分P序号（默认 1）
        include_visuals: 是否同时抽取全片视觉关键帧与 3x3 故事板拼图（默认 True，强烈建议开启以阅读画面 PPT/代码）
        max_keyframes: 全片抽取的最大关键帧数量（默认 0 表示按时长自适应分配：<=15分钟30帧、15~35分钟42帧、35~75分钟54帧、>75分钟66帧；亦可显式传入 6~90）
        preferred_langs: 字幕语言优先级，逗号分隔（默认 "zh,en"）
        enable_asr_fallback: 无公开字幕时是否自动下载轻量音频并用本地 faster-whisper 全片转写（默认 True）
        whisper_model: 离线语音转写模型大小（默认 "auto"：英文自动选 base.en、<=10 分钟中文选 small、更长视频选 base；亦可手动指定 "tiny", "base", "small", "medium"）
        force_refresh: 是否忽略已有本地缓存重新提取（默认 False）
        cookies_from_browser: 可选浏览器名称以加载登录 Cookie（如 "edge", "chrome"）
        cookie_file: 可选 Netscape cookies.txt 路径（留空时自动读取 `${PLUGIN_DATA}/config.json` 中的 `cookie_file`）
        l3_mode: L3 通用动态视觉路由模式（默认 "auto"：屏幕/PPT/代码课保持纯 CPU 路线 A，实拍/3D/高动态视频自动调用独立 Python 3.12 GPU Worker；可选 "on" 强制开启或 "off" 禁用）
        goal: 可选学习目标（如 `"reproduce_code"` / `"debug"` / `"exam"` / `"overview"` 或具体问题），用于动态调权 Attention Hints 并按需提前运行代码演进与音画矛盾检测
    """
    target = resolve_video_target(url_or_id, part=part)
    effective_cookie_file = _resolve_cookie_file(cookie_file)
    effective_browser = _resolve_cookies_from_browser(cookies_from_browser)
    sdir = _session_dir(target.video_key)
    session_file = sdir / "session.json"

    existing_cached = _load_cached_session(target.video_key) if session_file.exists() else None
    local_stale = _is_local_cache_stale(target, existing_cached)
    eff_force_refresh = bool(force_refresh or local_stale)
    if eff_force_refresh:
        existing_cached = None
        shutil.rmtree(sdir / "l3", ignore_errors=True)
        shutil.rmtree(sdir / "visuals", ignore_errors=True)
    session: dict[str, Any] | None = None
    if not eff_force_refresh and existing_cached and existing_cached.get("segments"):
        has_v20_visuals = (not include_visuals) or (
            bool(existing_cached.get("storyboards"))
            and existing_cached.get("schema_version") in ("1.8", "2.0")
        )
        if has_v20_visuals:
            session = existing_cached
            dirty_cache = False
            if "audio_anchors" not in session or "attention_hints" not in session:
                dur_cached = float((session.get("metadata") or {}).get("duration_sec") or 0)
                anchors_cached = detect_audio_anchors(session.get("cues") or [], total_duration=dur_cached)
                hints_cached = build_attention_hints(
                    anchors_cached,
                    visual_events=session.get("visual_events") or [],
                    keyframes=session.get("keyframes") or [],
                    total_duration=dur_cached,
                    max_hints=recommended_attention_budget(dur_cached),
                )
                session["audio_anchors"] = anchors_cached
                session["attention_hints"] = hints_cached
                dirty_cache = True
            if "chapter_hierarchy" not in session:
                session["chapter_hierarchy"] = build_hierarchical_chapter_index(
                    session.get("segments") or [],
                    world_model=session.get("screen_world_model"),
                    visual_events=session.get("visual_events"),
                    attention_hints=session.get("attention_hints"),
                )
                dirty_cache = True
            if dirty_cache:
                try:
                    session_file.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
                except OSError:
                    pass

    if session is None:
        media_dir = sdir / "media"
        visual_dir = sdir / "visuals"

        meta_warning = ""
        precomputed_vis_scan: tuple[Path | None, str, dict[str, Any] | None] | None = None
        # Reuse cached metadata & transcript during seamless v1.4 -> v1.5 visual upgrade
        upgrading_cached = (not eff_force_refresh) and bool(existing_cached and existing_cached.get("cues") and existing_cached.get("metadata"))
        if upgrading_cached:
            meta = existing_cached["metadata"]
            transcript_data = {
                "cues": existing_cached["cues"],
                "cue_count": existing_cached.get("cue_count", len(existing_cached["cues"])),
                "total_chars": existing_cached.get("raw_text_chars", existing_cached.get("total_chars", 0)),
                "source": existing_cached.get("transcript_source", "cached"),
                "language": existing_cached.get("transcript_language", "unknown"),
            }
        else:
            try:
                meta = fetch_video_metadata(
                    target,
                    cookies_from_browser=effective_browser,
                    cookie_file=effective_cookie_file,
                )
            except Exception as meta_exc:
                if existing_cached and existing_cached.get("metadata"):
                    meta = existing_cached["metadata"]
                    meta_warning = f"实时元数据拉取受限（{meta_exc}），已自动复用本地缓存元数据继续离线处理。"
                    logger.warning(meta_warning)
                else:
                    return _format_metadata_access_error("视频预处理", target, meta_exc)

            # Warm-start persistent L3 Worker subprocess ONLY after metadata validation succeeds and ONLY when explicit
            # L3 mode is requested (NEVER on invalid URLs/missing files, and NEVER on auto/off so Route-A keeps 0 VRAM!).
            if (l3_mode or "").strip().lower() in ("on", "l3", "route_b", "b", "true", "1"):
                warm_data_dir = get_data_dir()

                def _warm_start_l3_worker(ddir: Path = warm_data_dir) -> None:
                    try:
                        c = get_l3_client(ddir)
                        h_fn = getattr(c, "health", None)
                        if callable(h_fn):
                            h_fn()
                    except Exception:
                        pass

                threading.Thread(target=_warm_start_l3_worker, daemon=True, name="vr-l3-warmstart").start()

            can_parallel_prescan = include_visuals and (extract_visuals_for_video is _ORIG_EXTRACT_VISUALS_FOR_VIDEO)
            if can_parallel_prescan:
                prescan_dur = float(meta.get("duration_sec") or 0.0)

                def _run_visual_prescan() -> tuple[Path | None, str, dict[str, Any] | None]:
                    v_p, s_err = ensure_video_stream(
                        target,
                        media_cache_dir=media_dir,
                        max_height=720,
                        cookies_from_browser=effective_browser,
                        cookie_file=effective_cookie_file,
                    )
                    if v_p is None:
                        return None, s_err, None
                    eff_dur = prescan_dur
                    if eff_dur <= 0.0:
                        try:
                            _, probed_dur = _probe_local_video_info(v_p)
                            if probed_dur > 0.0:
                                eff_dur = float(probed_dur)
                        except Exception:
                            pass
                    try:
                        sc = scan_visual_timeline(v_p, total_duration=eff_dur)
                    except Exception as sc_exc:
                        logger.debug("Parallel visual timeline prescan fallback (%s)", sc_exc)
                        return v_p, s_err, None
                    return v_p, s_err, sc

                with concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="vr-vis-scan") as vis_pool:
                    vis_future = vis_pool.submit(_run_visual_prescan)
                    transcript_data = extract_full_transcript(
                        target,
                        metadata=meta,
                        media_cache_dir=media_dir,
                        preferred_langs=preferred_langs,
                        enable_asr_fallback=enable_asr_fallback,
                        whisper_model=whisper_model,
                        cookies_from_browser=effective_browser,
                        cookie_file=effective_cookie_file,
                    )
                    precomputed_vis_scan = vis_future.result()
            else:
                transcript_data = extract_full_transcript(
                    target,
                    metadata=meta,
                    media_cache_dir=media_dir,
                    preferred_langs=preferred_langs,
                    enable_asr_fallback=enable_asr_fallback,
                    whisper_model=whisper_model,
                    cookies_from_browser=effective_browser,
                    cookie_file=effective_cookie_file,
                )
            # Never clobber good cached transcript with empty data if live refresh hit a rate/bot gate
            if transcript_data["cue_count"] == 0 and existing_cached and existing_cached.get("cues"):
                transcript_data = {
                    "cues": existing_cached["cues"],
                    "cue_count": existing_cached.get("cue_count", len(existing_cached["cues"])),
                    "total_chars": existing_cached.get("raw_text_chars", existing_cached.get("total_chars", 0)),
                    "source": f"{existing_cached.get('transcript_source', 'cached')} (preserved_cache)",
                    "language": existing_cached.get("transcript_language", "unknown"),
                }

        total_dur_sec = float(meta.get("duration_sec") or 0)
        audio_anchors = detect_audio_anchors(transcript_data["cues"], total_duration=total_dur_sec)

        keyframes: list[dict[str, Any]] = []
        storyboards: list[str] = []
        visual_timeline: dict[str, Any] = {}
        visual_events: list[dict[str, Any]] = []
        screen_world_model: dict[str, Any] = {}
        visual_source = "disabled"
        visual_error = ""
        if include_visuals:
            vis_kwargs: dict[str, Any] = {}
            if precomputed_vis_scan is not None and (extract_visuals_for_video is _ORIG_EXTRACT_VISUALS_FOR_VIDEO):
                vis_kwargs["precomputed_scan"] = precomputed_vis_scan
            vis = extract_visuals_for_video(
                target,
                media_cache_dir=media_dir,
                visual_dir=visual_dir,
                total_duration=total_dur_sec,
                chapters=meta.get("chapters") or [],
                max_keyframes=_recommended_keyframe_budget(total_dur_sec, max_keyframes),
                cookies_from_browser=effective_browser,
                cookie_file=effective_cookie_file,
                audio_anchors=audio_anchors,
                **vis_kwargs,
            )
            keyframes = vis.get("keyframes") or []
            storyboards = vis.get("storyboards") or []
            visual_timeline = vis.get("visual_timeline") or {}
            visual_events = vis.get("visual_events") or []
            screen_world_model = vis.get("screen_world_model") or {}
            visual_source = vis.get("visual_source") or "unavailable"
            visual_error = vis.get("visual_error") or ""
            preserved_legacy_visuals = False
            if not keyframes and existing_cached and existing_cached.get("keyframes"):
                preserved_legacy_visuals = True
                keyframes = existing_cached["keyframes"]
                storyboards = existing_cached.get("storyboards") or []
                visual_timeline = visual_timeline or existing_cached.get("visual_timeline") or {}
                visual_events = visual_events or existing_cached.get("visual_events") or []
                screen_world_model = screen_world_model or existing_cached.get("screen_world_model") or {}
                visual_source = f"{existing_cached.get('visual_source', 'cached')} (preserved_cache)"

        segments = build_video_segments(
            target,
            cues=transcript_data["cues"],
            chapters=meta.get("chapters") or [],
            total_duration=total_dur_sec,
            keyframes=keyframes,
        )
        for seg in segments:
            seg["activity_sparkline"] = build_activity_sparkline(
                visual_timeline,
                float(seg["start_time"]),
                float(seg["end_time"]),
            )
            seg["event_count"] = sum(
                1
                for ev in visual_events
                if float(ev.get("end", ev.get("t", 0.0))) >= float(seg["start_time"])
                and float(ev.get("start", ev.get("t", 0.0))) < float(seg["end_time"])
            )
        seg_total_chars = sum(int(seg.get("char_count") or 0) for seg in segments)

        attention_hints = build_attention_hints(
            audio_anchors,
            visual_events=visual_events,
            keyframes=keyframes,
            total_duration=total_dur_sec,
            max_hints=recommended_attention_budget(total_dur_sec),
        )
        chapter_hierarchy = build_hierarchical_chapter_index(
            segments,
            world_model=screen_world_model,
            visual_events=visual_events,
            attention_hints=attention_hints,
        )

        # Remove internal raw subtitle URLs before persisting
        clean_meta = {k: v for k, v in meta.items() if not k.startswith("_")}
        eff_schema = (
            str(existing_cached.get("schema_version") or "1.4")
            if (locals().get("preserved_legacy_visuals") and existing_cached)
            else "2.0"
        )
        session = {
            "schema_version": eff_schema,
            "video_key": target.video_key,
            "target": {
                "platform": target.platform,
                "canonical_url": target.canonical_url,
                "video_id": target.video_id,
                "part": target.part,
            },
            "metadata": clean_meta,
            "transcript_source": transcript_data["source"],
            "transcript_language": transcript_data["language"],
            "cue_count": transcript_data["cue_count"],
            "total_chars": seg_total_chars,
            "raw_text_chars": transcript_data["total_chars"],
            "cues": transcript_data["cues"],
            "audio_anchors": audio_anchors,
            "attention_hints": attention_hints,
            "visual_source": visual_source,
            "visual_error": visual_error,
            "visual_timeline": visual_timeline,
            "visual_events": visual_events,
            "screen_world_model": screen_world_model,
            "chapter_hierarchy": chapter_hierarchy,
            "meta_warning": meta_warning,
            "keyframes": keyframes,
            "storyboards": storyboards,
            "segments": segments,
        }
        if existing_cached and existing_cached.get("verified_snippets"):
            session["verified_snippets"] = existing_cached["verified_snippets"]
        if locals().get("preserved_legacy_visuals") and existing_cached and existing_cached.get("ocr_index"):
            session["ocr_index"] = existing_cached["ocr_index"]
        if effective_browser:
            session["cookies_from_browser"] = effective_browser
        session_file.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")

    meta = session["metadata"]
    segments = session["segments"]
    storyboards = session.get("storyboards") or []
    keyframes = session.get("keyframes") or []
    visual_source = session.get("visual_source") or "unknown"
    visual_error = session.get("visual_error") or ""

    is_local_sess = meta.get("platform") == "local" or target.platform == "local"
    raw_meta_url = str(meta.get("canonical_url") or target.canonical_url)
    display_meta_url = Path(raw_meta_url).resolve().as_uri() if is_local_sess and raw_meta_url else raw_meta_url

    out = [
        f"# 全片预处理完成：{meta.get('title')}",
        f"- **`video_key`**: `{session['video_key']}`",
        f"- **链接**: {display_meta_url}  |  **作者**: {meta.get('author') or '未知'}",
    ]
    if is_local_sess and raw_meta_url:
        out.append(f"- **本地路径**: `{raw_meta_url}`")
    out.extend(
        [
            f"- **全片时长**: `{meta.get('duration')}`  |  **总分段数**: `{len(segments)}` 段",
            f"- **文稿来源**: `{session['transcript_source']}` (语言: `{session['transcript_language']}`, 共 {session['cue_count']} 条字幕 / {session['total_chars']:,} 字)",
            f"- **视觉抽帧**: 来源 `{visual_source}`，共抽取 `{len(keyframes)}` 张关键帧，合成 `{len(storyboards)}` 张 3x3 故事板拼图",
        ]
    )
    if visual_error:
        out.append(f"- **视觉管道诊断**: {visual_error}")
    if session.get("meta_warning"):
        out.append(f"- **元数据诊断**: {session['meta_warning']}")

    if meta.get("total_parts", 1) > 1:
        out.append(
            f"- **多P提醒**: 该视频共有 `{meta['total_parts']}` 个分P，当前已加载 **P{meta.get('part', 1)}**。如需学习其他分P，请传入对应 `part` 参数。"
        )

    if storyboards:
        out.append("\n## 视觉故事板拼图（请调用 `read_file` 直接看图浏览全片 PPT/板书/画面）")
        for idx, sb_path in enumerate(storyboards, start=1):
            out.append(f"- Storyboard {idx}: `{sb_path}`")

    world_md = format_world_model_markdown(session.get("screen_world_model"), keyframes=keyframes)
    if world_md:
        out.append("\n" + world_md)

    # Smart Route A vs Route B (L3) routing: screen tutorials stay 100% lightweight CPU Route A;
    # live-action / 3D / high-motion videos (or explicit l3_mode="on") invoke decoupled Python 3.12 L3 GPU worker.
    t1_data: dict[str, Any] | None = None
    route_info = classify_video_routing(session, requested_mode=l3_mode)
    is_explicit_l3_off = route_info.get("reason") == "explicit_route_a"
    prev_l3_disabled = bool(session.get("l3_disabled"))
    session["l3_disabled"] = is_explicit_l3_off
    if eff_force_refresh and is_explicit_l3_off:
        (sdir / "l3" / "l3_tier1.json").unlink(missing_ok=True)
        action_events_path(sdir).unlink(missing_ok=True)
        session.pop("l3_tier1_ref", None)

    if route_info["route"] == "route_b_l3":
        t1_data, l3_note = _ensure_l3_tier1(
            target.video_key,
            session,
            sdir,
            target=target,
            cookies_from_browser=effective_browser,
            cookie_file=effective_cookie_file,
            force_refresh=eff_force_refresh,
        )
        if t1_data:
            out.append(_format_l3_tier1_markdown(t1_data, target, route_info))
        elif l3_note and (l3_mode or "").strip().lower() in ("on", "l3", "route_b", "b", "true", "1"):
            out.append(f"\n> L3 动态视觉提示：{l3_note}")

    # v2.2 Cognitive State & Evolution (code git-log, AV contradictions, silent counterexamples, UI timeline)
    # Automatically runs whenever OCR index is already cached OR `goal` explicitly targets code/debug/verify.
    goal_str = (goal or "").strip()
    want_proactive_cog = bool(
        goal_str
        and any(k in goal_str.lower() for k in ("reproduce", "code", "debug", "verify", "audit", "复现", "代码", "报错", "核对", "反例"))
    )
    if want_proactive_cog and keyframes and not ((session.get("ocr_index") or {}).get("items")):
        new_ocr = build_clean_deck_ocr_index(session, max_frames=min(45, len(keyframes)))
        if new_ocr.get("items"):
            session["ocr_index"] = new_ocr
            _save_session_atomic(sdir, session)

    cog_hints: list[dict[str, Any]] = []
    if (session.get("ocr_index") or {}).get("items"):
        cog_summary = build_cognitive_summary(session)
        session["cognitive_summary"] = cog_summary
        cog_hints = build_cognitive_attention_hints(cog_summary)
        cog_md = format_cognitive_summary_markdown(cog_summary, target)
        if cog_md:
            out.append(cog_md)

    l3_hotspots: list[dict[str, Any]] = (t1_data or {}).get("action_hotspots") or []
    dur_h = float(meta.get("duration_sec") or 0.0)
    session_dirty_l3 = prev_l3_disabled != is_explicit_l3_off

    if route_info["route"] == "route_a_screen":
        has_stale_l3_hints = any(
            str(h.get("kind") or "").startswith("l3_") or h.get("zoom_mode") == "l3_track"
            for h in (session.get("attention_hints") or [])
        )
        if has_stale_l3_hints:
            clean_ra_hints = build_attention_hints(
                session.get("audio_anchors") or [],
                visual_events=session.get("visual_events") or [],
                keyframes=keyframes,
                total_duration=dur_h,
                max_hints=recommended_attention_budget(dur_h),
                goal="",
                cognitive_hints=cog_hints or None,
                l3_hotspots=None,
            )
            session["attention_hints"] = clean_ra_hints
            session["chapter_hierarchy"] = build_hierarchical_chapter_index(
                segments,
                world_model=session.get("screen_world_model"),
                visual_events=session.get("visual_events"),
                attention_hints=clean_ra_hints,
            )
            session_dirty_l3 = True

    if l3_hotspots:
        # Always persist goal-neutral L3-enriched hints + chapter hierarchy for subsequent `read_video_segment` calls
        base_l3_hints = build_attention_hints(
            session.get("audio_anchors") or [],
            visual_events=session.get("visual_events") or [],
            keyframes=keyframes,
            total_duration=dur_h,
            max_hints=recommended_attention_budget(dur_h),
            goal="",
            cognitive_hints=cog_hints or None,
            l3_hotspots=l3_hotspots,
        )
        base_l3_hier = build_hierarchical_chapter_index(
            segments,
            world_model=session.get("screen_world_model"),
            visual_events=session.get("visual_events"),
            attention_hints=base_l3_hints,
        )
        session["attention_hints"] = base_l3_hints
        session["chapter_hierarchy"] = base_l3_hier
        session_dirty_l3 = True

    if session_dirty_l3:
        _save_session_atomic(sdir, session)

    eff_hints = session.get("attention_hints") or []
    if goal_str or (cog_hints and not l3_hotspots):
        eff_hints = build_attention_hints(
            session.get("audio_anchors") or [],
            visual_events=session.get("visual_events") or [],
            keyframes=keyframes,
            total_duration=dur_h,
            max_hints=recommended_attention_budget(dur_h),
            goal=goal_str,
            cognitive_hints=cog_hints or None,
            l3_hotspots=l3_hotspots or None,
        )
    if goal_str:
        out.append(f"\n> 🎯 **目标驱动模式（Goal）**: `{goal_str}`（已按目标重排重点审看清单并开启针对性认知核查）")

    hints_md = format_attention_hints_markdown(eff_hints)
    if hints_md:
        out.append("\n" + hints_md)

    if goal_str or (cog_hints and not l3_hotspots):
        ch_hier = build_hierarchical_chapter_index(
            segments,
            world_model=session.get("screen_world_model"),
            visual_events=session.get("visual_events"),
            attention_hints=eff_hints,
        )
    else:
        ch_hier = session.get("chapter_hierarchy") or build_hierarchical_chapter_index(
            segments,
            world_model=session.get("screen_world_model"),
            visual_events=session.get("visual_events"),
            attention_hints=session.get("attention_hints"),
        )
    hier_md = format_hierarchical_index_markdown(ch_hier)
    if hier_md:
        out.append("\n" + hier_md)
    else:
        out.append(f"\n## 全片分段精读导航（共 {len(segments)} 段 —— 请完整阅读 1..{len(segments)} 段，切勿跳读）")
        for seg in segments:
            out.append(
                f"- **Segment {seg['segment_index']}/{len(segments)}** [`{seg['start_label']} - {seg['end_label']}`] "
                f"**{seg['title']}** — 文稿 {seg['char_count']} 字, 关键帧 {len(seg.get('keyframes') or [])} 张"
            )

    # Auto-inline complete transcript when short enough so short videos need zero extra tool calls
    if len(segments) <= 2 and session["total_chars"] <= 12000 and session["total_chars"] > 0:
        out.append("\n---\n## 全片完整逐字稿（短片已自动内联全部段落）")
        for seg in segments:
            out.append(
                f"\n### Segment {seg['segment_index']}/{len(segments)}: {seg['title']} "
                f"(`{seg['start_label']} - {seg['end_label']}` | [跳转原片]({seg['deep_link']}))"
            )
            for kf in seg.get("keyframes") or []:
                tags: list[str] = []
                if kf.get("state_id"):
                    tags.append(str(kf["state_id"]))
                if kf.get("progressive_from_label"):
                    tags.append(f"渐进终态 {kf['progressive_from_label']}→{kf['timestamp_label']}")
                elif kf.get("is_final_state"):
                    tags.append("终态")
                tag_str = f" ({' · '.join(tags)})" if tags else ""
                out.append(f"  - 🖼️ 画面帧 `[{kf['timestamp_label']}]`{tag_str}: `{kf['path']}`")
            out.append(seg["transcript"] or "（本段无语音文稿，请结合上方关键帧画面阅读）")
    else:
        out.append(
            f"\n> 下一步：请调用 `read_video_segment(video_key=\"{session['video_key']}\", start_segment=1, end_segment=3)` "
            f"按序分批读完全部 {len(segments)} 个段落，并结合 `read_file` 查看关键画面。"
        )

    return "\n".join(out)


@mcp.tool()
def read_video_segment(
    video_key: str,
    start_segment: int = 1,
    end_segment: int = 0,
    include_keyframes: bool = True,
    zoom_timestamps: str = "",
    zoom_region: str = "",
    zoom_mode: str = "auto",
    layout: str = "interleaved",
    cookies_from_browser: str = "",
    cookie_file: str = "",
    track_entities: str = "",
    prediction: str = "",
) -> str:
    """按段落序号无损读取视频完整带时间戳逐字稿、视觉动态事件与关键画面帧路径，并支持按需抽取指定秒数高清放大帧、运动残影图、滚动全景拼接图及可选 L3 深度实体/长程点追踪与切片包。

    支持单段读取（仅传 `start_segment`）或连续多段批量读取（如 `start_segment=1, end_segment=3`），
    用于从头到尾 100% 读完中长视频。

    Args:
        video_key: `prepare_full_video` 返回的视频缓存标识（如 "bilibili_BV1xxx_p1" 或 "youtube_xxxx"）
        start_segment: 起始段落编号（从 1 开始）
        end_segment: 结束段落编号（默认 0 表示仅读取 `start_segment` 单段；可设为更大值一次连读多段）
        include_keyframes: 是否列出该时间段关联的高清关键帧图片路径（默认 True）
        zoom_timestamps: 可选视觉放大镜与高密动作连拍参数：支持逗号分隔时间点（如 "01:52, 06:29"）或亚秒级动作连拍区间（如 "08:47-08:50@0.25" 或 "120-140:5"，步长最低 0.1s、最多 36 帧，>=4 帧自动合成连拍接触表）
        zoom_region: 可选空间区域放大裁剪参数，配合 `zoom_timestamps` 使用：支持方位词（如 `"右下"`、`"中央"`、`"bottom-right"`）或归一化边界框 `"x0,y0,x1,y1"`（如 `"0.5,0.65,1.0,1.0"`）
        zoom_mode: 连拍视觉合成模式，默认 `"auto"`（2 帧局部变化自动输出结构化区域文本/色彩 Diff；滚动自动拼接全景图；>=3 帧连续动作自动合成运动残影轨迹图或光标点击追踪）；可选 `"diff"`、`"clip"`、`"motion"`、`"panorama"`、`"frames"`，以及可选 L3 GPU 模式 `"l3_track"`（支持无提示自动发现运动显著/开放类别目标 + 跨切镜视觉 Re-ID 保号 + SAM 2.1 跨遮挡追踪 + CoTracker3 长程点追踪 + 相机解耦光流 + 原生切片包）与 `"l3_bundle"`（快速导出带音轨 H.264/AAC + 0.25x 慢放 + 全跨度联系表 + Sidecar）
        layout: 输出排版模式，默认 `"interleaved"`（按时间轴交织输出逐字稿、视觉事件流、视觉活跃度曲线与关键帧）；传入 `"classic"` 恢复传统分离式输出
        cookies_from_browser: 可选浏览器名称以加载登录 Cookie（留空时自动复用 `prepare_full_video` 阶段或 `${PLUGIN_DATA}/config.json` 配置）
        cookie_file: 可选 Netscape cookies.txt 路径（留空时自动读取 `${PLUGIN_DATA}/config.json`）
        track_entities: 可选，逗号分隔的开放词表目标实体提示词（如 `"person, bicycle"`、`"cup, wrench"`）；留空或传入 `"auto"` 且 `zoom_mode="l3_track"` 时自动启用**4,585 类开放世界无提示实体发现与双域实拍手物交互（HOI）追踪**（`yoloe-26s-seg-pf` + `MediaPipe HandLandmarker` + `yolo26n-pose` + 相机解耦运动显著性 + 跨切镜视觉 Re-ID 保号，无新权重时自动优雅回退至 `yoloe-11s-seg` 超类发现）；传入具体词表时自动拉起 L3 Tier-2 跨遮挡与跨切镜追踪（无 GPU Worker 时自动优雅回退至路线 A）
        prediction: 可选，先猜后看（Predict–Verify）协议：在读取本段前写下你的 1~2 句预期，引擎将自动把它与本段实际发生的视觉事件、音画矛盾和代码变更做对照
    """
    session = _load_cached_session(video_key.strip())
    if not session:
        return f"未找到 `{video_key}` 的缓存数据，请先调用 `prepare_full_video`。"

    segments: list[dict[str, Any]] = session.get("segments") or []
    total = len(segments)
    if total == 0:
        return "该视频暂无分段数据。"

    st_idx = max(1, min(int(start_segment), total))
    et_idx = st_idx if int(end_segment or 0) < st_idx else min(int(end_segment), total)

    out: list[str] = [
        f"# 视频精读分段：{session['metadata'].get('title')} (Segment {st_idx}..{et_idx} / 共 {total} 段)"
    ]

    # v2.2 Predict-Verify Protocol: juxtapose caller's pre-reading prediction against actual segment events/conflicts
    if (prediction or "").strip():
        seg_lo = float(segments[st_idx - 1].get("start_time", 0.0))
        seg_hi = float(segments[et_idx - 1].get("end_time", seg_lo))
        pv_signals: list[str] = []
        for ev in session.get("visual_events") or []:
            es = float(ev.get("start", ev.get("t", -1.0)))
            ee = float(ev.get("end", es))
            if ee >= seg_lo and es <= seg_hi:
                pv_signals.append(f"`{format_timestamp(es)}` 视觉事件 `{ev.get('type')}` ({ev.get('loc', '')})")
        for anc in session.get("audio_anchors") or []:
            at = float(anc.get("t", anc.get("start", -1.0)))
            if seg_lo <= at <= seg_hi and anc.get("type") == "correction":
                pv_signals.append(f"`{format_timestamp(at)}` 纠正/撤回信号「{anc.get('matched')}」")
        cog = session.get("cognitive_summary") or {}
        for nc in (cog.get("av_contradictions") or {}).get("numeric_contradictions") or []:
            if seg_lo <= float(nc.get("t", -1.0)) <= seg_hi:
                pv_signals.append(
                    f"`{format_timestamp(float(nc['t']))}` ⚠️ 音画矛盾：`{nc['variable']}` 口述 `{nc['spoken_value']}` ≠ 画面 `{nc['screen_value']}`"
                )
        for ce in (cog.get("av_contradictions") or {}).get("silent_counterexamples") or []:
            if seg_lo <= float(ce.get("t", -1.0)) <= seg_hi:
                pv_signals.append(
                    f"`{format_timestamp(float(ce['t']))}` ⚠️ 静默反例：画面出现 `{', '.join(ce.get('error_tokens') or [])}`"
                )
        out.append(
            "\n## 预测—验证对照（Predict–Verify）\n"
            f"- **读前预期**: {prediction.strip()}\n"
            f"- **本段实际高信号事件**: {('；'.join(pv_signals[:6]) if pv_signals else '本段无显著视觉突变/纠正信号，请核对下方逐字稿与画面是否有认知偏差')}\n"
            "> 提示：若实际结果与你的读前预期不同，请直接记入笔记的「意外与坑点（Prediction Errors）」章节。"
        )

    if zoom_timestamps.strip():
        target = _target_from_session(session)
        sdir = _session_dir(session["video_key"])
        z_mode = (zoom_mode or "auto").strip().lower()
        eff_browser = _resolve_cookies_from_browser(cookies_from_browser, session=session)
        eff_cookie = _resolve_cookie_file(cookie_file)
        z_frames: list[dict[str, Any]] = []
        z_err = ""
        explicit_entities = _parse_explicit_track_entities(track_entities)
        # Never let `track_entities="auto"` or punctuation-only strings hijack Route A modes (`auto`/`diff`/`panorama`)!
        want_l3_tier2 = (z_mode in ("l3_track", "l3_bundle")) or (
            bool(explicit_entities) and z_mode in ("auto", "l3_track", "l3_bundle")
        )
        handled_by_l3 = False

        if want_l3_tier2:
            clip_span = _parse_clip_interval(zoom_timestamps)
            vpath_l3, apath_l3 = _find_session_media_paths(sdir, session=session, target=target)
            l3_client = get_l3_client(get_data_dir())
            if clip_span is not None and vpath_l3 is not None and l3_client.is_available():
                apath_l3 = _maybe_ensure_l3_audio(
                    target,
                    sdir,
                    vpath_l3,
                    apath_l3,
                    cookies_from_browser=eff_browser,
                    cookie_file=eff_cookie,
                )
                c_st, c_en = clip_span
                req_en = c_en
                dur_meta = float((session.get("metadata") or {}).get("duration_sec") or 0.0)
                c_st = max(0.0, c_st)
                if dur_meta > 0.0:
                    c_st = min(c_st, max(0.0, dur_meta - 0.5))
                if c_en <= c_st + 0.25:
                    c_en = c_st + 5.0
                was_clamped = (c_en - c_st) > 15.0
                c_en = min(c_st + 15.0, c_en)
                if dur_meta > 0.0:
                    c_en = min(dur_meta, c_en)
                if c_en <= c_st + 0.1:
                    c_st = max(0.0, c_en - 1.0)

                # Slice transcript cues & cached Tier-1 acoustic events for sidecar.json completeness
                t_excerpt = [
                    {
                        "start": round(float(c.get("start", 0.0)), 2),
                        "end": round(float(c.get("end", 0.0)), 2),
                        "text": str(c.get("text") or ""),
                    }
                    for c in (session.get("cues") or [])
                    if float(c.get("end", 0.0)) >= c_st and float(c.get("start", 0.0)) <= c_en
                ][:40]
                a_excerpt: list[dict[str, Any]] = []
                t1_json = sdir / "l3" / "l3_tier1.json"
                if t1_json.is_file():
                    try:
                        t1_data = json.loads(t1_json.read_text(encoding="utf-8"))
                        a_excerpt = [
                            ev
                            for ev in ((t1_data.get("audio_summary") or {}).get("events") or [])
                            if float(ev.get("end_sec", 0.0)) >= c_st and float(ev.get("start_sec", 0.0)) <= c_en
                        ][:20]
                    except Exception:
                        pass

                is_fast_bundle = (z_mode == "l3_bundle") and (not explicit_entities)
                eff_action = "l3_bundle" if is_fast_bundle else "l3_track"
                raw_toks = [
                    t.strip().lower()
                    for t in (track_entities or "").replace(";", ",").replace("，", ",").split(",")
                    if t.strip()
                ]
                has_auto_tok = any(t in _L3_AUTO_ENTITY_TOKENS for t in raw_toks)
                prompt_canon = (
                    ",".join(sorted(e.lower() for e in explicit_entities)) + ("+__auto__" if has_auto_tok else "")
                    if explicit_entities
                    else "__auto__"
                )
                key_sig = hashlib.sha1(f"{eff_action}|{prompt_canon}".encode("utf-8")).hexdigest()[:8]
                t2_dir = sdir / "l3" / f"tier2_{int(round(c_st * 10))}_{int(round(c_en * 10))}_{key_sig}"

                notes_l3: list[str] = []
                if was_clamped:
                    notes_l3.append(f"L3 窗口已从 `{format_timestamp(req_en)}` 自动截断至 15s 上限 `{format_timestamp(c_en)}`。")
                if (zoom_region or "").strip():
                    notes_l3.append("L3 深度追踪/切片包基于全画面上下文执行，已忽略局部 `zoom_region` 裁剪参数。")

                if is_fast_bundle:
                    resp_b = l3_client.call(
                        "export_clip_bundle",
                        {
                            "video_path": str(vpath_l3),
                            "audio_path": str(apath_l3) if apath_l3 else None,
                            "bundle_dir": str(t2_dir / "bundle"),
                            "start_sec": c_st,
                            "end_sec": c_en,
                            "include_slowmo": (c_en - c_st) <= 6.0,
                            "audio_events": a_excerpt or None,
                            "transcript_excerpt": t_excerpt or None,
                        },
                        timeout_sec=120.0,
                    )
                    if resp_b.get("ok"):
                        bd = resp_b.get("result") or {}
                        b_wrap = {
                            "window": {"start_sec": c_st, "end_sec": c_en},
                            "clip_bundle": bd,
                            "telemetry": {"total_elapsed_sec": resp_b.get("worker_elapsed_sec", 0), "max_stage_vram_mb": 0},
                        }
                        out.append(_format_l3_tier2_markdown(b_wrap, target))
                        if notes_l3:
                            out.append("> " + " ".join(notes_l3))
                        handled_by_l3 = True
                    else:
                        out.append(f"\n> L3 ClipBundle 导出失败（{resp_b.get('error')}），已自动回退至路线 A。")
                else:
                    # Pass normalized explicit prompts (or None for prompt-free auto-discovery / hybrid when `"auto"` also present)
                    eff_prompts = track_entities.strip() if explicit_entities else None
                    resp_t2 = l3_client.call(
                        "tier2_analyze",
                        {
                            "video_path": str(vpath_l3),
                            "audio_path": str(apath_l3) if apath_l3 else None,
                            "out_dir": str(t2_dir),
                            "start_sec": c_st,
                            "end_sec": c_en,
                            "entity_prompts": eff_prompts,
                            "analysis_fps": 4.0,
                            "include_slowmo": (c_en - c_st) <= 6.0,
                            "audio_events": a_excerpt or None,
                            "transcript_excerpt": t_excerpt or None,
                        },
                        timeout_sec=180.0,
                    )
                    if resp_t2.get("ok"):
                        t2_res = resp_t2.get("result") or {}
                        upsert_tier2_verified_event(sdir, session["video_key"], t2_res)
                        out.append(_format_l3_tier2_markdown(t2_res, target))
                        if notes_l3:
                            out.append("> " + " ".join(notes_l3))
                        handled_by_l3 = True
                    else:
                        out.append(f"\n> L3 Tier-2 深度追踪调用失败（{resp_t2.get('error')}），已自动回退至路线 A。")
            else:
                reason = (
                    "无法解析时间区间"
                    if clip_span is None
                    else ("本地缓存无完整视频流" if vpath_l3 is None else "未检测到 Python 3.12 L3 GPU Worker")
                )
                out.append(f"\n> L3 深度追踪/切片包未触发（{reason}），已自动回退至路线 A 轻量视觉工具。")
            if (not handled_by_l3) and z_mode in ("l3_track", "l3_bundle"):
                z_mode = "clip"

        if handled_by_l3:
            pass
        elif z_mode == "clip":
            clip_span = _parse_clip_interval(zoom_timestamps)
            if clip_span is not None:
                clip_st, clip_en = clip_span
                clip_meta, clip_err = extract_video_clip(
                    target,
                    media_cache_dir=sdir / "media",
                    visual_dir=sdir / "visuals",
                    start_sec=clip_st,
                    end_sec=clip_en,
                    cookies_from_browser=eff_browser,
                    cookie_file=eff_cookie,
                    zoom_region=zoom_region,
                )
                if clip_meta:
                    reg_bit = f" | 裁剪区域 `{clip_meta['region']}`" if clip_meta.get("region") else ""
                    out.append(
                        "\n## 原生动态短视频切片（Native Video Clip，无声纯画面切片，保留连续动作与原始帧率；如宿主支持原生视频输入可直接用 `read_file` 观看）\n"
                        f"- **短视频切片路径**: `{clip_meta['path']}`\n"
                        f"- **切片信息**: [`{clip_meta['start_label']} → {clip_meta['end_label']}`]({clip_meta['deep_link']}) "
                        f"（无声纯画面，时长 `{clip_meta['duration_sec']}s` | `{clip_meta['width']}x{clip_meta['height']}` @ `{clip_meta['fps']}fps` | "
                        f"`{clip_meta['size_mb']} MB` | `{clip_meta['codec']}` / `{clip_meta['source_tier']}`{reg_bit}）"
                    )
                else:
                    out.append(f"\n> 原生短视频切片导出失败（{clip_err}），可改用 `zoom_mode=\"auto\"` 查看高清连拍帧。")
            else:
                out.append(f"\n> 原生短视频切片提示：无法解析时间区间 `{zoom_timestamps}`（示例：`\"00:10-00:16\"` 或 `\"00:10, 00:16\"`）。")
        else:
            ts_list = _parse_timestamp_spec(zoom_timestamps)
            if ts_list:
                need_synth = z_mode in ("auto", "motion", "panorama", "diff") and len(ts_list) >= 2
                z_frames, z_err = extract_precision_frames(
                    target,
                    media_cache_dir=sdir / "media",
                    visual_dir=sdir / "visuals",
                    timestamps=ts_list,
                    cookies_from_browser=eff_browser,
                    cookie_file=eff_cookie,
                    zoom_region=zoom_region,
                    include_raw=need_synth,
                )
            if z_frames:
                inspected_dir = sdir / "visuals" / "inspected"
                pano: dict[str, Any] | None = None
                if z_mode in ("auto", "panorama") and len(z_frames) >= 2:
                    pano = stitch_scroll_panorama(
                        z_frames,
                        inspected_dir,
                        min_valid_steps=1 if z_mode == "panorama" else 2,
                    )
                    if pano:
                        dir_zh = "向下滚动" if pano["direction"] == "down" else "向上滚动"
                        out.append(
                            "\n## 滚动全景拼接图（Scroll Panorama，已将连续滚动的长代码/文档拼为单张完整长图，请用 `read_file` 查看）\n"
                            f"- **全景图路径**: `{pano['path']}`\n"
                            f"- **滚动遥测**: {dir_zh} `+{pano['total_scroll_px']}px`（{pano['height_ratio']}x 视口高度，拼接 {pano['stitched_steps']} 步，对齐相关度 `{pano['mean_corr']}`）"
                        )
                    elif z_mode == "panorama":
                        out.append("\n> 滚动全景拼接提示：该区间未检测到稳定一致的垂直滚动位移，请检查区间或改用 `zoom_mode=\"motion\"`。")

                # Structured Region Code/Formula/UI Text Diff (`zoom_mode="diff"` OR automatic for 2-frame non-scroll compares)
                if len(z_frames) >= 2 and (z_mode == "diff" or (z_mode == "auto" and len(z_frames) == 2 and pano is None)):
                    fa, fb = z_frames[0], z_frames[-1]
                    if fa.get("rgb") is not None and fb.get("rgb") is not None:
                        rdiff = compute_structured_region_diff(
                            fa["rgb"],
                            fb["rgb"],
                            ts_a=float(fa["timestamp"]),
                            ts_b=float(fb["timestamp"]),
                            ts_a_lbl=str(fa["timestamp_label"]),
                            ts_b_lbl=str(fb["timestamp_label"]),
                            out_dir=inspected_dir,
                            run_ocr=True,
                            region_tag=zoom_region,
                            skip_full_cut_card=(z_mode == "auto"),
                        )
                        if z_mode == "diff" or (rdiff.get("has_changes") and not rdiff.get("is_full_cut")):
                            out.append(format_region_diff_markdown(rdiff, str(fa["timestamp_label"]), str(fb["timestamp_label"])))

                # In auto mode, synthesize Motion Composite unless a high-confidence scroll panorama already captured pure scrolling
                mc: dict[str, Any] | None = None
                skip_motion_for_pure_scroll = z_mode == "auto" and pano is not None and float(pano.get("mean_corr", 0.0)) >= 0.80
                if z_mode in ("auto", "motion") and len(z_frames) >= 3 and not skip_motion_for_pure_scroll:
                    mc = build_motion_composite(z_frames, inspected_dir, save_unreliable=(z_mode == "motion"))
                    if mc and (mc.get("reliable") or z_mode == "motion"):
                        if mc.get("mode") == "drawing_order":
                            out.append(
                                "\n## 绘制顺序图（Drawing Order：蓝=先画 → 青 → 黄 → 红=后画，请用 `read_file` 一图看清笔画出现先后）\n"
                                f"- **绘制顺序图路径**: `{mc['path']}`\n"
                                f"- **绘制遥测**: 累积绘制（Drawing Order） | 笔画覆盖面积 `{mc['motion_coverage_pct']}%` | "
                                f"时长 `{mc['duration_sec']}s`（`{mc['frame_count']}` 帧）"
                            )
                        else:
                            if mc.get("reliable"):
                                if mc.get("subjects"):
                                    subj_bits = "；".join(
                                        f"#{s['id']} `{s['direction']}`（{s['pacing']}，`{s['start_pos']}`→`{s['end_pos']}`）"
                                        for s in mc["subjects"]
                                    )
                                    telemetry = (
                                        f"- **多主体运动遥测（共 {len(mc['subjects'])} 个独立主体）**: {subj_bits} | "
                                        f"运动面积 `{mc['motion_coverage_pct']}%`"
                                    )
                                else:
                                    rev_note = f" | 折返次数 `{mc['reversals']}`" if mc.get("reversals") else ""
                                    telemetry = (
                                        f"- **运动遥测**: 方向 `{mc['dominant_direction']}` | 节奏 `{mc['pacing']}` | "
                                        f"起点 `{mc['start_loc']} {mc['start_pos']}` → 终点 `{mc['end_loc']} {mc['end_pos']}` | "
                                        f"平直度 `{mc['straightness']}`{rev_note} | 运动面积 `{mc['motion_coverage_pct']}%`"
                                    )
                            else:
                                telemetry = (
                                    f"- ⚠️ **低可信**：{'；'.join(mc['unreliable_reasons'])}。残影图仅供参考，方向/节奏遥测已省略，请以下方连拍拼图为准。"
                                )
                            out.append(
                                "\n## 运动残影轨迹图（Motion Composite：蓝=起点 → 青 → 黄 → 红=终点，请用 `read_file` 一图看懂运动弧线与节奏）\n"
                                f"- **残影图路径**: `{mc['path']}`\n" + telemetry
                            )
                    elif mc:
                        out.append(
                            f"\n> 运动残影图已自动省略：{'；'.join(mc['unreliable_reasons'])}，残影叠加会产生误导。请直接审看下方连拍拼图（如确需查看可传 `zoom_mode=\"motion\"`）。"
                        )
                        # On static-screen UI bursts where onion-skin is omitted, check for compact cursor/click trajectory
                        cursor_info = track_cursor_in_burst(z_frames)
                        if cursor_info:
                            c_line = (
                                f"- **光标/指针轨迹**: `{cursor_info['start_loc']} {cursor_info['start_pos']}` → "
                                f"`{cursor_info['end_loc']} {cursor_info['end_pos']}`（追踪 {cursor_info['tracked_frames']} 帧）"
                            )
                            if cursor_info.get("click_hotspot"):
                                hs = cursor_info["click_hotspot"]
                                c_line += (
                                    f" | **疑似点击热点**: `{hs['loc']} {hs['pos']}` @ `{format_timestamp(hs['t'])}`"
                                    f"（随后触发 `{hs['triggered_ui_loc']}` 变化）→ `zoom_region=\"{hs['zoom_region']}\"`"
                                )
                            elif cursor_info.get("hover_hesitation"):
                                hh = cursor_info["hover_hesitation"]
                                c_line += (
                                    f" | **悬停犹豫（未点击）**: `{hh['loc']} {hh['pos']}` 停留 `{hh['dwell_sec']}s`"
                                    f"（`{format_timestamp(hh['start_t'])}→{format_timestamp(hh['end_t'])}`，未触发界面变化）"
                                )
                            out.append(c_line)

                has_reliable_synth = bool(pano) or bool(mc and mc.get("reliable"))
                burst_sheets = build_motion_burst_sheets(z_frames, inspected_dir)
                if burst_sheets:
                    if pano:
                        b_hint = f"备选：上方滚动全景图已完整可读时可跳过，仅需核对局部时刻再用 `read_file` 查看，共 {len(burst_sheets)} 张"
                    elif mc and mc.get("reliable"):
                        b_hint = f"按需核验：优先看上方合成图；遇往复重叠/多主体交错/遮挡时再用 `read_file` 审看连拍，共 {len(burst_sheets)} 张"
                    else:
                        b_hint = f"共 {len(burst_sheets)} 张，请用 `read_file` 连续审看动作过程"
                    out.append(f"\n## 高密动作连拍拼图（Motion Burst Contact Sheet，{b_hint}）")
                    for b_idx, b_path in enumerate(burst_sheets, start=1):
                        out.append(f"- Motion Burst {b_idx}: `{b_path}`")
                z_hint = (
                    f"共 {len(z_frames)} 张，备选原图：上方合成图已清晰时可跳过，仅需看局部细节再 `read_file`"
                    if has_reliable_synth
                    else f"共 {len(z_frames)} 张，请用 `read_file` 查看"
                )
                out.append(f"\n## 视觉放大镜高清帧（{z_hint}）")
                for zf in z_frames:
                    out.append(f"- **[`{zf['timestamp_label']}`]({zf['deep_link']})**: `{zf['path']}`")
            elif z_err:
                out.append(f"\n> 视觉放大镜提示：未能抽取高清帧（{z_err}）")
    accumulated_chars = 0
    max_batch_chars = 28000
    use_interleaved = (layout or "interleaved").strip().lower() != "classic"
    all_cues: list[dict[str, Any]] = session.get("cues") or []
    all_events: list[dict[str, Any]] = session.get("visual_events") or []
    all_anchors: list[dict[str, Any]] = session.get("audio_anchors") or []
    v_timeline: dict[str, Any] = session.get("visual_timeline") or {}
    hier_nodes = session.get("chapter_hierarchy") or build_hierarchical_chapter_index(
        segments,
        world_model=session.get("screen_world_model"),
        visual_events=all_events,
        attention_hints=session.get("attention_hints"),
    )
    hier_by_idx = {int(n.get("segment_index") or 0): n for n in hier_nodes}
    sdir_seg = _session_dir(session["video_key"])
    target_seg = _target_from_session(session)
    has_l3_events_store = (not bool(session.get("l3_disabled"))) and action_events_path(sdir_seg).is_file()

    for idx in range(st_idx - 1, et_idx):
        seg = segments[idx]
        kfs = seg.get("keyframes") or []
        if use_interleaved and (all_cues or all_events or kfs):
            body_text = render_interleaved_segment(
                seg,
                cues=all_cues,
                visual_events=all_events,
                audio_anchors=all_anchors,
                keyframes=kfs,
                include_keyframes=include_keyframes,
            )
            seg_chars = len(body_text)
        else:
            body_text = seg["transcript"] if seg["transcript"] else "（本段无语音对白，请通过关键帧查看纯画面演示）"
            seg_chars = int(seg.get("char_count") or len(body_text))

        if accumulated_chars > 0 and accumulated_chars + seg_chars > max_batch_chars:
            out.append(
                f"\n> ⚠️ 为防止单次响应过长，已在第 {seg['segment_index'] - 1} 段暂停；"
                f"请继续调用 `read_video_segment(video_key=\"{video_key}\", start_segment={seg['segment_index']}, end_segment={et_idx})` 读取后续段落。"
            )
            break

        out.append(
            f"\n## Segment {seg['segment_index']}/{total}: {seg['title']}\n"
            f"- **时间范围**: `{seg['start_label']} - {seg['end_label']}`  |  **直达原视频**: {seg['deep_link']}"
        )
        hnode = hier_by_idx.get(int(seg["segment_index"]))
        if hnode:
            if hnode.get("state_ids"):
                out.append(f"- **本段屏幕状态**: `{' → '.join(hnode['state_ids'][:10])}`")
            local_hints = hnode.get("local_hints") or []
            if local_hints:
                lh_parts: list[str] = []
                for lh in local_hints[:3]:
                    zm_s = f', zoom_mode="{lh["zoom_mode"]}"' if lh.get("zoom_mode") else ""
                    lh_parts.append(f'`{lh["kind"]}` `{lh["zoom"]}`{zm_s}（{lh["why"]}）')
                out.append(f"- **本段重点审看**: {'；'.join(lh_parts)}")
        spark = seg.get("activity_sparkline") or build_activity_sparkline(
            v_timeline, float(seg["start_time"]), float(seg["end_time"])
        )
        if spark:
            out.append(f"- **视觉活跃度** `{seg['start_label']}→{seg['end_label']}`: `{spark}`")
        if has_l3_events_store:
            l3_seg_md = format_segment_l3_foveation_markdown(
                sdir_seg,
                target_seg,
                float(seg["start_time"]),
                float(seg["end_time"]),
                is_last_segment=(int(seg["segment_index"]) == total),
            )
            if l3_seg_md:
                out.append(l3_seg_md)

        if use_interleaved and (all_cues or all_events or kfs):
            out.append("\n### 音画交织稿")
            out.append(body_text)
        else:
            if include_keyframes and kfs:
                out.append("- **本段高清关键帧（可用 `read_file` 查看 PPT/代码/图表细节）**:")
                for kf in kfs:
                    kf_lbl = kf.get("timestamp_label") or format_timestamp(float(kf.get("timestamp") or 0.0))
                    kf_rsn = kf.get("reason") or "keyframe"
                    out.append(f"  - `[{kf_lbl}]` ({kf_rsn}): `{kf.get('path', '')}`")
            out.append("\n### 逐字稿内容")
            out.append(body_text)
        accumulated_chars += seg_chars

    return "\n".join(out)


@mcp.tool()
def search_in_video(
    video_key: str,
    keyword: str = "",
    max_hits: int = 20,
    search_visuals: bool = True,
    event_type: str = "",
    state_id: str = "",
    visual_query: str = "",
    audio_query: str = "",
    use_l3: str = "auto",
) -> str:
    """在已预处理的完整视频中进行跨模态检索：同时搜索语音逐字稿、全关键帧布局感知 OCR 画面文字、本地 SigLIP2 多语种视觉语义搜图、动态视觉事件、屏幕状态，以及可选 L3 非语音声学事件（CED-Mini）与多模态 RRF 融合检索。

    当 ASR 语音转写错听专有名词、代码标识符、报错信息、公式或医学/工程术语时，画面文字 OCR 可直接精准定位对应幻灯片/代码帧；当要寻找无文字图形、图表、3D 视图或界面状态时，使用 `visual_query` 直接做本地中英多语种语义搜图；当要搜掌声、笑声、爆炸、键盘敲击或提示音等非语音声学事件时，使用 `audio_query` 调用可选 L3 Worker（无 GPU Worker 时自动优雅回退）。

    Args:
        video_key: `prepare_full_video` 返回的视频缓存标识
        keyword: 要检索的关键词（支持空格分隔多词匹配与 OCR 形近/模糊容错；当指定 `visual_query`、`audio_query`、`event_type` 或 `state_id` 时可留空）
        max_hits: 最大返回命中处数（默认 20）
        search_visuals: 是否同时检索关键帧画面文字与视觉语义（首次自动建立并缓存本地索引，默认 True）
        event_type: 可选，按事件类型直接筛查全片事件（路线 A 屏幕事件：`"silent_active"`, `"correction"`, `"scroll"`, `"revisit"`, `"uncovered_screen"`, `"continuous_motion"`, `"deictic"`；v2.5 L3 动态与手物交互事件：`"hoi"`, `"3d_orbit"`, `"cross_cut_reid"`, `"l3_action"`, `"occlusion"`, `"acoustic_impact"`, `"onset_click"`，支持逗号分隔组合如 `"hoi,3d_orbit"`，或 `"all"`）
        state_id: 可选，直接查询屏幕世界模型中某个持久状态的完整时段、关键帧与画面文字（如 "S1", "S5"）
        visual_query: 可选，本地 SigLIP2 视觉概念语义检索词（中英文皆可，如 "棋盘格 UV 贴图"、"红色报错弹窗"、"3D wireframe cube"、"architecture flowchart"）
        audio_query: 可选，L3 非语音声学事件检索词（中英文皆可，如 "掌声"、"笑声"、"爆炸"、"键盘敲击"、"提示音"、"applause"、"explosion"、"beep"）
        use_l3: 是否启用可选 Python 3.12 L3 Worker 跨模态检索，默认 `"auto"`（若已存在 L3 索引或传入 `audio_query` 时自动启用；`"on"` 强制按需建立 L3 索引；`"off"` 严格走路线 A）
    """
    vk = video_key.strip()
    session = _load_cached_session(vk)
    if not session:
        return f"未找到 `{video_key}` 的缓存，请先调用 `prepare_full_video`。"

    target = _target_from_session(session)
    limit = max(1, int(max_hits))
    sdir = _session_dir(vk)
    visual_dir = sdir / "visuals"
    aq = (audio_query or "").strip()
    l3_flag = (use_l3 or "auto").strip().lower()

    # 1. Direct Screen State lookup (`state_id="S5"`)
    if (state_id or "").strip():
        return query_screen_state(session, target, state_id=state_id)

    vq = (visual_query or "").strip()
    ev_type = (event_type or "").strip()
    is_l3_ev = is_l3_event_type(ev_type)
    l3_t1_file = sdir / "l3" / "l3_tier1.json"
    l3_act_file = action_events_path(sdir)
    l3_explicit = l3_flag in ("on", "l3", "true", "1")
    l3_disabled = (l3_flag in ("off", "route_a", "a", "false", "0")) or (
        l3_flag == "auto" and bool(session.get("l3_disabled"))
    )

    # Ensure `l3_action_events.json` is lazily upgraded/seeded via `_ensure_l3_tier1` (never directly from an
    # un-upgraded legacy `l3_tier1.json` lacking `"action_hotspots"`, preventing stale cache poisoning!)
    if (not l3_disabled) and l3_t1_file.is_file() and (not l3_act_file.is_file()):
        _ensure_l3_tier1(vk, session, sdir, target=target, force_refresh=False)

    # 2. Direct Visual Event / Audio Anchor / L3 Action & HOI Event filter (`event_type=...` only)
    if ev_type and not (keyword or "").strip() and not vq and not aq:
        if is_l3_event_type(ev_type) and (not l3_disabled) and (not l3_act_file.is_file()):
            _ensure_l3_tier1(vk, session, sdir, target=target, force_refresh=False)
        l3_ev_lines: list[str] = []
        if (not l3_disabled) and l3_act_file.is_file():
            l3_ev_lines, _ = search_action_events_local(
                sdir, target, query="", event_type=ev_type, max_hits=min(limit, 10)
            )
        ev_hits = query_visual_events(session, target, event_type=ev_type, max_hits=limit)
        if not ev_hits and not l3_ev_lines:
            return f"在 `{vk}` 中未找到类型为 `{event_type}` 的视觉事件或语音锚点。"
        if l3_ev_lines and not ev_hits:
            return (
                f"# 视频事件检索：`{event_type}`（命中 {len(l3_ev_lines)} 处）\n\n"
                f"## L3 动态动作与手物交互事件命中（{len(l3_ev_lines)} 处）\n" + "\n".join(l3_ev_lines)
            )
        if l3_ev_lines and ev_hits:
            return (
                f"# 视频事件检索：`{event_type}`（命中 {len(ev_hits) + len(l3_ev_lines)} 处）\n\n"
                + "\n".join(ev_hits)
                + f"\n\n## L3 动态动作与手物交互事件命中（{len(l3_ev_lines)} 处）\n"
                + "\n".join(l3_ev_lines)
            )
        return f"# 视频事件检索：`{event_type}`（命中 {len(ev_hits)} 处）\n\n" + "\n".join(ev_hits)

    # 3. Direct Visual Semantic Search (`visual_query=...`) when neither keyword, audio_query, event_type, nor L3 visual/action search is active
    l3_can_handle_vq = (not l3_disabled) and search_visuals and (l3_explicit or l3_t1_file.is_file() or l3_act_file.is_file())
    if vq and not (keyword or "").strip() and not ev_type and not aq and not l3_can_handle_vq:
        sem_hits, sem_note, _ = search_visual_semantic(
            session, visual_dir, vq, target, top_k=min(limit, 8), min_sim=0.068, allow_download=True
        )
        if not sem_hits:
            return f"在 `{vk}` 视觉语义检索 `{vq}` 未命中可用结果。{sem_note}"
        return f"# 视频视觉语义检索 `{vq}`（命中 {len(sem_hits)} 帧）{sem_note}\n\n" + "\n".join(sem_hits)

    terms = [t.lower() for t in (keyword or "").strip().split() if t.strip()]
    if not terms and not vq and not aq:
        return "请输入有效的搜索关键词 `keyword`、视觉概念 `visual_query`、声学事件 `audio_query`，或指定 `event_type` / `state_id`。"

    sections: list[str] = []

    # Layer A: Transcript cues search (multi-term ranked)
    cues: list[dict[str, Any]] = session.get("cues") or []
    scored_hits: list[tuple[int, str, dict[str, Any]]] = []
    if terms:
        for i, cue in enumerate(cues):
            txt_low = cue["text"].lower()
            matched_count = sum(1 for term in terms if term in txt_low)
            if matched_count > 0:
                prev_txt = cues[i - 1]["text"] if i > 0 else ""
                next_txt = cues[i + 1]["text"] if i + 1 < len(cues) else ""
                ts_lbl = format_timestamp(cue["start"])
                link = build_timestamp_url(target, cue["start"])
                context = " / ".join(x for x in (prev_txt, f"**{cue['text']}**", next_txt) if x)
                scored_hits.append((matched_count, f"- [`{ts_lbl}`]({link}) {context}", cue))
    scored_hits.sort(key=lambda x: x[0], reverse=True)
    text_hits = [line for _, line, _ in scored_hits[:limit]]
    if text_hits:
        sections.append(f"## 逐字稿命中（{len(text_hits)} 处）\n" + "\n".join(text_hits))

    # Layer B: Lazy Full-Keyframe Layout OCR search (recovers garbled ASR terms/code/formulas!)
    ocr_note = ""
    ocr_hits: list[str] = []
    if terms and search_visuals and (session.get("keyframes") or []):
        all_kfs = session.get("keyframes") or []
        ocr_cap = max(30, min(90, len(all_kfs)))
        ocr_idx = session.get("ocr_index")
        ocr_items = (ocr_idx or {}).get("items") or []
        valid_kf_disk = sum(1 for k in all_kfs[:ocr_cap] if k.get("path") and Path(str(k["path"])).is_file())
        legacy_missing_blocks = (
            bool(ocr_items)
            and (ocr_idx or {}).get("engine") == "rapidocr_onnxruntime"
            and all("blocks" not in it for it in ocr_items)
            and valid_kf_disk > 0
        )
        incomplete_legacy_coverage = (
            bool(ocr_items)
            and (ocr_idx or {}).get("engine") == "rapidocr_onnxruntime"
            and len(ocr_items) < valid_kf_disk
            and valid_kf_disk <= ocr_cap
        )
        if not ocr_idx or not ocr_items or legacy_missing_blocks or incomplete_legacy_coverage:
            new_ocr_idx = build_clean_deck_ocr_index(session, max_frames=ocr_cap)
            if new_ocr_idx.get("items"):
                ocr_idx = new_ocr_idx
                session["ocr_index"] = ocr_idx
                _save_session_atomic(_session_dir(vk), session)
                reuse_note = (
                    f"，跨帧复用 {ocr_idx['reused_boxes']} 个静态文本框"
                    if int(ocr_idx.get("reused_boxes") or 0) > 0
                    else ""
                )
                ocr_note = f"（已为 {ocr_idx['frame_count']} 张关键帧建立离线 OCR 索引，耗时 {ocr_idx['elapsed_sec']}s{reuse_note}，引擎 `{ocr_idx['engine']}`，后续检索毫秒级复用）"
        ocr_hits = search_ocr_index(ocr_idx, keyword=keyword, target=target, max_hits=min(limit, 10))
        if ocr_hits:
            sections.append(f"## 画面文字命中（全关键帧 OCR，{len(ocr_hits)} 处）{ocr_note}\n" + "\n".join(ocr_hits))

    # Layer B2: Local L3 Action & HOI Event Store search (`< 1 ms`, ranks Tier-2 verified tracks above Tier-1 hotspots).
    # When `keyword` is empty and ONLY `visual_query` (`vq`) is provided (without `event_type` or `audio_query`),
    # restrict Layer B2 lexical hits strictly to `tier2_verified` entity/HOI records so unverified Tier-1 hotspots
    # never produce false lexical hits before SigLIP2 NaFlex runs!
    if is_l3_ev and (not l3_disabled) and (not l3_act_file.is_file()):
        _ensure_l3_tier1(vk, session, sdir, target=target, force_refresh=False)
    l3_act_hits: list[str] = []
    act_query = (keyword or vq or aq).strip()
    vq_only_untyped = bool(vq) and not (keyword or "").strip() and not ev_type and not aq
    if (not l3_disabled) and l3_act_file.is_file():
        l3_act_hits, _ = search_action_events_local(
            sdir,
            target,
            query=act_query,
            event_type=ev_type,
            max_hits=min(limit, 10),
            require_verified=vq_only_untyped,
        )
        if l3_act_hits:
            sections.append(f"## L3 动态动作与手物交互事件命中（{len(l3_act_hits)} 处）\n" + "\n".join(l3_act_hits))

    # Layer E (run before Route A Layer C when L3 is active so we avoid duplicate visual queries & surprise ONNX downloads):
    # Gate strictly so plain keyword searches with existing text/OCR hits, Route-A event_types, or search_visuals=False NEVER trigger a GPU storm!
    want_l3_search = (not l3_disabled) and (
        bool(aq)
        or l3_explicit
        or (
            l3_flag == "auto"
            and l3_t1_file.is_file()
            and search_visuals
            and (bool(vq) or (not text_hits and not ocr_hits))
        )
        or (
            l3_flag == "auto"
            and l3_act_file.is_file()
            and (is_l3_ev or (search_visuals and not text_hits and not ocr_hits))
        )
    )
    l3_hits_count = 0
    l3_handled_visual = False
    if want_l3_search:
        allow_tier1_build = l3_explicit or bool(aq) or (is_l3_ev and not l3_act_file.is_file())
        t1_data: dict[str, Any] | None = None
        l3_err = ""
        if allow_tier1_build:
            t1_data, l3_err = _ensure_l3_tier1(vk, session, sdir, target=target, force_refresh=False)
        elif l3_t1_file.is_file():
            try:
                t1_data = json.loads(l3_t1_file.read_text(encoding="utf-8"))
            except Exception:
                t1_data = None
        l3_client = get_l3_client(get_data_dir())
        if t1_data or (l3_act_file.is_file() and l3_client.is_available()):
            t1_eff = t1_data or {}
            ocr_cands = search_ocr_records(session.get("ocr_index"), keyword, max_hits=10) if terms else []
            # Reuse Layer A's multi-term ranked cues (not chronological first-10)
            tr_cands = [
                {
                    "start_sec": float(cue.get("start") or 0.0),
                    "end_sec": float(cue.get("end") or cue.get("start") or 0.0),
                    "anchor_t": float(cue.get("start") or 0.0),
                    "rank": rank_idx,
                    "raw_score": float(mc),
                    "calibrated_conf": min(0.95, 0.70 + 0.10 * mc),
                    "evidence": f"Transcript: {str(cue.get('text') or '')[:80]}",
                }
                for rank_idx, (mc, _, cue) in enumerate(scored_hits[:10], start=1)
            ]
            # Only encode visual_query in L3 if search_visuals is True and either explicit vq or semantic fallback/explicit L3
            l3_vq = ""
            if search_visuals:
                if vq:
                    l3_vq = vq
                elif (not aq) and (l3_explicit or (not text_hits and not ocr_hits)):
                    l3_vq = keyword.strip()
            npz_p = (t1_eff.get("semantic_summary") or {}).get("npz_path")
            resp_s = l3_client.call(
                "semantic_search",
                {
                    "semantic_npz_path": npz_p,
                    "tier1_json_path": str(l3_t1_file) if l3_t1_file.is_file() else None,
                    "action_events_json_path": str(l3_act_file) if l3_act_file.is_file() else "",
                    "action_query": act_query,
                    "event_type": ev_type,
                    "visual_query": l3_vq,
                    "audio_query": aq,
                    "ocr_candidates": ocr_cands,
                    "transcript_candidates": tr_cands,
                    "top_k": min(limit, 10),
                },
                timeout_sec=60.0,
            )
            if resp_s.get("ok"):
                sres = resp_s.get("result") or {}
                v_hits_l3 = sres.get("visual_hits") or []
                a_hits_l3 = sres.get("audio_hits") or []
                fused_l3 = sres.get("fused_hits") or []
                if l3_vq and npz_p and Path(str(npz_p)).is_file():
                    l3_handled_visual = True
                if a_hits_l3:
                    a_lines = [
                        f"- [`{format_timestamp(float(h['anchor_t']))}`]({build_timestamp_url(target, float(h['anchor_t']))}) {h['evidence']}"
                        for h in a_hits_l3
                    ]
                    sections.append(f"## L3 非语音声学事件命中（CED-Mini，{len(a_lines)} 处）\n" + "\n".join(a_lines))
                    l3_hits_count += len(a_lines)
                if l3_act_hits and fused_l3:
                    fused_l3 = [
                        fh
                        for fh in fused_l3
                        if set((fh.get("modalities") or {}).keys()) != {"l3_action"}
                    ]
                if fused_l3 and (l3_vq or aq or is_l3_ev or len(fused_l3[0].get("modalities") or {}) >= 2):
                    f_lines = []
                    for fh in fused_l3[: min(limit, 8)]:
                        t_anc = float(fh["anchor_t"])
                        mods = "+".join(f"{m}#{r}" for m, r in (fh.get("modalities") or {}).items())
                        evs_txt = " | ".join((fh.get("evidences") or [])[:2])
                        f_lines.append(
                            f"- [`{format_timestamp(t_anc)}`]({build_timestamp_url(target, t_anc)}) `RRF={fh['rrf_score']}` (`{mods}`) — {evs_txt}"
                        )
                    sections.append(f"## L3 多模态 RRF 融合定位（SigLIP2 NaFlex + 声学 + OCR/逐字稿，{len(f_lines)} 处）\n" + "\n".join(f_lines))
                    l3_hits_count += len(f_lines)
                elif v_hits_l3 and l3_vq:
                    v_lines = [
                        f"- [`{format_timestamp(float(h['anchor_t']))}`]({build_timestamp_url(target, float(h['anchor_t']))}) {h['evidence']}"
                        for h in v_hits_l3[: min(limit, 8)]
                    ]
                    sections.append(f"## L3 视觉语义命中（SigLIP2 NaFlex，{len(v_lines)} 处）\n" + "\n".join(v_lines))
                    l3_hits_count += len(v_lines)
            elif aq or l3_explicit:
                sections.append(
                    f"## L3 声学/动态检索提示\n> L3 多模态检索调用失败（{resp_s.get('error', 'unknown')}），已回退路线 A。"
                )
        elif aq or l3_explicit:
            sections.append(f"## L3 声学/动态检索提示\n> {l3_err}")

    # Layer C: Local Route A SigLIP 2 ONNX Visual Semantic Search (skipped when L3 NaFlex already handled visual_query)
    sem_hits: list[str] = []
    sem_note = ""
    is_explicit_vq = bool(vq)
    sem_q = (
        ""
        if l3_handled_visual
        else (
            vq
            or (
                keyword.strip()
                if (search_visuals and not text_hits and not ocr_hits and (session.get("keyframes") or []))
                else ""
            )
        )
    )
    if sem_q and (session.get("keyframes") or []):
        sem_hits, sem_note, _ = search_visual_semantic(
            session,
            visual_dir,
            sem_q,
            target,
            top_k=min(limit, 6),
            min_sim=0.068 if is_explicit_vq else 0.115,
            min_z=None if is_explicit_vq else 1.5,
            allow_download=is_explicit_vq,  # automatic fallback stays strictly offline/cached so zero surprise download!
        )
        if sem_hits:
            hdr_lbl = "视觉语义命中（SigLIP2）" if is_explicit_vq else "视觉语义兜底命中（SigLIP2，逐字稿与 OCR 未命中时自动语义搜图）"
            sections.append(f"## {hdr_lbl}（{len(sem_hits)} 帧）{sem_note}\n" + "\n".join(sem_hits))
        elif is_explicit_vq:
            sections.append(f"## 视觉语义检索（SigLIP2）\n> 未命中 `{vq}`。{sem_note}")

    # Layer D: Optional combined event filter when event_type is supplied alongside keyword or visual_query
    ev_hits: list[str] = []
    if (event_type or "").strip():
        ev_hits = query_visual_events(session, target, event_type=event_type, max_hits=min(limit, 12))
        if ev_hits:
            sections.append(f"## 关联视觉事件 `{event_type}`（{len(ev_hits)} 处）\n" + "\n".join(ev_hits))

    if not sections:
        extra_tip = f" {ocr_note}" if ocr_note else ""
        return f"在 `{vk}` 全片逐字稿、画面 OCR 与本地视觉语义中均未找到包含 `{keyword or vq or aq}` 的内容。{extra_tip}"

    total_found = len(text_hits) + len(ocr_hits) + len(sem_hits) + len(ev_hits) + len(l3_act_hits) + l3_hits_count
    q_parts = [p for p in (keyword.strip(), f"视觉:{vq}" if vq else "", f"声学:{aq}" if aq else "", f"事件:{ev_type}" if ev_type else "") if p]
    query_label = " / ".join(q_parts)
    return f"# 视频内跨模态检索 `{query_label}`（共命中 {total_found} 处，优先多词全匹配）\n\n" + "\n\n".join(sections)


def _split_legacy_colon_step(a_str: str, b_str: str) -> tuple[str, str]:
    """Safely splits legacy `:step` suffixes (`"120-140:5"`, `"01:10-01:12:0.5"`) WITHOUT corrupting
    1-hour boundary ranges like `"59:55-01:00:03"` where `a_str` is `MM:SS` and `b_str` is `HH:MM:SS`."""
    if ":" not in b_str or b_str.count(":") <= a_str.count(":"):
        return b_str, ""
    b_cand, _, step_cand = b_str.rpartition(":")
    try:
        is_legacy_step = (
            b_str.count(":") >= 3
            or a_str.count(":") == 0
            or parse_timestamp_str(b_cand) >= parse_timestamp_str(a_str)
        )
    except ValueError:
        return b_str, ""
    if is_legacy_step:
        return b_cand, step_cand
    return b_str, ""


def _parse_clip_interval(spec: str) -> tuple[float, float] | None:
    """Parses a raw `[start, end]` interval for `zoom_mode="clip"` without discrete stepping or 36-frame caps.

    Handles reversed endpoints (`"00:20-00:14"` -> `(14.0, 20.0)`), 1-hour crossings (`"59:55-01:00:03"` -> `(3595.0, 3603.0)`),
    sub-second bounds (`"00:09.2-00:11.8"`), burst syntax (`"00:02-00:12@0.1"` -> `(2.0, 12.0)`), comma pairs, and single points.
    """
    pts: list[float] = []
    for raw_tok in (spec or "").split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        if "-" in tok and not tok.startswith("-"):
            range_str = tok.rpartition("@")[0] if "@" in tok else tok
            if range_str.count("-") == 1:
                a_str, b_str = range_str.split("-", 1)
                if "@" not in tok:
                    b_str, _ = _split_legacy_colon_step(a_str, b_str)
                try:
                    pts.append(max(0.0, float(parse_timestamp_str(a_str))))
                    pts.append(max(0.0, float(parse_timestamp_str(b_str))))
                    continue
                except ValueError:
                    pass
        try:
            pts.append(max(0.0, float(parse_timestamp_str(tok))))
        except ValueError:
            continue
    if not pts:
        return None
    return (min(pts), max(pts))


def _parse_timestamp_spec(spec: str) -> list[float]:
    """Parses timestamps ('01:20, 95.5') and dense motion burst ranges ('08:47-08:50@0.25', '120-140:5', '59:55-01:00:03').

    Supports sub-second steps down to 0.1s and up to 36 frames per burst for continuous motion inspection.
    """
    ts_list: list[float] = []
    max_frames = 36
    for raw_tok in (spec or "").split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        if "-" in tok and not tok.startswith("-"):
            step_str = ""
            range_str = tok
            if "@" in tok:
                range_str, _, step_str = tok.rpartition("@")
            if range_str.count("-") == 1:
                a_str, b_str = range_str.split("-", 1)
                if not step_str:
                    b_str, step_str = _split_legacy_colon_step(a_str, b_str)
                try:
                    st = parse_timestamp_str(a_str)
                    et = parse_timestamp_str(b_str)
                    step = max(0.1, float(step_str)) if step_str.strip() else 1.0
                    cur = st
                    while cur <= et + 1e-6 and len(ts_list) < max_frames:
                        ts_list.append(round(cur, 2))
                        cur += step
                    continue
                except ValueError:
                    pass
        try:
            ts_list.append(round(parse_timestamp_str(tok), 2))
        except ValueError:
            continue
    return ts_list[:max_frames]


@mcp.tool()
def verify_video_code(
    code: str,
    language: str = "python",
    expected_output: str = "",
    video_key: str = "",
    timestamp: str = "",
    mock_setup: str = "",
    title: str = "",
    timeout_sec: float = 8.0,
    strip_repl_prompts: bool = True,
) -> str:
    """在受限本地沙箱中静态校验并执行从编程/算法/SQL 视频画面提取的代码，与视频屏幕输出进行精确或数值容差对拍，并持久化验证记录。

    支持 `python`、`sql`（内置 SQLite 内存库）与 `javascript`（Node.js）。若代码依赖本机未安装的外部宿主 SDK（如 Blender `bpy`、Unreal、CUDA），
    绝不伪装跑通，而是诚实返回 `UNAVAILABLE_RUNTIME`（仅完成 AST 静态校验）；传入 `mock_setup` 时将显式标注为 `PASS_MOCK_STUB`（离线桩验证草案）。

    Args:
        code: 从视频关键帧/OCR/逐字稿中提取的代码片段（Python 支持自动剥离 `>>> ` / `... ` 交互提示符并回显末行表达式）
        language: 代码语言，支持 `"python"`（默认）、`"sql"`、`"javascript"`
        expected_output: 可选，视频画面/终端/PPT 上展示的预期输出结果（支持精确匹配与四舍五入数值容差自动对拍）
        video_key: 可选，关联已缓存视频的 `video_key`，用于自动生成时间戳深链、附带邻近画面 OCR 参考并持久化记录到 `session.json`
        timestamp: 可选，该代码对应的视频时间点（如 `"03:07"` 或 `"382"`）
        mock_setup: 可选，仅当需要离线桩/数值等价验证外部 SDK 代码时提供的前置桩代码（如注入模拟 `bpy` 对象或 SQL 建表数据），结果会显式标注为离线草案
        title: 可选，代码片段标题（如 "RRF 文档 A vs B 分数计算" 或 "Blender 评估依赖图读取属性"）
        timeout_sec: 安全执行超时秒数（1~15 秒，默认 8 秒）
        strip_repl_prompts: 是否自动剥离 Python 交互控制台的 `>>> ` / `... ` 提示符（默认 True）
    """
    import hashlib

    result = verify_code_snippet(
        code,
        language=language,
        expected_output=expected_output,
        mock_setup=mock_setup,
        timeout_sec=timeout_sec,
        strip_repl_prompts=strip_repl_prompts,
    )

    vk = (video_key or "").strip()
    ts_label = ""
    deep_link = ""
    state_id = ""
    kf_path = ""
    nearby_ocr = ""
    ts_sec: float | None = None

    if (timestamp or "").strip():
        try:
            ts_sec = max(0.0, float(parse_timestamp_str(timestamp.strip())))
            ts_label = format_timestamp(ts_sec)
        except ValueError:
            ts_sec = None

    if vk:
        session = _load_cached_session(vk)
        if session:
            target = _target_from_session(session)
            if ts_sec is not None and target.canonical_url:
                deep_link = build_timestamp_url(target, ts_sec)

            kfs: list[dict[str, Any]] = session.get("keyframes") or []
            nearest_kf: dict[str, Any] | None = None
            if kfs and ts_sec is not None:
                nearest_kf = min(kfs, key=lambda k: abs(float(k.get("timestamp") or 0.0) - ts_sec))
                if abs(float(nearest_kf.get("timestamp") or 0.0) - ts_sec) <= 30.0:
                    state_id = str(nearest_kf.get("state_id") or "")
                    kf_path = str(nearest_kf.get("path") or "")

            ocr_items = (session.get("ocr_index") or {}).get("items") or []
            if ocr_items and ts_sec is not None:
                near_ocr = min(ocr_items, key=lambda it: abs(float(it.get("timestamp") or 0.0) - ts_sec))
                if abs(float(near_ocr.get("timestamp") or 0.0) - ts_sec) <= 30.0:
                    nearby_ocr = str(near_ocr.get("text") or "")

            # Persist verification record in session.json["verified_snippets"] (deduped by hash + ts)
            snip_id = hashlib.sha1(f"{result['language']}|{ts_label}|{code.strip()}|{mock_setup.strip()}".encode("utf-8")).hexdigest()[:10]
            rec = {
                "snippet_id": snip_id,
                "title": (title or "").strip(),
                "language": result["language"],
                "timestamp": ts_sec,
                "timestamp_label": ts_label,
                "deep_link": deep_link,
                "state_id": state_id,
                "status": result["status"],
                "used_mock_stub": result["used_mock_stub"],
                "missing_modules": result["missing_modules"],
                "expected_output": (expected_output or "")[:500],
                "stdout": (result.get("stdout") or "")[:1000],
                "comparison_mode": (result.get("comparison") or {}).get("mode", ""),
                "elapsed_sec": result["elapsed_sec"],
            }
            existing_snips: list[dict[str, Any]] = list(session.get("verified_snippets") or [])
            existing_snips = [s for s in existing_snips if s.get("snippet_id") != snip_id]
            existing_snips.append(rec)
            session["verified_snippets"] = existing_snips[-30:]
            _save_session_atomic(_session_dir(vk), session)

    md_out = format_verification_markdown(
        result,
        title=title.strip(),
        video_key=vk,
        timestamp_label=ts_label,
        deep_link=deep_link,
        state_id=state_id,
        keyframe_path=kf_path,
        nearby_ocr_text=nearby_ocr,
    )

    # v2.2 Closed-Loop Code-Error Auto-Rewind: if verification failed/mismatched, search cached OCR for the
    # failing identifier/line and suggest an exact timestamp + zoom_region to re-inspect the video!
    fail_statuses = {"FAIL", "RUNTIME_ERROR", "SYNTAX_ERROR", "OUTPUT_MISMATCH", "TIMEOUT"}
    if str(result.get("status") or "").upper() in fail_statuses and vk:
        sess_rw = _load_cached_session(vk)
        if sess_rw and ((sess_rw.get("ocr_index") or {}).get("items")):
            import re as _re

            # Extract distinctive identifiers from code & error output (skip Python traceback boilerplate)
            tb_stop = {"traceback", "most", "recent", "call", "last", "file", "line", "module", "name", "defined", "error", "print", "return", "import", "from", "true", "false", "none"}
            code_toks = [
                t for t in _re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b", f"{code}\n{result.get('stderr') or ''}")
                if t.lower() not in tb_stop
            ]
            rw_hits: list[dict[str, Any]] = []
            for tok in list(dict.fromkeys(code_toks))[:5]:
                rw_hits = search_ocr_records(sess_rw.get("ocr_index"), tok, max_hits=3)
                if rw_hits:
                    break
            if rw_hits:
                top_rw = rw_hits[0]
                t_rw = float(top_rw.get("anchor_t", 0.0))
                z_reg = str(top_rw.get("zoom_region") or "")
                reg_arg = f', zoom_region="{z_reg}"' if z_reg else ""
                md_out += (
                    "\n\n## 🔁 跑不通自动回看纠偏建议（Auto-Rewind Zoom）\n"
                    f"- 沙箱执行未通过（`{result.get('status')}`），已自动反查画面 OCR 定位到相关代码帧：`{format_timestamp(t_rw)}`\n"
                    f"- 建议立即放大复核原画面是否有抄录偏差或中途改写：\n"
                    f"  `read_video_segment(video_key=\"{vk}\", start_segment=1, zoom_timestamps=\"{format_timestamp(t_rw)}\"{reg_arg})`"
                )
    return md_out


@mcp.tool()
def save_study_note(
    title: str,
    video_url: str,
    markdown_content: str,
    topic_tags: str = "",
    summary: str = "",
    video_key: str = "",
) -> str:
    """将复盘整合后的结构化视频学习笔记归档至本地知识库（Knowledge Vault），并自动执行确定性规范门禁校验。

    Args:
        title: 学习笔记标题（如 "Transformer 注意力机制全解 - 深度复盘"）
        video_url: 原视频链接（多视频综合复盘可填主要链接或用逗号分隔）
        markdown_content: 完整的结构化复盘 Markdown 正文（建议包含知识脉络图、章节精要、带时间戳链接的核心论点、关键画面解读、费曼自测题与实践行动项）
        topic_tags: 逗号分隔的主题标签（如 "AI, Transformer, DeepLearning"）
        summary: 一句话核心摘要
        video_key: 可选关联的 `video_key`
    """
    vault = KnowledgeVault(get_data_dir())
    tags = [t.strip() for t in topic_tags.split(",") if t.strip()]
    lint_warnings = lint_study_note(markdown_content)
    verified_count = 0
    cached_s: dict[str, Any] | None = None
    if (video_key or "").strip():
        cached_s = _load_cached_session(video_key.strip())
        if cached_s:
            verified_count = len(cached_s.get("verified_snippets") or [])
    lint_advisories = lint_study_note_advisories(markdown_content, verified_code_count=verified_count)
    if cached_s:
        ev_warns, ev_tips = lint_study_note_evidence(markdown_content, cached_s)
        lint_warnings.extend(ev_warns)
        lint_advisories.extend(ev_tips)
    record = vault.save_note(
        title=title,
        video_url=video_url,
        markdown_content=markdown_content,
        topic_tags=tags,
        summary=summary,
        video_key=video_key,
    )
    lines = [
        "# 学习笔记已归档至知识库",
        f"- **笔记 ID**: `{record['note_id']}`",
        f"- **标题**: {record['title']}",
        f"- **标签**: {', '.join(record['tags']) or '无'}",
        f"- **本地文件路径**: `{record['file_path']}`",
        f"- **更新时间**: {record['updated_at']}",
    ]
    if record.get("previous_revision_backup"):
        lines.append(f"- **历史版本备份**: `{record['previous_revision_backup']}`")
    if verified_count > 0:
        lines.append(f"- **已关联代码验证记录**: `{verified_count}` 条（来自 `verify_video_code` 沙箱实测）")
    if lint_warnings:
        lines.append(f"\n## ⚠️ 规范门禁警告（共 {len(lint_warnings)} 项，请按提示修订后重新保存）")
        for w in lint_warnings:
            lines.append(f"- {w}")
    else:
        lines.append("- **规范门禁**: ✅ 规范门禁全检通过（时间戳秒数一致、Mermaid 架构图、费曼自测与实践行动项齐备）")
    if lint_advisories:
        lines.append("\n### 💡 深度学习建议（非阻断提示）")
        for tip in lint_advisories:
            lines.append(f"- {tip}")
    return "\n".join(lines)


@mcp.tool()
def query_study_vault(
    query: str = "",
    tag: str = "",
    note_id: str = "",
    limit: int = 10,
) -> str:
    """检索或读取本地视频学习知识库中的历史复盘笔记，支持跨视频主题整合、对比复盘与复习自测。

    Args:
        query: 搜索关键词（留空则返回最近学习的笔记列表）
        tag: 按主题标签过滤
        note_id: 若传入具体 `note_id`（如 "note_a1b2c3d4e5"），则直接读取该篇笔记的完整 Markdown 全文
        limit: 列表最多返回篇数（默认 10）
    """
    vault = KnowledgeVault(get_data_dir())
    if note_id.strip():
        note = vault.get_note(note_id.strip())
        if not note:
            return f"未找到 ID 为 `{note_id}` 的学习笔记。"
        return (
            f"# 笔记全文：{note['title']} (`{note['note_id']}`)\n"
            f"- **原视频**: {note['video_url']}\n"
            f"- **文件路径**: `{note['file_path']}`\n\n---\n\n"
            f"{note['content']}"
        )

    notes = vault.search_notes(query=query, tag=tag, limit=limit)
    if not notes:
        return "知识库中暂无匹配的视频学习笔记。"

    lines = [f"# 视频知识库检索结果（共 {len(notes)} 篇）\n"]
    for idx, n in enumerate(notes, start=1):
        tags_str = ", ".join(n.get("tags") or []) or "无标签"
        lines.append(
            f"{idx}. **{n['title']}** (`{n['note_id']}`)\n"
            f"   - 标签: `{tags_str}`  |  更新时间: {n.get('updated_at')}\n"
            f"   - 原视频: {n.get('video_url')}\n"
            f"   - 文件路径: `{n.get('file_path')}`\n"
            f"   - 摘要: {n.get('summary')}"
        )
    lines.append("\n> 提示：传入 `note_id`（或直接对文件路径调用 `read_file`）可读取多篇笔记全文并进行跨视频知识体系整合。")
    return "\n".join(lines)


def main() -> None:
    global DATA_DIR
    parser = argparse.ArgumentParser(description="Video Reading & Knowledge Synthesis MCP Server")
    parser.add_argument(
        "--data-dir",
        default="",
        help="Persistent directory for video caches and study notes vault",
    )
    args, _ = parser.parse_known_args()
    DATA_DIR = _resolve_data_dir(args.data_dir)
    logger.info("Starting video-reading-server (data_dir=%s)", DATA_DIR)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
