"""Search and metadata discovery for YouTube, Bilibili, and generic video sites."""

from __future__ import annotations

import html
import re
import time
from pathlib import Path
from typing import Any

import httpx
import yt_dlp

from utils import (
    DEFAULT_HEADERS,
    ResolvedVideoTarget,
    StderrYtdlpLogger,
    apply_cookie_opts,
    format_timestamp,
    logger,
    parse_timestamp_str,
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_DESC_CHAPTER_RE = re.compile(
    r"^\s*(?:[-*•]|\d+[.)、])?\s*(\d{1,2}:\d{2}(?::\d{2})?)\s+[-–—:：|\s]*(\S.*)$"
)


def _strip_html(raw: str) -> str:
    return html.unescape(_HTML_TAG_RE.sub("", raw or "")).strip()


def extract_chapters_from_description(description: str, total_duration: float) -> list[dict[str, Any]]:
    """Extracts chapter timeline markers (e.g. '00:00 Introduction') from description text."""
    if not description:
        return []
    markers: list[tuple[float, str]] = []
    for line in description.splitlines():
        m = _DESC_CHAPTER_RE.match(line)
        if not m:
            continue
        sec = parse_timestamp_str(m.group(1))
        title = m.group(2).strip()
        if title and (total_duration <= 0 or sec < total_duration):
            markers.append((sec, title))
    if len(markers) < 2:
        return []
    markers.sort(key=lambda x: x[0])
    chapters: list[dict[str, Any]] = []
    for idx, (start_sec, title) in enumerate(markers):
        end_sec = markers[idx + 1][0] if idx + 1 < len(markers) else max(total_duration, start_sec + 60.0)
        if end_sec <= start_sec:
            continue
        chapters.append(
            {
                "index": idx + 1,
                "title": title,
                "start_time": round(start_sec, 2),
                "end_time": round(end_sec, 2),
                "start_label": format_timestamp(start_sec),
                "end_label": format_timestamp(end_sec),
            }
        )
    return chapters


def search_youtube(query: str, max_results: int = 6) -> list[dict[str, Any]]:
    """Searches YouTube via yt-dlp without requiring an API key."""
    limit = max(1, min(int(max_results), 20))
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "extract_flat": True,
        "skip_download": True,
        "socket_timeout": 15,
        "retries": 2,
        "logger": StderrYtdlpLogger(),
    }
    results: list[dict[str, Any]] = []
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(f"ytsearch{limit}:{query}", download=False)
            for entry in (info or {}).get("entries") or []:
                if not entry:
                    continue
                vid = entry.get("id") or ""
                url = entry.get("url") or (f"https://www.youtube.com/watch?v={vid}" if vid else "")
                if url and not url.startswith("http"):
                    url = f"https://www.youtube.com/watch?v={vid}"
                dur = entry.get("duration") or 0
                results.append(
                    {
                        "platform": "youtube",
                        "video_id": vid,
                        "title": entry.get("title") or "",
                        "url": url,
                        "author": entry.get("uploader") or entry.get("channel") or "",
                        "duration_sec": dur,
                        "duration": format_timestamp(dur) if dur else "unknown",
                        "views": entry.get("view_count"),
                        "description": (entry.get("description") or "")[:240],
                    }
                )
    except Exception as exc:
        logger.warning("YouTube search failed for '%s': %s", query, exc)
    return results


def search_bilibili(query: str, max_results: int = 6) -> list[dict[str, Any]]:
    """Searches Bilibili videos via Bilibili Web Search API with yt-dlp fallback."""
    limit = max(1, min(int(max_results), 20))
    headers = {
        **DEFAULT_HEADERS,
        "Referer": "https://www.bilibili.com/",
    }
    results: list[dict[str, Any]] = []
    try:
        with httpx.Client(headers=headers, follow_redirects=True, timeout=12.0) as client:
            # Acquire buvid cookies from main page so search API responds reliably
            client.get("https://www.bilibili.com/")
            resp = client.get(
                "https://api.bilibili.com/x/web-interface/search/type",
                params={
                    "search_type": "video",
                    "keyword": query,
                    "page": 1,
                    "page_size": limit,
                },
            )
            data = resp.json()
            items = ((data.get("data") or {}).get("result")) or []
            for item in items[:limit]:
                bvid = item.get("bvid") or ""
                if not bvid:
                    continue
                raw_dur = str(item.get("duration") or "0:00")
                dur_sec = int(parse_timestamp_str(raw_dur)) if ":" in raw_dur else 0
                results.append(
                    {
                        "platform": "bilibili",
                        "video_id": bvid,
                        "title": _strip_html(item.get("title") or ""),
                        "url": f"https://www.bilibili.com/video/{bvid}/",
                        "author": item.get("author") or "",
                        "duration_sec": dur_sec,
                        "duration": format_timestamp(dur_sec) if dur_sec else raw_dur,
                        "views": item.get("play"),
                        "danmaku": item.get("video_review"),
                        "favorites": item.get("favorites"),
                        "description": _strip_html(item.get("description") or "")[:240],
                    }
                )
    except Exception as exc:
        logger.warning("Bilibili HTTP search failed for '%s': %s", query, exc)

    if results:
        return results

    # Fallback: yt-dlp bilisearch
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "extract_flat": True,
        "skip_download": True,
        "socket_timeout": 15,
        "retries": 2,
        "logger": StderrYtdlpLogger(),
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(f"bilisearch{limit}:{query}", download=False)
            for entry in (info or {}).get("entries") or []:
                if not entry:
                    continue
                vid = entry.get("id") or ""
                dur = entry.get("duration") or 0
                results.append(
                    {
                        "platform": "bilibili",
                        "video_id": vid,
                        "title": _strip_html(entry.get("title") or ""),
                        "url": entry.get("url") or entry.get("webpage_url") or "",
                        "author": entry.get("uploader") or "",
                        "duration_sec": dur,
                        "duration": format_timestamp(dur) if dur else "unknown",
                        "views": entry.get("view_count"),
                        "description": _strip_html(entry.get("description") or "")[:240],
                    }
                )
    except Exception as exc:
        logger.warning("Bilibili yt-dlp fallback search failed: %s", exc)
    return results


def fetch_bilibili_api_metadata(target: ResolvedVideoTarget) -> dict[str, Any]:
    """Fetches fast Bilibili view metadata, multi-part pages, chapters, and CC subtitle list."""
    headers = {
        **DEFAULT_HEADERS,
        "Referer": target.canonical_url,
    }
    params: dict[str, Any] = {}
    if target.video_id.startswith("BV"):
        params["bvid"] = target.video_id
    elif target.video_id.lower().startswith("av"):
        params["aid"] = target.video_id[2:]
    else:
        return {}

    with httpx.Client(headers=headers, follow_redirects=True, timeout=12.0) as client:
        # Warm buvid3 cookies from main page to prevent Bilibili HTTP 412 anti-scrape rejections
        try:
            client.get("https://www.bilibili.com/")
        except Exception:
            pass
        resp = client.get("https://api.bilibili.com/x/web-interface/view", params=params)
        if resp.status_code == 412:
            # Brief backoff + re-warm when back-to-back overview -> prepare calls trip transient 412
            time.sleep(1.2)
            try:
                client.get("https://www.bilibili.com/")
            except Exception:
                pass
            resp = client.get("https://api.bilibili.com/x/web-interface/view", params=params)
        if resp.status_code != 200:
            return {}
        payload = resp.json()
        if payload.get("code") != 0 or not payload.get("data"):
            return {}
        vdata = payload["data"]
        bvid = vdata.get("bvid") or target.video_id
        aid = vdata.get("aid")
        pages_raw = vdata.get("pages") or []
        pages: list[dict[str, Any]] = []
        selected_cid = vdata.get("cid")
        selected_duration = float(vdata.get("duration") or 0)
        selected_part_title = ""

        for p in pages_raw:
            p_num = int(p.get("page") or 1)
            p_dur = float(p.get("duration") or 0)
            p_title = p.get("part") or f"P{p_num}"
            pages.append(
                {
                    "part": p_num,
                    "cid": p.get("cid"),
                    "title": p_title,
                    "duration_sec": p_dur,
                    "duration": format_timestamp(p_dur),
                }
            )
            if p_num == target.part:
                selected_cid = p.get("cid")
                selected_duration = p_dur
                selected_part_title = p_title

        # Query player v2 for chapters (view_points) and CC subtitles
        view_points: list[dict[str, Any]] = []
        subtitles_meta: list[dict[str, Any]] = []
        if selected_cid:
            try:
                p_resp = client.get(
                    "https://api.bilibili.com/x/player/wbi/v2",
                    params={"bvid": bvid, "cid": selected_cid},
                )
                pdata = (p_resp.json().get("data")) or {}
                for idx, vp in enumerate(pdata.get("view_points") or []):
                    st = float(vp.get("from") or 0)
                    et = float(vp.get("to") or selected_duration)
                    view_points.append(
                        {
                            "index": idx + 1,
                            "title": vp.get("content") or f"Chapter {idx + 1}",
                            "start_time": st,
                            "end_time": et,
                            "start_label": format_timestamp(st),
                            "end_label": format_timestamp(et),
                        }
                    )
                for sub in ((pdata.get("subtitle") or {}).get("subtitles")) or []:
                    sub_url = sub.get("subtitle_url") or ""
                    if sub_url.startswith("//"):
                        sub_url = "https:" + sub_url
                    subtitles_meta.append(
                        {
                            "lang": sub.get("lan") or "",
                            "label": sub.get("lan_doc") or "",
                            "url": sub_url,
                            "is_ai": bool(sub.get("ai_type")),
                        }
                    )
            except Exception as exc:
                logger.debug("Bilibili player v2 lookup skipped: %s", exc)

        description = vdata.get("desc") or ""
        if not view_points:
            view_points = extract_chapters_from_description(description, selected_duration)

        full_title = vdata.get("title") or ""
        if len(pages) > 1 and selected_part_title:
            full_title = f"{full_title} [P{target.part}: {selected_part_title}]"

        stat = vdata.get("stat") or {}
        return {
            "platform": "bilibili",
            "video_key": target.video_key,
            "video_id": bvid,
            "aid": aid,
            "cid": selected_cid,
            "part": target.part,
            "total_parts": len(pages) or 1,
            "pages": pages,
            "title": full_title,
            "canonical_url": target.canonical_url,
            "author": (vdata.get("owner") or {}).get("name") or "",
            "duration_sec": selected_duration,
            "duration": format_timestamp(selected_duration),
            "description": description,
            "stats": {
                "views": stat.get("view"),
                "danmaku": stat.get("danmaku"),
                "likes": stat.get("like"),
                "coins": stat.get("coin"),
                "favorites": stat.get("favorite"),
                "shares": stat.get("share"),
            },
            "chapters": view_points,
            "available_subtitles": [
                {"lang": s["lang"], "label": s["label"], "source": "bilibili_cc"}
                for s in subtitles_meta
            ],
            "_bilibili_subtitles": subtitles_meta,
        }


def resolve_bilibili_public_stream_urls(
    target: ResolvedVideoTarget,
    kind: str = "video",
    max_height: int = 720,
    *,
    timeout: float = 20.0,
    min_height: int = 0,
) -> tuple[list[str], dict[str, str], str]:
    """Resolves Bilibili public DASH CDN URLs + headers via playurl API (without downloading the stream).

    Returns `(candidate_urls, cdn_headers, default_filename)`.
    """
    vid = (target.video_id or "").strip()
    is_bv = vid.startswith("BV")
    is_av = vid.lower().startswith("av") and vid[2:].isdigit()
    if target.platform != "bilibili" or not (is_bv or is_av):
        return [], {}, ""
    headers = {
        **DEFAULT_HEADERS,
        "Referer": "https://www.bilibili.com/",
    }
    req_timeout = max(1.5, float(timeout))
    try:
        with httpx.Client(headers=headers, follow_redirects=True, timeout=req_timeout) as client:
            if req_timeout > 4.0:
                try:
                    client.get("https://www.bilibili.com/")
                except Exception:
                    pass  # Warmup cookie failure must not abort API lookup

            view_params = {"bvid": vid} if is_bv else {"aid": vid[2:]}
            v_http = client.get("https://api.bilibili.com/x/web-interface/view", params=view_params)
            if v_http.status_code == 412 and req_timeout >= 8.0:
                time.sleep(0.6)
                v_http = client.get("https://api.bilibili.com/x/web-interface/view", params=view_params)
            if v_http.status_code != 200:
                return [], {}, ""
            v_resp = v_http.json()
            if v_resp.get("code") != 0 or not v_resp.get("data"):
                return [], {}, ""
            vdata = v_resp["data"]
            resolved_bvid = str(vdata.get("bvid") or (vid if is_bv else ""))
            pages = vdata.get("pages") or []
            cid = None
            if pages:
                for p in pages:
                    if int(p.get("page") or 1) == int(target.part or 1):
                        cid = p.get("cid")
                        break
                if cid is None:
                    if int(target.part or 1) == 1:
                        cid = vdata.get("cid")
                    else:
                        logger.warning("Bilibili part P%s not found in %s (%d pages)", target.part, vid, len(pages))
                        return [], {}, ""
            else:
                cid = vdata.get("cid")
            if not cid:
                return [], {}, ""

            qn = 80 if max_height >= 1080 else 64
            play_params: dict[str, Any] = {"cid": cid, "qn": qn, "fnval": 16}
            if resolved_bvid:
                play_params["bvid"] = resolved_bvid
            else:
                play_params["avid"] = vid[2:]
            p_http = client.get("https://api.bilibili.com/x/player/playurl", params=play_params)
            if p_http.status_code != 200:
                return [], {}, ""
            p_resp = p_http.json()
            if p_resp.get("code") != 0:
                return [], {}, ""
            dash = (p_resp.get("data") or {}).get("dash") or {}

            candidate_urls: list[str] = []
            if kind == "audio":
                audios = dash.get("audio") or []
                if not audios:
                    return [], {}, ""
                audios.sort(key=lambda a: int(a.get("bandwidth") or 0))
                chosen = audios[0]
                fname = "audio.m4s"
            else:
                videos = dash.get("video") or []
                if not videos:
                    return [], {}, ""
                # Prefer H.264/avc <= max_height for fastest PyAV/OpenCV seeking
                fit = [v for v in videos if int(v.get("height") or 9999) <= max_height] or videos
                avc_fit = [v for v in fit if "avc" in str(v.get("codecs") or "").lower()]
                pool = avc_fit or fit
                pool.sort(key=lambda v: (int(v.get("height") or 0), int(v.get("bandwidth") or 0)), reverse=True)
                chosen = pool[0]
                actual_h = int(chosen.get("height") or 0)
                if min_height > 0 and actual_h > 0 and actual_h < min_height:
                    return [], {}, ""
                fname = f"video_{actual_h or max_height}p.m4s"

            for key in ("baseUrl", "base_url"):
                if chosen.get(key):
                    candidate_urls.append(str(chosen[key]))
            for bkey in ("backupUrl", "backup_url"):
                for bu in (chosen.get(bkey) or []):
                    if bu and str(bu) not in candidate_urls:
                        candidate_urls.append(str(bu))

            cdn_headers = {
                "User-Agent": DEFAULT_HEADERS["User-Agent"],
                "Referer": "https://www.bilibili.com/",
            }
            return candidate_urls, cdn_headers, fname
    except Exception as exc:
        logger.warning("Bilibili direct public stream URL resolution (%s) failed: %s", kind, exc)
    return [], {}, ""


def download_bilibili_public_stream(
    target: ResolvedVideoTarget,
    media_cache_dir: Any,
    kind: str = "video",
    max_height: int = 720,
) -> Any:
    """Downloads Bilibili public DASH video or audio stream via standard playurl API (avoids yt-dlp 412)."""
    from pathlib import Path

    candidate_urls, base_cdn_headers, fname = resolve_bilibili_public_stream_urls(
        target, kind=kind, max_height=max_height
    )
    if not candidate_urls or not fname:
        return None
    out_dir = Path(media_cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / fname
    cdn_headers = {**base_cdn_headers, "Range": "bytes=0-"}
    tmp_path = out_path.with_suffix(".part")
    try:
        with httpx.Client(headers=cdn_headers, follow_redirects=True, timeout=httpx.Timeout(20.0, read=60.0)) as cdn:
            for stream_url in candidate_urls:
                try:
                    with cdn.stream("GET", stream_url) as r:
                        if r.status_code not in (200, 206):
                            continue
                        with tmp_path.open("wb") as f:
                            for chunk in r.iter_bytes(chunk_size=131072):
                                if chunk:
                                    f.write(chunk)
                    if tmp_path.exists() and tmp_path.stat().st_size > 0:
                        tmp_path.replace(out_path)
                        return out_path
                except Exception as cdn_exc:
                    logger.debug("Bilibili CDN mirror skipped (%s): %s", stream_url[:48], cdn_exc)
                    tmp_path.unlink(missing_ok=True)
    except Exception as exc:
        logger.warning("Bilibili direct public stream (%s) fallback failed: %s", kind, exc)
    return None


_EXPLICIT_LOCAL_PATH_SYNTAX_RE = re.compile(r"^(?:file://|[A-Za-z]:[/\\]|\\\\)", re.IGNORECASE)
_TEXT_SUBTITLE_CODECS = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text", "utf8"}


def is_explicit_local_path_syntax(raw: str) -> bool:
    """Returns True when `raw` is explicitly a `file://` URI, Windows drive path (`C:\\...`), or UNC path (`\\\\...`)."""
    s = (raw or "").strip().strip('"').strip("'")
    return bool(_EXPLICIT_LOCAL_PATH_SYNTAX_RE.match(s))


def compute_local_subtitles_sig(video_path: Path) -> list[list[Any]]:
    """Computes a JSON-serializable signature `[[name, size, mtime_ns], ...]` for all sibling `.srt`/`.vtt` files."""
    subs = _discover_local_sibling_subtitles(video_path.resolve())
    sig: list[list[Any]] = []
    for s in subs:
        sp = Path(str(s.get("path") or ""))
        try:
            sst = sp.stat()
            sig.append([sp.name, int(sst.st_size), int(sst.st_mtime_ns)])
        except OSError:
            continue
    sig.sort(key=lambda item: str(item[0]).lower())
    return sig


def _discover_local_sibling_subtitles(video_path: Path) -> list[dict[str, Any]]:
    """Discovers sibling `.srt` / `.vtt` files next to `video_path` without glob bracket pitfalls."""
    parent = video_path.parent
    if not parent.is_dir():
        return []
    stem = video_path.stem
    stem_low = stem.lower()
    found: list[dict[str, Any]] = []
    try:
        entries = sorted(parent.iterdir(), key=lambda c: c.name.lower())
    except OSError:
        return []
    for cand in entries:
        if not cand.is_file():
            continue
        ext = cand.suffix.lower()
        if ext not in (".srt", ".vtt"):
            continue
        name_no_ext = cand.name[: -len(ext)]
        if name_no_ext.lower() == stem_low:
            found.append(
                {
                    "lang": "default",
                    "source": "local_subtitle",
                    "path": str(cand.resolve()),
                }
            )
        elif len(name_no_ext) > len(stem) + 1 and name_no_ext[: len(stem)].lower() == stem_low and name_no_ext[len(stem)] == ".":
            lang_tag = name_no_ext[len(stem) + 1 :].strip() or "und"
            found.append(
                {
                    "lang": lang_tag,
                    "source": "local_subtitle",
                    "path": str(cand.resolve()),
                }
            )
    return found


def fetch_local_video_metadata(target: ResolvedVideoTarget) -> dict[str, Any]:
    """Probes a local video file via PyAV (with OpenCV fallback) with zero network calls."""
    p = Path(target.canonical_url).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"本地视频文件不存在: {target.canonical_url}")

    dur = 0.0
    width = 0
    height = 0
    has_audio = False
    container_desc = ""
    chapters: list[dict[str, Any]] = []
    embedded_subs: list[dict[str, Any]] = []

    try:
        import av

        with av.open(str(p), mode="r") as container:
            if container.duration is not None and container.duration > 0:
                dur = float(container.duration) / float(av.time_base)
            if container.streams.video:
                vs = container.streams.video[0]
                width = int(vs.width or 0)
                height = int(vs.height or 0)
                if dur <= 0.0 and vs.duration is not None and vs.time_base:
                    dur = float(vs.duration * vs.time_base)
            has_audio = bool(container.streams.audio)
            if dur <= 0.0 and container.streams.audio:
                aus = container.streams.audio[0]
                if aus.duration is not None and aus.time_base:
                    dur = float(aus.duration * aus.time_base)

            c_meta = container.metadata or {}
            container_desc = str(c_meta.get("description") or c_meta.get("comment") or "").strip()

            raw_chaps = getattr(container, "chapters", None) or []
            for idx, ch in enumerate(raw_chaps, start=1):
                try:
                    tb = float(ch.time_base) if getattr(ch, "time_base", None) else 1.0
                    st = max(0.0, float(ch.start) * tb)
                    et = max(st, float(ch.end) * tb)
                    if et <= st:
                        continue
                    ch_meta = getattr(ch, "metadata", None) or {}
                    ch_title = str(ch_meta.get("title") or f"Chapter {idx}").strip()
                    chapters.append(
                        {
                            "index": idx,
                            "title": ch_title,
                            "start_time": round(st, 2),
                            "end_time": round(et, 2),
                            "start_label": format_timestamp(st),
                            "end_label": format_timestamp(et),
                        }
                    )
                except Exception:
                    continue

            for s_idx, sub_s in enumerate(container.streams.subtitles, start=1):
                codec_name = str(
                    getattr(getattr(sub_s, "codec_context", None), "name", "")
                    or getattr(sub_s, "name", "")
                    or ""
                ).strip().lower()
                if codec_name and codec_name not in _TEXT_SUBTITLE_CODECS:
                    continue
                s_meta = sub_s.metadata or {}
                s_lang = str(s_meta.get("language") or f"track_{s_idx}")
                embedded_subs.append({"lang": s_lang, "source": "embedded_subtitle"})
    except Exception as exc:
        logger.debug("PyAV local metadata probe fallback to OpenCV for %s: %s", p, exc)

    if dur <= 0.0 or width <= 0 or height <= 0:
        try:
            import cv2

            cap = cv2.VideoCapture(str(p))
            try:
                if cap.isOpened():
                    width = width or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                    height = height or int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    cnt = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
                    if dur <= 0.0 and fps > 0.0 and cnt > 0.0:
                        dur = cnt / fps
            finally:
                cap.release()
        except Exception as cv_exc:
            logger.debug("OpenCV local metadata fallback failed for %s: %s", p, cv_exc)

    dur = max(0.0, round(dur, 3))
    if not chapters and container_desc:
        chapters = extract_chapters_from_description(container_desc, dur)

    sibling_subs = _discover_local_sibling_subtitles(p)
    available_subs = [{"lang": s["lang"], "source": s["source"]} for s in sibling_subs] + embedded_subs
    st_info = p.stat()
    size_mb = round(st_info.st_size / (1024.0 * 1024.0), 2)
    res_tag = f"{width}x{height}, " if (width > 0 and height > 0) else ""
    desc = container_desc or f"Local video file: {p.name} ({res_tag}{size_mb} MB)"

    return {
        "platform": "local",
        "video_key": target.video_key,
        "video_id": target.video_id,
        "part": 1,
        "total_parts": 1,
        "pages": [],
        "title": p.stem,
        "canonical_url": str(p),
        "author": "local_file",
        "upload_date": "",
        "duration_sec": dur,
        "duration": format_timestamp(dur),
        "width": width,
        "height": height,
        "has_audio": has_audio,
        "source_stat": {
            "size": int(st_info.st_size),
            "mtime_ns": int(st_info.st_mtime_ns),
            "subtitles_sig": compute_local_subtitles_sig(p),
        },
        "description": desc,
        "stats": {},
        "chapters": chapters,
        "available_subtitles": available_subs,
        "_local_subtitles": sibling_subs,
    }


def fetch_video_metadata(
    target: ResolvedVideoTarget,
    cookies_from_browser: str = "",
    cookie_file: str = "",
) -> dict[str, Any]:
    """Fetches comprehensive metadata, multi-part info, chapters, and subtitle tracks."""
    if target.platform == "local":
        return fetch_local_video_metadata(target)
    if is_explicit_local_path_syntax(target.canonical_url):
        raise FileNotFoundError(f"本地视频文件不存在: {target.canonical_url}")

    if target.platform == "bilibili":
        try:
            bili_meta = fetch_bilibili_api_metadata(target)
            if bili_meta:
                return bili_meta
        except Exception as exc:
            logger.warning("Bilibili fast API metadata failed, falling back to yt-dlp: %s", exc)

    base_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "skip_download": True,
        "noplaylist": True,
        "socket_timeout": 15,
        "retries": 2,
        "logger": StderrYtdlpLogger(),
    }
    opts = apply_cookie_opts(base_opts, cookies_from_browser, cookie_file)

    info: dict[str, Any] | None = None
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(target.canonical_url, download=False)
    except Exception as exc:
        if cookies_from_browser:
            logger.warning("Cookie extraction failed (%s), retrying without browser cookies...", exc)
            try:
                with yt_dlp.YoutubeDL(base_opts) as ydl:
                    info = ydl.extract_info(target.canonical_url, download=False)
            except Exception as retry_exc:
                raise RuntimeError(
                    f"{retry_exc} (浏览器 Cookie 读取亦失败: {exc})"
                ) from retry_exc
        else:
            raise

    info = info or {}
    duration = float(info.get("duration") or 0)
    description = info.get("description") or ""

    chapters: list[dict[str, Any]] = []
    for idx, ch in enumerate(info.get("chapters") or []):
        st = float(ch.get("start_time") or 0)
        et = float(ch.get("end_time") or duration)
        chapters.append(
            {
                "index": idx + 1,
                "title": ch.get("title") or f"Chapter {idx + 1}",
                "start_time": round(st, 2),
                "end_time": round(et, 2),
                "start_label": format_timestamp(st),
                "end_label": format_timestamp(et),
            }
        )
    if not chapters:
        chapters = extract_chapters_from_description(description, duration)

    manual_subs = list((info.get("subtitles") or {}).keys())
    auto_subs = list((info.get("automatic_captions") or {}).keys())
    available_subs = [{"lang": l, "source": "manual"} for l in manual_subs] + [
        {"lang": l, "source": "auto_caption"} for l in auto_subs[:15]
    ]

    return {
        "platform": target.platform,
        "video_key": target.video_key,
        "video_id": info.get("id") or target.video_id,
        "part": target.part,
        "total_parts": 1,
        "pages": [],
        "title": info.get("title") or target.video_id,
        "canonical_url": info.get("webpage_url") or target.canonical_url,
        "author": info.get("uploader") or info.get("channel") or "",
        "upload_date": info.get("upload_date") or "",
        "duration_sec": duration,
        "duration": format_timestamp(duration),
        "description": description,
        "stats": {
            "views": info.get("view_count"),
            "likes": info.get("like_count"),
            "comments": info.get("comment_count"),
        },
        "chapters": chapters,
        "available_subtitles": available_subs,
    }
