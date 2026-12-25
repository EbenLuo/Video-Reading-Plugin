"""Visual reading engine: direct HTTPS stream priority, YouTube storyboard fallback,
4x4 tiled dark-IDE scene-change detection, timestamp watermarks, and 3x3 storyboards.
"""

from __future__ import annotations

from collections import deque
from fractions import Fraction
import hashlib
import io
import math
import time
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import yt_dlp
from PIL import Image, ImageDraw, ImageFont

from utils import (
    DEFAULT_HEADERS,
    ResolvedVideoTarget,
    StderrYtdlpLogger,
    apply_cookie_opts,
    build_timestamp_url,
    format_timestamp,
    logger,
)


_REMOTE_STREAM_URL_CACHE: dict[tuple[str, int, str, str, int], tuple[float, list[str], dict[str, str]]] = {}
_REMOTE_STREAM_NEG_CACHE: dict[tuple[str, int, str, str, int, bool], tuple[float, str]] = {}
_REMOTE_STREAM_TTL_SEC = 600.0
_REMOTE_STREAM_NEG_TTL_SEC = 30.0
_REMOTE_STREAM_CACHE_MAX = 128


def _cookie_file_sig(cookie_file: str) -> str:
    raw = (cookie_file or "").strip()
    if not raw:
        return ""
    try:
        st = Path(raw).expanduser().stat()
        return f"{raw}|{int(st.st_mtime_ns)}|{int(st.st_size)}"
    except OSError:
        return raw


def _evict_stream_caches() -> None:
    if len(_REMOTE_STREAM_URL_CACHE) > _REMOTE_STREAM_CACHE_MAX:
        oldest = sorted(_REMOTE_STREAM_URL_CACHE.items(), key=lambda kv: kv[1][0])[: len(_REMOTE_STREAM_URL_CACHE) - _REMOTE_STREAM_CACHE_MAX]
        for k, _ in oldest:
            _REMOTE_STREAM_URL_CACHE.pop(k, None)
    if len(_REMOTE_STREAM_NEG_CACHE) > _REMOTE_STREAM_CACHE_MAX:
        oldest_n = sorted(_REMOTE_STREAM_NEG_CACHE.items(), key=lambda kv: kv[1][0])[: len(_REMOTE_STREAM_NEG_CACHE) - _REMOTE_STREAM_CACHE_MAX]
        for k, _ in oldest_n:
            _REMOTE_STREAM_NEG_CACHE.pop(k, None)


def _invalidate_remote_stream_cache(
    target: ResolvedVideoTarget,
    max_height: int = 1080,
    cookies_from_browser: str = "",
    cookie_file: str = "",
    min_height: int = 0,
) -> None:
    pos_key = (
        target.video_key,
        int(max_height),
        cookies_from_browser.strip().lower(),
        _cookie_file_sig(cookie_file),
        int(min_height),
    )
    _REMOTE_STREAM_URL_CACHE.pop(pos_key, None)


def _probe_local_video_info(video_path: Path) -> tuple[int, float]:
    """Fast header-only probe returning `(height_px, duration_sec)` for a local video file."""
    try:
        import av

        with av.open(str(video_path)) as c:
            if c.streams.video:
                vs = c.streams.video[0]
                h = int(vs.height or 0)
                dur = 0.0
                if c.duration is not None and c.duration > 0:
                    dur = float(c.duration) / float(av.time_base)
                elif vs.duration is not None and vs.time_base:
                    dur = float(vs.duration * vs.time_base)
                return h, max(0.0, dur)
    except Exception:
        pass
    try:
        cap = cv2.VideoCapture(str(video_path))
        try:
            if cap.isOpened():
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                cnt = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
                dur = (cnt / fps) if (fps > 0 and cnt > 0) else 0.0
                return h, max(0.0, dur)
        finally:
            cap.release()
    except Exception:
        pass
    return 0, 0.0


def _find_cached_video_stream(media_cache_dir: Path, max_height: int = 720) -> Path | None:
    """Returns an existing non-empty cached video stream for the requested resolution tier, or None."""
    if not media_cache_dir.exists():
        return None
    tier = f"video_{max_height}p"
    existing = [
        p
        for p in media_cache_dir.glob(f"{tier}.*")
        if p.is_file() and not p.name.endswith(".part") and p.stat().st_size > 0
    ]
    if not existing and max_height <= 720:
        existing = [
            p
            for p in media_cache_dir.glob("video.*")
            if p.is_file() and not p.name.endswith(".part") and p.stat().st_size > 0
        ]
    return existing[0] if existing else None


def _direct_https_format_selector(max_height: int) -> str:
    return (
        f"bestvideo[height<={max_height}][protocol^=https][protocol!*=m3u8][vcodec^=avc][ext=mp4]/"
        f"best[height<={max_height}][protocol^=https][protocol!*=m3u8][ext=mp4]/"
        f"bestvideo[height<={max_height}][protocol^=https][protocol!*=m3u8][vcodec!*=av01]/"
        f"bestvideo[height<={max_height}][protocol^=https][protocol!*=m3u8]/"
        f"best[height<={max_height}][protocol^=https][protocol!*=m3u8]/"
        f"bestvideo[height<={max_height}][vcodec!*=av01]/"
        f"best[height<={max_height}]/"
        "worst[vcodec!=none]"
    )


def resolve_direct_video_stream_urls(
    target: ResolvedVideoTarget,
    max_height: int = 1080,
    cookies_from_browser: str = "",
    cookie_file: str = "",
    *,
    fast_fail: bool = False,
    min_height: int = 0,
) -> tuple[list[str], dict[str, str], str]:
    """Resolves seekable direct HTTPS video stream URL(s) + HTTP headers WITHOUT downloading the file.

    Used by `extract_precision_frames` and `extract_video_clip` for PyAV HTTP-Range seeking so zooming
    3 seconds of a 2-hour video transfers ~1-3 MB instead of downloading a multi-GB full 1080p file.
    """
    if target.platform == "local":
        return [], {}, "local_file_direct"

    browser_norm = cookies_from_browser.strip().lower()
    cookie_sig = _cookie_file_sig(cookie_file)
    min_h = max(0, int(min_height))
    pos_key = (target.video_key, int(max_height), browser_norm, cookie_sig, min_h)
    neg_key = (target.video_key, int(max_height), browser_norm, cookie_sig, min_h, bool(fast_fail))
    now = time.monotonic()

    cached_pos = _REMOTE_STREAM_URL_CACHE.get(pos_key)
    if cached_pos and (now - cached_pos[0]) < _REMOTE_STREAM_TTL_SEC:
        return list(cached_pos[1]), dict(cached_pos[2]), ""

    cached_neg = _REMOTE_STREAM_NEG_CACHE.get(neg_key)
    if cached_neg and (now - cached_neg[0]) < _REMOTE_STREAM_NEG_TTL_SEC:
        return [], {}, cached_neg[1] or "cached_remote_unavailable"

    has_auth = bool(browser_norm or cookie_file.strip())
    bili_timeout = 3.0 if fast_fail else 15.0

    # Anonymous Bilibili: fast public DASH playurl API avoids yt-dlp HTTP 412 cleanly
    if target.platform == "bilibili" and not has_auth:
        from providers import resolve_bilibili_public_stream_urls

        b_urls, b_hdrs, _ = resolve_bilibili_public_stream_urls(
            target, kind="video", max_height=max_height, timeout=bili_timeout, min_height=min_h
        )
        if b_urls:
            _REMOTE_STREAM_URL_CACHE[pos_key] = (now, list(b_urls), dict(b_hdrs))
            _evict_stream_caches()
            return b_urls, b_hdrs, ""
        # Anonymous Bilibili without cookies cannot exceed public playurl via yt-dlp either when fast_fail=True
        if fast_fail:
            _REMOTE_STREAM_NEG_CACHE[neg_key] = (now, "bilibili_public_stream_unavailable")
            _evict_stream_caches()
            return [], {}, "bilibili_public_stream_unavailable"

    fmt = _direct_https_format_selector(max_height)
    attempt_profiles: list[tuple[str, dict[str, Any]]] = [("default", {})]
    if target.platform == "youtube" and not fast_fail:
        attempt_profiles.append(
            ("youtube_android_ios", {"extractor_args": {"youtube": {"player_client": ["android", "ios", "tv_embedded"]}}})
        )

    last_error = ""
    sock_timeout = 3 if fast_fail else 10
    for profile_name, extra_opts in attempt_profiles:
        base_opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "skip_download": True,
            "format": fmt,
            "noplaylist": True,
            "socket_timeout": sock_timeout,
            "retries": 0,
            "extractor_retries": 0,
            "logger": StderrYtdlpLogger(),
            **extra_opts,
        }
        opts = apply_cookie_opts(base_opts, cookies_from_browser, cookie_file)
        info: dict[str, Any] | None = None
        used_unauth_fallback = False
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(target.canonical_url, download=False)
        except Exception as exc:
            last_error = f"[{profile_name}] {exc}"
            if cookies_from_browser:
                try:
                    with yt_dlp.YoutubeDL(base_opts) as ydl:
                        info = ydl.extract_info(target.canonical_url, download=False)
                    used_unauth_fallback = True
                except Exception as plain_exc:
                    last_error = f"[{profile_name}_plain] {plain_exc}"
        if not info:
            continue

        stream_url = str(info.get("url") or "").strip()
        hdrs = dict(info.get("http_headers") or {})
        stream_h = int(info.get("height") or 0)
        if not stream_url and isinstance(info.get("requested_formats"), list):
            for rf in info["requested_formats"]:
                if rf.get("vcodec") and rf.get("vcodec") != "none" and rf.get("url"):
                    stream_url = str(rf["url"]).strip()
                    hdrs = dict(rf.get("http_headers") or hdrs)
                    stream_h = int(rf.get("height") or stream_h)
                    break
        if min_h > 0 and stream_h > 0 and stream_h < min_h:
            last_error = f"remote stream height {stream_h}p < required {min_h}p"
            continue
        if stream_url and stream_url.startswith(("http://", "https://")) and ".m3u8" not in stream_url.lower():
            if target.platform == "bilibili" and "Referer" not in hdrs:
                hdrs["Referer"] = "https://www.bilibili.com/"
            # Never poison an authenticated cache key with an unauthenticated fallback stream!
            if not (has_auth and used_unauth_fallback):
                _REMOTE_STREAM_URL_CACHE[pos_key] = (now, [stream_url], dict(hdrs))
                _evict_stream_caches()
            return [stream_url], hdrs, ""

    # Fallback to public Bilibili DASH playurl API ONLY if authed yt-dlp hit HTTP 412 (never repeat for anon!)
    if target.platform == "bilibili" and has_auth:
        from providers import resolve_bilibili_public_stream_urls

        b_urls, b_hdrs, _ = resolve_bilibili_public_stream_urls(
            target, kind="video", max_height=max_height, timeout=bili_timeout, min_height=min_h
        )
        if b_urls:
            # Do not store anonymous fallback under the authenticated browser/cookie cache key
            return b_urls, b_hdrs, ""

    err_msg = last_error or "Unable to resolve seekable direct stream URL."
    _REMOTE_STREAM_NEG_CACHE[neg_key] = (now, err_msg)
    _evict_stream_caches()
    return [], {}, err_msg


def ensure_video_stream(
    target: ResolvedVideoTarget,
    media_cache_dir: Path,
    max_height: int = 720,
    cookies_from_browser: str = "",
    cookie_file: str = "",
) -> tuple[Path | None, str]:
    """Downloads a compact video stream isolated by resolution tier (no external ffmpeg muxing needed).

    Returns (video_path_or_none, error_message_if_failed).
    """
    if target.platform == "local":
        local_p = Path(target.canonical_url)
        if local_p.is_file():
            return local_p.resolve(), ""
        return None, f"Local video file not found: {target.canonical_url}"

    media_cache_dir.mkdir(parents=True, exist_ok=True)
    cached = _find_cached_video_stream(media_cache_dir, max_height=max_height)
    if cached is not None:
        return cached, ""

    tier = f"video_{max_height}p"
    # Strictly prefer direct HTTPS streams (avoid m3u8_native HLS which requires external ffmpeg CLI)
    fmt = _direct_https_format_selector(max_height)

    attempt_profiles: list[tuple[str, dict[str, Any]]] = [("default", {})]
    if target.platform == "youtube":
        attempt_profiles.append(
            ("youtube_android_ios", {"extractor_args": {"youtube": {"player_client": ["android", "ios", "tv_embedded"]}}})
        )

    last_error = ""
    for profile_name, extra_opts in attempt_profiles:
        base_opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "format": fmt,
            "noplaylist": True,
            "outtmpl": str(media_cache_dir / f"{tier}.%(ext)s"),
            "logger": StderrYtdlpLogger(),
            **extra_opts,
        }
        opts = apply_cookie_opts(base_opts, cookies_from_browser, cookie_file)
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([target.canonical_url])
        except Exception as exc:
            last_error = f"[{profile_name}] {exc}"
            if cookies_from_browser:
                logger.warning("Video stream with browser cookies failed (%s), retrying plain...", exc)
                try:
                    with yt_dlp.YoutubeDL(base_opts) as ydl:
                        ydl.download([target.canonical_url])
                except Exception as plain_exc:
                    last_error = f"[{profile_name}_plain] {plain_exc}"
            else:
                logger.warning("Video stream download attempt %s failed: %s", profile_name, exc)

        candidates = [
            p
            for p in media_cache_dir.glob(f"{tier}.*")
            if p.is_file() and not p.name.endswith(".part") and p.stat().st_size > 0
        ]
        if candidates:
            return candidates[0], ""

    # Bilibili direct public DASH stream fallback when yt-dlp webpage hits HTTP 412
    if target.platform == "bilibili":
        from providers import download_bilibili_public_stream

        bili_path = download_bilibili_public_stream(
            target, media_cache_dir=media_cache_dir, kind="video", max_height=max_height
        )
        if bili_path is not None:
            return bili_path, ""

    return None, last_error or "Unable to download a direct video stream."


_CJK_FONT_CANDIDATES = (
    "msyh.ttc",
    "msyhbd.ttc",
    "simhei.ttf",
    "Deng.ttf",
    "PingFang.ttc",
    "NotoSansCJK-Regular.ttc",
    "NotoSansSC-Regular.otf",
    "wqy-zenhei.ttc",
)

_LOC_ASCII_FALLBACK = {
    "左上": "TL",
    "上中": "TC",
    "右上": "TR",
    "中左": "ML",
    "中央": "CTR",
    "中右": "MR",
    "左下": "BL",
    "下中": "BC",
    "右下": "BR",
    "全屏切换": "CUT",
    "全屏": "FULL",
    "Δ": "d",
}


def _load_badge_font(font_size: int, has_non_ascii: bool = False) -> tuple[Any, bool]:
    """Loads a crisp TrueType font (preferring CJK-capable fonts when needed). Returns (font, supports_cjk)."""
    if has_non_ascii:
        for fname in _CJK_FONT_CANDIDATES:
            try:
                return ImageFont.truetype(fname, font_size), True
            except Exception:
                continue
    for fname in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(fname, font_size), False
        except Exception:
            continue
    return ImageFont.load_default(), False


def _sanitize_badge_ascii(text: str) -> str:
    out = text
    for k, v in _LOC_ASCII_FALLBACK.items():
        out = out.replace(k, v)
    return "".join(ch if ord(ch) < 128 else "?" for ch in out)


def _annotate_frame_pil(rgb_array: np.ndarray, badge_text: str, *, pad_top: bool = False) -> Image.Image:
    """Draws a crisp high-contrast timestamp badge on an RGB frame.

    When `pad_top=True` (used for spatial crops), prepends a compact dark header bar ABOVE the frame so
    zero pixels of a tightly cropped UI dialog, formula, or code block are ever occluded.
    """
    src_img = Image.fromarray(rgb_array)
    w, h = src_img.size
    font_size = max(13, min(20, int(h * 0.045))) if pad_top else max(14, int(h * 0.035))
    has_non_ascii = any(ord(ch) >= 128 for ch in badge_text)
    font, supports_cjk = _load_badge_font(font_size, has_non_ascii=has_non_ascii)
    render_text = badge_text if (not has_non_ascii or supports_cjk) else _sanitize_badge_ascii(badge_text)

    probe = ImageDraw.Draw(src_img)
    bbox = probe.textbbox((0, 0), render_text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]

    if pad_top:
        bar_h = max(24, th + 10)
        canvas = Image.new("RGB", (w, h + bar_h), (15, 23, 42))
        canvas.paste(src_img, (0, bar_h))
        draw = ImageDraw.Draw(canvas)
        draw.line([(0, bar_h - 1), (w, bar_h - 1)], fill=(56, 189, 248), width=1)
        ty = max(2, (bar_h - th) // 2 - bbox[1])
        draw.text((8, ty), render_text, fill=(248, 250, 252), font=font)
        return canvas

    draw = ImageDraw.Draw(src_img, "RGBA")
    pad_x, pad_y = 9, 5
    rect = (10, 10, 10 + tw + pad_x * 2, 10 + th + pad_y * 2)
    draw.rounded_rectangle(rect, radius=6, fill=(15, 23, 42, 215), outline=(56, 189, 248, 230), width=2)
    draw.text((10 + pad_x, 10 + pad_y - bbox[1]), render_text, fill=(248, 250, 252, 255), font=font)
    return src_img


def _decode_frame_at_sec_opencv(cap: cv2.VideoCapture, sec: float) -> np.ndarray | None:
    """Seeks OpenCV VideoCapture to `sec` and returns RGB numpy array."""
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, sec) * 1000.0)
    ok, bgr = cap.read()
    if not ok or bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _decode_frames_at_timestamps(
    video_source: Path | str,
    timestamps: list[float],
    *,
    http_headers: dict[str, str] | None = None,
) -> list[tuple[float, np.ndarray]]:
    """Decodes RGB frames at sorted timestamps using PyAV (supports BOTH local files and
    HTTP-Range remote URLs without downloading the full video), with local OpenCV fallback."""
    sorted_ts = sorted(set(max(0.0, round(float(t), 2)) for t in timestamps))
    if not sorted_ts:
        return []

    src_str = str(video_source)
    is_remote = src_str.startswith(("http://", "https://"))

    # Try PyAV first (handles VP9/HEVC/H264 & HTTP Range seeking natively via bundled FFmpeg libs)
    try:
        import av

        av_opts: dict[str, str] = {}
        if is_remote:
            av_opts = {
                "seekable": "1",
                "reconnect": "1",
                "reconnect_streamed": "1",
                "reconnect_delay_max": "2",
                "rw_timeout": "15000000",
            }
            if http_headers:
                hdr_lines = "".join(
                    f"{k}: {v}\r\n"
                    for k, v in http_headers.items()
                    if str(k).lower() not in ("range", "accept-encoding")
                )
                if hdr_lines:
                    av_opts["headers"] = hdr_lines

        decoded: list[tuple[float, np.ndarray]] = []
        with av.open(src_str, options=av_opts or None) as container:
            if not container.streams.video:
                raise RuntimeError("No video stream in container")
            vstream = container.streams.video[0]
            vstream.thread_type = "AUTO"
            time_base = float(vstream.time_base) if vstream.time_base else (1.0 / 1000.0)
            start_pts = int(vstream.start_time) if vstream.start_time is not None else 0

            frame_iter = None
            last_frame = None
            last_sec = -1.0
            seen_actual: set[float] = set()
            for target_sec in sorted_ts:
                # Avoid redundant backward seeks & GOP re-decoding when consecutive burst targets are close ahead
                if frame_iter is None or target_sec < last_sec - 0.02 or (target_sec - last_sec) > 4.0:
                    pts_target = start_pts + int(max(0.0, target_sec) / time_base)
                    container.seek(pts_target, stream=vstream, any_frame=False, backward=True)
                    frame_iter = container.decode(vstream)
                    last_frame = None
                    last_sec = -1.0
                best_frame = last_frame
                actual_sec = last_sec if last_frame is not None else target_sec
                if best_frame is None or actual_sec < target_sec - 0.02:
                    for frame in frame_iter:
                        f_sec = float((frame.pts - start_pts) * time_base) if frame.pts is not None else target_sec
                        best_frame = frame
                        actual_sec = max(0.0, f_sec)
                        last_frame = frame
                        last_sec = actual_sec
                        if actual_sec >= target_sec - 0.02:
                            break
                if best_frame is not None:
                    rounded_sec = round(actual_sec, 2)
                    if rounded_sec not in seen_actual:
                        seen_actual.add(rounded_sec)
                        decoded.append((rounded_sec, best_frame.to_ndarray(format="rgb24")))
        if decoded:
            return decoded
    except Exception as exc:
        logger.debug("PyAV frame decode failed for %s (%s)", "remote_url" if is_remote else src_str, exc)

    if is_remote:
        return []

    # Fallback: OpenCV VideoCapture (local files only)
    results: list[tuple[float, np.ndarray]] = []
    cap = cv2.VideoCapture(src_str)
    try:
        if not cap.isOpened():
            return []
        for ts in sorted_ts:
            rgb = _decode_frame_at_sec_opencv(cap, ts)
            if rgb is not None:
                results.append((ts, rgb))
    finally:
        cap.release()
    return results


def _frame_signature(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """Computes a 256x144 grayscale signature + mean brightness for 4x4 tiled & Sobel edge change detection."""
    small = cv2.resize(rgb, (256, 144), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    brightness = float(np.mean(gray))
    return gray, brightness


def compute_dhash(gray: np.ndarray, mask_bottom_frac: float = 0.0) -> int:
    """Computes a 64-bit perceptual difference hash (9x8 horizontal gradient)."""
    src = gray
    if mask_bottom_frac > 0.0:
        keep_h = max(8, int(round(gray.shape[0] * (1.0 - mask_bottom_frac))))
        src = gray[:keep_h, :]
    tiny = cv2.resize(src, (9, 8), interpolation=cv2.INTER_AREA)
    bits = tiny[:, 1:] > tiny[:, :-1]
    val = 0
    for b in bits.ravel():
        val = (val << 1) | int(bool(b))
    return val


def dhash_distance(a: int, b: int) -> int:
    """Hamming distance between two 64-bit dHashes."""
    return (int(a) ^ int(b)).bit_count()


def max_tile_mad_8x8(gray_a: np.ndarray, gray_b: np.ndarray, mask_bottom_frac: float = 0.0) -> float:
    """Largest per-tile mean absolute diff on an 8x8 spatial grid."""
    a, b = gray_a, gray_b
    if mask_bottom_frac > 0.0:
        keep_h = max(8, int(round(a.shape[0] * (1.0 - mask_bottom_frac))))
        a, b = a[:keep_h, :], b[:keep_h, :]
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    h, w = diff.shape
    th, tw = max(1, h // 8), max(1, w // 8)
    tiles = diff[: th * 8, : tw * 8].reshape(8, th, 8, tw).mean(axis=(1, 3))
    return float(tiles.max())


def bbox_to_loc_zh(bbox: list[float] | tuple[float, float, float, float]) -> str:
    """Maps a normalized (x0, y0, x1, y1) bounding box to a human-readable Chinese screen location."""
    if not bbox or len(bbox) != 4:
        return "全屏"
    x0, y0, x1, y1 = [float(v) for v in bbox]
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if area >= 0.65:
        return "全屏"
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    row = 0 if cy < 1.0 / 3.0 else (1 if cy <= 2.0 / 3.0 else 2)
    col = 0 if cx < 1.0 / 3.0 else (1 if cx <= 2.0 / 3.0 else 2)
    grid = (
        ("左上", "上中", "右上"),
        ("中左", "中央", "中右"),
        ("左下", "下中", "右下"),
    )
    return grid[row][col]


def detect_scroll_step(
    prev_sig: np.ndarray,
    cur_sig: np.ndarray,
    active_box_px: tuple[int, int, int, int],
) -> dict[str, Any] | None:
    """Detects coherent vertical scrolling inside `active_box_px` (on 256x144) via normalized template matching."""
    x0, y0, x1, y1 = active_box_px
    h, w = y1 - y0, x1 - x0
    if h < 36 or w < 32:
        return None
    ms_y = max(6, min(36, h // 3))
    ms_x = max(2, min(10, w // 8))
    if h - 2 * ms_y < 12 or w - 2 * ms_x < 12:
        return None
    tpl = prev_sig[y0 + ms_y : y1 - ms_y, x0 + ms_x : x1 - ms_x]
    if float(np.std(tpl)) < 3.0:
        return None
    search = cur_sig[y0:y1, x0:x1]
    res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
    _, maxv, _, maxl = cv2.minMaxLoc(res)
    dx = int(maxl[0] - ms_x)
    dy = int(maxl[1] - ms_y)
    zero_corr = float(res[ms_y, ms_x])
    if abs(dy) < 4:
        return None
    if abs(dx) > max(3, int(abs(dy) * 0.35)):
        return None
    gain = float(maxv - zero_corr)
    if maxv < 0.72 or gain < 0.15:
        return None
    return {
        "dir": "down" if dy < 0 else "up",
        "dy": dy,
        "dx": dx,
        "corr": round(float(maxv), 3),
        "gain": round(gain, 3),
    }


def _detect_subtitle_band(
    tiles_seq: list[list[float]],
    small_frames: list[np.ndarray] | None = None,
) -> bool:
    """Detects persistent burned-in subtitles flickering in the bottom-center band (row=3, cols 1..2),
    while rejecting left-aligned IDE bottom terminals and full-width video editor timelines."""
    if len(tiles_seq) < 15:
        return False
    arr = np.asarray(tiles_seq, dtype=np.float32)  # (N, 16)
    bl = arr[:, 12]
    bc_left = arr[:, 13]
    bc_right = arr[:, 14]
    br = arr[:, 15]
    bc = 0.5 * (bc_left + bc_right)
    upper_med = np.median(arr[:, :12], axis=1)

    active_frac = float(np.mean(bc >= 6.0))
    p75_bc = float(np.percentile(bc, 75))
    p75_upper = float(np.percentile(upper_med, 75))
    p75_l = float(np.percentile(bc_left, 75))
    p75_r = float(np.percentile(bc_right, 75))
    p75_bl = float(np.percentile(bl, 75))
    p75_br = float(np.percentile(br, 75))
    sym_ratio = abs(p75_l - p75_r) / max(1.0, max(p75_l, p75_r))

    if not (active_frac >= 0.30 and p75_bc >= 10.0 and p75_bc >= 2.2 * max(1.0, p75_upper) and sym_ratio <= 0.55):
        return False

    # Horizontal center concentration: burned-in subtitles peak in bottom-center (tiles 13..14),
    # whereas left-aligned IDE terminals keep tile 12 heavily active and full-width timelines light up both corners.
    corner_avg = 0.5 * (p75_bl + p75_br)
    if p75_bl > 0.72 * p75_bc or corner_avg > 0.68 * p75_bc:
        return False

    # Optional vertical strip localization: true subtitles concentrate in the bottom ~20% strip
    # rather than extending uniformly upward into a tall bottom-half terminal/panel.
    if small_frames is not None and len(small_frames) >= 15:
        sf = np.stack(small_frames, axis=0)
        h, w = sf.shape[1], sf.shape[2]
        sfc = sf[:, :, w // 4 : (3 * w) // 4].astype(np.float32)
        rd = np.abs(np.diff(sfc, axis=0)).mean(axis=(0, 2))
        above_rd = float(np.mean(rd[int(h * 0.60) : int(h * 0.75)]))
        band_rd = float(np.mean(rd[int(h * 0.78) : int(h * 0.97)]))
        if band_rd < 1.08 * max(0.2, above_rd):
            return False

    return True


def _compute_tile_metrics(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    mag_a: np.ndarray | None = None,
    mag_b: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Computes (global_mad, tiles_4x4[16], edge_tiles_4x4[16], max_tile_8x8)."""
    diff = np.abs(sig_a - sig_b)
    global_mad = float(np.mean(diff))
    h, w = diff.shape
    th4, tw4 = max(1, h // 4), max(1, w // 4)
    tiles_4 = diff[: th4 * 4, : tw4 * 4].reshape(4, th4, 4, tw4).mean(axis=(1, 3)).ravel()

    th8, tw8 = max(1, h // 8), max(1, w // 8)
    max_8 = float(diff[: th8 * 8, : tw8 * 8].reshape(8, th8, 8, tw8).mean(axis=(1, 3)).max())

    if mag_a is None:
        mag_a = cv2.magnitude(cv2.Sobel(sig_a, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sig_a, cv2.CV_32F, 0, 1, ksize=3))
    if mag_b is None:
        mag_b = cv2.magnitude(cv2.Sobel(sig_b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sig_b, cv2.CV_32F, 0, 1, ksize=3))
    edge_diff = np.abs(mag_a - mag_b)[: th4 * 4, : tw4 * 4]
    edge_tiles_4 = edge_diff.reshape(4, th4, 4, tw4).mean(axis=(1, 3)).ravel()
    return global_mad, tiles_4, edge_tiles_4, max_8


def scan_visual_timeline(
    video_path: Path,
    total_duration: float = 0.0,
    sample_step: float = 0.0,
) -> dict[str, Any]:
    """Single-pass sequential visual timeline scanner (1fps for <=90min videos, adaptive for longer).

    Produces a compact JSON-serializable `timeline` plus in-memory `_internal` features
    for event classification and surprise-driven keyframe selection.
    """
    dur = float(total_duration or 0.0)
    use_nonkey = False
    if sample_step <= 0.0:
        if dur > 10800.0:
            use_nonkey = True
            step = 5.0
        elif dur > 5400.0:
            step = 2.0
        else:
            step = 1.0
    else:
        step = max(0.25, float(sample_step))

    t_list: list[float] = []
    g_list: list[float] = []
    l_list: list[float] = []
    e_list: list[float] = []
    m8_list: list[float] = []
    micro_ui_list: list[int] = []
    micro_ui_boxes: list[list[float] | None] = []
    bright_list: list[float] = []
    sharp_list: list[float] = []
    tiles_raw: list[list[float]] = []
    edge_tiles_raw: list[list[float]] = []

    small_frames: list[np.ndarray] = []
    dhashes_full: list[int] = []
    dhashes_nosub: list[int] = []
    active_boxes: list[list[float] | None] = []
    centroids: list[tuple[float, float] | None] = []
    scroll_steps: list[dict[str, Any] | None] = []

    prev_sig: np.ndarray | None = None
    prev_mag: np.ndarray | None = None
    # 5-frame 480x270 RGB ring buffer (~1.9 MB RAM) for step-function micro-UI toggle detection
    q_ring: deque[np.ndarray] = deque(maxlen=5)

    def _eval_micro_ui_step(target_idx: int, q_prev2: np.ndarray | None, q_prev: np.ndarray, q_cur: np.ndarray, q_next1: np.ndarray, q_next2: np.ndarray | None) -> None:
        """Detects compact persistent RGB step-changes (checkboxes, dropdowns, 1-line code edits)
        strictly on quiet static screens (`g < 0.8`, `m8 < 10.0`), rejecting moving cursors & carets."""
        if target_idx <= 0 or target_idx >= len(g_list):
            return
        if g_list[target_idx] >= 0.8 or m8_list[target_idx] >= 10.0:
            return
        d_step = np.max(np.abs(q_cur - q_prev), axis=2)
        d_after1 = np.max(np.abs(q_next1 - q_cur), axis=2)
        step_mask = (d_step >= 35) & (d_after1 <= 12)
        if q_prev2 is not None:
            step_mask &= np.max(np.abs(q_prev - q_prev2), axis=2) <= 12
        if q_next2 is not None:
            step_mask &= np.max(np.abs(q_next2 - q_cur), axis=2) <= 12
        cnt = int(step_mask.sum())
        if 55 <= cnt <= 420:
            ys, xs = np.where(step_mask)
            box = [
                round(float(xs.min()) / 480.0, 3),
                round(float(ys.min()) / 270.0, 3),
                round(float(xs.max() + 1) / 480.0, 3),
                round(float(ys.max() + 1) / 270.0, 3),
            ]
            micro_ui_list[target_idx] = cnt
            micro_ui_boxes[target_idx] = box
            if active_boxes[target_idx] is None:
                active_boxes[target_idx] = box

    def _process_rgb(t_sec: float, rgb: np.ndarray) -> None:
        nonlocal prev_sig, prev_mag
        sig, bright = _frame_signature(rgb)
        mag = cv2.magnitude(cv2.Sobel(sig, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sig, cv2.CV_32F, 0, 1, ksize=3))
        sharp = float(np.mean(np.abs(cv2.Laplacian(sig, cv2.CV_32F))))
        small = cv2.resize(sig, (128, 72), interpolation=cv2.INTER_AREA).astype(np.uint8)
        q_rgb = (
            rgb.astype(np.int16)
            if (rgb.shape[0] == 270 and rgb.shape[1] == 480)
            else cv2.resize(rgb, (480, 270), interpolation=cv2.INTER_AREA).astype(np.int16)
        )

        t_list.append(round(float(t_sec), 2))
        bright_list.append(round(bright, 1))
        sharp_list.append(round(sharp, 2))
        small_frames.append(small)
        dhashes_full.append(compute_dhash(small, 0.0))
        dhashes_nosub.append(compute_dhash(small, 0.22))
        micro_ui_list.append(0)
        micro_ui_boxes.append(None)

        if prev_sig is None:
            g_list.append(0.0)
            l_list.append(0.0)
            e_list.append(0.0)
            m8_list.append(0.0)
            tiles_raw.append([0.0] * 16)
            edge_tiles_raw.append([0.0] * 16)
            active_boxes.append(None)
            centroids.append(None)
            scroll_steps.append(None)
        else:
            g_mad, t4, e4, m8 = _compute_tile_metrics(sig, prev_sig, mag, prev_mag)
            g_list.append(round(g_mad, 2))
            l_list.append(round(float(np.mean(np.sort(t4)[-2:])), 2))
            e_list.append(round(float(np.mean(np.sort(e4)[-2:])), 2))
            m8_list.append(round(m8, 2))
            tiles_raw.append([float(x) for x in t4])
            edge_tiles_raw.append([float(x) for x in e4])

            diff = np.abs(sig - prev_sig)
            ys, xs = np.where(diff > 10.0)
            if len(xs) >= 24:
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                active_boxes.append([round(x0 / 256.0, 3), round(y0 / 144.0, 3), round(x1 / 256.0, 3), round(y1 / 144.0, 3)])
                centroids.append((round(float(xs.mean()) / 256.0, 4), round(float(ys.mean()) / 144.0, 4)))
                if 1.0 <= g_mad < 45.0 or m8 >= 10.0:
                    scroll_steps.append(detect_scroll_step(prev_sig, sig, (x0, y0, x1, y1)))
                else:
                    scroll_steps.append(None)
            else:
                active_boxes.append(None)
                centroids.append(None)
                scroll_steps.append(None)

        q_ring.append(q_rgb)
        if len(q_ring) >= 4:
            cur_idx = len(t_list) - 3
            qp2 = q_ring[0] if len(q_ring) == 5 else None
            qp1 = q_ring[-4]
            qc = q_ring[-3]
            qn1 = q_ring[-2]
            qn2 = q_ring[-1]
            _eval_micro_ui_step(cur_idx, qp2, qp1, qc, qn1, qn2)

        prev_sig = sig
        prev_mag = mag

    # Primary fast path: single sequential PyAV decode pass with C-SIMD libswscale YUV->480x270 RGB24 downscale
    decoded_ok = False
    try:
        import av

        reformatter: Any = None
        try:
            from av.video.reformatter import VideoReformatter

            reformatter = VideoReformatter()
        except Exception:
            reformatter = None

        interp_mode: str | None = "AREA"

        def _frame_to_small_rgb(vf: Any) -> np.ndarray:
            nonlocal interp_mode
            if int(getattr(vf, "width", 0) or 0) > 480 and int(getattr(vf, "height", 0) or 0) > 270:
                if interp_mode is not None:
                    for cand_interp in (interp_mode, "BILINEAR"):
                        try:
                            if reformatter is not None:
                                rf = reformatter.reformat(
                                    vf, width=480, height=270, format="rgb24", interpolation=cand_interp
                                )
                            else:
                                rf = vf.reformat(width=480, height=270, format="rgb24", interpolation=cand_interp)
                            interp_mode = cand_interp
                            return rf.to_ndarray()
                        except Exception:
                            continue
                    interp_mode = None
                try:
                    if reformatter is not None:
                        return reformatter.reformat(vf, width=480, height=270, format="rgb24").to_ndarray()
                    return vf.reformat(width=480, height=270, format="rgb24").to_ndarray()
                except Exception:
                    pass
            return vf.to_ndarray(format="rgb24")

        with av.open(str(video_path)) as container:
            if not container.streams.video:
                raise RuntimeError("No video stream")
            vstream = container.streams.video[0]
            vstream.thread_type = "AUTO"
            if use_nonkey:
                vstream.codec_context.skip_frame = "NONKEY"
            next_t = 0.0
            for frame in container.decode(vstream):
                t_sec = float(frame.time) if frame.time is not None else next_t
                if not use_nonkey and t_sec + 1e-6 < next_t:
                    continue
                _process_rgb(t_sec, _frame_to_small_rgb(frame))
                if not use_nonkey:
                    next_t = (math.floor(t_sec / step) + 1.0) * step
        decoded_ok = len(t_list) > 0
    except Exception as exc:
        logger.debug("PyAV sequential timeline scan fallback to OpenCV (%s)", exc)

    if not decoded_ok:
        cap = cv2.VideoCapture(str(video_path))
        try:
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                frame_step = max(1, int(round(fps * step)))
                idx = 0
                while True:
                    ok = cap.grab()
                    if not ok:
                        break
                    if idx % frame_step == 0:
                        ok_r, bgr = cap.retrieve()
                        if ok_r and bgr is not None:
                            _process_rgb(idx / fps, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    idx += 1
        finally:
            cap.release()

    # Flush trailing penultimate frame in 5-frame ring buffer
    if len(q_ring) >= 3:
        tail_idx = len(t_list) - 2
        qp2 = q_ring[-4] if len(q_ring) >= 4 else None
        _eval_micro_ui_step(tail_idx, qp2, q_ring[-3], q_ring[-2], q_ring[-1], None)

    # Auto-detect persistent burned-in subtitle strip and downweight its tiles (only when detected)
    sub_band = _detect_subtitle_band(tiles_raw, small_frames=small_frames)
    if sub_band and len(t_list) > 1:
        weights = np.ones(16, dtype=np.float32)
        weights[13] = 0.25
        weights[14] = 0.25
        for i in range(1, len(t_list)):
            wt = np.asarray(tiles_raw[i], dtype=np.float32) * weights
            we = np.asarray(edge_tiles_raw[i], dtype=np.float32) * weights
            l_list[i] = round(float(np.mean(np.sort(wt)[-2:])), 2)
            e_list[i] = round(float(np.mean(np.sort(we)[-2:])), 2)
            m8_list[i] = round(max_tile_mad_8x8(small_frames[i], small_frames[i - 1], mask_bottom_frac=0.22), 2)
            mb = micro_ui_boxes[i]
            if mb is not None and mb[1] >= 0.78:
                micro_ui_list[i] = 0
                micro_ui_boxes[i] = None

    quant_tiles = [[min(255, int(round(v))) for v in row] for row in tiles_raw]
    timeline = {
        "t": t_list,
        "g": g_list,
        "l": l_list,
        "e": e_list,
        "m8": m8_list,
        "micro_ui": micro_ui_list,
        "brightness": bright_list,
        "sharpness": sharp_list,
        "tiles": quant_tiles,
        "subtitle_band_detected": sub_band,
        "resolution": "gop" if use_nonkey else f"{step:g}s",
        "sample_step": step,
    }
    return {
        "timeline": timeline,
        "_internal": {
            "small_frames": small_frames,
            "dhashes": dhashes_nosub if sub_band else dhashes_full,
            "active_boxes": active_boxes,
            "centroids": centroids,
            "scroll_steps": scroll_steps,
        },
    }


def _union_bboxes(boxes: list[list[float] | None]) -> list[float]:
    valid = [b for b in boxes if b and len(b) == 4]
    if not valid:
        return [0.0, 0.0, 1.0, 1.0]
    return [
        round(min(b[0] for b in valid), 3),
        round(min(b[1] for b in valid), 3),
        round(max(b[2] for b in valid), 3),
        round(max(b[3] for b in valid), 3),
    ]


def classify_visual_events(
    scan_result: dict[str, Any],
    audio_anchors: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Classifies timeline activity into semantic dynamic visual events.

    Event types: `scene_cut`, `revisit`, `scroll`, `continuous_motion`, `local_change`, `silent_active`.
    """
    tl = scan_result.get("timeline") or {}
    mem = scan_result.get("_internal") or {}
    ts: list[float] = tl.get("t") or []
    n = len(ts)
    if n < 2:
        return []

    g: list[float] = tl["g"]
    l: list[float] = tl["l"]
    e: list[float] = tl["e"]
    m8: list[float] = tl["m8"]
    micro_ui: list[int] = tl.get("micro_ui") or [0] * n
    bright: list[float] = tl["brightness"]
    sub_mask = 0.22 if tl.get("subtitle_band_detected") else 0.0

    small_frames: list[np.ndarray] = mem.get("small_frames") or []
    dhashes: list[int] = mem.get("dhashes") or []
    active_boxes: list[list[float] | None] = mem.get("active_boxes") or [None] * n
    centroids: list[tuple[float, float] | None] = mem.get("centroids") or [None] * n
    scroll_steps: list[dict[str, Any] | None] = mem.get("scroll_steps") or [None] * n

    events: list[dict[str, Any]] = []
    claimed: set[int] = set()

    # 1. Scroll runs (coherent vertical translation)
    i = 1
    while i < n:
        ss = scroll_steps[i]
        if ss is None:
            i += 1
            continue
        direction = ss["dir"]
        run = [i]
        j = i + 1
        while j < n:
            if scroll_steps[j] is not None and scroll_steps[j]["dir"] == direction:
                run.append(j)
                j += 1
            elif j + 1 < n and scroll_steps[j + 1] is not None and scroll_steps[j + 1]["dir"] == direction and g[j] < 13.0:
                run.append(j)
                run.append(j + 1)
                j += 2
            else:
                break
        strong_single = len(run) == 1 and ss["corr"] >= 0.85 and ss["gain"] >= 0.25
        if len(run) >= 2 or strong_single:
            bbox = _union_bboxes([active_boxes[k] for k in run])
            st_idx = max(0, run[0] - 1)
            en_idx = run[-1]
            corrs = [scroll_steps[k]["corr"] for k in run if scroll_steps[k] is not None]
            events.append(
                {
                    "type": "scroll",
                    "start": ts[st_idx],
                    "end": ts[en_idx],
                    "dir": direction,
                    "loc": bbox_to_loc_zh(bbox),
                    "bbox": bbox,
                    "confidence": round(float(np.mean(corrs)), 3),
                }
            )
            claimed.update(run)
        i = j

    # 2. Scene cuts & revisits (comparing settled scenes against ALL earlier seen scenes)
    seen_scenes: list[tuple[float, int, np.ndarray]] = []
    if small_frames and dhashes:
        first_i = next((k for k in range(min(n, 5)) if bright[k] >= 10.0), 0)
        seen_scenes.append((ts[first_i], dhashes[first_i], small_frames[first_i]))

    i = 1
    while i < n:
        if i in claimed or g[i] < 13.0 or bright[i] < 10.0:
            i += 1
            continue
        # Measure how many consecutive seconds have high global diff:
        # 1-2s = sharp scene cut / fade transition; >=3s = continuous camera orbit / fast animation
        high_end = i
        while high_end + 1 < n and g[high_end + 1] >= 13.0 and (high_end + 1) not in claimed:
            high_end += 1
        if (high_end - i + 1) >= 3:
            # Sustained high-energy motion -> leave unclaimed for Step 3 (`continuous_motion`)
            i = high_end + 1
            continue

        # Advance to settled frame after brief 1-2s cut/fade
        settled = high_end
        if settled + 1 < n and g[settled + 1] >= 10.0 and (settled + 1) not in claimed:
            settled += 1

        matched_prev_t: float | None = None
        if small_frames and dhashes:
            cur_h = dhashes[settled]
            cur_sm = small_frames[settled]
            for prev_t, prev_h, prev_sm in seen_scenes:
                if ts[settled] - prev_t < 5.0:
                    continue
                if dhash_distance(cur_h, prev_h) <= 6 and max_tile_mad_8x8(cur_sm, prev_sm, sub_mask) < 8.5:
                    matched_prev_t = prev_t
                    break

        if matched_prev_t is not None:
            events.append(
                {
                    "type": "revisit",
                    "t": ts[i],
                    "start": ts[i],
                    "end": ts[settled],
                    "revisit_of_t": matched_prev_t,
                    "loc": "全屏",
                    "bbox": [0.0, 0.0, 1.0, 1.0],
                    "confidence": 0.9,
                }
            )
        else:
            events.append(
                {
                    "type": "scene_cut",
                    "t": ts[i],
                    "start": ts[i],
                    "end": ts[settled],
                    "loc": "全屏",
                    "bbox": [0.0, 0.0, 1.0, 1.0],
                    "strength": round(float(max(g[i : settled + 1])), 1),
                    "confidence": 0.95,
                }
            )
            if small_frames and dhashes:
                seen_scenes.append((ts[settled], dhashes[settled], small_frames[settled]))

        claimed.update(range(i, settled + 1))
        i = settled + 1

    # 3. Remaining localized / continuous motion runs
    def _is_step_active(k: int) -> bool:
        if k in claimed or bright[k] < 10.0:
            return False
        if g[k] >= 1.5 or l[k] >= 6.0 or e[k] >= 8.0 or m8[k] >= 12.0 or micro_ui[k] >= 55:
            return True
        # Catch slow incremental typing/drawing (e.g. 5..12 per-step m8 sustained over consecutive seconds)
        if m8[k] >= 4.5:
            prev_ok = k - 1 >= 1 and (k - 1) not in claimed and m8[k - 1] >= 4.5
            next_ok = k + 1 < n and (k + 1) not in claimed and m8[k + 1] >= 4.5
            if prev_ok or next_ok:
                return True
        return False

    i = 1
    while i < n:
        if not _is_step_active(i):
            i += 1
            continue
        run = [i]
        j = i + 1
        while j < n:
            if _is_step_active(j):
                run.append(j)
                j += 1
            elif j + 1 < n and j not in claimed and _is_step_active(j + 1) and (ts[j + 1] - ts[run[-1]] <= 2.5):
                run.append(j + 1)
                j += 2
            else:
                break

        st_ref = max(0, run[0] - 1)
        en_idx = run[-1]
        bbox = _union_bboxes([active_boxes[k] for k in run])
        area = max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])
        pts = [centroids[k] for k in run if centroids[k] is not None]
        net_disp = 0.0
        path_disp = 0.0
        if len(pts) >= 2:
            net_disp = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
            path_disp = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))

        med_g = float(np.median([g[k] for k in run]))
        med_m8 = float(np.median([m8[k] for k in run]))
        peak_l = float(max(l[k] for k in run))
        peak_e = float(max(e[k] for k in run))
        peak_m8 = float(max(m8[k] for k in run))
        cum_m8 = (
            max_tile_mad_8x8(small_frames[st_ref], small_frames[en_idx], sub_mask)
            if small_frames
            else peak_m8
        )

        is_motion = len(run) >= 3 and (
            net_disp >= 0.14
            or (path_disp >= 0.25 and med_m8 >= 15.0 and area >= 0.08)
            or (med_g >= 3.0 and med_m8 >= 18.0)
        )
        if is_motion:
            events.append(
                {
                    "type": "continuous_motion",
                    "start": ts[st_ref],
                    "end": ts[en_idx],
                    "loc": bbox_to_loc_zh(bbox),
                    "bbox": bbox,
                    "displacement": round(net_disp, 3),
                    "confidence": round(min(0.95, 0.65 + min(0.3, len(run) / 15.0)), 3),
                }
            )
            claimed.update(run)
        elif cum_m8 >= 10.0 or peak_l >= 10.0 or peak_e >= 12.0 or peak_m8 >= 15.0 or max(micro_ui[k] for k in run) >= 55:
            is_micro = max(micro_ui[k] for k in run) >= 55 and cum_m8 < 10.0 and peak_m8 < 15.0
            ev_obj: dict[str, Any] = {
                "type": "local_change",
                "start": ts[st_ref],
                "end": ts[en_idx],
                "loc": bbox_to_loc_zh(bbox),
                "bbox": bbox,
                "strength": round(max(peak_l, peak_m8, cum_m8, float(max(micro_ui[k] for k in run)) / 10.0), 1),
                "confidence": round(min(0.92, 0.6 + min(0.32, cum_m8 / 60.0)), 3),
            }
            if is_micro:
                ev_obj["micro_ui"] = True
            events.append(ev_obj)
            claimed.update(run)
        i = j

    # 4. Silent active operations (silence_gap intersected with visual activity)
    for anc in audio_anchors or []:
        if anc.get("type") != "silence_gap":
            continue
        g_st = float(anc.get("start", anc.get("t", 0.0)))
        g_et = float(anc.get("end", g_st))
        if g_et - g_st < 2.5:
            continue
        act_idx = [
            k
            for k in range(1, n)
            if g_st <= ts[k] <= g_et
            and (k in claimed or g[k] >= 1.8 or l[k] >= 7.0 or m8[k] >= 12.0)
        ]
        if len(act_idx) >= 2 and (ts[act_idx[-1]] - ts[act_idx[0]]) >= 1.5:
            bbox = _union_bboxes([active_boxes[k] for k in act_idx])
            s_st = max(g_st, ts[max(0, act_idx[0] - 1)])
            s_et = min(g_et, ts[act_idx[-1]])
            events.append(
                {
                    "type": "silent_active",
                    "start": round(s_st, 2),
                    "end": round(s_et, 2),
                    "duration": round(max(0.0, s_et - s_st), 2),
                    "loc": bbox_to_loc_zh(bbox),
                    "bbox": bbox,
                    "confidence": 0.9,
                }
            )

    events.sort(key=lambda ev: (float(ev.get("start", ev.get("t", 0.0))), ev["type"]))
    return events


def compute_visual_diff_metrics(sig_a: np.ndarray, sig_b: np.ndarray) -> tuple[float, float, float]:
    """Computes (global_mad, local_top2_tile_mad, local_top2_edge_delta) on a 4x4 spatial grid.

    - global_mad: catches full-slide / scene cuts
    - local_top2_tile_mad: catches dark-IDE console / panel edits
    - local_top2_edge_delta: catches fine-line sketching on whiteboards / Adobe Animate
    """
    diff = np.abs(sig_a - sig_b)
    global_mad = float(np.mean(diff))
    h, w = diff.shape
    th, tw = max(1, h // 4), max(1, w // 4)
    cropped = diff[: th * 4, : tw * 4]
    tiles = cropped.reshape(4, th, 4, tw).mean(axis=(1, 3)).ravel()
    local_top2_mad = float(np.mean(np.sort(tiles)[-2:]))

    # Sobel edge magnitude delta catches thin strokes drawn on white/uniform canvas
    gx_a = cv2.Sobel(sig_a, cv2.CV_32F, 1, 0, ksize=3)
    gy_a = cv2.Sobel(sig_a, cv2.CV_32F, 0, 1, ksize=3)
    mag_a = cv2.magnitude(gx_a, gy_a)

    gx_b = cv2.Sobel(sig_b, cv2.CV_32F, 1, 0, ksize=3)
    gy_b = cv2.Sobel(sig_b, cv2.CV_32F, 0, 1, ksize=3)
    mag_b = cv2.magnitude(gx_b, gy_b)

    edge_diff = np.abs(mag_a - mag_b)[: th * 4, : tw * 4]
    edge_tiles = edge_diff.reshape(4, th, 4, tw).mean(axis=(1, 3)).ravel()
    local_top2_edge = float(np.mean(np.sort(edge_tiles)[-2:]))
    return global_mad, local_top2_mad, local_top2_edge


def build_storyboards(
    keyframes: list[dict[str, Any]],
    out_dir: Path,
    cols: int = 3,
    rows: int = 3,
    tile_w: int = 480,
    tile_h: int = 270,
    use_delta: bool = True,
) -> list[str]:
    """Composes 3x3 Storyboard Contact Sheets so the agent can visually scan 9 keyframes per image read."""
    if not keyframes:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    per_sheet = cols * rows
    sheet_paths: list[str] = []

    for sheet_idx in range(math.ceil(len(keyframes) / per_sheet)):
        batch = keyframes[sheet_idx * per_sheet : (sheet_idx + 1) * per_sheet]
        used_rows = math.ceil(len(batch) / cols)
        pad = 12
        header_h = 40
        canvas_w = cols * tile_w + (cols + 1) * pad
        canvas_h = header_h + used_rows * tile_h + (used_rows + 1) * pad

        canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 23, 42))
        draw = ImageDraw.Draw(canvas)
        try:
            title_font = ImageFont.truetype("arial.ttf", 18)
        except Exception:
            title_font = ImageFont.load_default()

        first_lbl = batch[0]["timestamp_label"]
        last_lbl = batch[-1]["timestamp_label"]
        header_txt = (
            f"Storyboard #{sheet_idx + 1}  |  Range: {first_lbl} -> {last_lbl}  "
            f"|  ({len(batch)} Keyframes - Use read_video_segment(zoom_timestamps='MM:SS') to zoom)"
        )
        draw.text((pad, 10), header_txt, fill=(226, 232, 240), font=title_font)

        for i, kf in enumerate(batch):
            r, c = divmod(i, cols)
            x = pad + c * (tile_w + pad)
            y = header_h + pad + r * (tile_h + pad)
            src_path = (kf.get("delta_path") if use_delta else None) or kf["path"]
            try:
                with Image.open(src_path) as tile_img:
                    resized = tile_img.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                    canvas.paste(resized, (x, y))
            except Exception as exc:
                logger.debug("Storyboard tile paste skipped: %s", exc)

        sheet_file = out_dir / f"storyboard_{sheet_idx + 1:02d}.jpg"
        canvas.save(sheet_file, format="JPEG", quality=86, optimize=True)
        sheet_paths.append(str(sheet_file.resolve()))

    return sheet_paths


def _tile_max_mad_batch(ref: np.ndarray, stack: np.ndarray, chunk_size: int = 512) -> np.ndarray:
    """Vectorized 8x8 per-tile max MAD between `ref` (H, W) and `stack` (N, H, W) uint8."""
    n, h, w = stack.shape
    th, tw = max(1, h // 8), max(1, w // 8)
    h_use, w_use = th * 8, tw * 8
    ref_f = ref[:h_use, :w_use].astype(np.float32)[None]
    out = np.empty(n, dtype=np.float32)
    for st in range(0, n, chunk_size):
        en = min(n, st + chunk_size)
        blk = stack[st:en, :h_use, :w_use].astype(np.float32)
        diff = np.abs(blk - ref_f)
        tiles = diff.reshape(en - st, 8, th, 8, tw).mean(axis=(2, 4))
        out[st:en] = tiles.reshape(en - st, -1).max(axis=1)
    return out


def _compute_plateau_bounds(stack: np.ndarray, max_radius: int = 24, mad_thr: float = 15.0) -> tuple[np.ndarray, np.ndarray]:
    """For each index i, finds contiguous left/right bounds where frames stay within `mad_thr` of frame i."""
    n, h, w = stack.shape
    th, tw = max(1, h // 8), max(1, w // 8)
    h_use, w_use = th * 8, tw * 8
    cropped = stack[:, :h_use, :w_use]

    left = np.arange(n, dtype=np.int32)
    right = np.arange(n, dtype=np.int32)
    active_r = np.ones(n, dtype=bool)
    active_l = np.ones(n, dtype=bool)

    for delta in range(1, min(max_radius + 1, n)):
        m = n - delta
        # Compare stack[0..m-1] against stack[delta..n-1] in chunks
        same = np.empty(m, dtype=bool)
        for st in range(0, m, 512):
            en = min(m, st + 512)
            a = cropped[st:en].astype(np.float32)
            b = cropped[st + delta : en + delta].astype(np.float32)
            tiles = np.abs(a - b).reshape(en - st, 8, th, 8, tw).mean(axis=(2, 4))
            same[st:en] = tiles.reshape(en - st, -1).max(axis=1) <= mad_thr

        # Extend right bounds for indices i in [0..m-1]
        can_r = active_r[:m] & same
        right[:m][can_r] = np.arange(m, dtype=np.int32)[can_r] + delta
        active_r[:m] &= same
        active_r[m:] = False

        # Extend left bounds for indices j = i + delta in [delta..n-1]
        can_l = active_l[delta:] & same
        left[delta:][can_l] = np.arange(delta, n, dtype=np.int32)[can_l] - delta
        active_l[delta:] &= same
        active_l[:delta] = False

        if not (active_r.any() or active_l.any()):
            break

    return left, right


def extract_change_regions(
    prev_rgb: np.ndarray,
    cur_rgb: np.ndarray,
    subtitle_band_detected: bool = False,
    max_regions: int = 3,
) -> tuple[list[dict[str, Any]], str, float]:
    """Extracts up to `max_regions` localized bounding boxes describing where `cur_rgb` changed vs `prev_rgb`."""
    sig_prev, _ = _frame_signature(prev_rgb)
    sig_cur, _ = _frame_signature(cur_rgb)
    diff = np.abs(sig_cur - sig_prev)
    global_mad = float(np.mean(diff))
    if global_mad >= 18.0:
        return [], "全屏切换", global_mad

    work_diff = diff.copy()
    if subtitle_band_detected:
        # Suppress bottom-center subtitle box if upper content has meaningful change
        upper_peak = float(np.percentile(work_diff[: int(144 * 0.78), :], 98))
        if upper_peak >= 12.0:
            work_diff[int(144 * 0.78) :, int(256 * 0.15) : int(256 * 0.85)] = 0.0

    p96 = float(np.percentile(work_diff, 96))
    thr = max(14.0, p96 * 0.45)
    mask = (work_diff >= thr).astype(np.uint8) * 255
    if int(np.count_nonzero(mask)) < 12:
        return [], "微弱变化", global_mad

    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    mask = cv2.dilate(mask, kernel_dilate, iterations=1)

    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    raw_regions: list[tuple[int, list[float]]] = []
    for lbl_id in range(1, num_labels):
        x, y, w, h, area_px = [int(v) for v in stats[lbl_id]]
        if area_px < 20 or w < 4 or h < 4:
            continue
        x0 = max(0.0, (x - 2) / 256.0)
        y0 = max(0.0, (y - 2) / 144.0)
        x1 = min(1.0, (x + w + 2) / 256.0)
        y1 = min(1.0, (y + h + 2) / 144.0)
        raw_regions.append((area_px, [round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)]))

    raw_regions.sort(key=lambda item: item[0], reverse=True)
    regions: list[dict[str, Any]] = []
    for _px, bbox in raw_regions[:max_regions]:
        area = round(max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1]), 4)
        regions.append({"bbox": bbox, "area": area, "loc": bbox_to_loc_zh(bbox)})

    if not regions:
        return [], "微弱变化", global_mad
    main = regions[0]
    total_area_pct = min(100, int(round(sum(r["area"] for r in regions) * 100)))
    summary = f"局部变化 · {main['loc']} · 面积 {max(1, total_area_pct)}%"
    return regions, summary, global_mad


def render_delta_overlay(
    rgb_array: np.ndarray,
    badge_text: str,
    change_regions: list[dict[str, Any]],
) -> Image.Image:
    """Draws non-occluding 2px amber outlines around `change_regions` plus a top-left badge."""
    img = _annotate_frame_pil(rgb_array, badge_text)
    if not change_regions:
        return img
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    line_w = max(2, int(round(min(w, h) * 0.004)))
    for reg in change_regions:
        b = reg.get("bbox") or []
        if len(b) != 4:
            continue
        x0 = max(0, int(round(b[0] * w)))
        y0 = max(0, int(round(b[1] * h)))
        x1 = min(w - 1, int(round(b[2] * w)))
        y1 = min(h - 1, int(round(b[3] * h)))
        if x1 - x0 >= 4 and y1 - y0 >= 4:
            draw.rectangle((x0, y0, x1, y1), outline=(245, 158, 11, 240), width=line_w)
    return img


def select_keyframes_by_surprise(
    scan_result: dict[str, Any],
    visual_events: list[dict[str, Any]] | None = None,
    audio_anchors: list[dict[str, Any]] | None = None,
    chapters: list[dict[str, Any]] | None = None,
    total_duration: float = 0.0,
    max_keyframes: int = 30,
    use_events: bool = True,
    use_anchors: bool = True,
    dedup_revisits: bool = True,
) -> list[dict[str, Any]]:
    """Greedy surprise + coverage + revisit-deduplicated keyframe selector over the dense timeline."""
    tl = scan_result.get("timeline") or {}
    mem = scan_result.get("_internal") or {}
    ts: list[float] = tl.get("t") or []
    small_frames: list[np.ndarray] = mem.get("small_frames") or []
    dhashes: list[int] = mem.get("dhashes") or []
    n = len(ts)
    if n == 0 or not small_frames:
        return []

    dur = max(float(total_duration or 0.0), ts[-1] if ts else 1.0, 1.0)
    g = np.asarray(tl["g"], dtype=np.float32)
    m8 = np.asarray(tl["m8"], dtype=np.float32)
    bright = np.asarray(tl["brightness"], dtype=np.float32)
    sharp = np.asarray(tl["sharpness"], dtype=np.float32)
    sub_band = bool(tl.get("subtitle_band_detected"))

    # Stack compact 128x72 frames (masking bottom subtitle strip if detected)
    raw_stack = np.stack(small_frames, axis=0)  # (N, 72, 128) uint8
    if sub_band:
        keep_h = max(8, int(round(raw_stack.shape[1] * 0.78)))
        stack = raw_stack[:, :keep_h, :]
    else:
        stack = raw_stack

    t_arr = np.asarray(ts, dtype=np.float32)
    prior = np.full(n, 0.15, dtype=np.float32)
    reason_tag: list[str] = ["coverage"] * n
    eligible = bright >= 10.0
    if not eligible.any():
        eligible[:] = True

    # 1. Stability & sharpness shaping (prefer settled final states over mid-fade transitions)
    next_g = np.empty(n, dtype=np.float32)
    next_g[:-1] = g[1:]
    next_g[-1] = 0.0
    next_m8 = np.empty(n, dtype=np.float32)
    next_m8[:-1] = m8[1:]
    next_m8[-1] = 0.0

    mid_fade = (g >= 13.0) & (next_g >= 10.0)
    settled = (next_g < 4.0) & (next_m8 < 10.0) & (~mid_fade)
    prior[mid_fade] -= 0.45
    prior[settled] += 0.20

    sharp_scale = float(np.percentile(sharp, 90)) if n > 0 else 1.0
    if sharp_scale > 1.0:
        prior += 0.08 * np.clip(sharp / sharp_scale, 0.0, 1.0)

    def _nearest_idx(sec: float) -> int:
        return int(np.argmin(np.abs(t_arr - sec)))

    def _best_settled_in(lo_sec: float, hi_sec: float) -> int | None:
        idxs = np.where((t_arr >= lo_sec) & (t_arr <= hi_sec) & eligible)[0]
        if len(idxs) == 0:
            return None
        # Prefer settled & sharper frame inside window
        scores = prior[idxs] + (0.25 * settled[idxs].astype(np.float32))
        return int(idxs[int(np.argmax(scores))])

    # 2. Transient spike detection: brief settled popup over a QUIET background that returns to baseline
    if use_events and n >= 9:
        for k in (3, 5):
            if n <= 2 * k:
                continue
            m = n - 2 * k
            h_eff, w_eff = stack.shape[1], stack.shape[2]
            th, tw = max(1, h_eff // 8), max(1, w_eff // 8)
            hc, wc = th * 8, tw * 8
            for st in range(0, m, 512):
                en = min(m, st + 512)
                bef = stack[st:en, :hc, :wc].astype(np.float32)
                mid = stack[st + k : en + k, :hc, :wc].astype(np.float32)
                aft = stack[st + 2 * k : en + 2 * k, :hc, :wc].astype(np.float32)
                d_b = np.abs(mid - bef).reshape(en - st, 8, th, 8, tw).mean(axis=(2, 4)).reshape(en - st, -1).max(axis=1)
                d_a = np.abs(mid - aft).reshape(en - st, 8, th, 8, tw).mean(axis=(2, 4)).reshape(en - st, -1).max(axis=1)
                d_ar = np.abs(aft - bef).reshape(en - st, 8, th, 8, tw).mean(axis=(2, 4)).reshape(en - st, -1).max(axis=1)
                quiet_bg = (m8[st:en] < 8.0) & (m8[st + 2 * k : en + 2 * k] < 8.0)
                is_trans = (d_b >= 35.0) & (d_a >= 35.0) & (d_ar <= 6.0) & quiet_bg
                for off in np.where(is_trans)[0]:
                    idx_t = st + k + int(off)
                    if eligible[idx_t]:
                        prior[idx_t] = max(prior[idx_t], 0.50)
                        reason_tag[idx_t] = "transient"

    # 3. Dynamic visual events -> subtle tie-breakers inside visual novelty & plateau coverage
    if use_events:
        silent_events = [ev for ev in (visual_events or []) if ev.get("type") == "silent_active" and float(ev.get("duration", 0.0)) >= 4.0]
        silent_events.sort(key=lambda ev: float(ev.get("duration", 0.0)), reverse=True)
        top_silent_ids = {id(ev) for ev in silent_events[:6]}

        for ev in visual_events or []:
            etype = ev.get("type", "")
            ev_st = float(ev.get("start", ev.get("t", 0.0)))
            ev_en = float(ev.get("end", ev_st))
            if etype == "scene_cut":
                # Outgoing slide/code/board is usually in its MOST COMPLETE final_state right BEFORE a scene cut
                pre_idx = _best_settled_in(max(0.0, ev_st - 3.0), max(0.0, ev_st - 1.0))
                if pre_idx is not None:
                    prior[pre_idx] += 0.10
                    if reason_tag[pre_idx] == "coverage":
                        reason_tag[pre_idx] = "final_state"
                post_idx = _best_settled_in(ev_en, min(dur, ev_en + 2.5))
                if post_idx is not None:
                    prior[post_idx] += 0.05
                    if reason_tag[post_idx] == "coverage":
                        reason_tag[post_idx] = "scene_cut"
            elif etype == "local_change":
                idx = _best_settled_in(ev_en, min(dur, ev_en + 2.0))
                if idx is not None:
                    if ev.get("micro_ui"):
                        prior[idx] += 0.30
                        reason_tag[idx] = "micro_ui_change"
                    else:
                        prior[idx] += 0.08
                        if reason_tag[idx] == "coverage":
                            reason_tag[idx] = "local_change"
            elif etype == "scroll":
                idx = _best_settled_in(ev_en, min(dur, ev_en + 2.0))
                if idx is not None:
                    prior[idx] += 0.08
                    if reason_tag[idx] == "coverage":
                        reason_tag[idx] = "scroll"
            elif etype == "continuous_motion":
                mid_t = 0.5 * (ev_st + ev_en)
                idx = _nearest_idx(mid_t)
                if eligible[idx]:
                    prior[idx] += 0.08
                    if reason_tag[idx] == "coverage":
                        reason_tag[idx] = "continuous_motion"
            elif etype == "silent_active" and id(ev) in top_silent_ids:
                idx = _best_settled_in(max(ev_st, ev_en - 1.0), min(dur, ev_en + 1.0))
                if idx is not None:
                    prior[idx] += 0.10
                    if reason_tag[idx] == "coverage":
                        reason_tag[idx] = "silent_active"

    # 4. Spoken audio anchors (gentle tie-breakers so visual coverage isn't derailed by noisy ASR hits)
    if use_anchors:
        for anc in audio_anchors or []:
            atype = anc.get("type", "")
            at = float(anc.get("t", anc.get("start", 0.0)))
            if atype == "deictic":
                idx = _best_settled_in(at, min(dur, at + 2.5))
                if idx is not None:
                    prior[idx] += 0.18
                    reason_tag[idx] = "deictic"
            elif atype == "correction":
                # Sample before (at-1.5s), during (at+1.0s — captures the mistaken/undone state on screen),
                # and after (at+3.0s — captures the restored/corrected state) the spoken correction cue.
                for target_t, half_w in (
                    (max(0.0, at - 1.5), 1.0),
                    (min(dur, at + 1.0), 0.75),
                    (min(dur, at + 3.0), 1.0),
                ):
                    idx = _best_settled_in(max(0.0, target_t - half_w), min(dur, target_t + half_w))
                    if idx is not None:
                        prior[idx] += 0.15
                        reason_tag[idx] = "correction"
            elif atype == "emphasis":
                idx = _best_settled_in(at, min(dur, at + 2.5))
                if idx is not None:
                    prior[idx] += 0.10
                    if reason_tag[idx] == "coverage":
                        reason_tag[idx] = "emphasis"

    # 5. Chapter anchors
    for ch in chapters or []:
        c_st = float(ch.get("start_time") or 0.0)
        idx = _best_settled_in(c_st + 1.0, min(dur, c_st + 4.5))
        if idx is not None:
            prior[idx] += 0.18
            reason_tag[idx] = "chapter"

    # 6. Precompute local plateau coverage bounds for O(N) representativeness gain per greedy step
    left_cov, right_cov = _compute_plateau_bounds(stack, max_radius=24, mad_thr=15.0)
    plateau_len = np.maximum(1, right_cov - left_cov + 1).astype(np.float32)
    # Mild late-settled tie-breaker inside a plateau so completed slides/boards beat early incomplete frames
    plateau_pos = (np.arange(n, dtype=np.float32) - left_cov) / plateau_len
    prior += 0.08 * plateau_pos * settled.astype(np.float32)

    # Coarse time segments for guaranteed coverage across the full video
    seg_bounds: list[tuple[float, float]] = []
    if chapters:
        for ch in chapters:
            seg_bounds.append((float(ch["start_time"]), float(ch["end_time"])))
    else:
        n_segs = max(1, min(max(1, max_keyframes // 3), int(math.ceil(dur / 480.0))))
        seg_w = dur / n_segs
        for s_i in range(n_segs):
            seg_bounds.append((s_i * seg_w, (s_i + 1) * seg_w))

    seg_of = np.zeros(n, dtype=np.int32)
    for s_i, (s_lo, s_hi) in enumerate(seg_bounds):
        seg_of[(t_arr >= s_lo) & (t_arr <= s_hi)] = s_i
    seg_covered = np.zeros(len(seg_bounds), dtype=bool)

    # Greedy surprise + facility-location + temporal dispersion selection
    avg_gap = dur / max(1.0, float(max_keyframes))
    min_gap = max(2.0, min(14.0, avg_gap * 0.32))
    rep_norm = max(8.0, min(28.0, avg_gap))

    selected_indices: list[tuple[int, str, float]] = []
    min_dist = np.full(n, 255.0, dtype=np.float32)
    min_hdist = np.full(n, 64, dtype=np.int32)
    dt_nearest = np.full(n, dur, dtype=np.float32)
    blocked = ~eligible

    # Step 0: opening settled bright frame (strictly before first major scene cut)
    first_cut_t = min(
        (float(ev.get("start", ev.get("t", dur))) for ev in (visual_events or []) if ev.get("type") == "scene_cut" and float(ev.get("start", ev.get("t", dur))) >= 2.0),
        default=dur,
    )
    open_hi = min(5.0, max(1.0, first_cut_t - 1.0), dur)
    open_idx = _best_settled_in(0.0 if open_hi <= 2.0 else 1.0, open_hi)
    if open_idx is None:
        open_idx = int(np.argmax(eligible))
    selected_indices.append((open_idx, "opening", 1.0))
    seg_covered[seg_of[open_idx]] = True
    is_transient_arr = np.asarray([r == "transient" for r in reason_tag], dtype=bool)
    is_micro_ui_arr = np.asarray([r == "micro_ui_change" for r in reason_tag], dtype=bool)
    is_correction_arr = np.asarray([r == "correction" for r in reason_tag], dtype=bool)
    min_dist = np.minimum(min_dist, _tile_max_mad_batch(stack[open_idx], stack))
    # Track distance to non-transient persistent scenes separately so distinct distant popups over quiet bg aren't suppressed
    min_bg_dist = min_dist.copy()
    if dhashes:
        oh = dhashes[open_idx]
        min_hdist = np.minimum(min_hdist, np.fromiter((dhash_distance(oh, h) for h in dhashes), dtype=np.int32, count=n))
    dt_nearest = np.minimum(dt_nearest, np.abs(t_arr - t_arr[open_idx]))
    blocked |= (np.abs(t_arr - t_arr[open_idx]) < min_gap) & (~is_correction_arr)
    blocked |= (np.abs(t_arr - t_arr[open_idx]) < 2.0) & is_correction_arr

    # Steps 1..max_keyframes-1
    for _ in range(1, max(1, int(max_keyframes))):
        uncovered = (min_dist > 15.0).astype(np.int32)
        ps = np.empty(n + 1, dtype=np.int32)
        ps[0] = 0
        np.cumsum(uncovered, out=ps[1:])
        rep_gain = (ps[right_cov + 1] - ps[left_cov]).astype(np.float32)

        eff_dist = np.where(is_transient_arr, min_bg_dist, min_dist)
        nov = np.clip(eff_dist / 40.0, 0.0, 1.0)
        rep = np.clip(rep_gain / rep_norm, 0.0, 1.0)
        # Temporal dispersion term prevents starving long stretches of the video
        temp_spread = np.clip(dt_nearest / max(10.0, avg_gap), 0.0, 1.6)
        seg_bonus = (~seg_covered[seg_of]).astype(np.float32) * 0.45
        score = 0.90 * nov + 0.50 * rep + 0.80 * prior + 0.75 * temp_spread + seg_bonus

        valid = ~blocked
        if dedup_revisits:
            # Reject revisit / near-duplicate frames of ANY previously chosen persistent scene
            # (exempt confirmed persistent micro-UI toggles, and allow spoken `correction` anchors
            # with genuine localized delta `eff_dist >= 1.2` so 1-line undone edits aren't suppressed!)
            corr_keep = is_correction_arr & (eff_dist >= 1.2)
            dup_mask = (~is_micro_ui_arr) & (~corr_keep) & (
                (eff_dist < 5.0) | ((~is_transient_arr) & (min_hdist <= 3) & (min_dist < 6.5))
            )
            valid &= ~dup_mask
        else:
            valid &= is_micro_ui_arr | (is_correction_arr & (eff_dist >= 1.2)) | (eff_dist >= 2.0)

        if not valid.any():
            break

        masked_score = np.where(valid, score, -1e9)
        best = int(np.argmax(masked_score))
        if masked_score[best] <= -1e8:
            break

        surprise_val = round(float(min(1.0, max(0.0, masked_score[best] / 3.0))), 3)
        best_rsn = reason_tag[best]
        selected_indices.append((best, best_rsn, surprise_val))
        seg_covered[seg_of[best]] = True
        d_best = _tile_max_mad_batch(stack[best], stack)
        min_dist = np.minimum(min_dist, d_best)
        if best_rsn != "transient":
            min_bg_dist = np.minimum(min_bg_dist, d_best)
        if dhashes:
            bh = dhashes[best]
            min_hdist = np.minimum(
                min_hdist, np.fromiter((dhash_distance(bh, h) for h in dhashes), dtype=np.int32, count=n)
            )
        dt_nearest = np.minimum(dt_nearest, np.abs(t_arr - t_arr[best]))
        gap_use = max(min_gap, 10.0) if best_rsn == "transient" else min_gap
        # Keep paired spoken `correction` anchors (placed at at-1.5s and at+3.0s) from being
        # suppressed by long min_gap or a nearby 10s transient popup cooldown.
        blocked |= (np.abs(t_arr - t_arr[best]) < min_gap) & (~is_correction_arr)
        blocked |= (np.abs(t_arr - t_arr[best]) < 2.0) & is_correction_arr
        if gap_use > min_gap:
            blocked |= (np.abs(t_arr - t_arr[best]) < gap_use) & (~is_correction_arr) & (~is_micro_ui_arr)

    selected_indices.sort(key=lambda item: ts[item[0]])
    return [
        {"timeline_index": idx, "timestamp": ts[idx], "reason": rsn, "surprise": surp}
        for idx, rsn, surp in selected_indices
    ]


def _save_selected_keyframes_with_deltas(
    target: ResolvedVideoTarget,
    decoded: list[tuple[float, np.ndarray]],
    picks: list[dict[str, Any]],
    visual_dir: Path,
    subtitle_band_detected: bool = False,
    source_label: str = "video_stream_720p",
) -> dict[str, Any]:
    """Saves clean keyframes + amber-outlined delta frames + 3x3 delta storyboards."""
    frames_dir = visual_dir / "keyframes"
    sheets_dir = visual_dir / "storyboards"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old_f in frames_dir.glob("*.jpg"):
        old_f.unlink(missing_ok=True)
    for old_s in sheets_dir.glob("*.jpg"):
        old_s.unlink(missing_ok=True)
    (visual_dir / "siglip_embeddings.npz").unlink(missing_ok=True)

    if not decoded:
        return {"keyframes": [], "storyboards": [], "visual_source": "unavailable"}

    # Align each decoded frame with its closest pick metadata
    keyframes_meta: list[dict[str, Any]] = []
    prev_rgb: np.ndarray | None = None

    for idx, (ts, rgb) in enumerate(decoded, start=1):
        match = min(picks, key=lambda p: abs(float(p["timestamp"]) - ts)) if picks else {"reason": "coverage", "surprise": 0.5}
        reason = str(match.get("reason") or "coverage")
        surprise = float(match.get("surprise") or 0.5)
        lbl = format_timestamp(ts)

        # Resize down if > 1280px wide before saving
        work_rgb = rgb
        if work_rgb.shape[1] > 1280:
            new_h = int(work_rgb.shape[0] * (1280 / work_rgb.shape[1]))
            work_rgb = cv2.resize(work_rgb, (1280, new_h), interpolation=cv2.INTER_AREA)

        clean_img = _annotate_frame_pil(work_rgb, f"#{idx:02d}  [{lbl}]")
        fname = f"kf_{idx:03d}_{int(ts):05d}s.jpg"
        fpath = frames_dir / fname
        clean_img.save(fpath, format="JPEG", quality=88, optimize=True)

        if prev_rgb is None:
            regions: list[dict[str, Any]] = []
            summary = "开场画面"
            delta_path = str(fpath.resolve())
        else:
            regions, summary, g_mad = extract_change_regions(
                prev_rgb, work_rgb, subtitle_band_detected=subtitle_band_detected
            )
            if regions:
                delta_badge = f"#{idx:02d} [{lbl}] Δ {regions[0]['loc']}"
            elif g_mad >= 18.0:
                delta_badge = f"#{idx:02d} [{lbl}] 全屏切换"
            else:
                delta_badge = f"#{idx:02d} [{lbl}]"
            delta_img = render_delta_overlay(work_rgb, delta_badge, regions)
            dfpath = frames_dir / f"kf_{idx:03d}_{int(ts):05d}s_delta.jpg"
            delta_img.save(dfpath, format="JPEG", quality=88, optimize=True)
            delta_path = str(dfpath.resolve())

        prev_rgb = work_rgb
        keyframes_meta.append(
            {
                "index": idx,
                "timestamp": ts,
                "timestamp_label": lbl,
                "reason": reason,
                "surprise": surprise,
                "change_regions": regions,
                "change_summary": summary,
                "path": str(fpath.resolve()),
                "delta_path": delta_path,
                "deep_link": build_timestamp_url(target, ts),
            }
        )

    storyboards = build_storyboards(keyframes_meta, sheets_dir, use_delta=True)
    return {
        "keyframes": keyframes_meta,
        "storyboards": storyboards,
        "visual_source": source_label,
    }


def _select_and_save_keyframes(
    target: ResolvedVideoTarget,
    decoded: list[tuple[float, np.ndarray]],
    visual_dir: Path,
    total_duration: float,
    chapter_anchors: set[float],
    max_keyframes: int = 36,
    source_label: str = "video_stream",
) -> dict[str, Any]:
    """Runs 4x4 tiled scene-change detection, Laplacian settle look-ahead, and writes keyframes + storyboards."""
    frames_dir = visual_dir / "keyframes"
    sheets_dir = visual_dir / "storyboards"
    frames_dir.mkdir(parents=True, exist_ok=True)

    if not decoded:
        return {"keyframes": [], "storyboards": [], "visual_source": "unavailable"}

    min_gap = max(4.5, total_duration / (max_keyframes * 2.4))
    max_gap = max(35.0, total_duration / max(4, max_keyframes // 2))

    selected: list[tuple[float, np.ndarray, str]] = []
    prev_sig: np.ndarray | None = None
    last_kept_ts = -999.0

    for idx_dec, (ts, rgb) in enumerate(decoded):
        sig, brightness = _frame_signature(rgb)
        if brightness < 10.0 and len(decoded) > 5:
            continue

        is_anchor = any(abs(ts - a) < 2.0 for a in chapter_anchors)
        if prev_sig is None:
            selected.append((ts, rgb, "opening"))
            prev_sig = sig
            last_kept_ts = ts
            continue

        global_mad, local_top2_mad, local_top2_edge = compute_visual_diff_metrics(sig, prev_sig)
        elapsed = ts - last_kept_ts

        # Ignore completely static screens (global, local gray, and fine-stroke edges all unchanged)
        is_static = global_mad < 1.8 and local_top2_mad < 5.5 and local_top2_edge < 6.0
        if is_static:
            continue

        is_scene_change = (global_mad >= 13.0) or (local_top2_mad >= 20.0) or (local_top2_edge >= 22.0)
        keep_anchor = is_anchor and elapsed >= 4.0
        keep_scene = is_scene_change and elapsed >= min_gap
        keep_interval = (elapsed >= max_gap) and (global_mad >= 2.8 or local_top2_mad >= 8.0 or local_top2_edge >= 10.0)

        if keep_anchor or keep_scene or keep_interval:
            reason = (
                "chapter"
                if keep_anchor
                else ("local_ui_change" if (keep_scene and global_mad < 13.0) else ("scene_change" if keep_scene else "interval"))
            )
            chosen_ts, chosen_rgb, chosen_sig = ts, rgb, sig
            # Peek one candidate ahead on global slide cuts to skip mid-fade PPT transitions
            if reason == "scene_change" and idx_dec + 1 < len(decoded):
                nxt_ts, nxt_rgb = decoded[idx_dec + 1]
                if (nxt_ts - ts) <= 4.5:
                    nxt_sig, nxt_bright = _frame_signature(nxt_rgb)
                    cur_edges = float(np.mean(np.abs(cv2.Laplacian(sig, cv2.CV_32F))))
                    nxt_edges = float(np.mean(np.abs(cv2.Laplacian(nxt_sig, cv2.CV_32F))))
                    if nxt_bright >= 12.0 and nxt_edges > cur_edges * 1.15:
                        chosen_ts, chosen_rgb, chosen_sig = nxt_ts, nxt_rgb, nxt_sig

            selected.append((chosen_ts, chosen_rgb, reason))
            prev_sig = chosen_sig
            last_kept_ts = chosen_ts

    # Downsample evenly if scene changes exceeded max_keyframes
    if len(selected) > max_keyframes:
        stride = len(selected) / max_keyframes
        selected = [selected[int(i * stride)] for i in range(max_keyframes)]

    # Clear old frames and save annotated JPEGs
    for old_f in frames_dir.glob("*.jpg"):
        old_f.unlink(missing_ok=True)
    for old_s in sheets_dir.glob("*.jpg"):
        old_s.unlink(missing_ok=True)
    (visual_dir / "siglip_embeddings.npz").unlink(missing_ok=True)

    keyframes_meta: list[dict[str, Any]] = []
    for idx, (ts, rgb, reason) in enumerate(selected, start=1):
        lbl = format_timestamp(ts)
        badge = f"#{idx:02d}  [{lbl}]"
        work_rgb = rgb
        if work_rgb.shape[1] > 1280:
            new_h = int(work_rgb.shape[0] * (1280 / work_rgb.shape[1]))
            work_rgb = cv2.resize(work_rgb, (1280, new_h), interpolation=cv2.INTER_AREA)
        pil_img = _annotate_frame_pil(work_rgb, badge)

        fname = f"kf_{idx:03d}_{int(ts):05d}s.jpg"
        fpath = frames_dir / fname
        pil_img.save(fpath, format="JPEG", quality=88, optimize=True)
        keyframes_meta.append(
            {
                "index": idx,
                "timestamp": ts,
                "timestamp_label": lbl,
                "reason": reason,
                "path": str(fpath.resolve()),
                "deep_link": build_timestamp_url(target, ts),
            }
        )

    storyboards = build_storyboards(keyframes_meta, sheets_dir)
    return {
        "keyframes": keyframes_meta,
        "storyboards": storyboards,
        "visual_source": source_label,
    }


def extract_smart_keyframes(
    target: ResolvedVideoTarget,
    video_path: Path,
    visual_dir: Path,
    total_duration: float,
    chapters: list[dict[str, Any]] | None = None,
    max_keyframes: int = 36,
    audio_anchors: list[dict[str, Any]] | None = None,
    use_events: bool = True,
    use_anchors: bool = True,
    dedup_revisits: bool = True,
    refine_progressive: bool = True,
    precomputed_scan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Scans the full video stream at 1fps, classifies dynamic events, picks surprise-ranked keyframes + deltas,
    applies path-monotonic progressive final-state deduplication, and builds the persistent Screen World Model.
    """
    from world_model import build_screen_world_model, detect_uncovered_screens, refine_progressive_keyframes

    if total_duration <= 0:
        _, probed_dur = _probe_local_video_info(video_path)
        tl_max = 0.0
        if precomputed_scan is not None:
            tl_t = (precomputed_scan.get("timeline") or {}).get("t") or []
            if tl_t:
                tl_max = float(tl_t[-1])
        total_duration = max(float(probed_dur), tl_max)
    if total_duration <= 0:
        total_duration = 300.0

    scan = precomputed_scan if precomputed_scan is not None else scan_visual_timeline(video_path, total_duration=total_duration)
    visual_events = classify_visual_events(scan, audio_anchors=audio_anchors) if use_events else []

    picks = select_keyframes_by_surprise(
        scan,
        visual_events=visual_events,
        audio_anchors=audio_anchors if use_anchors else [],
        chapters=chapters,
        total_duration=total_duration,
        max_keyframes=max_keyframes,
        use_events=use_events,
        use_anchors=use_anchors,
        dedup_revisits=dedup_revisits,
    )
    world_ctx: dict[str, Any] | None = None
    if picks:
        if refine_progressive and dedup_revisits:
            picks, world_ctx = refine_progressive_keyframes(
                picks,
                scan_result=scan,
                audio_anchors=audio_anchors if use_anchors else [],
            )
        win_ts = [float(p["timestamp"]) for p in picks]
        decoded = _decode_frames_at_timestamps(video_path, win_ts)
        sub_band = bool((scan.get("timeline") or {}).get("subtitle_band_detected"))
        out = _save_selected_keyframes_with_deltas(
            target,
            decoded=decoded,
            picks=picks,
            visual_dir=visual_dir,
            subtitle_band_detected=sub_band,
            source_label="video_stream_720p",
        )
    else:
        # Fallback if timeline scan produced zero frames
        candidate_count = min(180, max(45, max_keyframes * 4))
        step = max(3.0, total_duration / candidate_count)
        candidates: list[float] = [round(i * step, 2) for i in range(int(total_duration // step) + 1)]
        decoded = _decode_frames_at_timestamps(video_path, candidates)
        out = _select_and_save_keyframes(
            target,
            decoded=decoded,
            visual_dir=visual_dir,
            total_duration=total_duration,
            chapter_anchors=set(),
            max_keyframes=max_keyframes,
            source_label="video_stream_720p",
        )

    # Link revisit events to their matching kept keyframe index
    kfs = out.get("keyframes") or []
    if kfs and visual_events:
        for ev in visual_events:
            if ev.get("type") == "revisit" and ev.get("revisit_of_t") is not None:
                ref_t = float(ev["revisit_of_t"])
                nearest = min(kfs, key=lambda k: abs(float(k["timestamp"]) - ref_t))
                if abs(float(nearest["timestamp"]) - ref_t) <= 15.0:
                    ev["revisit_of_index"] = nearest["index"]

    # Build Screen World Model (persistent screen states, transition path, clean final-state deck)
    screen_world_model: dict[str, Any] = {}
    if kfs and (scan.get("_internal") or {}).get("small_frames"):
        if world_ctx is None:
            _, world_ctx = refine_progressive_keyframes([], scan_result=scan)
        screen_world_model = build_screen_world_model(scan, keyframes=kfs, picks=picks, world_ctx=world_ctx)
        if use_events and picks and world_ctx is not None:
            dyn_spots = max(4, min(10, int(max(total_duration, 60.0) // 300) + 2))
            uncovered = detect_uncovered_screens(scan, picks=picks, world_ctx=world_ctx, max_spots=dyn_spots)
            if uncovered:
                visual_events = sorted(
                    list(visual_events) + uncovered,
                    key=lambda ev: (float(ev.get("start", ev.get("t", 0.0))), str(ev.get("type", ""))),
                )

    out["visual_timeline"] = scan["timeline"]
    out["visual_events"] = visual_events
    out["screen_world_model"] = screen_world_model
    return out


def slice_sprite_sheet_frames(
    sprite_images: list[tuple[bytes, float, int, int]],
    total_duration: float,
) -> list[tuple[float, np.ndarray]]:
    """Slices downloaded YouTube storyboard sprite sheets into timestamped RGB frames."""
    decoded: list[tuple[float, np.ndarray]] = []
    elapsed = 0.0
    for img_bytes, frag_dur, rows, cols in sprite_images:
        try:
            sheet = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception:
            elapsed += frag_dur
            continue
        sw, sh = sheet.size
        tile_w = sw // max(1, cols)
        tile_h = sh // max(1, rows)
        per_sheet = max(1, rows * cols)
        frame_dt = frag_dur / per_sheet if frag_dur > 0 else 5.0

        for idx in range(per_sheet):
            ts = elapsed + idx * frame_dt
            if total_duration > 0 and ts > total_duration + 1.0:
                break
            r, c = divmod(idx, cols)
            crop = sheet.crop((c * tile_w, r * tile_h, (c + 1) * tile_w, (r + 1) * tile_h))
            arr = np.asarray(crop)
            # Skip trailing empty black padding tiles on the last storyboard sheet
            if float(np.mean(arr)) < 4.0 and idx > 0:
                continue
            decoded.append((round(ts, 2), arr))
        elapsed += frag_dur
    return decoded


def extract_youtube_storyboard_fallback(
    target: ResolvedVideoTarget,
    visual_dir: Path,
    total_duration: float,
    chapters: list[dict[str, Any]] | None = None,
    max_keyframes: int = 36,
    cookies_from_browser: str = "",
    cookie_file: str = "",
) -> dict[str, Any]:
    """Fallback visual extractor using YouTube's public native Storyboard sprite sheets (sb0/sb1).

    Requires ZERO video stream download and works even when YouTube media streams are gated.
    """
    base_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "skip_download": True,
        "noplaylist": True,
        "logger": StderrYtdlpLogger(),
    }
    opts = apply_cookie_opts(base_opts, cookies_from_browser, cookie_file)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(target.canonical_url, download=False) or {}
    except Exception as exc:
        logger.warning("YouTube storyboard metadata probe failed: %s", exc)
        return {"keyframes": [], "storyboards": [], "visual_source": "unavailable"}

    if total_duration <= 0:
        total_duration = float(info.get("duration") or 0)

    sb_formats = [
        f
        for f in (info.get("formats") or [])
        if (f.get("ext") == "mhtml" or str(f.get("format_id", "")).startswith("sb"))
        and f.get("fragments")
    ]
    if not sb_formats:
        return {"keyframes": [], "storyboards": [], "visual_source": "unavailable"}

    # Pick highest-resolution storyboard format (typically sb0: 320x180, 3x3)
    sb_formats.sort(key=lambda f: int(f.get("width") or 0) * int(f.get("height") or 0), reverse=True)
    best_sb = sb_formats[0]
    rows = int(best_sb.get("rows") or 3)
    cols = int(best_sb.get("columns") or 3)
    fragments = best_sb.get("fragments") or []
    # Cap sprite downloads to 25 sheets for ultra-long videos by striding evenly
    if len(fragments) > 25:
        stride = len(fragments) / 25
        fragments = [fragments[int(i * stride)] for i in range(25)]

    sprite_images: list[tuple[bytes, float, int, int]] = []
    with httpx.Client(headers=DEFAULT_HEADERS, follow_redirects=True, timeout=12.0) as client:
        for frag in fragments:
            url = frag.get("url") or ""
            dur = float(frag.get("duration") or 0)
            if not url:
                continue
            try:
                resp = client.get(url)
                if resp.status_code == 200 and resp.content:
                    sprite_images.append((resp.content, dur, rows, cols))
            except Exception as exc:
                logger.debug("Skipped storyboard sprite fragment %s: %s", url, exc)

    decoded = slice_sprite_sheet_frames(sprite_images, total_duration=total_duration)
    chapter_anchors = {
        round(min(max(1.0, float(ch["start_time"]) + 2.5), max(1.0, total_duration - 1.0)), 2)
        for ch in (chapters or [])
    }
    return _select_and_save_keyframes(
        target,
        decoded=decoded,
        visual_dir=visual_dir,
        total_duration=total_duration,
        chapter_anchors=chapter_anchors,
        max_keyframes=max_keyframes,
        source_label=f"youtube_storyboard_fallback_{best_sb.get('format_id', 'sb')}",
    )


def extract_visuals_for_video(
    target: ResolvedVideoTarget,
    media_cache_dir: Path,
    visual_dir: Path,
    total_duration: float,
    chapters: list[dict[str, Any]] | None = None,
    max_keyframes: int = 36,
    cookies_from_browser: str = "",
    cookie_file: str = "",
    audio_anchors: list[dict[str, Any]] | None = None,
    precomputed_scan: tuple[Path | None, str, dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Two-tier visual pipeline: direct 720p HTTPS video stream -> YouTube native storyboard fallback."""
    scan_cached: dict[str, Any] | None = None
    if precomputed_scan is not None:
        video_path, stream_err, scan_cached = precomputed_scan
    else:
        video_path, stream_err = ensure_video_stream(
            target,
            media_cache_dir=media_cache_dir,
            max_height=720,
            cookies_from_browser=cookies_from_browser,
            cookie_file=cookie_file,
        )
    if video_path is not None:
        vis = extract_smart_keyframes(
            target,
            video_path=video_path,
            visual_dir=visual_dir,
            total_duration=total_duration,
            chapters=chapters,
            max_keyframes=max_keyframes,
            audio_anchors=audio_anchors,
            precomputed_scan=scan_cached,
        )
        if vis.get("keyframes"):
            vis["visual_error"] = ""
            return vis

    # Tier 2 fallback for YouTube when direct stream is blocked/unavailable
    if target.platform == "youtube":
        sb_vis = extract_youtube_storyboard_fallback(
            target,
            visual_dir=visual_dir,
            total_duration=total_duration,
            chapters=chapters,
            max_keyframes=max_keyframes,
            cookies_from_browser=cookies_from_browser,
            cookie_file=cookie_file,
        )
        if sb_vis.get("keyframes"):
            sb_vis["visual_error"] = f"720p stream unavailable ({stream_err}); automatically fell back to YouTube native storyboard sprites."
            return sb_vis

    return {
        "keyframes": [],
        "storyboards": [],
        "visual_source": "unavailable",
        "visual_error": stream_err or "Visual frame extraction returned no frames.",
    }


def _format_precision_ts_label(ts: float, show_subsec: bool = False) -> str:
    base = format_timestamp(ts)
    if show_subsec or (abs(ts - round(ts)) >= 0.01):
        frac = int(round((ts - int(ts)) * 100))
        if frac >= 100:
            return f"{format_timestamp(int(ts) + 1)}.00"
        return f"{base}.{frac:02d}"
    return base


def build_motion_burst_sheets(
    frames: list[dict[str, Any]],
    out_dir: Path,
    cols: int = 3,
    rows: int = 3,
    tile_w: int = 480,
    tile_h: int = 270,
) -> list[str]:
    """Stitches dense motion-burst precision frames (>= 4) into crisp contact sheets for temporal review."""
    if len(frames) < 4:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    per_sheet = cols * rows
    pad = 8
    header_h = 36
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font = ImageFont.load_default()
    st_sec = int(frames[0].get("timestamp") or 0)
    et_sec = int(frames[-1].get("timestamp") or 0)
    sheet_paths: list[str] = []

    for s_idx in range(0, len(frames), per_sheet):
        chunk = frames[s_idx : s_idx + per_sheet]
        actual_rows = (len(chunk) + cols - 1) // cols
        canvas_w = cols * tile_w + (cols + 1) * pad
        canvas_h = header_h + actual_rows * tile_h + (actual_rows + 1) * pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 22, 28))
        draw = ImageDraw.Draw(canvas)
        part_num = s_idx // per_sheet + 1
        r_start = chunk[0]["timestamp_label"]
        r_end = chunk[-1]["timestamp_label"]
        draw.text(
            (pad, 8),
            f"Motion Burst #{part_num}  |  Range: {r_start} -> {r_end}  |  ({len(chunk)} Consecutive Frames)",
            fill=(235, 240, 248),
            font=font,
        )
        for i, fitem in enumerate(chunk):
            r = i // cols
            c = i % cols
            try:
                tile = Image.open(fitem["path"]).convert("RGB")
                tile = tile.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                x = pad + c * (tile_w + pad)
                y = header_h + pad + r * (tile_h + pad)
                canvas.paste(tile, (x, y))
            except Exception as exc:
                logger.warning("Failed to paste burst frame %s: %s", fitem.get("path"), exc)

        sp = out_dir / f"burst_{st_sec:05d}s_{et_sec:05d}s_p{part_num:02d}.jpg"
        canvas.save(sp, format="JPEG", quality=90, optimize=True)
        sheet_paths.append(str(sp.resolve()))
    return sheet_paths


_NAMED_REGIONS: dict[str, tuple[float, float, float, float]] = {
    "左上": (0.0, 0.0, 0.55, 0.55),
    "上中": (0.20, 0.0, 0.80, 0.55),
    "右上": (0.45, 0.0, 1.0, 0.55),
    "中左": (0.0, 0.20, 0.55, 0.80),
    "中央": (0.18, 0.18, 0.82, 0.82),
    "中右": (0.45, 0.20, 1.0, 0.80),
    "左下": (0.0, 0.45, 0.55, 1.0),
    "下中": (0.20, 0.45, 0.80, 1.0),
    "右下": (0.45, 0.45, 1.0, 1.0),
    "top-left": (0.0, 0.0, 0.55, 0.55),
    "top": (0.20, 0.0, 0.80, 0.55),
    "top-right": (0.45, 0.0, 1.0, 0.55),
    "left": (0.0, 0.20, 0.55, 0.80),
    "center": (0.18, 0.18, 0.82, 0.82),
    "right": (0.45, 0.20, 1.0, 0.80),
    "bottom-left": (0.0, 0.45, 0.55, 1.0),
    "bottom": (0.20, 0.45, 0.80, 1.0),
    "bottom-right": (0.45, 0.45, 1.0, 1.0),
}


def parse_zoom_region(region: str) -> tuple[float, float, float, float] | None:
    """Parses a named location ('右下', 'center') or normalized bbox ('0.5,0.6,1.0,1.0')."""
    raw = (region or "").strip().lower()
    if not raw:
        return None
    if raw in _NAMED_REGIONS:
        return _NAMED_REGIONS[raw]
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) == 4:
        try:
            x0, y0, x1, y1 = [float(p) for p in parts]
            x0, x1 = max(0.0, min(1.0, x0)), max(0.0, min(1.0, x1))
            y0, y1 = max(0.0, min(1.0, y0)), max(0.0, min(1.0, y1))
            if x1 - x0 >= 0.05 and y1 - y0 >= 0.05:
                return (x0, y0, x1, y1)
        except ValueError:
            return None
    return None


def extract_precision_frames(
    target: ResolvedVideoTarget,
    media_cache_dir: Path,
    visual_dir: Path,
    timestamps: list[float],
    cookies_from_browser: str = "",
    cookie_file: str = "",
    zoom_region: str = "",
    include_raw: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Extracts high-resolution frames (up to 1080p, max 36 frames) at exact or sub-second burst timestamps,
    with optional spatial crop and zero full-video 1080p re-downloading.

    Resolution strategy:
    1. Cached local `video_1080p.*` (instant, zero network);
    2. On-demand remote 1080p HTTP-Range direct seeking via PyAV (~1-3 MB transferred, zero disk bloat);
    3. Cached local `video_720p.*` (instant offline/fallback without triggering full-video download);
    4. Last resort only when no local video exists: download `video_720p.*`.
    """
    # Deduplicate BEFORE enforcing the 36-frame cap so duplicate inputs never drop later unique timestamps
    clamped: list[float] = []
    seen_ts: set[float] = set()
    for raw_t in timestamps:
        rt = max(0.0, round(float(raw_t), 2))
        if rt not in seen_ts:
            seen_ts.add(rt)
            clamped.append(rt)
            if len(clamped) >= 36:
                break
    if not clamped:
        return [], ""

    decoded: list[tuple[float, np.ndarray]] = []
    source_tier = ""
    err = ""

    # Tier 0 (Local file): Decode directly from local media path with zero copying or network
    if target.platform == "local":
        local_src = Path(target.canonical_url)
        if local_src.is_file():
            decoded = _decode_frames_at_timestamps(local_src.resolve(), clamped)
            if decoded:
                source_tier = "local_file"
            else:
                return [], f"Failed to decode requested timestamps from local file: {local_src}"
        else:
            return [], f"Local video file not found: {target.canonical_url}"

    # Tier 1: Already cached local 1080p stream
    local_1080 = _find_cached_video_stream(media_cache_dir, max_height=1080) if not decoded else None
    if local_1080 is not None:
        decoded = _decode_frames_at_timestamps(local_1080, clamped)
        if decoded:
            source_tier = "local_1080p"

    # Tier 2: On-demand 1080p HTTP-Range direct seek (never downloads full GB-sized 1080p file,
    # and NEVER downgrades resolution below an already-cached local 720p stream!)
    local_720 = _find_cached_video_stream(media_cache_dir, max_height=720)
    local_h = 0
    if local_720 is not None:
        local_h, _ = _probe_local_video_info(local_720)
    min_remote_h = (local_h + 1) if local_h >= 480 else 0

    if not decoded:
        remote_urls, remote_hdrs, r_err = resolve_direct_video_stream_urls(
            target,
            max_height=1080,
            cookies_from_browser=cookies_from_browser,
            cookie_file=cookie_file,
            fast_fail=(local_720 is not None),
            min_height=min_remote_h,
        )
        remote_decode_failed = False
        for r_url in remote_urls:
            cand = _decode_frames_at_timestamps(r_url, clamped, http_headers=remote_hdrs)
            if cand:
                # Guard against resolution downgrade if local_720p is already equal or sharper
                if local_720 is not None and local_h > 0 and cand[0][1].shape[0] <= local_h:
                    logger.debug(
                        "Skipping remote stream (%dp) <= cached local_720p (%dp)",
                        cand[0][1].shape[0],
                        local_h,
                    )
                    continue
                decoded = cand
                source_tier = "ranged_1080p"
                break
            remote_decode_failed = True
        if not decoded and remote_decode_failed:
            _invalidate_remote_stream_cache(
                target,
                max_height=1080,
                cookies_from_browser=cookies_from_browser,
                cookie_file=cookie_file,
                min_height=min_remote_h,
            )
        if not decoded and r_err:
            err = r_err

    # Tier 3: Instant fallback to already cached local 720p stream (no full-file re-download!)
    if not decoded and local_720 is not None:
        decoded = _decode_frames_at_timestamps(local_720, clamped)
        if decoded:
            source_tier = "local_720p"

    # Tier 4: Last resort ONLY when no local video exists at all — download 720p tier (never multi-GB 1080p)
    if not decoded and local_720 is None and local_1080 is None:
        video_path, err720 = ensure_video_stream(
            target,
            media_cache_dir=media_cache_dir,
            max_height=720,
            cookies_from_browser=cookies_from_browser,
            cookie_file=cookie_file,
        )
        if video_path is None:
            return [], err720 or err or "Unable to extract precision frames."
        decoded = _decode_frames_at_timestamps(video_path, clamped)
        source_tier = "downloaded_720p"

    if not decoded:
        return [], err or "Failed to decode requested timestamps."

    inspect_dir = visual_dir / "inspected"
    inspect_dir.mkdir(parents=True, exist_ok=True)

    # Show centiseconds when timestamps are sub-second spaced or collide on integer seconds
    int_secs = [int(t) for t in clamped]
    show_subsec = len(set(int_secs)) < len(int_secs) or any(abs(t - round(t)) >= 0.01 for t in clamped)
    crop_box = parse_zoom_region(zoom_region)
    crop_hash = (
        hashlib.sha1(f"{crop_box[0]:.3f},{crop_box[1]:.3f},{crop_box[2]:.3f},{crop_box[3]:.3f}".encode("ascii")).hexdigest()[:6]
        if crop_box is not None
        else ""
    )

    results: list[dict[str, Any]] = []
    for idx, (ts, rgb) in enumerate(decoded, start=1):
        lbl = _format_precision_ts_label(ts, show_subsec=show_subsec)
        work_rgb = rgb
        crop_suffix = ""
        if crop_box is not None:
            h, w = work_rgb.shape[:2]
            cx0, cy0 = int(round(crop_box[0] * w)), int(round(crop_box[1] * h))
            cx1, cy1 = int(round(crop_box[2] * w)), int(round(crop_box[3] * h))
            if cx1 - cx0 >= 32 and cy1 - cy0 >= 32:
                work_rgb = work_rgb[cy0:cy1, cx0:cx1]
                crop_suffix = f"_crop_{crop_hash}"
        region_tag = f" ({zoom_region.strip()})" if crop_suffix else ""
        badge = f"#{idx:02d} [{lbl}]{region_tag}" if len(decoded) >= 4 else f"ZOOM [{lbl}]{region_tag}"
        pil_img = _annotate_frame_pil(work_rgb, badge, pad_top=bool(crop_suffix))
        sec_i, cs_i = divmod(int(round(max(0.0, float(ts)) * 100)), 100)
        fpath = inspect_dir / f"zoom_{sec_i:05d}s_{cs_i:02d}{crop_suffix}.jpg"
        pil_img.save(fpath, format="JPEG", quality=92, optimize=True)
        rec: dict[str, Any] = {
            "timestamp": ts,
            "timestamp_label": lbl,
            "path": str(fpath.resolve()),
            "deep_link": build_timestamp_url(target, ts),
            "region": zoom_region.strip() if crop_suffix else "",
            "source_tier": source_tier,
        }
        if include_raw:
            rec["rgb"] = work_rgb
        results.append(rec)
    return results, ""


def _cut_clip_pyav(
    source: Path | str,
    out_path: Path,
    start_sec: float,
    end_sec: float,
    *,
    http_headers: dict[str, str] | None = None,
    crop_box: tuple[float, float, float, float] | None = None,
    min_src_height: int = 0,
) -> tuple[dict[str, Any] | None, str]:
    """Extracts a compact silent native MP4 video clip `[start_sec, end_sec]` via bundled PyAV (zero external ffmpeg).

    Preserves true 1.00x real-time playback speed across 6fps/24fps/30fps/60fps/VFR sources by
    subsampling >30fps streams cleanly and encoding real timestamp-derived PTS on a 1ms timebase.
    """
    import av

    src_str = str(source)
    is_remote = src_str.startswith(("http://", "https://"))
    av_opts: dict[str, str] = {}
    if is_remote:
        av_opts = {
            "seekable": "1",
            "reconnect": "1",
            "reconnect_streamed": "1",
            "reconnect_delay_max": "2",
            "rw_timeout": "15000000",
        }
        if http_headers:
            hdr_lines = "".join(
                f"{k}: {v}\r\n"
                for k, v in http_headers.items()
                if str(k).lower() not in ("range", "accept-encoding")
            )
            if hdr_lines:
                av_opts["headers"] = hdr_lines

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".tmp.mp4")

    try:
        with av.open(src_str, options=av_opts or None) as in_c:
            if not in_c.streams.video:
                return None, "No video stream in source"
            in_v = in_c.streams.video[0]
            in_v.thread_type = "AUTO"
            src_h = int(in_v.height or 0)
            if min_src_height > 0 and src_h > 0 and src_h < min_src_height:
                return None, f"source_height_{src_h}p_below_{min_src_height}p"

            tb = float(in_v.time_base) if in_v.time_base else (1.0 / 1000.0)
            start_pts = int(in_v.start_time) if in_v.start_time is not None else 0
            src_fps = float(in_v.average_rate) if in_v.average_rate else 24.0
            if src_fps <= 0.1 or src_fps > 240.0:
                src_fps = 24.0
            target_fps = min(30.0, src_fps)
            min_step = (1.0 / target_fps) - 0.002 if src_fps > 30.5 else 0.0

            # Seek cleanly to keyframe at or before start_sec (respecting non-zero start_time)
            in_c.seek(start_pts + int(max(0.0, start_sec) / tb), stream=in_v, any_frame=False, backward=True)

            clip_reformatter: Any = None
            try:
                from av.video.reformatter import VideoReformatter

                clip_reformatter = VideoReformatter()
            except Exception:
                clip_reformatter = None

            frames_timed: list[tuple[float, np.ndarray]] = []
            first_ts: float | None = None
            last_kept_ts: float = -1e9
            last_ts: float = start_sec
            for frame in in_c.decode(in_v):
                f_sec = float((frame.pts - start_pts) * tb) if frame.pts is not None else last_ts
                if f_sec < start_sec - 0.05:
                    continue
                if f_sec > end_sec + 0.05:
                    break
                if min_step > 0.0 and frames_timed and (f_sec - last_kept_ts) < min_step:
                    continue
                if first_ts is None:
                    first_ts = f_sec
                last_kept_ts = f_sec
                last_ts = f_sec
                fw_raw = int(getattr(frame, "width", 0) or 0)
                fh_raw = int(getattr(frame, "height", 0) or 0)
                if crop_box is None and clip_reformatter is not None and fw_raw > 0 and fh_raw > 0:
                    if fw_raw > 1280:
                        out_w = 1280
                        out_h = int(round(fh_raw * (1280.0 / fw_raw)))
                        out_h = max(2, out_h - (out_h % 2))
                    else:
                        out_w = max(2, fw_raw - (fw_raw % 2))
                        out_h = max(2, fh_raw - (fh_raw % 2))
                    try:
                        arr = clip_reformatter.reformat(
                            frame, width=out_w, height=out_h, format="rgb24", interpolation="AREA"
                        ).to_ndarray()
                    except Exception:
                        arr = clip_reformatter.reformat(frame, width=out_w, height=out_h, format="rgb24").to_ndarray()
                else:
                    if clip_reformatter is not None:
                        arr = clip_reformatter.reformat(frame, format="rgb24").to_ndarray()
                    else:
                        arr = frame.to_ndarray(format="rgb24")
                    if crop_box is not None:
                        fh, fw = arr.shape[:2]
                        cx0, cy0 = int(round(crop_box[0] * fw)), int(round(crop_box[1] * fh))
                        cx1, cy1 = int(round(crop_box[2] * fw)), int(round(crop_box[3] * fh))
                        if cx1 - cx0 >= 32 and cy1 - cy0 >= 32:
                            arr = arr[cy0:cy1, cx0:cx1]
                    # Cap width at 1280 for compact, fast VLM ingestion while keeping code/UI razor-sharp
                    if arr.shape[1] > 1280:
                        nh = int(round(arr.shape[0] * (1280.0 / arr.shape[1])))
                        nh = max(2, nh - (nh % 2))
                        arr = cv2.resize(arr, (1280, nh), interpolation=cv2.INTER_AREA)
                frames_timed.append((f_sec, arr))
                if len(frames_timed) >= int(math.ceil(max(1.0, target_fps) * 22.0)):
                    break

        if not frames_timed:
            return None, "No video frames decoded in requested clip interval"

        h, w = frames_timed[0][1].shape[:2]
        # Ensure even dimensions required by yuv420p encoders
        ew, eh = max(2, w - (w % 2)), max(2, h - (h % 2))
        if ew != w or eh != h:
            frames_timed = [(ts_f, fr[:eh, :ew]) for ts_f, fr in frames_timed]
            w, h = ew, eh

        # Compute actual nominal fps & exact 1ms PTS so playback speed is strictly 1.00x (for 6fps, 24fps, 60fps & VFR!)
        actual_st_raw = first_ts if first_ts is not None else start_sec
        span_raw = max(0.05, last_ts - actual_st_raw)
        est_fps = (
            max(1, min(30, int(round((len(frames_timed) - 1) / span_raw))))
            if len(frames_timed) >= 2 and span_raw >= 0.2
            else max(1, min(30, int(round(target_fps))))
        )
        ms_tb = Fraction(1, 1000)

        # Prefer universally playable H.264 (`libx264`) with fallback to `mpeg4`; put `movflags=+faststart` on container!
        codec_used = ""
        last_enc_err = ""
        for codec_name, codec_opts in (
            ("libx264", {"crf": "23", "preset": "veryfast"}),
            ("mpeg4", {"qscale:v": "4"}),
        ):
            try:
                with av.open(str(tmp_out), mode="w", format="mp4", options={"movflags": "+faststart"}) as out_c:
                    out_s = out_c.add_stream(codec_name, rate=est_fps)
                    out_s.width = w
                    out_s.height = h
                    out_s.pix_fmt = "yuv420p"
                    out_s.time_base = ms_tb
                    if codec_opts:
                        out_s.options = codec_opts
                    prev_pts = -1
                    for f_sec, rgb in frames_timed:
                        vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                        pts_ms = int(round(max(0.0, f_sec - actual_st_raw) * 1000.0))
                        if pts_ms <= prev_pts:
                            pts_ms = prev_pts + 1
                        prev_pts = pts_ms
                        vf.pts = pts_ms
                        vf.time_base = ms_tb
                        for pkt in out_s.encode(vf):
                            out_c.mux(pkt)
                    for pkt in out_s.encode(None):
                        out_c.mux(pkt)
                if tmp_out.is_file() and tmp_out.stat().st_size > 0:
                    codec_used = codec_name
                    break
            except Exception as enc_exc:
                last_enc_err = str(enc_exc)
                tmp_out.unlink(missing_ok=True)

        if not codec_used or not tmp_out.is_file():
            return None, f"PyAV MP4 clip encode failed: {last_enc_err}"

        tmp_out.replace(out_path)
        size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
        actual_st = round(actual_st_raw, 2)
        actual_en = round(max(actual_st + 0.1, last_ts), 2)
        return {
            "path": str(out_path.resolve()),
            "start": actual_st,
            "end": actual_en,
            "duration_sec": round(actual_en - actual_st, 2),
            "frame_count": len(frames_timed),
            "fps": est_fps,
            "width": w,
            "height": h,
            "size_mb": size_mb,
            "codec": codec_used,
            "has_audio": False,
        }, ""
    except Exception as exc:
        tmp_out.unlink(missing_ok=True)
        return None, str(exc)


def extract_video_clip(
    target: ResolvedVideoTarget,
    media_cache_dir: Path,
    visual_dir: Path,
    start_sec: float,
    end_sec: float,
    *,
    cookies_from_browser: str = "",
    cookie_file: str = "",
    zoom_region: str = "",
    max_duration: float = 20.0,
) -> tuple[dict[str, Any] | None, str]:
    """Exports a compact silent native `.mp4` clip `[start_sec, end_sec]` (clamped to <=20s) for native VLM playback.

    Reuses the exact 4-tier zero-full-download resolution chain (`local_1080p` -> `ranged_1080p` ->
    `local_720p` -> fallback `downloaded_720p`) and requires zero external `ffmpeg` binary.
    """
    st = max(0.0, float(start_sec))
    en = max(0.0, float(end_sec))
    if en < st:
        st, en = en, st
    if (en - st) < 0.25:
        # Single timestamp point -> expand into a 6s contextual clip centered near the point
        st = max(0.0, st - 2.5)
        en = st + 6.0
    if en - st > max_duration:
        en = st + max_duration

    crop_box = parse_zoom_region(zoom_region)
    rtag = (
        "_crop_"
        + hashlib.sha1(f"{crop_box[0]:.3f},{crop_box[1]:.3f},{crop_box[2]:.3f},{crop_box[3]:.3f}".encode("ascii")).hexdigest()[:6]
        if crop_box is not None
        else ""
    )
    clips_dir = visual_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    st_s, st_cs = divmod(int(round(st * 100)), 100)
    en_s, en_cs = divmod(int(round(en * 100)), 100)
    out_path = clips_dir / f"clip_{st_s:05d}s_{st_cs:02d}_{en_s:05d}s_{en_cs:02d}{rtag}.mp4"

    meta: dict[str, Any] | None = None
    source_tier = ""
    err = ""

    # Tier 0 (Local file): Cut directly from local media file with zero copying or network
    if target.platform == "local":
        local_src = Path(target.canonical_url)
        if local_src.is_file():
            meta, err = _cut_clip_pyav(local_src.resolve(), out_path, st, en, crop_box=crop_box)
            if meta:
                source_tier = "local_file"
            else:
                return None, err or f"Failed to export MP4 clip from local file: {local_src}"
        else:
            return None, f"Local video file not found: {target.canonical_url}"

    # Tier 1: Local cached 1080p
    local_1080 = _find_cached_video_stream(media_cache_dir, max_height=1080) if meta is None else None
    if local_1080 is not None:
        meta, err = _cut_clip_pyav(local_1080, out_path, st, en, crop_box=crop_box)
        if meta:
            source_tier = "local_1080p"

    # Tier 2: On-demand 1080p HTTP-Range direct seek (skip downgrade if local_720p is already sharper!)
    local_720 = _find_cached_video_stream(media_cache_dir, max_height=720)
    local_h, local_dur = _probe_local_video_info(local_720) if local_720 is not None else (0, 0.0)
    min_remote_h = (local_h + 1) if local_h >= 480 else 0
    beyond_local_eof = local_dur > 0.5 and st >= local_dur + 0.5

    if meta is None and not beyond_local_eof:
        remote_urls, remote_hdrs, r_err = resolve_direct_video_stream_urls(
            target,
            max_height=1080,
            cookies_from_browser=cookies_from_browser,
            cookie_file=cookie_file,
            fast_fail=(local_720 is not None),
            min_height=min_remote_h,
        )
        remote_failed = False
        for r_url in remote_urls:
            meta, err = _cut_clip_pyav(
                r_url, out_path, st, en, http_headers=remote_hdrs, crop_box=crop_box, min_src_height=min_remote_h
            )
            if meta:
                source_tier = "ranged_1080p"
                break
            remote_failed = True
        if meta is None and remote_failed:
            _invalidate_remote_stream_cache(
                target,
                max_height=1080,
                cookies_from_browser=cookies_from_browser,
                cookie_file=cookie_file,
                min_height=min_remote_h,
            )
        if meta is None and r_err and not err:
            err = r_err

    # Tier 3: Instant local cached 720p
    if meta is None and local_720 is not None:
        meta, err = _cut_clip_pyav(local_720, out_path, st, en, crop_box=crop_box)
        if meta:
            source_tier = "local_720p"

    # Tier 4: Last resort ONLY when no local video exists at all
    if meta is None and local_720 is None and local_1080 is None:
        video_path, err720 = ensure_video_stream(
            target,
            media_cache_dir=media_cache_dir,
            max_height=720,
            cookies_from_browser=cookies_from_browser,
            cookie_file=cookie_file,
        )
        if video_path is None:
            return None, err720 or err or "Unable to export video clip."
        meta, err = _cut_clip_pyav(video_path, out_path, st, en, crop_box=crop_box)
        if meta:
            source_tier = "downloaded_720p"

    if meta is None:
        return None, err or "Failed to export MP4 clip."

    meta["source_tier"] = source_tier
    meta["region"] = zoom_region.strip() if crop_box is not None else ""
    meta["start_label"] = format_timestamp(meta["start"])
    meta["end_label"] = format_timestamp(meta["end"])
    meta["deep_link"] = build_timestamp_url(target, meta["start"])
    return meta, ""
