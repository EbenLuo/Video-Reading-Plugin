"""Visual reading engine: direct HTTPS stream priority, YouTube storyboard fallback,
4x4 tiled dark-IDE scene-change detection, timestamp watermarks, and 3x3 storyboards.
"""

from __future__ import annotations

import io
import math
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
    media_cache_dir.mkdir(parents=True, exist_ok=True)
    tier = f"video_{max_height}p"
    existing = [
        p
        for p in media_cache_dir.glob(f"{tier}.*")
        if p.is_file() and not p.name.endswith(".part") and p.stat().st_size > 0
    ]
    # Also recognize legacy v1.0 cached `video.*` stream for <= 720p tier so upgrades stay seamless
    if not existing and max_height <= 720:
        existing = [
            p
            for p in media_cache_dir.glob("video.*")
            if p.is_file() and not p.name.endswith(".part") and p.stat().st_size > 0
        ]
    if existing:
        return existing[0], ""

    # Strictly prefer direct HTTPS streams (avoid m3u8_native HLS which requires external ffmpeg CLI)
    fmt = (
        f"bestvideo[height<={max_height}][protocol^=https][protocol!*=m3u8][vcodec^=avc][ext=mp4]/"
        f"best[height<={max_height}][protocol^=https][protocol!*=m3u8][ext=mp4]/"
        f"bestvideo[height<={max_height}][protocol^=https][protocol!*=m3u8][vcodec!*=av01]/"
        f"bestvideo[height<={max_height}][protocol^=https][protocol!*=m3u8]/"
        f"best[height<={max_height}][protocol^=https][protocol!*=m3u8]/"
        f"bestvideo[height<={max_height}][vcodec!*=av01]/"
        f"best[height<={max_height}]/"
        "worst[vcodec!=none]"
    )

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


def _annotate_frame_pil(rgb_array: np.ndarray, badge_text: str) -> Image.Image:
    """Draws a crisp high-contrast timestamp badge in the top-left corner of an RGB frame."""
    img = Image.fromarray(rgb_array)
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    font_size = max(14, int(h * 0.035))
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), badge_text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 9, 5
    rect = (10, 10, 10 + tw + pad_x * 2, 10 + th + pad_y * 2)
    draw.rounded_rectangle(rect, radius=6, fill=(15, 23, 42, 215), outline=(56, 189, 248, 230), width=2)
    draw.text((10 + pad_x, 10 + pad_y - bbox[1]), badge_text, fill=(248, 250, 252, 255), font=font)
    return img


def _decode_frame_at_sec_opencv(cap: cv2.VideoCapture, sec: float) -> np.ndarray | None:
    """Seeks OpenCV VideoCapture to `sec` and returns RGB numpy array."""
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, sec) * 1000.0)
    ok, bgr = cap.read()
    if not ok or bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _decode_frames_at_timestamps(video_path: Path, timestamps: list[float]) -> list[tuple[float, np.ndarray]]:
    """Decodes RGB frames at sorted timestamps using PyAV (fast seek) with OpenCV fallback."""
    sorted_ts = sorted(set(max(0.0, round(float(t), 2)) for t in timestamps))
    if not sorted_ts:
        return []

    # Try PyAV first (handles VP9/HEVC/H264 cleanly via bundled FFmpeg libs)
    try:
        import av

        decoded: list[tuple[float, np.ndarray]] = []
        with av.open(str(video_path)) as container:
            if not container.streams.video:
                raise RuntimeError("No video stream in container")
            vstream = container.streams.video[0]
            vstream.thread_type = "AUTO"
            time_base = float(vstream.time_base) if vstream.time_base else (1.0 / 1000.0)

            for target_sec in sorted_ts:
                pts_target = int(target_sec / time_base)
                container.seek(pts_target, stream=vstream, any_frame=False, backward=True)
                best_arr: np.ndarray | None = None
                actual_sec = target_sec
                for frame in container.decode(vstream):
                    f_sec = float(frame.pts * time_base) if frame.pts is not None else target_sec
                    best_arr = frame.to_ndarray(format="rgb24")
                    actual_sec = f_sec
                    if f_sec >= target_sec - 0.15:
                        break
                if best_arr is not None:
                    decoded.append((round(actual_sec, 2), best_arr))
        if decoded:
            return decoded
    except Exception as exc:
        logger.debug("PyAV frame decode fallback to OpenCV (%s)", exc)

    # Fallback: OpenCV VideoCapture
    results: list[tuple[float, np.ndarray]] = []
    cap = cv2.VideoCapture(str(video_path))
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


def _detect_subtitle_band(tiles_seq: list[list[float]]) -> bool:
    """Detects persistent burned-in subtitles flickering in the bottom-center band (row=3, cols 1..2)."""
    if len(tiles_seq) < 15:
        return False
    arr = np.asarray(tiles_seq, dtype=np.float32)  # (N, 16)
    bc_left = arr[:, 13]
    bc_right = arr[:, 14]
    bc = 0.5 * (bc_left + bc_right)
    upper_med = np.median(arr[:, :12], axis=1)

    active_frac = float(np.mean(bc >= 6.0))
    p75_bc = float(np.percentile(bc, 75))
    p75_upper = float(np.percentile(upper_med, 75))
    p75_l = float(np.percentile(bc_left, 75))
    p75_r = float(np.percentile(bc_right, 75))
    sym_ratio = abs(p75_l - p75_r) / max(1.0, max(p75_l, p75_r))

    return active_frac >= 0.30 and p75_bc >= 10.0 and p75_bc >= 2.2 * max(1.0, p75_upper) and sym_ratio <= 0.55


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

    def _process_rgb(t_sec: float, rgb: np.ndarray) -> None:
        nonlocal prev_sig, prev_mag
        sig, bright = _frame_signature(rgb)
        mag = cv2.magnitude(cv2.Sobel(sig, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sig, cv2.CV_32F, 0, 1, ksize=3))
        sharp = float(np.mean(np.abs(cv2.Laplacian(sig, cv2.CV_32F))))
        small = cv2.resize(sig, (128, 72), interpolation=cv2.INTER_AREA).astype(np.uint8)

        t_list.append(round(float(t_sec), 2))
        bright_list.append(round(bright, 1))
        sharp_list.append(round(sharp, 2))
        small_frames.append(small)
        dhashes_full.append(compute_dhash(small, 0.0))
        dhashes_nosub.append(compute_dhash(small, 0.22))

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

        prev_sig = sig
        prev_mag = mag

    # Primary fast path: single sequential PyAV decode pass (much faster than random seeks)
    decoded_ok = False
    try:
        import av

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
                _process_rgb(t_sec, frame.to_ndarray(format="rgb24"))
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

    # Auto-detect persistent burned-in subtitle strip and downweight its tiles (only when detected)
    sub_band = _detect_subtitle_band(tiles_raw)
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

    quant_tiles = [[min(255, int(round(v))) for v in row] for row in tiles_raw]
    timeline = {
        "t": t_list,
        "g": g_list,
        "l": l_list,
        "e": e_list,
        "m8": m8_list,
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
        if g[k] >= 1.5 or l[k] >= 6.0 or e[k] >= 8.0 or m8[k] >= 12.0:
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
        elif cum_m8 >= 10.0 or peak_l >= 10.0 or peak_e >= 12.0 or peak_m8 >= 15.0:
            events.append(
                {
                    "type": "local_change",
                    "start": ts[st_ref],
                    "end": ts[en_idx],
                    "loc": bbox_to_loc_zh(bbox),
                    "bbox": bbox,
                    "strength": round(max(peak_l, peak_m8, cum_m8), 1),
                    "confidence": round(min(0.92, 0.6 + min(0.32, cum_m8 / 60.0)), 3),
                }
            )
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
            try:
                with Image.open(kf["path"]) as tile_img:
                    resized = tile_img.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                    canvas.paste(resized, (x, y))
            except Exception as exc:
                logger.debug("Storyboard tile paste skipped: %s", exc)

        sheet_file = out_dir / f"storyboard_{sheet_idx + 1:02d}.jpg"
        canvas.save(sheet_file, format="JPEG", quality=86, optimize=True)
        sheet_paths.append(str(sheet_file.resolve()))

    return sheet_paths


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

    keyframes_meta: list[dict[str, Any]] = []
    for idx, (ts, rgb, reason) in enumerate(selected, start=1):
        lbl = format_timestamp(ts)
        badge = f"#{idx:02d}  [{lbl}]"
        pil_img = _annotate_frame_pil(rgb, badge)
        if pil_img.width > 1280:
            new_h = int(pil_img.height * (1280 / pil_img.width))
            pil_img = pil_img.resize((1280, new_h), Image.Resampling.LANCZOS)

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
) -> dict[str, Any]:
    """Scans the full video stream for dynamic visual events, timeline, keyframes, and storyboards."""
    if total_duration <= 0:
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            fcnt = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            if fps > 0 and fcnt > 0:
                total_duration = float(fcnt / fps)
        cap.release()
    if total_duration <= 0:
        total_duration = 300.0

    scan = scan_visual_timeline(video_path, total_duration=total_duration)
    visual_events = classify_visual_events(scan, audio_anchors=audio_anchors)

    candidate_count = min(180, max(45, max_keyframes * 4))
    step = max(3.0, total_duration / candidate_count)
    candidates: list[float] = [round(i * step, 2) for i in range(int(total_duration // step) + 1)]
    if candidates and candidates[0] < 1.5 and total_duration > 10.0:
        candidates[0] = 2.0

    chapter_anchors: set[float] = set()
    for ch in chapters or []:
        anchor = min(max(1.0, float(ch["start_time"]) + 2.5), max(1.0, total_duration - 1.0))
        candidates.append(round(anchor, 2))
        chapter_anchors.add(round(anchor, 2))

    decoded = _decode_frames_at_timestamps(video_path, candidates)
    out = _select_and_save_keyframes(
        target,
        decoded=decoded,
        visual_dir=visual_dir,
        total_duration=total_duration,
        chapter_anchors=chapter_anchors,
        max_keyframes=max_keyframes,
        source_label="video_stream_720p",
    )
    out["visual_timeline"] = scan["timeline"]
    out["visual_events"] = visual_events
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
) -> dict[str, Any]:
    """Two-tier visual pipeline: direct 720p HTTPS video stream -> YouTube native storyboard fallback."""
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


def extract_precision_frames(
    target: ResolvedVideoTarget,
    media_cache_dir: Path,
    visual_dir: Path,
    timestamps: list[float],
    cookies_from_browser: str = "",
    cookie_file: str = "",
) -> tuple[list[dict[str, Any]], str]:
    """Extracts high-resolution frames (up to 1080p, max 36 frames) at exact or sub-second burst timestamps."""
    video_path, err = ensure_video_stream(
        target,
        media_cache_dir=media_cache_dir,
        max_height=1080,
        cookies_from_browser=cookies_from_browser,
        cookie_file=cookie_file,
    )
    if video_path is None:
        # Fallback to 720p tier if 1080p stream is unavailable
        video_path, err720 = ensure_video_stream(
            target,
            media_cache_dir=media_cache_dir,
            max_height=720,
            cookies_from_browser=cookies_from_browser,
            cookie_file=cookie_file,
        )
        if video_path is None:
            return [], err or err720

    inspect_dir = visual_dir / "inspected"
    inspect_dir.mkdir(parents=True, exist_ok=True)

    clamped = timestamps[:36]
    # Show centiseconds when timestamps are sub-second spaced or collide on integer seconds
    int_secs = [int(t) for t in clamped]
    show_subsec = len(set(int_secs)) < len(int_secs) or any(abs(t - round(t)) >= 0.01 for t in clamped)

    decoded = _decode_frames_at_timestamps(video_path, clamped)
    results: list[dict[str, Any]] = []
    for idx, (ts, rgb) in enumerate(decoded, start=1):
        lbl = _format_precision_ts_label(ts, show_subsec=show_subsec)
        badge = f"#{idx:02d} [{lbl}]" if len(decoded) >= 4 else f"ZOOM [{lbl}]"
        pil_img = _annotate_frame_pil(rgb, badge)
        fpath = inspect_dir / f"zoom_{int(ts):05d}s_{int((ts % 1) * 100):02d}.jpg"
        pil_img.save(fpath, format="JPEG", quality=92, optimize=True)
        results.append(
            {
                "timestamp": ts,
                "timestamp_label": lbl,
                "path": str(fpath.resolve()),
                "deep_link": build_timestamp_url(target, ts),
            }
        )
    return results, ""
