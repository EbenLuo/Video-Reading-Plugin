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
) -> dict[str, Any]:
    """Scans the full video stream for slide/UI transitions and generates keyframes + storyboards."""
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
    return _select_and_save_keyframes(
        target,
        decoded=decoded,
        visual_dir=visual_dir,
        total_duration=total_duration,
        chapter_anchors=chapter_anchors,
        max_keyframes=max_keyframes,
        source_label="video_stream_720p",
    )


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
