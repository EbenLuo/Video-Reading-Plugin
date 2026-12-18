"""Visual reading engine: smart scene-change keyframe extraction, timestamp watermarks, and 3x3 storyboards."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yt_dlp
from PIL import Image, ImageDraw, ImageFont

from utils import (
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
) -> Path | None:
    """Downloads a compact video stream isolated by resolution tier (no external ffmpeg muxing needed)."""
    media_cache_dir.mkdir(parents=True, exist_ok=True)
    tier = f"video_{max_height}p"
    existing = [
        p
        for p in media_cache_dir.glob(f"{tier}.*")
        if p.is_file() and not p.name.endswith(".part") and p.stat().st_size > 0
    ]
    if existing:
        return existing[0]

    # Prefer H.264/MP4 video-only or pre-muxed stream <= max_height so PyAV/OpenCV decodes fast without ffmpeg CLI
    fmt = (
        f"bestvideo[height<={max_height}][vcodec^=avc][ext=mp4]/"
        f"best[height<={max_height}][ext=mp4]/"
        f"bestvideo[height<={max_height}][vcodec!*=av01]/"
        f"bestvideo[height<={max_height}]/"
        f"best[height<={max_height}]/"
        "worst[vcodec!=none]"
    )
    base_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "format": fmt,
        "noplaylist": True,
        "outtmpl": str(media_cache_dir / f"{tier}.%(ext)s"),
        "logger": StderrYtdlpLogger(),
    }
    opts = apply_cookie_opts(base_opts, cookies_from_browser, cookie_file)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([target.canonical_url])
    except Exception as exc:
        if cookies_from_browser:
            logger.warning("Video stream download with browser cookies failed (%s), retrying plain...", exc)
            with yt_dlp.YoutubeDL(base_opts) as ydl:
                ydl.download([target.canonical_url])
        else:
            logger.warning("Failed to download video stream for visual extraction: %s", exc)
            return None

    candidates = [
        p
        for p in media_cache_dir.glob(f"{tier}.*")
        if p.is_file() and not p.name.endswith(".part") and p.stat().st_size > 0
    ]
    return candidates[0] if candidates else None


def _annotate_frame_pil(rgb_array: np.ndarray, badge_text: str) -> Image.Image:
    """Draws a crisp high-contrast timestamp badge in the top-left corner of an RGB frame."""
    img = Image.fromarray(rgb_array)
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    font_size = max(16, int(h * 0.035))
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), badge_text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 10, 6
    rect = (12, 12, 12 + tw + pad_x * 2, 12 + th + pad_y * 2)
    draw.rounded_rectangle(rect, radius=6, fill=(15, 23, 42, 215), outline=(56, 189, 248, 230), width=2)
    draw.text((12 + pad_x, 12 + pad_y - bbox[1]), badge_text, fill=(248, 250, 252, 255), font=font)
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
    """Computes a compact 64x36 grayscale signature + mean brightness for slide/scene change detection."""
    small = cv2.resize(rgb, (64, 36), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    brightness = float(np.mean(gray))
    return gray, brightness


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
            f"|  ({len(batch)} Keyframes - Use inspect_video_frames to zoom into any timestamp)"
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


def extract_smart_keyframes(
    target: ResolvedVideoTarget,
    video_path: Path,
    visual_dir: Path,
    total_duration: float,
    chapters: list[dict[str, Any]] | None = None,
    max_keyframes: int = 36,
) -> dict[str, Any]:
    """Scans the full video for slide/scene transitions and generates timestamped keyframes + storyboards."""
    frames_dir = visual_dir / "keyframes"
    sheets_dir = visual_dir / "storyboards"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Probe duration if missing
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

    # Sample ~160 candidate points across the entire video + chapter starts
    candidate_count = min(180, max(40, max_keyframes * 4))
    step = max(3.0, total_duration / candidate_count)
    candidates: list[float] = [round(i * step, 2) for i in range(int(total_duration // step) + 1)]
    if candidates and candidates[0] < 1.5 and total_duration > 10.0:
        candidates[0] = 2.0  # Skip 0.0s black fade-in

    chapter_anchors: set[float] = set()
    for ch in chapters or []:
        anchor = min(max(1.0, float(ch["start_time"]) + 2.5), max(1.0, total_duration - 1.0))
        candidates.append(round(anchor, 2))
        chapter_anchors.add(round(anchor, 2))

    decoded = _decode_frames_at_timestamps(video_path, candidates)
    if not decoded:
        return {"keyframes": [], "storyboards": []}

    # Score visual change across consecutive candidate frames
    min_gap = max(5.0, total_duration / (max_keyframes * 2.2))
    max_gap = max(30.0, total_duration / max(4, max_keyframes // 2))
    diff_threshold = 14.0

    selected: list[tuple[float, np.ndarray, str]] = []
    prev_sig: np.ndarray | None = None
    last_kept_ts = -999.0

    for idx_dec, (ts, rgb) in enumerate(decoded):
        sig, brightness = _frame_signature(rgb)
        # Skip near-black fade frames unless nothing else is kept
        if brightness < 10.0 and len(decoded) > 5:
            continue

        is_anchor = any(abs(ts - a) < 1.5 for a in chapter_anchors)
        if prev_sig is None:
            selected.append((ts, rgb, "opening"))
            prev_sig = sig
            last_kept_ts = ts
            continue

        mad = float(np.mean(np.abs(sig - prev_sig)))
        elapsed = ts - last_kept_ts

        # Skip visually identical static screens (mad < 3.0) so static backgrounds don't spam storyboards
        if (is_anchor and elapsed >= 4.0 and mad >= 2.0) or (mad >= diff_threshold and elapsed >= min_gap) or (elapsed >= max_gap and mad >= 3.5):
            reason = "chapter" if is_anchor else ("scene_change" if mad >= diff_threshold else "interval")
            chosen_ts, chosen_rgb, chosen_sig = ts, rgb, sig
            # If triggered by a scene change, peek one step ahead to avoid mid-fade PPT transitions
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
        # Cap width at 1280px for crisp text readability without bloated file size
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
    }


def extract_precision_frames(
    target: ResolvedVideoTarget,
    media_cache_dir: Path,
    visual_dir: Path,
    timestamps: list[float],
    cookies_from_browser: str = "",
    cookie_file: str = "",
) -> list[dict[str, Any]]:
    """Extracts high-resolution frames (up to 1080p) at exact user/agent-requested timestamps."""
    video_path = ensure_video_stream(
        target,
        media_cache_dir=media_cache_dir,
        max_height=1080,
        cookies_from_browser=cookies_from_browser,
        cookie_file=cookie_file,
    )
    if video_path is None:
        return []

    inspect_dir = visual_dir / "inspected"
    inspect_dir.mkdir(parents=True, exist_ok=True)

    decoded = _decode_frames_at_timestamps(video_path, timestamps[:24])
    results: list[dict[str, Any]] = []
    for ts, rgb in decoded:
        lbl = format_timestamp(ts)
        pil_img = _annotate_frame_pil(rgb, f"ZOOM [{lbl}]")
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
    return results
