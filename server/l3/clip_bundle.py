"""Pillar 5: Native VLM 5-15s Clip Bundle protocol (clip.mp4 + slowmo + always-on contact_sheet + sidecar.json).

Audit-hardened guarantees:
- Universal H.264 yuv420p + AAC + faststart MP4 strictly <= 10 MB via PyAV (zero external ffmpeg CLI).
- Optional companion `clip_slowmo_025x.mp4` for sub-second fast actions (counters Gemini 1fps default).
- ALWAYS-ON full-span `contact_sheet.jpg` (3x3 / 4x3 timestamped grid with CJK font support) so
  image-only hosts (Claude/OpenAI) degrade seamlessly across the entire clip duration.
"""

from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .json_utils import dumps_strict_json, sanitize_json
from .media_io import ClipResult, cut_clip_av, decode_video_rgb_pts, probe_clip_integrity

VALID_HOST_PROFILES = {"auto", "native_video", "image_only"}
MAX_SLOWMO_SOURCE_SEC = 6.0

_CJK_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    r"C:\Windows\Fonts\segoeui.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def _load_ui_font(size: int = 14) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in _CJK_FONT_CANDIDATES:
        try:
            if Path(cand).exists():
                return ImageFont.truetype(cand, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


@dataclass
class ClipBundleResult:
    bundle_dir: Path
    clip_path: Path | None
    slowmo_path: Path | None
    contact_sheet_path: Path
    sidecar_path: Path
    clip_info: dict[str, Any] | None
    slowmo_info: dict[str, Any] | None
    sidecar: dict[str, Any]
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_dir": str(self.bundle_dir.resolve()),
            "clip_path": str(self.clip_path.resolve()) if self.clip_path else None,
            "slowmo_path": str(self.slowmo_path.resolve()) if self.slowmo_path else None,
            "contact_sheet_path": str(self.contact_sheet_path.resolve()),
            "sidecar_path": str(self.sidecar_path.resolve()),
            "clip_info": self.clip_info,
            "slowmo_info": self.slowmo_info,
            **self.extra,
        }


def _fmt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def build_contact_sheet(
    frames_rgb: list[np.ndarray],
    timestamps: list[float],
    out_path: str | Path,
    *,
    cols: int = 4,
    tile_width: int = 384,
    max_tiles: int = 12,
    header_text: str = "",
) -> Path:
    """Renders a crisp timestamped contact sheet JPEG with CJK font support."""
    if int(tile_width) < 64:
        raise ValueError(f"tile_width must be >= 64, got {tile_width!r}")
    if int(max_tiles) < 1:
        raise ValueError(f"max_tiles must be >= 1, got {max_tiles!r}")
    if len(frames_rgb) != len(timestamps):
        raise ValueError(
            f"frames_rgb length ({len(frames_rgb)}) must match timestamps length ({len(timestamps)})"
        )

    tile_w = int(tile_width)
    max_t = int(max_tiles)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header_font = _load_ui_font(15)
    badge_font = _load_ui_font(13)

    if not frames_rgb:
        canvas = Image.new("RGB", (max(tile_w, 420), 120), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)
        if header_text:
            draw.text((10, 12), header_text[:120], fill=(235, 240, 245), font=header_font)
        draw.text((10, 52), "(No frames available)", fill=(170, 175, 185), font=badge_font)
        canvas.save(p, format="JPEG", quality=88)
        return p

    n = len(frames_rgb)
    if n > max_t:
        idxs = np.linspace(0, n - 1, max_t).round().astype(int).tolist()
        sel_frames = [frames_rgb[i] for i in idxs]
        sel_ts = [timestamps[i] for i in idxs]
    else:
        sel_frames = frames_rgb
        sel_ts = timestamps

    h0, w0 = sel_frames[0].shape[:2]
    tile_h = max(96, int(round(tile_w * (h0 / float(max(1, w0))))))
    cols_eff = max(1, min(int(cols), len(sel_frames)))
    rows = (len(sel_frames) + cols_eff - 1) // cols_eff
    pad = 6
    header_h = 34 if header_text else 0

    canvas_w = cols_eff * tile_w + (cols_eff + 1) * pad
    canvas_h = header_h + rows * tile_h + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)

    if header_text:
        # Fit header cleanly inside narrow 1-tile canvases without clipping off-canvas
        txt = header_text[:140]
        max_w = canvas_w - 2 * pad - 8
        while len(txt) > 8:
            bbox = draw.textbbox((0, 0), txt, font=header_font)
            if (bbox[2] - bbox[0]) <= max_w:
                break
            txt = txt[:-4] + "..."
        draw.text((pad + 4, 7), txt, fill=(235, 240, 245), font=header_font)

    for idx, (rgb, ts) in enumerate(zip(sel_frames, sel_ts)):
        r, c = divmod(idx, cols_eff)
        x = pad + c * (tile_w + pad)
        y = header_h + pad + r * (tile_h + pad)
        tile = Image.fromarray(rgb).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(tile, (x, y))
        badge = f"#{idx + 1:02d} [{_fmt_ts(ts)}]"
        tb = draw.textbbox((0, 0), badge, font=badge_font)
        bw = max(40, (tb[2] - tb[0]) + 10)
        bh = max(18, (tb[3] - tb[1]) + 6)
        draw.rectangle([x + 4, y + 4, x + 4 + bw, y + 4 + bh], fill=(0, 0, 0))
        draw.text((x + 9, y + 6), badge, fill=(255, 230, 120), font=badge_font)

    canvas.save(p, format="JPEG", quality=90, optimize=True)
    return p


def export_clip_bundle(
    video_source: str | Path | io.RawIOBase,
    bundle_dir: str | Path,
    start_sec: float,
    end_sec: float,
    *,
    audio_source: str | Path | io.RawIOBase | None = None,
    host_profile: str = "auto",  # "auto" | "native_video" | "image_only"
    include_slowmo: bool = False,
    slowmo_factor: float = 0.25,
    camera_summary: dict[str, Any] | None = None,
    audio_events: list[dict[str, Any]] | None = None,
    semantic_hits: list[dict[str, Any]] | None = None,
    entities: list[dict[str, Any]] | None = None,
    entities_meta: dict[str, Any] | None = None,
    tracks_summary: dict[str, Any] | None = None,
    transcript_excerpt: list[dict[str, Any]] | None = None,
    max_height: int = 720,
    max_tiles: int = 12,
) -> ClipBundleResult:
    """Exports a complete L3 Clip Bundle (`clip.mp4`, optional `slowmo`, full-span `contact_sheet.jpg`, `sidecar.json`)."""
    profile = (host_profile or "auto").strip().lower()
    if profile not in VALID_HOST_PROFILES:
        raise ValueError(f"Invalid host_profile {host_profile!r}; expected one of {sorted(VALID_HOST_PROFILES)}")
    if not math.isfinite(start_sec) or not math.isfinite(end_sec) or start_sec < 0 or end_sec <= start_sec:
        raise ValueError(f"Invalid clip window: start_sec={start_sec!r}, end_sec={end_sec!r}")
    if include_slowmo and (not math.isfinite(slowmo_factor) or not (0.1 <= float(slowmo_factor) <= 1.0)):
        raise ValueError(f"slowmo_factor must be in [0.1, 1.0], got {slowmo_factor!r}")

    bdir = Path(bundle_dir)
    bdir.mkdir(parents=True, exist_ok=True)

    clip_path: Path | None = None
    clip_res: ClipResult | None = None
    clip_probe: dict[str, Any] | None = None
    slowmo_path: Path | None = None
    slowmo_res: ClipResult | None = None
    warnings: list[str] = []
    extra_meta: dict[str, Any] = {}

    if profile != "image_only":
        clip_path = bdir / "clip.mp4"
        clip_res = cut_clip_av(
            video_source,
            clip_path,
            start_sec,
            end_sec,
            audio_source=audio_source,
            max_height=max_height,
        )
        clip_probe = probe_clip_integrity(clip_path)

        if include_slowmo:
            clip_span = end_sec - start_sec
            if clip_span <= MAX_SLOWMO_SOURCE_SEC:
                slowmo_path = bdir / f"clip_slowmo_{int(round(slowmo_factor * 100)):03d}x.mp4"
                # Cut slowmo directly from the already-local clip_path to avoid any second remote fetch!
                slowmo_res = cut_clip_av(
                    clip_path,
                    slowmo_path,
                    0.0,
                    max(0.5, clip_res.duration_sec),
                    audio_source=None,
                    max_height=min(max_height, 540),
                    slowmo_factor=slowmo_factor,
                )
            else:
                msg = (
                    f"Skipped slowmo export because requested window ({clip_span:.2f}s) exceeds "
                    f"MAX_SLOWMO_SOURCE_SEC={MAX_SLOWMO_SOURCE_SEC:.1f}s."
                )
                warnings.append(msg)
                extra_meta["slowmo_skipped_reason"] = "duration_exceeds_limit"

    # Always-on FULL-SPAN contact sheet (no 1.0 FPS floor that truncates >12s clips!)
    sheet_src = clip_path if (clip_path is not None and clip_path.exists()) else video_source
    sheet_start = 0.0 if sheet_src is clip_path else start_sec
    sheet_end = None if sheet_src is clip_path else end_sec
    actual_dur = (
        max(0.25, clip_res.duration_sec)
        if (sheet_src is clip_path and clip_res and clip_res.duration_sec > 0)
        else max(0.25, end_sec - start_sec)
    )
    # Sample ~1.5x max_tiles evenly across the FULL duration, then linspace down to exact max_tiles
    # so tile #1 starts at start_sec and the last tile reaches actual_end_sec even for 15s-60s clips!
    target_samples = max(max_tiles, min(24, max_tiles + 4))
    sheet_fps = min(4.0, max(0.1, float(target_samples) / actual_dur))
    s_frames, s_ts, _ = decode_video_rgb_pts(
        sheet_src,
        target_fps=sheet_fps,
        max_width=640,
        start_sec=sheet_start,
        end_sec=sheet_end,
        max_frames=None,
    )
    if sheet_src is clip_path:
        base_t = clip_res.actual_start_sec if clip_res else start_sec
        s_ts = [base_t + t for t in s_ts]

    sheet_path = bdir / "contact_sheet.jpg"
    header = f"Clip [{_fmt_ts(start_sec)} -> {_fmt_ts(end_sec)}] | profile={profile}"
    build_contact_sheet(s_frames, s_ts, sheet_path, cols=4, tile_width=360, max_tiles=max_tiles, header_text=header)

    sidecar: dict[str, Any] = {
        "schema_version": "2.3-l3",
        "window": {
            "requested_start_sec": round(start_sec, 3),
            "requested_end_sec": round(end_sec, 3),
            "actual_start_sec": round(clip_res.actual_start_sec, 3) if clip_res else round(start_sec, 3),
            "actual_end_sec": round(clip_res.actual_end_sec, 3) if clip_res else round(end_sec, 3),
        },
        "host_profile": profile,
        "artifacts": {
            "clip_mp4": str(clip_path.resolve()) if clip_path else None,
            "slowmo_mp4": str(slowmo_path.resolve()) if slowmo_path else None,
            "contact_sheet_jpg": str(sheet_path.resolve()),
        },
        "warnings": warnings,
        "clip_integrity": clip_probe,
        "camera_motion": camera_summary or {},
        "audio_events": audio_events or [],
        "semantic_hits": semantic_hits or [],
        "entities": entities or [],
        "entities_meta": entities_meta or {},
        "tracks_summary": tracks_summary or {},
        "transcript_excerpt": transcript_excerpt or [],
    }
    sidecar = sanitize_json(sidecar)
    sidecar_path = bdir / "sidecar.json"
    sidecar_path.write_text(dumps_strict_json(sidecar, indent=2), encoding="utf-8")

    return ClipBundleResult(
        bundle_dir=bdir,
        clip_path=clip_path,
        slowmo_path=slowmo_path,
        contact_sheet_path=sheet_path,
        sidecar_path=sidecar_path,
        clip_info=clip_res.to_dict() if clip_res else None,
        slowmo_info=slowmo_res.to_dict() if slowmo_res else None,
        sidecar=sidecar,
        extra=extra_meta,
    )
