"""Pillar 5: Native VLM 5-15s Clip Bundle protocol (clip.mp4 + slowmo + always-on contact_sheet + sidecar.json).

Audit-hardened guarantees:
- Universal H.264 yuv420p + AAC + faststart MP4 strictly <= 10 MB via PyAV (zero external ffmpeg CLI).
- Optional companion `clip_slowmo_025x.mp4` for sub-second fast actions (counters Gemini 1fps default).
- ALWAYS-ON `contact_sheet.jpg` (3x3 / 4x3 timestamped grid) so image-only hosts (Claude/OpenAI)
  degrade seamlessly without extra round-trips.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .media_io import ClipResult, cut_clip_av, decode_video_rgb_pts, probe_clip_integrity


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
    """Renders a crisp timestamped contact sheet JPEG (always-on fallback & visual audit aid)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not frames_rgb:
        img = Image.new("RGB", (tile_width, 120), (24, 24, 28))
        img.save(p, format="JPEG", quality=88)
        return p

    n = len(frames_rgb)
    if n > max_tiles:
        idxs = np.linspace(0, n - 1, max_tiles).round().astype(int).tolist()
        sel_frames = [frames_rgb[i] for i in idxs]
        sel_ts = [timestamps[i] for i in idxs]
    else:
        sel_frames = frames_rgb
        sel_ts = timestamps

    h0, w0 = sel_frames[0].shape[:2]
    tile_h = max(96, int(round(tile_width * (h0 / float(max(1, w0))))))
    cols = max(1, min(cols, len(sel_frames)))
    rows = (len(sel_frames) + cols - 1) // cols
    pad = 6
    header_h = 30 if header_text else 0

    canvas_w = cols * tile_width + (cols + 1) * pad
    canvas_h = header_h + rows * tile_h + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    if header_text:
        draw.text((pad + 4, 8), header_text[:120], fill=(235, 240, 245), font=font)

    for idx, (rgb, ts) in enumerate(zip(sel_frames, sel_ts)):
        r, c = divmod(idx, cols)
        x = pad + c * (tile_width + pad)
        y = header_h + pad + r * (tile_h + pad)
        tile = Image.fromarray(rgb).resize((tile_width, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(tile, (x, y))
        badge = f"#{idx + 1:02d} [{_fmt_ts(ts)}]"
        draw.rectangle([x + 4, y + 4, x + 4 + len(badge) * 7 + 8, y + 22], fill=(0, 0, 0))
        draw.text((x + 8, y + 7), badge, fill=(255, 230, 120), font=font)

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
    tracks_summary: dict[str, Any] | None = None,
    transcript_excerpt: list[dict[str, Any]] | None = None,
    max_height: int = 720,
) -> ClipBundleResult:
    """Exports a complete L3 Clip Bundle (`clip.mp4`, optional `slowmo`, always-on `contact_sheet.jpg`, `sidecar.json`)."""
    bdir = Path(bundle_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    profile = (host_profile or "auto").strip().lower()

    clip_path: Path | None = None
    clip_res: ClipResult | None = None
    clip_probe: dict[str, Any] | None = None
    slowmo_path: Path | None = None
    slowmo_res: ClipResult | None = None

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

        if include_slowmo and (end_sec - start_sec) <= 6.0:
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

    # Always-on contact sheet (decode from local clip.mp4 if available -> zero extra remote fetch!)
    sheet_src = clip_path if (clip_path is not None and clip_path.exists()) else video_source
    sheet_start = 0.0 if sheet_src is clip_path else start_sec
    sheet_end = None if sheet_src is clip_path else end_sec
    dur = max(0.5, end_sec - start_sec)
    sheet_fps = min(4.0, max(1.0, 12.0 / dur))
    s_frames, s_ts, _ = decode_video_rgb_pts(
        sheet_src,
        target_fps=sheet_fps,
        max_width=640,
        start_sec=sheet_start,
        end_sec=sheet_end,
        max_frames=12,
    )
    if sheet_src is clip_path:
        base_t = clip_res.actual_start_sec if clip_res else start_sec
        s_ts = [base_t + t for t in s_ts]

    sheet_path = bdir / "contact_sheet.jpg"
    header = f"Clip [{_fmt_ts(start_sec)} -> {_fmt_ts(end_sec)}] | profile={profile}"
    build_contact_sheet(s_frames, s_ts, sheet_path, cols=4, tile_width=360, max_tiles=12, header_text=header)

    sidecar: dict[str, Any] = {
        "schema_version": "2.0-l3",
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
        "clip_integrity": clip_probe,
        "camera_motion": camera_summary or {},
        "audio_events": audio_events or [],
        "semantic_hits": semantic_hits or [],
        "entities": entities or [],
        "tracks_summary": tracks_summary or {},
        "transcript_excerpt": transcript_excerpt or [],
    }
    sidecar_path = bdir / "sidecar.json"
    sidecar_path.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")

    return ClipBundleResult(
        bundle_dir=bdir,
        clip_path=clip_path,
        slowmo_path=slowmo_path,
        contact_sheet_path=sheet_path,
        sidecar_path=sidecar_path,
        clip_info=clip_res.to_dict() if clip_res else None,
        slowmo_info=slowmo_res.to_dict() if slowmo_res else None,
        sidecar=sidecar,
    )
