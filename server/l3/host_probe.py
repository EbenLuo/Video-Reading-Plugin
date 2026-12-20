"""Falsifiable Host VLM Effective FPS Probe (Audit Trap #10).

Generates a 3.0s 30fps H.264 MP4 flashing a distinct 4-digit code every 0.25s (12 codes total).
Passing this file to `read_file` reveals whether the host VLM samples at 1 FPS (sees ~3 codes)
or >=4 FPS (sees all 12 codes), dictating whether `clip_slowmo_025x.mp4` must be emitted.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np


def generate_host_fps_probe_mp4(
    out_path: str | Path,
    *,
    duration_sec: float = 3.0,
    flash_hz: float = 4.0,
    fps: int = 30,
) -> dict[str, Any]:
    """Creates a crisp high-contrast flash-code MP4 and returns the ground-truth code schedule."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n_codes = int(round(duration_sec * flash_hz))
    codes = [f"{1000 + (i + 1) * 73:04d}" for i in range(n_codes)]
    palette = [
        (30, 60, 140),
        (140, 45, 45),
        (35, 120, 65),
        (135, 95, 25),
    ]

    total_frames = int(round(duration_sec * fps))
    with av.open(str(p), mode="w", format="mp4", options={"movflags": "faststart"}) as out:
        stream = out.add_stream("libx264", rate=fps)
        stream.width = 640
        stream.height = 360
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "veryfast", "crf": "18"}

        for fi in range(total_frames):
            t = fi / float(fps)
            c_idx = min(n_codes - 1, int(t * flash_hz))
            code = codes[c_idx]
            bg = palette[c_idx % len(palette)]
            img = np.full((360, 640, 3), bg, dtype=np.uint8)
            cv2.rectangle(img, (40, 40), (600, 320), (245, 245, 245), 3)
            cv2.putText(img, f"CODE: {code}", (110, 195), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 5, cv2.LINE_AA)
            cv2.putText(
                img,
                f"t={t:04.2f}s  slot={c_idx + 1:02d}/{n_codes:02d}",
                (170, 275),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (255, 235, 130),
                2,
                cv2.LINE_AA,
            )
            vf = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuv420p")
            vf.pts = fi
            vf.time_base = Fraction(1, fps)
            for pkt in stream.encode(vf):
                out.mux(pkt)
        for pkt in stream.encode(None):
            out.mux(pkt)

    schedule = [
        {"slot": i + 1, "start_sec": round(i / flash_hz, 3), "end_sec": round((i + 1) / flash_hz, 3), "code": c}
        for i, c in enumerate(codes)
    ]
    return {
        "path": str(p.resolve()),
        "duration_sec": duration_sec,
        "flash_hz": flash_hz,
        "codes": codes,
        "schedule": schedule,
        "size_bytes": p.stat().st_size,
    }
