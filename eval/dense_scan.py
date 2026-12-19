"""Dense, plugin-independent scan of evaluation videos.

For each video in eval-media/videos/<key>/ this produces (in eval-media/scan/<key>/):

- signatures.npz   1 fps grayscale 128x72 signatures (objective ground truth for visual coverage)
- gop.json         I-frame (GOP) interval statistics from packet demux (no decode)
- sheets/*.jpg     uniform 5x5 contact sheets every 3 s, for annotators (NOT derived from any keyframe logic)
- scan_meta.json   decode timing etc.

Run:  python eval/dense_scan.py [--media ../eval-media] [--only KEY]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MEDIA = ROOT.parent / "eval-media"
SIG_W, SIG_H = 128, 72
SHEET_STEP = 3.0
SHEET_COLS, SHEET_ROWS = 5, 5
TILE_W, TILE_H = 256, 144


def _fmt(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def gop_stats(video: Path) -> dict:
    with av.open(str(video)) as c:
        s = c.streams.video[0]
        tb = float(s.time_base)
        kpts = [float(p.pts * tb) for p in c.demux(s) if p.is_keyframe and p.pts is not None]
    kpts.sort()
    gaps = np.diff(kpts) if len(kpts) > 1 else np.array([0.0])
    return {
        "keyframe_count": len(kpts),
        "gop_mean_sec": round(float(gaps.mean()), 3),
        "gop_median_sec": round(float(np.median(gaps)), 3),
        "gop_p90_sec": round(float(np.percentile(gaps, 90)), 3),
        "gop_max_sec": round(float(gaps.max()), 3),
    }


def _font(size: int):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _write_sheet(tiles: list[tuple[float, np.ndarray]], out: Path, idx: int) -> None:
    pad, header = 6, 30
    rows = (len(tiles) + SHEET_COLS - 1) // SHEET_COLS
    W = SHEET_COLS * TILE_W + (SHEET_COLS + 1) * pad
    H = header + rows * TILE_H + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), (15, 23, 42))
    d = ImageDraw.Draw(canvas)
    d.text((pad, 7), f"Uniform sheet #{idx:03d} | {_fmt(tiles[0][0])} -> {_fmt(tiles[-1][0])} | every {SHEET_STEP:g}s", fill=(226, 232, 240), font=_font(16))
    f = _font(14)
    for i, (t, rgb) in enumerate(tiles):
        r, c = divmod(i, SHEET_COLS)
        x, y = pad + c * (TILE_W + pad), header + pad + r * (TILE_H + pad)
        canvas.paste(Image.fromarray(rgb), (x, y))
        d.rectangle((x, y, x + 58, y + 18), fill=(0, 0, 0))
        d.text((x + 3, y + 2), _fmt(t), fill=(255, 230, 80), font=f)
    canvas.save(out / f"sheet_{idx:03d}.jpg", quality=85)


def scan(video: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    sheets_dir = out / "sheets"
    sheets_dir.mkdir(exist_ok=True)
    for old in sheets_dir.glob("*.jpg"):
        old.unlink()

    t0 = time.perf_counter()
    gop = gop_stats(video)
    t_gop = time.perf_counter() - t0

    ts, sigs = [], []
    tiles: list[tuple[float, np.ndarray]] = []
    sheet_idx = 0
    next_sig, next_tile = 0.0, 0.0
    decoded = 0
    t1 = time.perf_counter()
    with av.open(str(video)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        for frame in c.decode(s):
            decoded += 1
            t = float(frame.time or 0.0)
            if t + 1e-6 < next_sig and t + 1e-6 < next_tile:
                continue
            rgb = frame.to_ndarray(format="rgb24")
            if t + 1e-6 >= next_sig:
                g = cv2.cvtColor(cv2.resize(rgb, (SIG_W, SIG_H), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
                ts.append(round(t, 3))
                sigs.append(g)
                next_sig = np.floor(t) + 1.0
            if t + 1e-6 >= next_tile:
                tiles.append((t, cv2.resize(rgb, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)))
                next_tile = (np.floor(t / SHEET_STEP) + 1.0) * SHEET_STEP
                if len(tiles) == SHEET_COLS * SHEET_ROWS:
                    sheet_idx += 1
                    _write_sheet(tiles, sheets_dir, sheet_idx)
                    tiles = []
    if tiles:
        sheet_idx += 1
        _write_sheet(tiles, sheets_dir, sheet_idx)
    t_dec = time.perf_counter() - t1

    np.savez_compressed(out / "signatures.npz", t=np.array(ts, dtype=np.float32), sig=np.stack(sigs).astype(np.uint8))
    (out / "gop.json").write_text(json.dumps(gop, indent=2), encoding="utf-8")
    meta = {
        "video": str(video),
        "duration_sec": round(ts[-1], 2) if ts else 0.0,
        "samples_1fps": len(ts),
        "frames_decoded": decoded,
        "full_decode_sec": round(t_dec, 2),
        "gop_demux_sec": round(t_gop, 2),
        "sheets": sheet_idx,
        **gop,
    }
    (out / "scan_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--media", default=str(DEFAULT_MEDIA))
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    media = Path(args.media)
    for vdir in sorted((media / "videos").iterdir()):
        if not vdir.is_dir() or (args.only and vdir.name != args.only):
            continue
        vids = sorted(vdir.glob("video_720p.*"))
        if not vids:
            continue
        meta = scan(vids[0], media / "scan" / vdir.name)
        print(
            f"{vdir.name:28s} dur={meta['duration_sec']:7.1f}s decode={meta['full_decode_sec']:6.1f}s "
            f"gop_med={meta['gop_median_sec']}s p90={meta['gop_p90_sec']}s max={meta['gop_max_sec']}s sheets={meta['sheets']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
