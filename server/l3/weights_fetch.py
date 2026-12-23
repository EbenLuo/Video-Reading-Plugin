"""Optional one-shot installer helper to fetch v2.4 L3 open-world & HOI weights (~55.7 MB total).

Strictly offline-safe at runtime: runtime detectors (`_find_yoloe_pf_weights`, `_find_pose_weights`,
`_find_mediapipe_hand_task`) NEVER block on network downloads; invoke this module from `install.ps1 -EnableL3`
/ `install.sh --enable-l3` or manually (`python -m l3.weights_fetch`) to pre-populate `weights/`.
"""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

from .config import apply_l3_cache_env

V24_WEIGHT_SPECS: tuple[tuple[str, str, int], ...] = (
    (
        "yoloe-26s-seg-pf.pt",
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26s-seg-pf.pt",
        10_000_000,
    ),
    (
        "yolo26n-pose.pt",
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-pose.pt",
        2_000_000,
    ),
    (
        "hand_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        2_000_000,
    ),
)


def fetch_v24_weights(weights_dir: Path | None = None, *, timeout_sec: float = 60.0) -> dict[str, str]:
    target_dir = Path(weights_dir) if weights_dir is not None else apply_l3_cache_env().weights_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    status: dict[str, str] = {}
    for fname, url, min_bytes in V24_WEIGHT_SPECS:
        dst = target_dir / fname
        if dst.is_file() and dst.stat().st_size >= min_bytes:
            status[fname] = "cached"
            continue
        tmp = target_dir / f".{fname}.part"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Video-Reading-Plugin/2.4"})
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp, open(tmp, "wb") as f_out:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    f_out.write(chunk)
            if tmp.stat().st_size < min_bytes:
                raise IOError(f"Downloaded file too small ({tmp.stat().st_size} B)")
            os.replace(tmp, dst)
            status[fname] = "downloaded"
        except Exception as exc:
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass
            status[fname] = f"skipped ({exc})"
    return status


if __name__ == "__main__":
    res = fetch_v24_weights()
    for k, v in res.items():
        print(f"  [v2.4 weight] {k}: {v}")
    sys.exit(0)
