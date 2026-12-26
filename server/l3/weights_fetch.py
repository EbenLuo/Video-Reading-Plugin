"""Optional one-shot installer helper to fetch v2.4/v2.5 L3 open-world, HOI & optional 2.5D depth weights.

Strictly offline-safe at runtime: runtime detectors (`_find_yoloe_pf_weights`, `_find_pose_weights`,
`_find_mediapipe_hand_task`, `is_depth_model_cached`) NEVER block on network downloads; invoke this module
from `install.ps1 -EnableL3` / `install.sh --enable-l3` or manually
(`python -m l3.weights_fetch [--check] [--include-depth]`) to pre-populate `weights/` and HF cache.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path

from .config import apply_l3_cache_env

try:
    from .config import DEFAULT_DEPTH_MODEL_ID, is_depth_model_cached, resolve_hf_hub_dir
except ImportError:
    from .depth_estimator import DEFAULT_DEPTH_MODEL_ID, is_depth_model_cached

    def resolve_hf_hub_dir(
        hf_home: str | Path | None = None,
        *,
        create_dirs: bool = False,
    ) -> Path:
        paths = apply_l3_cache_env(create_dirs=create_dirs)
        if hf_home is not None:
            hub = Path(hf_home).expanduser() / "hub"
        else:
            env_hub = os.environ.get("HUGGINGFACE_HUB_CACHE", "").strip()
            if env_hub:
                hub = Path(env_hub).expanduser()
            else:
                env_home = os.environ.get("HF_HOME", "").strip()
                hub = (Path(env_home).expanduser() if env_home else paths.hf_cache) / "hub"
        if create_dirs:
            hub.mkdir(parents=True, exist_ok=True)
        return hub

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

V24_WEIGHT_MIN_BYTES: dict[str, int] = {fname: min_b for fname, _, min_b in V24_WEIGHT_SPECS}


def check_v24_weights(weights_dir: Path | None = None) -> dict[str, str]:
    """Dry-check status of all v2.4 weights without making any network requests."""
    target_dir = Path(weights_dir) if weights_dir is not None else apply_l3_cache_env(create_dirs=False).weights_dir
    status: dict[str, str] = {}
    for fname, _, min_bytes in V24_WEIGHT_SPECS:
        dst = target_dir / fname
        if dst.is_file() and dst.stat().st_size >= min_bytes:
            status[fname] = f"cached ({dst.stat().st_size} B)"
        elif dst.is_file():
            status[fname] = f"incomplete ({dst.stat().st_size} B < {min_bytes} B)"
        else:
            status[fname] = "missing"
    return status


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


def check_depth_weights(
    model_id: str = DEFAULT_DEPTH_MODEL_ID,
    *,
    hf_home: Path | None = None,
) -> str:
    """Dry-check offline cache status of v2.5 Depth-Anything-V2 weights (zero network or disk writes)."""
    return "cached" if is_depth_model_cached(model_id, hf_home=hf_home) else "missing"


def fetch_depth_weights(
    model_id: str = DEFAULT_DEPTH_MODEL_ID,
    *,
    hf_home: str | Path | None = None,
    timeout_sec: float = 60.0,
) -> str:
    """Pre-fetch v2.5 Depth-Anything-V2 processor & model weights into L3 HF cache (offline-safe)."""
    if is_depth_model_cached(model_id, hf_home=hf_home):
        return "cached"
    apply_l3_cache_env()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    try:
        hub_dir = resolve_hf_hub_dir(hf_home=hf_home, create_dirs=True)
        hub_dir.mkdir(parents=True, exist_ok=True)
        etag_to = max(5.0, min(20.0, float(timeout_sec)))
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            snapshot_download = None  # type: ignore[assignment]

        if snapshot_download is not None:
            snapshot_download(
                repo_id=model_id,
                cache_dir=str(hub_dir),
                allow_patterns=["*.json", "model.safetensors"],
                etag_timeout=etag_to,
            )
        else:
            from transformers import AutoImageProcessor, DepthAnythingForDepthEstimation

            proc = AutoImageProcessor.from_pretrained(model_id, cache_dir=str(hub_dir))
            mdl = DepthAnythingForDepthEstimation.from_pretrained(model_id, cache_dir=str(hub_dir))
            del proc, mdl

        if not is_depth_model_cached(model_id, hf_home=hf_home):
            return "skipped (downloaded snapshot incomplete or failed cache verification)"
        return "downloaded"
    except Exception as exc:
        return f"skipped ({exc})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m l3.weights_fetch",
        description="Check or pre-fetch optional v2.4/v2.5 L3 open-world, HOI & 2.5D depth model weights.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check local weight cache status only (no network downloads).",
    )
    parser.add_argument(
        "--include-depth",
        action="store_true",
        help="Also check or pre-fetch v2.5 Depth-Anything-V2-Small Hugging Face weights.",
    )
    parser.add_argument(
        "--weights-dir",
        type=str,
        default=None,
        help="Override target weights directory (defaults to <L3_DATA_DIR>/weights).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-file HTTP download timeout in seconds (default: 60).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return non-zero exit code if any weight is missing or failed to download.",
    )
    args = parser.parse_args(argv)

    w_dir = Path(args.weights_dir) if args.weights_dir else None
    if args.check:
        res = check_v24_weights(w_dir)
        for k, v in res.items():
            print(f"  [v2.4 weight] {k}: {v}")
        depth_ok = True
        if args.include_depth:
            depth_st = check_depth_weights()
            print(f"  [v2.5 depth] {DEFAULT_DEPTH_MODEL_ID}: {depth_st}")
            depth_ok = depth_st.startswith("cached")
        if args.strict and (any(not v.startswith("cached") for v in res.values()) or not depth_ok):
            return 1
        return 0

    res = fetch_v24_weights(w_dir, timeout_sec=float(args.timeout))
    for k, v in res.items():
        print(f"  [v2.4 weight] {k}: {v}")
    depth_ok = True
    if args.include_depth:
        depth_st = fetch_depth_weights(timeout_sec=float(args.timeout))
        print(f"  [v2.5 depth] {DEFAULT_DEPTH_MODEL_ID}: {depth_st}")
        depth_ok = not depth_st.startswith("skipped")
    if args.strict and (any(v.startswith("skipped") for v in res.values()) or not depth_ok):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
