"""Dynamic-vision capability measurement on deterministic synthetic videos.

Each capability check returns True (perceived) or False (gap). The script compares
results against `EXPECTED` for the current version and fails on ANY mismatch:

- an expected capability that is now missing   -> regression
- an expected gap that now passes               -> improvement; update EXPECTED

It also writes a JSON report to `eval/baseline/synthetic_<version>.json`.

Run:  python tests/test_dynamic_vision.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "server"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))

import transcript_engine  # noqa: E402
from utils import resolve_video_target  # noqa: E402
from visual_engine import extract_smart_keyframes  # noqa: E402
from synth_dynamic import generate_dynamic_fixture, generate_transient_long_fixture  # noqa: E402

VERSION = json.loads((ROOT_DIR / "plugin.json").read_text(encoding="utf-8"))["version"]
MAX_KEYFRAMES = 30  # prepare_full_video default

# Baseline expectations for v1.4.0 (measured, see eval/baseline/synthetic_1.4.0.json)
EXPECTED: dict[str, bool] = {
    "C01_scene_cut_frame": True,
    "C02_terminal_mid_output_frame": True,
    "C03_terminal_complete_frame": True,
    "C04_scroll_end_state_frame": True,
    "C05_motion_frame": False,  # 36px moving square stays below per-tile threshold
    "C06_change_region_exposed": False,
    "C07_scroll_event": True,
    "C08_motion_event": True,
    "C09_revisit_no_duplicate_frame": False,
    "C10_revisit_event": True,
    "C11_audio_anchor_deictic": True,
    "C12_audio_anchor_correction": True,
    "C13_silent_operation_flagged": True,
    "C14_long_video_transient_recall_ge_0_9": False,
}


# ---------------------------------------------------------------------------
# Pipeline adapter (single place to update when the v1.5 API lands)
# ---------------------------------------------------------------------------


def run_visual_pipeline(video_path: Path, duration: float, work_dir: Path, cues: list[dict[str, Any]] | None) -> dict[str, Any]:
    target = resolve_video_target("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    anchors = detect_anchors(cues or []) if cues else []
    return extract_smart_keyframes(
        target,
        video_path=video_path,
        visual_dir=work_dir / "visuals",
        total_duration=duration,
        max_keyframes=MAX_KEYFRAMES,
        audio_anchors=anchors,
    )


def detect_anchors(cues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fn: Callable[..., Any] | None = getattr(transcript_engine, "detect_audio_anchors", None)
    return list(fn(cues)) if fn else []


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _kf_times(vis: dict[str, Any]) -> list[float]:
    return [float(k["timestamp"]) for k in vis.get("keyframes") or []]


def _has_frame_in(vis: dict[str, Any], window: list[float] | tuple[float, float]) -> bool:
    lo, hi = window
    return any(lo <= t <= hi for t in _kf_times(vis))


def _events(vis: dict[str, Any], etype: str) -> list[dict[str, Any]]:
    return [e for e in vis.get("visual_events") or [] if e.get("type") == etype]


def _overlaps(ev: dict[str, Any], lo: float, hi: float) -> bool:
    st = float(ev.get("start", ev.get("t", -1)))
    et = float(ev.get("end", st))
    return st <= hi and et >= lo


def _clean_signature(path: str) -> np.ndarray:
    """Grayscale 256x144 signature with the timestamp badge (top-left) masked out."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    h, w = img.shape
    img[: int(h * 0.16), : int(w * 0.35)] = 0.0
    return cv2.resize(img, (256, 144), interpolation=cv2.INTER_AREA)


def _max_tile_mad(a: np.ndarray, b: np.ndarray, grid: int = 8) -> float:
    """Largest per-tile mean abs diff on a grid x grid layout (local changes are not averaged away)."""
    diff = np.abs(a - b)
    h, w = diff.shape
    th, tw = h // grid, w // grid
    tiles = diff[: th * grid, : tw * grid].reshape(grid, th, grid, tw).mean(axis=(1, 3))
    return float(tiles.max())


def _duplicate_pairs(vis: dict[str, Any], min_sep: float = 5.0, mad_thr: float = 4.0) -> list[tuple[float, float]]:
    kfs = vis.get("keyframes") or []
    sigs = [(float(k["timestamp"]), _clean_signature(k["path"])) for k in kfs]
    pairs = []
    for i in range(len(sigs)):
        for j in range(i + 1, len(sigs)):
            ti, si = sigs[i]
            tj, sj = sigs[j]
            if abs(tj - ti) >= min_sep and _max_tile_mad(si, sj) < mad_thr:
                pairs.append((ti, tj))
    return pairs


def _region_center_in(region: dict[str, Any], bbox: tuple[float, float, float, float]) -> bool:
    b = region.get("bbox") or []
    if len(b) != 4:
        return False
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return bbox[0] <= cx <= bbox[2] and bbox[1] <= cy <= bbox[3]


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def measure(work: Path) -> dict[str, Any]:
    results: dict[str, bool] = {}
    details: dict[str, Any] = {}

    # ---- 60s multi-event fixture -------------------------------------------------
    gt = generate_dynamic_fixture(work / "dynamic.mp4")
    t0 = time.perf_counter()
    vis = run_visual_pipeline(Path(gt["video_path"]), gt["duration"], work / "dyn", gt["cues"])
    details["dynamic_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    details["dynamic_keyframes"] = [
        {"t": float(k["timestamp"]), "reason": k.get("reason")} for k in vis.get("keyframes") or []
    ]

    km = {m["id"]: m["window"] for m in gt["key_moments"]}
    results["C01_scene_cut_frame"] = _has_frame_in(vis, km["KM1_cut_to_editor"])
    results["C02_terminal_mid_output_frame"] = _has_frame_in(vis, km["KM2_terminal_mid_output_deictic"])
    results["C03_terminal_complete_frame"] = _has_frame_in(vis, km["KM3_terminal_output_complete"])
    results["C04_scroll_end_state_frame"] = _has_frame_in(vis, km["KM4_scroll_end_state"])
    results["C05_motion_frame"] = _has_frame_in(vis, km["KM5_motion"])
    details["key_moment_recall"] = round(sum(_has_frame_in(vis, w) for w in km.values()) / len(km), 3)

    terminal_bbox = next(e["bbox"] for e in gt["events"] if e["type"] == "local_change")
    results["C06_change_region_exposed"] = any(
        15.0 <= float(k["timestamp"]) <= 23.0
        and any(_region_center_in(r, terminal_bbox) for r in k.get("change_regions") or [])
        for k in vis.get("keyframes") or []
    )
    results["C07_scroll_event"] = any(_overlaps(e, 25.0, 32.0) for e in _events(vis, "scroll"))
    results["C08_motion_event"] = any(_overlaps(e, 45.0, 50.0) for e in _events(vis, "continuous_motion"))

    dups = _duplicate_pairs(vis)
    details["duplicate_keyframe_pairs"] = dups
    results["C09_revisit_no_duplicate_frame"] = not any(a < 10.0 and 38.0 <= b <= 45.0 for a, b in dups)
    results["C10_revisit_event"] = any(_overlaps(e, 37.0, 41.0) for e in _events(vis, "revisit"))

    anchors = detect_anchors(gt["cues"])
    details["audio_anchors"] = anchors
    results["C11_audio_anchor_deictic"] = any(a.get("type") == "deictic" and 15.0 <= float(a.get("t", -1)) <= 17.5 for a in anchors)
    results["C12_audio_anchor_correction"] = any(a.get("type") == "correction" and 36.0 <= float(a.get("t", -1)) <= 38.0 for a in anchors)
    silent = [e for e in (vis.get("visual_events") or []) + anchors if e.get("type") == "silent_active"]
    results["C13_silent_operation_flagged"] = any(_overlaps(e, 25.0, 32.0) for e in silent)

    # ---- 30 min long video with 12 short transient popups -------------------------
    gl = generate_transient_long_fixture(work / "long.mp4")
    t0 = time.perf_counter()
    vis_long = run_visual_pipeline(Path(gl["video_path"]), gl["duration"], work / "long", None)
    details["long_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    caught = [ev["id"] for ev in gl["events"] if _has_frame_in(vis_long, (ev["start"], ev["end"]))]
    recall = len(caught) / len(gl["events"])
    details["long_transient_recall"] = round(recall, 3)
    details["long_transient_caught_ids"] = caught
    details["long_keyframe_count"] = len(vis_long.get("keyframes") or [])
    results["C14_long_video_transient_recall_ge_0_9"] = recall >= 0.9

    return {"version": VERSION, "results": results, "details": details}


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        report = measure(Path(tmp))

    out_dir = ROOT_DIR / "eval" / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_name = f"synthetic_{VERSION}.json" if "--save-baseline" in sys.argv else "synthetic_latest.json"
    (out_dir / save_name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    regressions, improvements = [], []
    print(f"\nDynamic-vision capability table (v{VERSION})")
    for key, ok in report["results"].items():
        exp = EXPECTED.get(key)
        flag = ""
        if exp is True and not ok:
            regressions.append(key)
            flag = "  <-- REGRESSION"
        elif exp is False and ok:
            improvements.append(key)
            flag = "  <-- NOW PASSING, update EXPECTED"
        print(f"  {'PASS' if ok else 'GAP '}  {key}{flag}")
    d = report["details"]
    print(
        f"\n  key_moment_recall={d['key_moment_recall']}  long_transient_recall={d['long_transient_recall']}"
        f"  dynamic={d['dynamic_elapsed_sec']}s  long={d['long_elapsed_sec']}s"
    )

    if regressions or improvements:
        print(f"\nEXPECTATION MISMATCH  regressions={regressions}  improvements={improvements}")
        return 1
    print("\nDYNAMIC_VISION_BASELINE_MATCHED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
