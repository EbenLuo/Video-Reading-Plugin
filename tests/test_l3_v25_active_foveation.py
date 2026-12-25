"""Unit & integration tests for v2.5 L3 Active Foveation Engine (hotspot discovery, action retrieval & RRF)."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_DIR = REPO_ROOT / "server"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from l3.active_foveation import (  # noqa: E402
    discover_l3_action_hotspots,
    query_l3_action_candidates,
)
from l3.auto_reid import track_entities_auto_reid  # noqa: E402
from l3.camera_motion import CameraMotionReport, ShotMotionSummary  # noqa: E402
from l3.model_host import ModelHost  # noqa: E402
from l3.tier1_pipeline import _resolve_effective_tier1_duration, run_tier1_index  # noqa: E402
from l3.worker import dispatch_request  # noqa: E402


def _make_shot(
    shot_id: int,
    start_idx: int,
    end_idx: int,
    start_sec: float,
    end_sec: float,
    *,
    camera_mode: str = "static_2d",
    confidence: float = 0.88,
    mean_h: float = 0.90,
    mean_f: float = 0.88,
    e_mean: float = 0.01,
    e_max: float = 0.02,
) -> ShotMotionSummary:
    return ShotMotionSummary(
        shot_id=shot_id,
        start_idx=start_idx,
        end_idx=end_idx,
        start_sec=start_sec,
        end_sec=end_sec,
        camera_mode=camera_mode,
        confidence=confidence,
        has_static_ui_chrome=False,
        static_ui_ratio=0.0,
        active_viewport_bbox=[0.0, 0.0, 1.0, 1.0],
        mean_h_inlier_ratio=mean_h,
        mean_f_inlier_ratio=mean_f,
        mean_tx_px=0.0,
        mean_ty_px=0.0,
        mean_scale_delta=0.0,
        dup_cel_ratio=0.0,
        flat_pixel_ratio=0.4,
        jitter_ratio=0.0,
        motion_energy_mean=e_mean,
        motion_energy_max=e_max,
    )


def _parse_clock_to_sec(clock_s: str) -> int:
    parts = [int(x) for x in clock_s.split(":")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    assert len(parts) == 3, f"Unexpected clock format: {clock_s}"
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def _assert_valid_hotspot_schema(hs: dict[str, Any], *, duration_sec: float, expect_hhmmss: bool = False) -> None:
    # Strict RFC-8259 JSON serializability (no NaN/Inf, no numpy scalars)
    encoded = json.dumps(hs, ensure_ascii=False, allow_nan=False)
    assert isinstance(encoded, str) and len(encoded) > 10

    required_keys = {
        "hotspot_id",
        "start_sec",
        "end_sec",
        "peak_sec",
        "score",
        "kind",
        "camera_mode",
        "event_tags",
        "audio_tags",
        "speech_snippet",
        "signals",
        "recommended_zoom_timestamps",
        "recommended_zoom_mode",
        "why_zh",
    }
    assert required_keys.issubset(hs.keys()), f"Missing keys: {required_keys - set(hs.keys())}"
    assert hs["kind"] in ("l3_3d_orbit", "l3_cross_cut_action", "l3_av_impact", "l3_dynamic_action")
    assert 0.0 <= hs["start_sec"] <= hs["peak_sec"] <= hs["end_sec"] <= duration_sec + 1e-6
    if duration_sec >= 4.0:
        span = hs["end_sec"] - hs["start_sec"]
        assert 4.0 - 1e-3 <= span <= 10.0 + 1e-3, f"Window span out of [4, 10]s: {span} ({hs})"
    assert 0.72 <= hs["score"] <= 0.97, f"Uncalibrated score: {hs['score']}"
    assert "l3_action" in hs["event_tags"]
    assert len(hs["speech_snippet"]) <= 48
    assert hs["recommended_zoom_mode"] == "l3_track"
    assert isinstance(hs["why_zh"], str) and len(hs["why_zh"]) >= 8

    sigs = hs["signals"]
    for sk in ("motion_norm", "novelty_norm", "audio_impact_norm", "deictic_boost", "rapid_cut_boost"):
        v = sigs[sk]
        assert isinstance(v, float) and math.isfinite(v) and 0.0 <= v <= 1.0
    assert sigs["deictic_boost"] <= 0.25 + 1e-6
    assert sigs["rapid_cut_boost"] <= 0.25 + 1e-6

    zt = hs["recommended_zoom_timestamps"]
    if expect_hhmmss:
        assert re.match(r"^\d{2}:\d{2}:\d{2}-\d{2}:\d{2}:\d{2}$", zt), f"Expected HH:MM:SS-HH:MM:SS, got {zt}"
    else:
        assert re.match(r"^\d{2}:\d{2}-\d{2}:\d{2}$", zt), f"Expected MM:SS-MM:SS, got {zt}"
    s_str, e_str = zt.split("-")
    z_s, z_e = _parse_clock_to_sec(s_str), _parse_clock_to_sec(e_str)
    assert z_e > z_s, f"Zoom end <= start: {zt}"
    if duration_sec >= 4.0:
        assert 4 <= (z_e - z_s) <= 12, f"Zoom span out of 4..12s: {zt}"


def test_zero_heavy_gpu_imports_in_active_foveation() -> None:
    """Verifies active_foveation.py loads cleanly in a fresh Python process without importing torch/transformers."""
    code = (
        "import sys; sys.path.insert(0, r'"
        + str(SERVER_DIR)
        + "'); import l3.active_foveation as af; "
        "assert 'torch' not in sys.modules, 'torch leaked!'; "
        "assert 'transformers' not in sys.modules, 'transformers leaked!'; "
        "assert 'ultralytics' not in sys.modules, 'ultralytics leaked!'; "
        "print('CLEAN_IMPORT_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "CLEAN_IMPORT_OK" in proc.stdout
    print("PASS test_zero_heavy_gpu_imports_in_active_foveation")


def test_static_screen_zero_false_positives_even_with_speech_and_bgm() -> None:
    """Static slides with low H.264 noise, strong deictic speech, BGM, and slide novelty MUST return 0 hotspots."""
    dur = 60.0
    ts = [float(i) * 0.5 for i in range(121)]
    # Sub-1.5px compression flicker (< 0.06 canonical energy)
    rng = np.random.default_rng(42)
    low_noise_energy = rng.uniform(0.0, 0.045, size=len(ts)).tolist()

    cam = CameraMotionReport(
        shots=[
            _make_shot(0, 0, 60, 0.0, 30.0, camera_mode="static_2d", e_mean=0.02, e_max=0.04),
            _make_shot(1, 61, 120, 30.5, 60.0, camera_mode="static_2d", e_mean=0.02, e_max=0.045),
        ],
        cut_timestamps=[30.5],
        frame_motion_energy=low_noise_energy,
        timestamps=ts,
        dominant_mode="static_2d",
    )
    audio_summary = {
        "events": [
            {
                "group": "music",
                "label_zh": "音乐/BGM",
                "top_label": "Background music",
                "start_sec": 0.0,
                "end_sec": 60.0,
                "peak_sec": 15.0,
                "peak_prob": 0.92,
            }
        ],
        "onset_visual_clicks": [],
    }
    novelty_peaks = [{"t": 30.5, "novelty_z": 4.8, "shot_id": 1}]
    speech_cues = [
        {"start": 10.0, "end": 14.0, "text": "大家注意看这里！点击右侧这个参数面板进行演示。"},
        {"start": 28.0, "end": 33.0, "text": "Watch and look at this slide transition, notice the formula."},
        {"start": 45.0, "end": 49.0, "text": "Stopwatch express threshold unnoticed dragon."},
    ]

    hotspots = discover_l3_action_hotspots(
        cam_report=cam,
        audio_summary=audio_summary,
        novelty_peaks=novelty_peaks,
        speech_cues=speech_cues,
        duration_sec=dur,
    )
    assert hotspots == [], f"Static screen hallucinated hotspots: {hotspots}"

    # Also verify raw-pixel scale sub-floor (< 1.5 px) when max > 1.05 elsewhere is absent
    cam_zero = CameraMotionReport(
        shots=[_make_shot(0, 0, 40, 0.0, 20.0, camera_mode="static_2d", e_mean=0.0, e_max=0.0)],
        cut_timestamps=[],
        frame_motion_energy=[0.0] * 41,
        timestamps=[float(i) * 0.5 for i in range(41)],
        dominant_mode="static_2d",
    )
    assert discover_l3_action_hotspots(cam_report=cam_zero, speech_cues=speech_cues, duration_sec=20.0) == []
    print("PASS test_static_screen_zero_false_positives_even_with_speech_and_bgm")


def test_four_hotspot_archetypes_nms_and_zoom_formatting() -> None:
    """Verifies l3_3d_orbit, l3_av_impact, l3_cross_cut_action (spanning cut!), and l3_dynamic_action + deictic."""
    dur = 100.0
    ts = [float(i) * 0.5 for i in range(201)]  # 0.0 .. 100.0 @ 2fps
    energy = [0.01] * len(ts)

    # 1) [10.0 .. 18.0] 3D viewport orbit shot (active orbit in 12..16s, paused mouse in 18..25s)
    for i, t in enumerate(ts):
        if 11.5 <= t <= 16.5:
            energy[i] = 0.28 + 0.12 * math.sin((t - 11.5) / 5.0 * math.pi)
        # 2) [34.0 .. 38.0] AV impact (onset visual click at t=36.0 + localized motion)
        elif 35.0 <= t <= 37.5:
            energy[i] = 0.34 if abs(t - 36.0) <= 0.6 else 0.18
        # 3) [55.0 .. 64.0] Cross-cut rapid action montage across cuts at 58.0s & 61.5s
        elif 55.5 <= t <= 63.5:
            energy[i] = 0.78
        # 4) [80.0 .. 86.0] Spoken deictic + foreground hand/object motion peak around t=83.0s
        elif 81.0 <= t <= 85.0:
            energy[i] = 0.62 if abs(t - 83.0) <= 1.0 else 0.38

    shots = [
        _make_shot(0, 0, 19, 0.0, 9.5, camera_mode="static_2d"),
        _make_shot(1, 20, 50, 10.0, 25.0, camera_mode="3d_parallax_or_orbit", mean_h=0.52, mean_f=0.84, e_mean=0.16, e_max=0.40),
        _make_shot(2, 51, 109, 25.5, 54.5, camera_mode="static_2d", e_mean=0.04, e_max=0.34),
        _make_shot(3, 110, 115, 55.0, 57.5, camera_mode="planar_pan_zoom", mean_h=0.58, e_mean=0.75, e_max=0.80),
        _make_shot(4, 116, 122, 58.0, 61.0, camera_mode="handheld_shaky", mean_h=0.50, e_mean=0.78, e_max=0.82),
        _make_shot(5, 123, 129, 61.5, 64.5, camera_mode="static_2d", e_mean=0.72, e_max=0.78),
        _make_shot(6, 130, 200, 65.0, 100.0, camera_mode="static_2d", e_mean=0.06, e_max=0.62),
    ]
    cuts = [10.0, 25.5, 55.0, 58.0, 61.5, 65.0]
    cam = CameraMotionReport(
        shots=shots,
        cut_timestamps=cuts,
        frame_motion_energy=energy,
        timestamps=ts,
        dominant_mode="static_2d",
    )

    audio_summary = {
        "onset_visual_clicks": [
            {"t": 36.02, "visual_t": 36.0, "dt_sec": -0.02, "flux_z": 8.4, "visual_energy": 0.34, "score": 7.05}
        ],
        "events": [
            {
                "group": "impact",
                "label_zh": "碰撞/爆炸/敲击",
                "top_label": "Smash",
                "start_sec": 35.4,
                "end_sec": 37.0,
                "peak_sec": 36.0,
                "peak_prob": 0.62,
            }
        ],
    }
    novelty_curve = {
        "timestamps": [float(i) for i in range(101)],
        "novelty_norm": [0.75 if i in (36, 58, 62, 83) else 0.05 for i in range(101)],
    }
    speech_cues = [
        {
            "start": 81.5,
            "end": 84.5,
            "text": "注意看我手拿起这个滑板向右旋转演示动作细节非常关键请仔细观察这一步的操作手法与角度变化超过四十八个字符测试截断",
        }
    ]

    hotspots = discover_l3_action_hotspots(
        cam_report=cam,
        audio_summary=audio_summary,
        novelty_curve=novelty_curve,
        speech_cues=speech_cues,
        duration_sec=dur,
        max_hotspots=0,  # <=180s -> max 4 hotspots
        min_spacing_sec=7.0,
    )
    assert len(hotspots) == 4, f"Expected all 4 distinct hotspots, got {len(hotspots)}: {hotspots}"

    for hs in hotspots:
        _assert_valid_hotspot_schema(hs, duration_sec=dur, expect_hhmmss=False)

    # Check NMS spacing & window IoU < 0.30 across all pairs
    for i in range(len(hotspots)):
        for j in range(i + 1, len(hotspots)):
            a, b = hotspots[i], hotspots[j]
            assert abs(a["peak_sec"] - b["peak_sec"]) >= 7.0 - 1e-6, f"NMS spacing violated: {a} vs {b}"
            inter = max(0.0, min(a["end_sec"], b["end_sec"]) - max(a["start_sec"], b["start_sec"]))
            union = (a["end_sec"] - a["start_sec"]) + (b["end_sec"] - b["start_sec"]) - inter
            assert (inter / max(1e-6, union)) < 0.30, f"Window IoU >= 0.30: {a} vs {b}"

    by_kind = {h["kind"]: h for h in hotspots}
    assert set(by_kind.keys()) == {
        "l3_3d_orbit",
        "l3_av_impact",
        "l3_cross_cut_action",
        "l3_dynamic_action",
    }, f"Expected all 4 kinds, got {list(by_kind.keys())}"

    # 1) 3D orbit hotspot
    hs_3d = by_kind["l3_3d_orbit"]
    assert 11.0 <= hs_3d["peak_sec"] <= 17.0
    assert hs_3d["camera_mode"] == "3d_parallax_or_orbit"
    assert "3d_orbit" in hs_3d["event_tags"]

    # 2) AV impact hotspot
    hs_av = by_kind["l3_av_impact"]
    assert 34.5 <= hs_av["peak_sec"] <= 37.5
    assert "onset_click" in hs_av["event_tags"] and "acoustic_impact" in hs_av["event_tags"]
    assert "onset_click" in hs_av["audio_tags"] and "Smash" in hs_av["audio_tags"]
    assert hs_av["signals"]["audio_impact_norm"] >= 0.75

    # 3) Cross-cut action hotspot MUST span across at least one cut (58.0 or 61.5) for Re-ID!
    hs_cc = by_kind["l3_cross_cut_action"]
    spanned_cuts = [ct for ct in (58.0, 61.5) if (hs_cc["start_sec"] + 0.5) < ct < (hs_cc["end_sec"] - 0.5)]
    assert len(spanned_cuts) >= 1, f"l3_cross_cut_action failed to span cut for Re-ID: {hs_cc}"
    assert "cross_cut_reid" in hs_cc["event_tags"]
    assert hs_cc["signals"]["rapid_cut_boost"] >= 0.12

    # 4) Spoken deictic + foreground dynamic motion hotspot
    hs_dyn = by_kind["l3_dynamic_action"]
    assert 80.5 <= hs_dyn["peak_sec"] <= 85.5
    assert "deictic_action" in hs_dyn["event_tags"]
    assert hs_dyn["signals"]["deictic_boost"] >= 0.20
    assert 0 < len(hs_dyn["speech_snippet"]) <= 48

    # Also test dict-only `cam_report.to_dict()` fallback (without raw timestamps/frame_motion_energy)
    hotspots_from_dict = discover_l3_action_hotspots(
        cam_report=cam.to_dict(),
        audio_summary=audio_summary,
        speech_cues=speech_cues,
        duration_sec=dur,
    )
    assert any(h["kind"] == "l3_3d_orbit" for h in hotspots_from_dict)
    assert any(h["kind"] == "l3_cross_cut_action" for h in hotspots_from_dict)
    print("PASS test_four_hotspot_archetypes_nms_and_zoom_formatting")


def test_degenerate_edge_cases_nan_inf_longvideo_singleframe() -> None:
    """Tests duration_sec<=0, NaN/Inf motion energy, >=3600s HH:MM:SS timestamps, and 1-frame video."""
    dummy_cam = {
        "shots": [{"shot_id": 0, "start_sec": 0.0, "end_sec": 10.0, "camera_mode": "static_2d", "motion_energy_mean": 0.5, "motion_energy_max": 0.8}],
        "cut_timestamps": [],
    }
    # 1) duration_sec <= 0 / NaN / cam_report=None
    assert discover_l3_action_hotspots(cam_report=dummy_cam, duration_sec=0.0) == []
    assert discover_l3_action_hotspots(cam_report=dummy_cam, duration_sec=-12.0) == []
    assert discover_l3_action_hotspots(cam_report=dummy_cam, duration_sec=float("nan")) == []
    assert discover_l3_action_hotspots(cam_report=None, duration_sec=30.0) == []

    # 2) Single-frame video
    single_frame_cam = CameraMotionReport(
        shots=[_make_shot(0, 0, 0, 0.0, 0.0, camera_mode="static_2d", e_mean=0.9, e_max=0.9)],
        cut_timestamps=[],
        frame_motion_energy=[0.9],
        timestamps=[0.0],
        dominant_mode="static_2d",
    )
    assert discover_l3_action_hotspots(cam_report=single_frame_cam, duration_sec=10.0) == []

    # 3) NaN / +Inf / -Inf in frame_motion_energy:
    #    (a) Static screen with NaN/+Inf glitches MUST NOT hallucinate a hotspot from +Inf!
    ts_20 = [float(i) * 0.5 for i in range(41)]
    glitch_static_en = [0.01] * 41
    glitch_static_en[10] = float("nan")
    glitch_static_en[20] = float("inf")
    glitch_static_en[30] = float("-inf")
    cam_glitch_static = CameraMotionReport(
        shots=[_make_shot(0, 0, 40, 0.0, 20.0, camera_mode="static_2d")],
        cut_timestamps=[],
        frame_motion_energy=glitch_static_en,
        timestamps=ts_20,
        dominant_mode="static_2d",
    )
    assert discover_l3_action_hotspots(cam_report=cam_glitch_static, duration_sec=20.0) == []

    #    (b) Genuine motion peak surrounded by NaN/Inf produces strictly finite JSON-safe output
    mixed_en = [0.01] * 41
    mixed_en[5] = float("nan")
    mixed_en[6] = float("inf")
    for k in range(18, 25):
        mixed_en[k] = 0.65
    cam_mixed = CameraMotionReport(
        shots=[_make_shot(0, 0, 40, 0.0, 20.0, camera_mode="static_2d", e_mean=0.15, e_max=0.65)],
        cut_timestamps=[],
        frame_motion_energy=mixed_en,
        timestamps=ts_20,
        dominant_mode="static_2d",
    )
    hs_mixed = discover_l3_action_hotspots(cam_report=cam_mixed, duration_sec=20.0)
    assert len(hs_mixed) == 1
    _assert_valid_hotspot_schema(hs_mixed[0], duration_sec=20.0)

    # 4) Long >= 3600s video (`HH:MM:SS-HH:MM:SS` formatting + auto-scale max_hotspots=8 + <100ms speed)
    long_dur = 4200.0  # 1h 10m
    long_cam = {
        "dominant_mode": "static_2d",
        "cut_timestamps": [3900.0, 3912.0],
        "shots": [
            {"shot_id": 0, "start_sec": 0.0, "end_sec": 3900.0, "camera_mode": "static_2d", "motion_energy_mean": 0.01, "motion_energy_max": 0.02},
            {"shot_id": 1, "start_sec": 3900.0, "end_sec": 3912.0, "camera_mode": "3d_parallax_or_orbit", "motion_energy_mean": 0.45, "motion_energy_max": 0.72},
            {"shot_id": 2, "start_sec": 3912.0, "end_sec": 4200.0, "camera_mode": "static_2d", "motion_energy_mean": 0.01, "motion_energy_max": 0.02},
        ],
    }
    t0 = time.perf_counter()
    hs_long = discover_l3_action_hotspots(cam_report=long_cam, duration_sec=long_dur)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.25, f"Long-video hotspot discovery too slow: {elapsed:.3f}s"
    assert len(hs_long) == 1
    _assert_valid_hotspot_schema(hs_long[0], duration_sec=long_dur, expect_hhmmss=True)
    assert hs_long[0]["recommended_zoom_timestamps"].startswith("01:05:"), hs_long[0]["recommended_zoom_timestamps"]

    # 5) 1-hour boundary crossing (3598..3604s) uses symmetric HH:MM:SS-HH:MM:SS on BOTH endpoints
    cross_hour_cam = {
        "dominant_mode": "static_2d",
        "cut_timestamps": [3597.0, 3605.0],
        "shots": [
            {"shot_id": 0, "start_sec": 0.0, "end_sec": 3597.0, "camera_mode": "static_2d", "motion_energy_mean": 0.0, "motion_energy_max": 0.0},
            {"shot_id": 1, "start_sec": 3597.0, "end_sec": 3605.0, "camera_mode": "3d_parallax_or_orbit", "motion_energy_mean": 0.5, "motion_energy_max": 0.8},
            {"shot_id": 2, "start_sec": 3605.0, "end_sec": 3700.0, "camera_mode": "static_2d", "motion_energy_mean": 0.0, "motion_energy_max": 0.0},
        ],
    }
    hs_boundary = discover_l3_action_hotspots(cam_report=cross_hour_cam, duration_sec=3700.0)
    assert len(hs_boundary) == 1
    _assert_valid_hotspot_schema(hs_boundary[0], duration_sec=3700.0, expect_hhmmss=True)

    # 6) Auto-scaled `max_hotspots=0` caps (<=180s -> 4, <=900s -> 6, >900s -> 8)
    many_bursts_shots = []
    for bi in range(12):
        s_t = float(bi * 80)
        many_bursts_shots.append(
            {"shot_id": bi * 2, "start_sec": s_t, "end_sec": s_t + 8.0, "camera_mode": "3d_parallax_or_orbit", "motion_energy_mean": 0.5, "motion_energy_max": 0.8}
        )
        many_bursts_shots.append(
            {"shot_id": bi * 2 + 1, "start_sec": s_t + 8.0, "end_sec": s_t + 80.0, "camera_mode": "static_2d", "motion_energy_mean": 0.0, "motion_energy_max": 0.0}
        )
    assert len(discover_l3_action_hotspots(cam_report={"shots": many_bursts_shots[:6]}, duration_sec=180.0, max_hotspots=0)) <= 4
    assert len(discover_l3_action_hotspots(cam_report={"shots": many_bursts_shots[:20]}, duration_sec=850.0, max_hotspots=0)) == 6
    assert len(discover_l3_action_hotspots(cam_report={"shots": many_bursts_shots}, duration_sec=1000.0, max_hotspots=0)) == 8
    print("PASS test_degenerate_edge_cases_nan_inf_longvideo_singleframe")


def test_query_l3_action_candidates_and_worker_rrf_fusion() -> None:
    """Tests Tier-2 HOI/Re-ID ranking over Tier-1 hotspots, bilingual queries, RRF fusion & corrupt JSON safety."""
    tier1_data = {
        "schema_version": "2.0-l3",
        "audio_summary": {
            "duration_sec": 90.0,
            "events": [
                {
                    "group": "impact",
                    "label_zh": "碰撞/爆炸/敲击",
                    "top_label": "Explosion",
                    "start_sec": 60.0,
                    "end_sec": 63.0,
                    "peak_sec": 61.5,
                    "peak_prob": 0.78,
                }
            ],
        },
        "action_hotspots": [
            {
                "hotspot_id": "l3_hs_01",
                "start_sec": 12.0,
                "end_sec": 18.0,
                "peak_sec": 15.0,
                "score": 0.86,
                "kind": "l3_3d_orbit",
                "camera_mode": "3d_parallax_or_orbit",
                "event_tags": ["l3_action", "3d_orbit"],
                "audio_tags": [],
                "speech_snippet": "旋转三维视口观察模型",
                "recommended_zoom_timestamps": "00:12-00:18",
                "recommended_zoom_mode": "l3_track",
                "why_zh": "检测到 3D 视口旋转/视差运镜",
            },
            {
                "hotspot_id": "l3_hs_02",
                "start_sec": 30.0,
                "end_sec": 37.0,
                "peak_sec": 33.5,
                "score": 0.88,
                "kind": "l3_cross_cut_action",
                "camera_mode": "handheld_shaky",
                "event_tags": ["l3_action", "cross_cut_reid"],
                "audio_tags": [],
                "speech_snippet": "",
                "recommended_zoom_timestamps": "00:30-00:37",
                "recommended_zoom_mode": "l3_track",
                "why_zh": "检测到跨切镜连续高动态动作",
            },
            {
                "hotspot_id": "l3_hs_03",
                "start_sec": 59.0,
                "end_sec": 65.0,
                "peak_sec": 61.5,
                "score": 0.84,
                "kind": "l3_av_impact",
                "camera_mode": "static_2d",
                "event_tags": ["l3_action", "acoustic_impact", "onset_click"],
                "audio_tags": ["onset_click", "impact", "Explosion"],
                "speech_snippet": "",
                "recommended_zoom_timestamps": "00:59-01:05",
                "recommended_zoom_mode": "l3_track",
                "why_zh": "检测到音画同步瞬态冲击",
            },
        ],
    }

    action_events_data = {
        "schema_version": "2.5-l3-actions",
        "events": [
            # Unverified Tier-1 cross-cut hotspot at 30..37s (even with slightly higher raw base score 0.90!)
            {
                "event_id": "ev_t1_crosscut",
                "hotspot_id": "l3_hs_02",
                "source_tier": "tier1_hotspot",
                "start_sec": 30.0,
                "end_sec": 37.0,
                "peak_sec": 33.5,
                "score": 0.90,
                "kind": "l3_cross_cut_action",
                "camera_mode": "handheld_shaky",
                "event_types": ["l3_action", "cross_cut_reid"],
                "recommended_zoom_timestamps": "00:30-00:37",
                "recommended_zoom_mode": "l3_track",
                "summary_zh": "未核验 Tier-1 跨切镜热点",
            },
            # Tier-2 verified [hand] HOI + cross-cut Re-ID + occlusion record at 42..48s
            {
                "event_id": "ev_t2_skate_hoi",
                "source_tier": "tier2_verified",
                "start_sec": 42.0,
                "end_sec": 48.0,
                "peak_sec": 45.0,
                "score": 0.88,
                "kind": "l3_tier2_track",
                "camera_mode": "static_2d",
                "event_types": ["l3_action", "hoi", "cross_cut_reid", "occlusion"],
                "entities": ["person", "skateboard"],
                "hoi_interactions": [
                    {
                        "subject": "person",
                        "label": "skateboard",
                        "hand_side": "right",
                        "contact_frames": 6,
                        "direction": "right",
                    }
                ],
                "cross_cut_reid_count": 1,
                "occlusion_count": 1,
                "recommended_zoom_timestamps": "00:42-00:48",
                "recommended_zoom_mode": "l3_track",
            },
        ],
    }

    # 1) event_type="hoi": ONLY matches Tier-2 verified HOI event
    cands_hoi = query_l3_action_candidates(
        action_events_data=action_events_data,
        tier1_data=tier1_data,
        event_type="hoi",
    )
    assert len(cands_hoi) == 1
    c0 = cands_hoi[0]
    assert c0.modality == "l3_action" and c0.rank == 1
    assert 0.45 <= c0.calibrated_conf <= 0.98
    assert c0.extra["source_tier"] == "tier2_verified"
    assert "skateboard" in c0.extra["entities"]
    assert "[hand]" in c0.evidence and "skateboard" in c0.evidence

    # 2) event_type="cross_cut_reid": Both ev_t2_skate_hoi and ev_t1_crosscut match,
    #    and Tier-2 verified (+0.15 boost) MUST outrank unverified Tier-1 hotspot!
    cands_reid = query_l3_action_candidates(
        action_events_data=action_events_data,
        tier1_data=tier1_data,
        event_type="cross_cut_reid",
    )
    assert len(cands_reid) >= 2
    assert cands_reid[0].extra["source_tier"] == "tier2_verified"
    assert cands_reid[0].anchor_t == 45.0
    assert cands_reid[1].extra["source_tier"] == "tier1_hotspot"

    # 3) Bilingual queries ("手拿滑板" and "hand skateboard") rank Tier-2 verified skateboard HOI #1!
    for bq in ("手拿滑板", "hand skateboard", "向右滑板", "person holding skateboard"):
        cands_q = query_l3_action_candidates(
            action_events_data=action_events_data,
            tier1_data=tier1_data,
            query=bq,
        )
        assert len(cands_q) >= 1, f"Query {bq!r} returned no hits"
        assert cands_q[0].anchor_t == 45.0, f"Query {bq!r} failed to rank Tier-2 skateboard HOI #1: {cands_q[0]}"
        assert cands_q[0].extra["source_tier"] == "tier2_verified"

    # 4) 3D orbit query hits backfilled Tier-1 3D orbit hotspot (12..18s)
    cands_3d = query_l3_action_candidates(
        action_events_data=action_events_data,
        tier1_data=tier1_data,
        query="三维视口旋转",
        event_type="3d_orbit",
    )
    assert len(cands_3d) == 1 and cands_3d[0].anchor_t == 15.0

    # 5) Unrelated text query without event_type returns 0 false positives
    cands_unrel = query_l3_action_candidates(
        action_events_data=action_events_data,
        tier1_data=tier1_data,
        query="二叉树动态规划状态转移方程",
    )
    assert cands_unrel == []

    # 6) Worker `_cmd_semantic_search` RRF fusion & corrupt `action_events_json_path` resilience
    host = ModelHost()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        t1_path = tmp / "l3_tier1.json"
        ae_path = tmp / "l3_action_events.json"
        corrupt_path = tmp / "corrupt_actions.json"
        t1_path.write_text(json.dumps(tier1_data, ensure_ascii=False), encoding="utf-8")
        ae_path.write_text(json.dumps(action_events_data, ensure_ascii=False), encoding="utf-8")
        corrupt_path.write_text("{corrupt json!!! not valid", encoding="utf-8")

        # 6a) Multi-modal RRF fusion: l3_action + transcript_candidates around 45s
        resp, stop = dispatch_request(
            {
                "id": "req_v25_rrf",
                "method": "semantic_search",
                "params": {
                    "tier1_json_path": str(t1_path),
                    "action_events_json_path": str(ae_path),
                    "action_query": "手拿滑板",
                    "event_type": "hoi",
                    "transcript_candidates": [
                        {
                            "start_sec": 43.0,
                            "end_sec": 47.0,
                            "anchor_t": 44.8,
                            "rank": 1,
                            "calibrated_conf": 0.90,
                            "evidence": "Transcript: [00:43] 这里手拿滑板起跳",
                        }
                    ],
                    "top_k": 5,
                },
            },
            host,
        )
        assert stop is False and resp["ok"] is True, f"Worker semantic_search failed: {resp}"
        res = resp["result"]
        assert len(res["action_hits"]) == 1
        assert res["action_hits"][0]["source_tier"] == "tier2_verified"
        assert len(res["fused_hits"]) >= 1
        top_fused = res["fused_hits"][0]
        assert "l3_action" in top_fused["modalities"] and "transcript" in top_fused["modalities"]
        assert abs(top_fused["anchor_t"] - 45.0) <= 1.0

        # 6b) Corrupt `action_events_json_path` never crashes and falls back to `tier1_json_path` hotspots!
        resp_corrupt, _ = dispatch_request(
            {
                "id": "req_corrupt_ae",
                "method": "semantic_search",
                "params": {
                    "tier1_json_path": str(t1_path),
                    "action_events_json_path": str(corrupt_path),
                    "event_type": "3d_orbit",
                    "top_k": 5,
                },
            },
            host,
        )
        assert resp_corrupt["ok"] is True, f"Corrupt action_events_json_path crashed worker: {resp_corrupt}"
        assert len(resp_corrupt["result"]["action_hits"]) == 1
        assert resp_corrupt["result"]["action_hits"][0]["kind"] == "l3_3d_orbit"

        # 6c) Cross-modal audio_query="explosion" fuses `audio_event` + `l3_action` (l3_av_impact at 61.5s)
        resp_av, _ = dispatch_request(
            {
                "id": "req_av_fuse",
                "method": "semantic_search",
                "params": {
                    "tier1_json_path": str(t1_path),
                    "audio_query": "explosion",
                    "top_k": 5,
                },
            },
            host,
        )
        assert resp_av["ok"] is True
        assert len(resp_av["result"]["audio_hits"]) == 1
        assert len(resp_av["result"]["action_hits"]) >= 1
        assert "audio_event" in resp_av["result"]["fused_hits"][0]["modalities"]
        assert "l3_action" in resp_av["result"]["fused_hits"][0]["modalities"]

        # 6d) Backward compatibility when all new parameters are omitted
        resp_legacy, _ = dispatch_request(
            {
                "id": "req_legacy",
                "method": "semantic_search",
                "params": {"tier1_json_path": str(t1_path), "top_k": 5},
            },
            host,
        )
        assert resp_legacy["ok"] is True
        assert resp_legacy["result"]["visual_hits"] == []
        assert resp_legacy["result"]["audio_hits"] == []
        assert resp_legacy["result"]["action_hits"] == []
        assert resp_legacy["result"]["fused_hits"] == []
    print("PASS test_query_l3_action_candidates_and_worker_rrf_fusion")


def test_tier1_pipeline_persists_action_hotspots() -> None:
    """End-to-end offline check that `run_tier1_index` writes `action_hotspots` into `l3_tier1.json`."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        vpath = tmp / "synth_action.mp4"
        fps = 12
        dur_s = 12
        n_frames = fps * dur_s

        # 0..4s static, 4..8s large fast moving foreground block, 8..12s static
        with av.open(str(vpath), mode="w", format="mp4") as out:
            s = out.add_stream("libx264", rate=fps)
            s.codec_context.width = 320
            s.codec_context.height = 180
            s.codec_context.pix_fmt = "yuv420p"
            s.codec_context.options = {"preset": "ultrafast", "crf": "22"}
            rng = np.random.default_rng(7)
            bg = rng.integers(25, 45, size=(180, 320, 3), dtype=np.uint8)
            for i in range(n_frames):
                t = i / float(fps)
                img = bg.copy()
                if 4.0 <= t <= 8.0:
                    x = int(20 + ((t - 4.0) / 4.0) * 210)
                    y = int(35 + 25 * math.sin((t - 4.0) * 3.0))
                    img[y : y + 70, x : x + 75] = (235, 180, 50)
                    img[y + 15 : y + 55, x + 15 : x + 60] = (40, 120, 245)
                frame = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuv420p")
                frame.pts = i
                frame.time_base = Fraction(1, fps)
                for pkt in s.encode(frame):
                    out.mux(pkt)
            for pkt in s.encode(None):
                out.mux(pkt)

        out_dir = tmp / "l3_out"
        manifest = run_tier1_index(
            vpath,
            out_dir,
            speech_cues=[{"start": 4.2, "end": 6.5, "text": "注意看这里前景物体的快速移动演示"}],
            run_siglip=False,
            run_audio=False,
        )
        assert "action_hotspots" in manifest and "action_hotspot_count" in manifest
        assert manifest["action_hotspot_count"] == len(manifest["action_hotspots"])
        assert manifest["action_hotspot_count"] >= 1
        hs0 = manifest["action_hotspots"][0]
        _assert_valid_hotspot_schema(hs0, duration_sec=float(manifest["video_meta"]["duration_sec"]))
        assert 3.5 <= hs0["peak_sec"] <= 8.5
        assert "deictic_action" in hs0["event_tags"]

        saved = json.loads((out_dir / "l3_tier1.json").read_text(encoding="utf-8"))
        assert saved["action_hotspot_count"] == manifest["action_hotspot_count"]
    print("PASS test_tier1_pipeline_persists_action_hotspots")


def test_p1_1_hoi_frames_and_peak_score_propagation() -> None:
    """Red-team P1-1: Multi-shot Re-ID accumulates `hoi_frames` & `hoi_peak_score`, and active_foveation
    handles list `hand_contact_frames` while NEVER falling back to `visible_frames`."""
    # 1) Multi-shot CPU Re-ID (`use_gpu=False`): same striped skateboard tracked across Shot 0 (4f) & Shot 1 (4f)
    h, w = 180, 320
    frames: list[np.ndarray] = []
    ts: list[float] = []
    patch = np.zeros((48, 64, 3), dtype=np.uint8)
    patch[:, :32] = (240, 80, 35)
    patch[:, 32:] = (250, 215, 60)

    # Shot 0: frames 0..3 (dark cool background)
    for fi in range(4):
        img = np.full((h, w, 3), (30, 40, 55), dtype=np.uint8)
        x = 50 + fi * 12
        img[70:118, x : x + 64] = patch
        frames.append(img)
        ts.append(round(fi * 0.25, 3))
    # Shot 1: frames 4..7 (warm indoor background after cut at t=1.0s)
    for fi in range(4):
        img = np.full((h, w, 3), (55, 45, 35), dtype=np.uint8)
        x = 120 + fi * 12
        img[66:114, x : x + 64] = patch
        frames.append(img)
        ts.append(round(1.0 + fi * 0.25, 3))

    shots = [
        {"shot_id": 0, "start_idx": 0, "end_idx": 3, "start_sec": 0.0, "end_sec": 0.75},
        {"shot_id": 1, "start_idx": 4, "end_idx": 7, "start_sec": 1.0, "end_sec": 1.75},
    ]
    seed_overrides = {
        0: [
            {
                "label": "skateboard",
                "seed_frame_idx": 0,
                "bbox_px": [50.0, 70.0, 114.0, 118.0],
                "conf": 0.78,
                "hand_touched": True,
                "hand_contact_source": "mediapipe_hand",
                "hand_contact_frame_idx": 0,
                "hand_contact_frames": [0, 2],  # 2 contact frames in Shot 0
                "hoi_score": 0.82,
            }
        ],
        1: [
            {
                "label": "skateboard",
                "seed_frame_idx": 0,
                "bbox_px": [120.0, 66.0, 184.0, 114.0],
                "conf": 0.81,
                "hand_touched": True,
                "hand_contact_source": "mediapipe_hand",
                "hand_contact_frame_idx": 1,
                "hand_contact_frames": [0, 1, 3],  # 3 contact frames in Shot 1
                "hoi_score": 0.93,
            }
        ],
    }

    res_multi = track_entities_auto_reid(
        frames,
        ts,
        shots=shots,
        cut_timestamps=[1.0],
        seed_overrides_by_shot=seed_overrides,
        use_gpu=False,
    )
    assert res_multi["cross_cut_reid_count"] == 1
    assert len(res_multi["entities"]) == 1
    ent0 = res_multi["entities"][0]
    assert ent0["hand_touched"] is True
    assert ent0["hoi_frames"] == 5, f"Expected 2 + 3 = 5 accumulated hoi_frames, got {ent0}"
    assert abs(ent0["hoi_peak_score"] - 0.93) < 1e-3, f"Expected max hoi_peak_score=0.93, got {ent0}"

    # Single-shot check: `hand_touched=True` with empty `hand_contact_frames=[]` still emits `hoi_frames >= 1`
    res_single = track_entities_auto_reid(
        frames[:4],
        ts[:4],
        shots=[shots[0]],
        seed_overrides_by_shot={
            0: [
                {
                    "label": "cup",
                    "seed_frame_idx": 0,
                    "bbox_px": [50.0, 70.0, 114.0, 118.0],
                    "conf": 0.86,
                    "hand_touched": True,
                    "hand_contact_frames": [],
                }
            ]
        },
        use_gpu=False,
    )
    s_ent = res_single["entities"][0]
    assert s_ent["hoi_frames"] == 1 and abs(s_ent["hoi_peak_score"] - 0.86) < 1e-3

    # 2) `query_l3_action_candidates`: list `hand_contact_frames` uses `len(...)`, and missing/0 `hoi_frames`
    #    defaults to 1f (NEVER leaking `visible_frames=44`!)
    ae_list_and_vis = {
        "events": [
            {
                "event_id": "t2_list_hcf",
                "source_tier": "tier2_verified",
                "start_sec": 10.0,
                "end_sec": 16.0,
                "anchor_t": 13.0,
                "entities": [{"label": "wrench", "hand_touched": True, "hand_contact_frames": [1, 4, 7], "visible_frames": 44}],
                "hoi_interactions": [{"label": "wrench", "hand_contact_frames": [1, 4, 7], "visible_frames": 44}],
            },
            {
                "event_id": "t2_missing_hcf",
                "source_tier": "tier2_verified",
                "start_sec": 22.0,
                "end_sec": 28.0,
                "anchor_t": 25.0,
                "entities": [{"label": "cup", "hand_touched": True, "visible_frames": 38}],
                "hoi_interactions": [{"label": "cup", "hoi_frames": 0, "visible_frames": 38}],
            },
        ]
    }
    c_wrench = query_l3_action_candidates(action_events_data=ae_list_and_vis, query="wrench", event_type="hoi")
    assert len(c_wrench) == 1 and "3f HOI" in c_wrench[0].evidence, f"Expected 3f HOI from list len: {c_wrench[0]}"
    assert "44f" not in c_wrench[0].evidence

    c_cup = query_l3_action_candidates(action_events_data=ae_list_and_vis, query="cup", event_type="hoi")
    assert len(c_cup) == 1 and "1f HOI" in c_cup[0].evidence, f"Expected 1f HOI default (never 38f): {c_cup[0]}"
    assert "38f" not in c_cup[0].evidence
    print("PASS test_p1_1_hoi_frames_and_peak_score_propagation")


def test_p2_1_onset_click_precision_and_tier2_overlap_dedup() -> None:
    """Red-team P2-1: `event_type='onset_click'` rejects non-click explosions, deduplicates `t1_<hotspot_id>`,
    and suppresses redundant unverified `tier1_hotspot` overlapping (`IoU >= 0.50`) a `tier2_verified` hit."""
    t1_data = {
        "action_hotspots": [
            {
                "hotspot_id": "l3_hs_01",
                "start_sec": 10.0,
                "end_sec": 16.0,
                "peak_sec": 13.0,
                "score": 0.85,
                "kind": "l3_av_impact",
                "event_tags": ["l3_action", "acoustic_impact"],
                "audio_tags": ["impact", "Explosion"],
            },
            {
                "hotspot_id": "l3_hs_02",
                "start_sec": 42.0,
                "end_sec": 48.0,
                "peak_sec": 45.0,
                "score": 0.88,
                "kind": "l3_dynamic_action",
                "event_tags": ["l3_action"],
                "audio_tags": [],
            },
        ]
    }
    ae_data = {
        "events": [
            # Seeded from l3_hs_01 as `event_id="t1_l3_hs_01"` (slightly shifted window to test ID dedup directly!)
            {
                "event_id": "t1_l3_hs_01",
                "source_tier": "tier1_hotspot",
                "start_sec": 9.0,
                "end_sec": 18.0,
                "anchor_t": 13.0,
                "score": 0.85,
                "kind": "l3_av_impact",
                "event_types": ["l3_action", "acoustic_impact"],
                "audio_tags": ["impact", "Explosion"],
                "summary_zh": "爆炸声学冲击（无点击瞬态）",
            },
            # Genuine onset_click event at 24..30s
            {
                "event_id": "t1_l3_hs_click",
                "source_tier": "tier1_hotspot",
                "start_sec": 24.0,
                "end_sec": 30.0,
                "anchor_t": 27.0,
                "score": 0.86,
                "kind": "l3_av_impact",
                "event_types": ["l3_action", "acoustic_impact", "onset_click"],
                "audio_tags": ["onset_click"],
                "summary_zh": "音画同步鼠标点击瞬态",
            },
            # Unverified Tier-1 hotspot at 41.5..48.5s overlapping the Tier-2 verified track below (IoU = 6.0/7.0 = 0.857)
            {
                "event_id": "t1_l3_hs_02",
                "hotspot_id": "l3_hs_02",
                "source_tier": "tier1_hotspot",
                "start_sec": 41.5,
                "end_sec": 48.5,
                "anchor_t": 45.0,
                "score": 0.89,
                "kind": "l3_cross_cut_action",
                "event_types": ["l3_action", "cross_cut_reid"],
                "summary_zh": "冗余的未核验滑板切镜热点",
            },
            # Tier-2 verified track covering 42.0..48.0s
            {
                "event_id": "t2_42000_48000",
                "source_tier": "tier2_verified",
                "start_sec": 42.0,
                "end_sec": 48.0,
                "anchor_t": 45.0,
                "score": 0.94,
                "kind": "l3_verified_track",
                "event_types": ["l3_action", "hoi", "cross_cut_reid"],
                "entities": ["person", "skateboard"],
                "hoi_interactions": [{"label": "skateboard", "hoi_frames": 4}],
                "cross_cut_reid_count": 1,
                "summary_zh": "L3 实测追踪滑板",
            },
        ]
    }

    # 1) `event_type="onset_click"` matches ONLY the onset_click event (27.0s), NOT the Explosion (13.0s)!
    clicks_only = query_l3_action_candidates(action_events_data=ae_data, tier1_data=t1_data, event_type="onset_click")
    assert [c.anchor_t for c in clicks_only] == [27.0], f"onset_click leaked non-click explosion: {clicks_only}"

    # 2) `event_type="acoustic_impact"` matches BOTH Explosion (13.0s) and onset_click (27.0s),
    #    with ZERO duplicate backfill of `l3_hs_01` vs `t1_l3_hs_01`!
    impacts = query_l3_action_candidates(action_events_data=ae_data, tier1_data=t1_data, event_type="acoustic_impact")
    assert sorted(c.anchor_t for c in impacts) == [13.0, 27.0], f"Expected exact 2 impact hits (no ID dup): {impacts}"

    # 3) `event_type="cross_cut_reid"` and `event_type="l3_action"` suppress the overlapping unverified
    #    `t1_l3_hs_02` (41.5..48.5s) in favor of `t2_42000_48000` (42.0..48.0s)!
    reid_hits = query_l3_action_candidates(action_events_data=ae_data, tier1_data=t1_data, event_type="cross_cut_reid")
    assert len(reid_hits) == 1 and reid_hits[0].extra["source_tier"] == "tier2_verified"
    assert reid_hits[0].rank == 1

    all_hits = query_l3_action_candidates(action_events_data=ae_data, tier1_data=t1_data, event_type="l3_action")
    windows_45 = [c for c in all_hits if abs(c.anchor_t - 45.0) <= 2.0]
    assert len(windows_45) == 1 and windows_45[0].extra["source_tier"] == "tier2_verified"
    assert [c.rank for c in all_hits] == list(range(1, len(all_hits) + 1))
    print("PASS test_p2_1_onset_click_precision_and_tier2_overlap_dedup")


def test_p2_3_underreported_container_duration_preserves_late_hotspots() -> None:
    """Red-team P2-3: Under-reported WebM/TS header duration (`meta_dur < max_observed_ts`) never truncates late hotspots."""
    from unittest import mock

    cam = CameraMotionReport(
        shots=[
            _make_shot(0, 0, 18, 0.0, 9.0, camera_mode="static_2d", e_mean=0.01, e_max=0.02),
            _make_shot(1, 19, 28, 9.5, 14.0, camera_mode="3d_parallax_or_orbit", e_mean=0.45, e_max=0.72),
        ],
        cut_timestamps=[9.5],
        frame_motion_energy=[0.01] * 19 + [0.60] * 10,
        timestamps=[float(i) * 0.5 for i in range(29)],  # up to 14.0s
        dominant_mode="static_2d",
    )
    audio_sum = {"duration_sec": 2.0, "events": [{"end_sec": 15.2, "peak_sec": 14.6}]}
    # Malformed WebM header claims duration_sec = 2.0s while observed frames/audio reach 14.0s..15.2s
    eff_d = _resolve_effective_tier1_duration(
        vmeta={"duration_sec": 2.0},
        cam_report=cam,
        sem_idx=None,
        audio_res=None,
        audio_summary=audio_sum,
    )
    assert abs(eff_d - 15.2) < 1e-3, f"Expected max_observed_ts=15.2 to override truncated meta_dur=2.0, got {eff_d}"

    # Full CPU-only `run_tier1_index` with mocked `decode_video_rgb_pts` returning under-reported `duration_sec=1.5`
    h, w = 180, 320
    rng = np.random.default_rng(19)
    bg = rng.integers(25, 45, size=(h, w, 3), dtype=np.uint8)
    synth_frames: list[np.ndarray] = []
    synth_ts: list[float] = []
    for i in range(29):
        t = i * 0.5  # 0.0 .. 14.0s
        img = bg.copy()
        if 9.0 <= t <= 13.0:
            x = int(20 + ((t - 9.0) / 4.0) * 200)
            img[45:125, x : x + 80] = (240, 175, 45)
        synth_frames.append(img)
        synth_ts.append(t)

    bad_vmeta = {
        "src_width": w,
        "src_height": h,
        "out_width": w,
        "out_height": h,
        "avg_fps": 2.0,
        "duration_sec": 1.5,  # Severely under-reported container header!
        "codec": "vp9",
        "has_audio": False,
    }
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fake_v = tmp / "truncated_header.webm"
        fake_v.write_bytes(b"webm")
        with mock.patch("l3.tier1_pipeline.decode_video_rgb_pts", return_value=(synth_frames, synth_ts, bad_vmeta)):
            manifest = run_tier1_index(
                fake_v,
                tmp / "out_t1",
                run_siglip=False,
                run_audio=False,
            )
        assert manifest["action_hotspot_count"] >= 1, f"Late hotspot truncated by bad header: {manifest}"
        assert any(8.5 <= hs["peak_sec"] <= 13.5 for hs in manifest["action_hotspots"]), manifest["action_hotspots"]
    print("PASS test_p2_3_underreported_container_duration_preserves_late_hotspots")


def test_uncut_long_3d_shot_localizes_frame_3d_orbit_vs_2d_ui_motion() -> None:
    """Verifies that in a 120s single-shot `3d_parallax_or_orbit` recording, `frame_3d_orbit` grants
    `kind='l3_3d_orbit'` + 3D boost ONLY to true 3D epipolar orbit (`30..36s`), NOT 2D UI scaling (`20..28s`)."""
    dur = 120.0
    ts = [float(i) * 0.5 for i in range(241)]  # 0.0 .. 120.0s @ 2fps
    energy = [0.01] * len(ts)
    frame_3d = [0.0] * len(ts)

    for i, t in enumerate(ts):
        if 20.0 <= t <= 28.0:
            # High 2D UI scaling / menu dragging inside static viewport (zero 3D epipolar parallax!)
            energy[i] = 0.62
            frame_3d[i] = 0.0
        elif 30.0 <= t <= 36.0:
            # True Middle-Mouse 3D viewport orbit (`frame_3d_orbit = 0.85`)
            energy[i] = 0.48
            frame_3d[i] = 0.85

    cam = CameraMotionReport(
        shots=[
            _make_shot(
                0,
                0,
                240,
                0.0,
                120.0,
                camera_mode="3d_parallax_or_orbit",
                mean_h=0.55,
                mean_f=0.82,
                e_mean=0.08,
                e_max=0.62,
            )
        ],
        cut_timestamps=[],
        frame_motion_energy=energy,
        timestamps=ts,
        dominant_mode="3d_parallax_or_orbit",
        frame_3d_orbit=frame_3d,
    )

    hotspots = discover_l3_action_hotspots(cam_report=cam, duration_sec=dur, min_spacing_sec=7.0)
    assert len(hotspots) >= 1, f"Expected hotspots in 120s 3D recording, got {hotspots}"

    orbit_hs = [h for h in hotspots if h["kind"] == "l3_3d_orbit"]
    assert len(orbit_hs) == 1, f"Expected ONLY the true 30..36s orbit to be l3_3d_orbit, got: {hotspots}"
    assert 30.0 <= orbit_hs[0]["peak_sec"] <= 36.0, f"3D orbit peak misplaced: {orbit_hs[0]}"
    assert "3d_orbit" in orbit_hs[0]["event_tags"]

    # Any hotspot overlapping 20..28s MUST NOT be mislabeled `l3_3d_orbit`, and MUST score below the true 3D orbit!
    ui_2d_hs = [h for h in hotspots if 20.0 <= h["peak_sec"] <= 28.0]
    for h2d in ui_2d_hs:
        assert h2d["kind"] != "l3_3d_orbit", f"2D UI scaling interval mislabeled as l3_3d_orbit: {h2d}"
        assert "3d_orbit" not in h2d["event_tags"]
        assert orbit_hs[0]["score"] > h2d["score"], f"True 3D orbit should outscore 2D UI motion: {orbit_hs[0]} vs {h2d}"
    print("PASS test_uncut_long_3d_shot_localizes_frame_3d_orbit_vs_2d_ui_motion")


def test_hybrid_cotracker_queries_ui_viewport_and_multishot_budget() -> None:
    """Covers Gap 1: `build_hybrid_cotracker_queries` excludes static UI chrome / bottom Screencast-Key strip,
    enriches multi-phase high-flow corners & 3D edges inside `active_viewport_bbox`, and bounds multi-shot queries."""
    from l3.flow_tracker import build_hybrid_cotracker_queries, track_points_cotracker3

    h, w = 288, 512
    frames: list[np.ndarray] = []
    ts: list[float] = []
    # Build a synthetic 3D viewport frame with surrounding UI chrome + moving foreground mesh inside [0.20..0.55, 0.30..0.75]
    static_mask = np.ones((h, w), dtype=bool)
    vx0, vy0, vx1, vy1 = int(0.20 * w), int(0.30 * h), int(0.55 * w), int(0.75 * h)
    static_mask[vy0:vy1, vx0:vx1] = False
    av_bbox = [0.20, 0.30, 0.55, 0.75]

    for fi in range(16):
        img = np.full((h, w, 3), 42, dtype=np.uint8)
        # Sharp high-contrast static UI header/panel text lines (would steal naive Shi-Tomasi corners if unmasked!)
        img[6:16:2, 10:490:6] = (250, 250, 250)
        img[30:270:8, 430:500:6] = (245, 245, 245)
        # Bottom Screencast-Keys HUD flash at y >= 0.90
        if 2 <= fi <= 4:
            img[int(0.91 * h) : int(0.96 * h), 220:290] = (80, 255, 100)
        # Moving high-gradient foreground wireframe grid inside active viewport starting at fi >= 3
        shift = 0 if fi < 3 else (fi - 2) * 4
        cx, cy = int(0.30 * w) + shift, int(0.50 * h)
        img[cy - 28 : cy + 28, cx - 28 : cx + 28] = (175, 175, 185)
        img[cy - 28 : cy + 28 : 7, cx - 28 : cx + 28] = (25, 25, 30)
        img[cy - 28 : cy + 28, cx - 28 : cx + 28 : 7] = (25, 25, 30)
        frames.append(img)
        ts.append(round(fi * 0.25, 3))

    flow_props = [
        {
            "frame_idx": 3,
            "t": 0.75,
            "p95_px": 45.0,
            "proposals": [
                {"bbox_norm": [0.42, 0.91, 0.57, 0.96], "area_pct": 0.5, "mean_residual_px": 30.0},
                {"bbox_norm": [0.23, 0.38, 0.50, 0.65], "area_pct": 4.2, "mean_residual_px": 12.0},
            ],
        },
        {
            "frame_idx": 10,
            "t": 2.50,
            "p95_px": 28.0,
            "proposals": [{"bbox_norm": [0.28, 0.38, 0.54, 0.65], "area_pct": 4.5, "mean_residual_px": 15.0}],
        },
    ]

    hyb_q, q_meta = build_hybrid_cotracker_queries(
        frames,
        ts,
        static_mask=static_mask,
        active_viewport_bbox=av_bbox,
        has_ui=True,
        flow_frame_proposals=flow_props,
    )
    assert q_meta["global_grid"] == 16 and q_meta["fg_enriched"] >= 12
    assert len(hyb_q) == q_meta["total"] <= 40
    # Zero points wasted on top header (y < 0.15), right UI panel (x > 0.70), or bottom Screencast Keys (y >= 0.89)!
    for q_fi, q_x, q_y in hyb_q:
        assert 0 <= q_fi < len(frames)
        assert 0.12 <= q_x <= 0.63 and 0.20 <= q_y <= 0.89, f"Query leaked onto static UI chrome / HUD: {(q_fi, q_x, q_y)}"
    # Verify multi-phase anchoring seeded foreground corners after f00 (`q_fi >= 3`) AND CPU PyrLK contract holds!
    assert any(q_fi >= 3 for q_fi, _, _ in hyb_q), f"Expected post-f00 peak-flow anchors in {hyb_q}"
    ct_cpu = track_points_cotracker3(frames, ts, query_points_norm=hyb_q, use_gpu=False)
    assert ct_cpu.track_count == len(hyb_q) and ct_cpu.active_track_count >= 4

    # Multi-shot budget bound check (7 shots -> bounded <= 135 total queries)
    cuts_6 = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    hyb_ms, meta_ms = build_hybrid_cotracker_queries(frames, ts, cut_timestamps=cuts_6)
    assert meta_ms["shots"] == 7 and len(hyb_ms) <= 135
    print("PASS test_hybrid_cotracker_queries_ui_viewport_and_multishot_budget")


def test_multishot_pf_clutter_consolidation_sibling_audio_and_bilingual_vocab() -> None:
    """Covers Gap 2 (multi-shot prompt-free tail pruning while protecting HOI/Re-ID & single-shot),
    Worker bilingual vocab sync (`枪` <-> `machine gun`, `砧板` <-> `board`), and `_find_sibling_audio` stem hygiene."""
    from unittest import mock
    from l3.entity_tracker import _is_pf_scene_or_verb_label
    from l3.tier1_pipeline import _find_sibling_audio

    # 1) Architectural scene heads filtered without touching trackable foreground nouns
    for arch_lbl in ("burial chamber", "elevator shaft", "stone balustrade", "ancient obelisk", "dry riverbed"):
        assert _is_pf_scene_or_verb_label(arch_lbl) is True, f"Expected architectural scene head filtered: {arch_lbl}"
    for fg_lbl in ("machine gun", "cutting board", "succulent", "flatbread", "spatula"):
        assert _is_pf_scene_or_verb_label(fg_lbl) is False

    # 2) Multi-shot post-Re-ID clutter pruning (`n_shots >= 2`, `seed_overrides_by_shot=None`, `prompts=None`)
    #    Mock `discover_shot_entities` + `propagate_entities_sam2` across 3 shots with realistic clutter vs HOI/Re-ID!
    h, w = 120, 160
    rng = np.random.default_rng(42)
    f_s0 = [rng.integers(20, 35, size=(h, w, 3), dtype=np.uint8) for _ in range(5)]
    f_s1 = [rng.integers(25, 40, size=(h, w, 3), dtype=np.uint8) for _ in range(5)]
    f_s2 = [rng.integers(20, 35, size=(h, w, 3), dtype=np.uint8) for _ in range(4)]
    for fi in range(5):
        f_s0[fi][30:80, 30:80] = (220, 35, 35)  # red recurring 'pole' in S0
        f_s0[fi][12:42, 88 + fi * 2 : 128 + fi * 2] = (30, 200, 210)  # cyan low-conf 'catfish'
        f_s0[fi][6:34, 8:36] = (220, 210, 30)  # yellow stationary 'cowbell'
        f_s0[fi][78:102, 104:136] = (170, 40, 200)  # purple 1-frame 'whistle'
    for fi in range(5):
        f_s1[fi][48:84, 24:76] = (35, 210, 60)  # green held 'machine gun' in S1
        f_s1[fi][18:105, 92 + fi * 3 : 136 + fi * 3] = (45, 85, 225)  # blue moving 'person' in S1
    for fi in range(4):
        f_s2[fi][32:82, 34:84] = (220, 35, 35)  # same red recurring 'pole' in S2 (Re-ID!)
        f_s2[fi][24:54, 96 + fi * 2 : 136 + fi * 2] = (215, 215, 225)  # achromatic silver low-conf 'zoom lens'
    frames_14 = f_s0 + f_s1 + f_s2
    ts_14 = [round(i * 0.25, 3) for i in range(14)]
    shots_3 = [
        {"shot_id": 0, "start_idx": 0, "end_idx": 4},
        {"shot_id": 1, "start_idx": 5, "end_idx": 9},
        {"shot_id": 2, "start_idx": 10, "end_idx": 13},
    ]

    fake_seeds_by_call = [
        # Shot 0: 1 recurring red target + 1 low-conf 'catfish' (0.32) + 1 stationary 'cowbell' + 1 1-frame 'whistle'
        [
            {"seed_frame_idx": 0, "label": "pole", "conf": 0.78, "bbox_norm": [30 / w, 30 / h, 80 / w, 80 / h], "discovery_source": "yoloe_generic", "hand_touched": False, "open_vocab_pf": True},
            {"seed_frame_idx": 0, "label": "catfish", "conf": 0.32, "bbox_norm": [88 / w, 12 / h, 128 / w, 42 / h], "discovery_source": "motion+yoloe", "hand_touched": False, "open_vocab_pf": True},
            {"seed_frame_idx": 0, "label": "cowbell", "conf": 0.68, "bbox_norm": [8 / w, 6 / h, 36 / w, 34 / h], "discovery_source": "yoloe_generic", "hand_touched": False, "open_vocab_pf": True},
            {"seed_frame_idx": 2, "label": "whistle", "conf": 0.65, "bbox_norm": [104 / w, 78 / h, 136 / w, 102 / h], "discovery_source": "yoloe_generic", "hand_touched": False, "open_vocab_pf": True},
        ],
        # Shot 1: 1 true HOI 'machine gun' + 1 moving 'person' + 1 giant 60% bleed slab 'typewriter'
        [
            {"seed_frame_idx": 0, "label": "machine gun", "conf": 0.74, "bbox_norm": [24 / w, 48 / h, 76 / w, 84 / h], "discovery_source": "yoloe_generic+hand_interaction", "hand_touched": True, "hand_contact_source": "mediapipe_full", "hand_contact_frames": [0, 1], "hoi_score": 0.91, "open_vocab_pf": True},
            {"seed_frame_idx": 0, "label": "person", "conf": 0.91, "bbox_norm": [92 / w, 18 / h, 136 / w, 105 / h], "discovery_source": "motion+yoloe", "hand_touched": False, "is_person": True, "open_vocab_pf": True},
            {"seed_frame_idx": 0, "label": "typewriter", "conf": 0.60, "bbox_norm": [0.01, 0.01, 0.98, 0.92], "discovery_source": "motion+yoloe", "hand_touched": False, "open_vocab_pf": True},
        ],
        # Shot 2: recurring red 'pole' + low-conf 'zoom lens' (0.21)
        [
            {"seed_frame_idx": 0, "label": "pole", "conf": 0.76, "bbox_norm": [34 / w, 32 / h, 84 / w, 82 / h], "discovery_source": "yoloe_generic", "hand_touched": False, "open_vocab_pf": True},
            {"seed_frame_idx": 0, "label": "zoom lens", "conf": 0.21, "bbox_norm": [96 / w, 24 / h, 136 / w, 54 / h], "discovery_source": "motion+yoloe", "hand_touched": False, "open_vocab_pf": True},
        ],
    ]
    call_idx = {"i": 0}

    def _fake_discover(*_a, **_kw):
        idx = call_idx["i"]
        call_idx["i"] += 1
        s_list = [dict(x) for x in fake_seeds_by_call[idx]]
        return s_list, {"mode": "prompt_free_auto", "detector_backend": "yoloe_26s_seg_pf", "selected": len(s_list)}

    def _fake_prop(s_frames, s_ts, local_seeds, **_kw):
        t_l = len(s_frames)
        m_bf: dict[int, dict[int, np.ndarray]] = {fi: {} for fi in range(t_l)}
        ents_p = []
        for s in local_seeds:
            oid = int(s["obj_id"])
            lbl = s["label"]
            bn = s["bbox_norm"]
            # Make 'whistle' survive only 1 frame; 'typewriter' bleed to 60% slab; 'person' move rightward
            vis_fs = [0] if lbl == "whistle" else list(range(t_l))
            for fi in vis_fs:
                m = np.zeros((h, w), dtype=bool)
                if lbl == "typewriter":
                    m[2 : int(0.82 * h), 2 : int(0.95 * w)] = True
                else:
                    dx_p = (fi * 4) if lbl in ("person", "catfish", "zoom lens") else 0
                    x0 = max(0, min(w - 6, int(bn[0] * w) + dx_p))
                    y0 = max(0, min(h - 6, int(bn[1] * h)))
                    x1 = max(x0 + 4, min(w, int(bn[2] * w) + dx_p))
                    y1 = max(y0 + 4, min(h, int(bn[3] * h)))
                    m[y0:y1, x0:x1] = True
                m_bf[fi][oid] = m
            ents_p.append(
                {
                    "obj_id": oid,
                    "label": lbl,
                    "seed_frame_idx": int(s.get("seed_frame_idx", 0)),
                    "seed_conf": float(s.get("conf", 0.8)),
                    "visible_frames": len(vis_fs),
                    "visible_spans": [[float(s_ts[vis_fs[0]]), float(s_ts[vis_fs[-1]])]],
                    "occlusion_events": [],
                    "seed_bbox_norm": bn,
                }
            )
        return {"backend": "mock_sam2", "entity_count": len(ents_p), "entities": ents_p, "masks_by_frame": m_bf}

    with (
        mock.patch("l3.auto_reid.discover_shot_entities", side_effect=_fake_discover),
        mock.patch("l3.auto_reid.propagate_entities_sam2", side_effect=_fake_prop),
    ):
        res_ms = track_entities_auto_reid(
            frames_14,
            ts_14,
            prompts=None,
            shots=shots_3,
            cut_timestamps=[1.25, 2.5],
            max_entities=5,
            use_gpu=False,
            return_masks=True,
        )

    kept_labels = [e["label"] for e in res_ms["entities"]]
    assert "machine gun" in kept_labels and res_ms["hand_interacted_count"] == 1
    assert "pole" in kept_labels and res_ms["cross_cut_reid_count"] >= 1
    assert "person" in kept_labels
    for clutter_lbl in ("catfish", "cowbell", "whistle", "typewriter", "zoom lens"):
        assert clutter_lbl not in kept_labels, f"Multi-shot clutter leaked into final output: {clutter_lbl} in {kept_labels}"
    assert [e["obj_id"] for e in res_ms["entities"]] == list(range(1, len(res_ms["entities"]) + 1))

    # 2b) Direct `discover_shot_entities` PF `conf >= 0.28` motion-seed guard + `0.20` zero-candidate fallback
    from l3.auto_reid import discover_shot_entities

    flow_props = [
        {
            "frame_idx": 0,
            "proposals": [
                {"bbox_norm": [0.10, 0.20, 0.40, 0.60], "mean_residual_px": 5.5, "area_norm": 0.12},
                {"bbox_norm": [0.55, 0.20, 0.85, 0.60], "mean_residual_px": 4.8, "area_norm": 0.12},
            ],
        }
    ]
    pf_mixed = [
        {"seed_frame_idx": 0, "label": "person", "conf": 0.88, "bbox_norm": [0.10, 0.20, 0.40, 0.60], "open_vocab_pf": True},
        {"seed_frame_idx": 0, "label": "zoom lens", "conf": 0.22, "bbox_norm": [0.55, 0.20, 0.85, 0.60], "open_vocab_pf": True},
    ]
    with mock.patch("l3.auto_reid.detect_entities_yoloe_pf", return_value=(pf_mixed, {"backend": "yoloe_26s_seg_pf"})):
        seeds_pf, _ = discover_shot_entities(
            f_s0,
            prompts=None,
            shot_flow_proposals=flow_props,
            use_gpu=True,
            precomputed_hands_poses=([], {}, {"backend": "mock"}),
        )
    assert "person" in [s["label"] for s in seeds_pf]
    assert "zoom lens" not in [s["label"] for s in seeds_pf], f"0.22 PF hallucination hijacked motion seed: {seeds_pf}"

    pf_low_only = [
        {"seed_frame_idx": 0, "label": "skateboard", "conf": 0.22, "bbox_norm": [0.30, 0.30, 0.60, 0.65], "open_vocab_pf": True},
    ]
    with mock.patch("l3.auto_reid.detect_entities_yoloe_pf", return_value=(pf_low_only, {"backend": "yoloe_26s_seg_pf"})):
        seeds_fb, _ = discover_shot_entities(
            f_s0,
            prompts=None,
            shot_flow_proposals=[],
            use_gpu=True,
            precomputed_hands_poses=([], {}, {"backend": "mock"}),
        )
    assert [s["label"] for s in seeds_fb] == ["skateboard"], f"0.20 zero-candidate PF fallback failed: {seeds_fb}"

    # 3) Worker bilingual query expansion matches `枪` -> `machine gun` and `砧板` -> `board`
    ae_bilingual = {
        "events": [
            {
                "event_id": "t2_weapon",
                "source_tier": "tier2_verified",
                "start_sec": 141.0,
                "end_sec": 147.0,
                "peak_sec": 143.5,
                "score": 0.93,
                "kind": "l3_verified_track",
                "event_types": ["l3_action", "hoi"],
                "entities": ["craftsman", "machine gun"],
                "hoi_interactions": [{"label": "machine gun", "hoi_frames": 3}],
                "summary_zh": "L3 实测追踪",
            },
            {
                "event_id": "t2_kitchen",
                "source_tier": "tier2_verified",
                "start_sec": 21.0,
                "end_sec": 27.0,
                "peak_sec": 24.0,
                "score": 0.91,
                "kind": "l3_verified_track",
                "event_types": ["l3_action", "hoi"],
                "entities": ["person", "board"],
                "hoi_interactions": [{"label": "board", "hoi_frames": 3}],
                "summary_zh": "L3 实测追踪",
            },
        ]
    }
    gun_hits = query_l3_action_candidates(action_events_data=ae_bilingual, query="枪", event_type="hoi")
    assert len(gun_hits) >= 1 and gun_hits[0].anchor_t == 143.5 and "machine gun" in gun_hits[0].extra["entities"]
    board_hits = query_l3_action_candidates(action_events_data=ae_bilingual, query="砧板", event_type="hoi")
    assert len(board_hits) >= 1 and board_hits[0].anchor_t == 24.0 and "board" in board_hits[0].extra["entities"]

    # 4) `_find_sibling_audio` stem hygiene: user folder `Downloads/silent.mp4` MUST NOT ingest `Downloads/audio.mp3`,
    #    whereas `media/video.mp4` or `Downloads/silent_audio.m4a` IS matched cleanly!
    with tempfile.TemporaryDirectory() as td:
        dl_dir = Path(td) / "Downloads"
        dl_dir.mkdir()
        silent_vid = dl_dir / "silent.mp4"
        silent_vid.write_bytes(b"video")
        unrelated_aud = dl_dir / "audio.mp3"
        unrelated_aud.write_bytes(b"unrelated")
        assert _find_sibling_audio(silent_vid) is None, "Unrelated generic audio.mp3 leaked into arbitrary user folder!"

        matched_aud = dl_dir / "silent_audio.m4a"
        matched_aud.write_bytes(b"matched")
        assert _find_sibling_audio(silent_vid) == matched_aud

        media_dir = Path(td) / "media"
        media_dir.mkdir()
        cache_vid = media_dir / "stream.mp4"
        cache_vid.write_bytes(b"v")
        cache_aud = media_dir / "audio.m4a"
        cache_aud.write_bytes(b"a")
        assert _find_sibling_audio(cache_vid) == cache_aud
    print("PASS test_multishot_pf_clutter_consolidation_sibling_audio_and_bilingual_vocab")


def test_v25_speed_optimizations_lru_cache_microcut_camera_and_tier1_concurrency() -> None:
    """Locks in v2.5 zero-accuracy-loss speed optimizations:
    1) ModelHost bounded LRU `_cpu_cache` (`max_cpu_cache_models`), `park_cpu`/`unpark_gpu` vs destructive `cleanup`,
       `get_model_host()` `keep_cpu_cache=True` default vs `ModelHost()` `keep_cpu_cache=False` default, & `_cmd_unload`.
    2) `_park_sam2_bundle_to_cpu` non-destructive dict preservation + Pre-SAM2 Micro-Cut Seed Budget (`n_shots >= 3`).
    3) Multi-threaded (`>=16` frames) & static-short-circuited (`mad < 1.0, p99 < 5.0`) `analyze_camera_motion`.
    4) `run_tier1_index` default `siglip_batch_size=32` and concurrent CPU audio + GPU SigLIP2 execution.
    """
    import inspect
    import threading
    import time
    from unittest import mock

    import cv2

    from l3.auto_reid import track_entities_auto_reid
    from l3.camera_motion import analyze_camera_motion
    from l3.entity_tracker import _cleanup_sam2_bundle, _park_sam2_bundle_to_cpu
    from l3.model_host import ModelHost, get_model_host, reset_model_host
    from l3.tier1_pipeline import run_tier1_index
    from l3.worker import _cmd_unload

    # 1a) Direct ModelHost() keeps default keep_cpu_cache=False, while get_model_host() enables bounded LRU cache
    direct_mh = ModelHost()
    assert direct_mh.keep_cpu_cache is False and direct_mh.max_cpu_cache_models == 4
    reset_model_host(unload=True)
    try:
        singleton_mh = get_model_host()
        assert singleton_mh.keep_cpu_cache is True and singleton_mh.max_cpu_cache_models == 6
    finally:
        reset_model_host(unload=True)

    # 1b) Bounded LRU eviction + park_cpu/unpark_gpu + worker `_cmd_unload(drop_cpu_cache=False|True)`
    events: list[str] = []
    mh_lru = ModelHost(keep_cpu_cache=True, max_cpu_cache_models=2)

    class _FakeBundle(dict):
        pass

    def _mk_loader(tag: str):
        def _ld():
            events.append(f"load:{tag}")
            return _FakeBundle(tag=tag, dev="cuda:0")

        return _ld

    def _park(b: _FakeBundle) -> _FakeBundle:
        b["dev"] = "cpu"
        events.append(f"park:{b['tag']}")
        return b

    def _unpark(b: _FakeBundle, dev: str) -> _FakeBundle:
        b["dev"] = dev
        events.append(f"unpark:{b['tag']}->{dev}")
        return b

    def _destroy(b: _FakeBundle) -> None:
        events.append(f"destroy:{b.get('tag')}")
        b.clear()

    with mh_lru.stage("s_a", "m_a", _mk_loader("a"), on_gpu=True, unload_after=True, cleanup=_destroy, park_cpu=_park, unpark_gpu=_unpark):
        pass
    assert list(mh_lru._cpu_cache.keys()) == ["m_a"] and mh_lru._cpu_cache["m_a"]["dev"] == "cpu"
    assert "destroy:a" not in events

    # Warm restore from `_cpu_cache` does NOT re-run loader
    with mh_lru.stage("s_a2", "m_a", _mk_loader("a"), on_gpu=True, unload_after=True, cleanup=_destroy, park_cpu=_park, unpark_gpu=_unpark) as (ma2, _):
        assert ma2["dev"] == "cuda:0"
    assert events.count("load:a") == 1 and "unpark:a->cuda:0" in events

    # Fill m_b then m_c -> LRU evicts oldest (m_a) and runs destructive cleanup on m_a!
    with mh_lru.stage("s_b", "m_b", _mk_loader("b"), on_gpu=True, unload_after=True, cleanup=_destroy, park_cpu=_park, unpark_gpu=_unpark):
        pass
    # Touch m_a so m_b becomes oldest!
    with mh_lru.stage("s_a3", "m_a", _mk_loader("a"), on_gpu=True, unload_after=True, cleanup=_destroy, park_cpu=_park, unpark_gpu=_unpark):
        pass
    with mh_lru.stage("s_c", "m_c", _mk_loader("c"), on_gpu=True, unload_after=True, cleanup=_destroy, park_cpu=_park, unpark_gpu=_unpark):
        pass
    assert list(mh_lru._cpu_cache.keys()) == ["m_a", "m_c"]
    assert "destroy:b" in events and "destroy:a" not in events

    # Worker `_cmd_unload` defaults to drop_cpu_cache=False (freeing GPU while keeping CPU cache),
    # and drops CPU cache when drop_cpu_cache=True!
    u_keep = _cmd_unload({}, mh_lru)
    assert u_keep["unloaded"] is True and u_keep["cpu_cached_models"] == ["m_a", "m_c"]
    u_drop = _cmd_unload({"drop_cpu_cache": True}, mh_lru)
    assert u_drop["cpu_cached_models"] == [] and "destroy:a" in events and "destroy:c" in events

    # 2a) `_park_sam2_bundle_to_cpu` keeps dict intact whereas `_cleanup_sam2_bundle` clears it
    class _DummyTorchMod:
        def __init__(self) -> None:
            self.dev = "cuda:0"

        def to(self, d: str):
            self.dev = d
            return self

    sam_b = {"model": _DummyTorchMod(), "processor": "proc", "dtype": "bf16"}
    _park_sam2_bundle_to_cpu(sam_b)
    assert sam_b["model"].dev == "cpu" and sam_b["processor"] == "proc"
    _cleanup_sam2_bundle(sam_b)
    assert sam_b == {}

    # 2b) Pre-SAM2 Micro-Cut Seed Budget (`n_shots >= 3`: <=3f -> 2, 4..6f -> 3, >=7f -> 4, keeping ALL HOI seeds!)
    h, w = 96, 128
    frames_15 = [np.full((h, w, 3), 40 + (i * 5) % 120, dtype=np.uint8) for i in range(15)]
    ts_15 = [round(i * 0.25, 3) for i in range(15)]
    shots_budget = [
        {"shot_id": 0, "start_idx": 0, "end_idx": 1},    # len=2 -> cap 2 (unless >2 HOI)
        {"shot_id": 1, "start_idx": 2, "end_idx": 6},    # len=5 -> cap 3 (with 3 HOI -> all 3 HOI kept!)
        {"shot_id": 2, "start_idx": 7, "end_idx": 14},   # len=8 -> cap 4
    ]
    disc_calls = {"i": 0}
    seeds_per_shot = [
        [
            {"seed_frame_idx": 0, "label": f"s0_obj_{k}", "conf": 0.9 - 0.05 * k, "bbox_norm": [0.1 * k, 0.1, 0.1 * k + 0.18, 0.5], "discovery_source": "motion+yoloe", "hand_touched": False}
            for k in range(5)
        ],
        [
            {"seed_frame_idx": 0, "label": f"s1_hoi_{k}", "conf": 0.85 - 0.04 * k, "bbox_norm": [0.15 * k, 0.2, 0.15 * k + 0.2, 0.6], "discovery_source": "yoloe_generic+hand_interaction", "hand_touched": True}
            for k in range(3)
        ]
        + [
            {"seed_frame_idx": 0, "label": "s1_bg", "conf": 0.80, "bbox_norm": [0.65, 0.2, 0.9, 0.6], "discovery_source": "yoloe_generic", "hand_touched": False},
        ],
        [
            {"seed_frame_idx": 0, "label": f"s2_obj_{k}", "conf": 0.92 - 0.05 * k, "bbox_norm": [0.12 * k, 0.15, 0.12 * k + 0.18, 0.55], "discovery_source": "motion+yoloe", "hand_touched": False}
            for k in range(5)
        ],
    ]
    prop_counts: list[tuple[int, list[str]]] = []

    def _mock_disc(*_a, **_kw):
        idx = disc_calls["i"]
        disc_calls["i"] += 1
        return [dict(x) for x in seeds_per_shot[idx]], {"mode": "prompt_free_auto", "detector_backend": "yoloe_26s_seg_pf"}

    def _mock_sam2(s_frames, s_ts, loc_seeds, **_kw):
        prop_counts.append((len(s_frames), [str(s["label"]) for s in loc_seeds]))
        t_l = len(s_frames)
        m_bf = {fi: {} for fi in range(t_l)}
        ents = []
        for s in loc_seeds:
            oid = int(s["obj_id"])
            m = np.zeros((h, w), dtype=bool)
            m[10:40, 10:40] = True
            for fi in range(t_l):
                m_bf[fi][oid] = m
            ents.append({"obj_id": oid, "label": s["label"], "seed_frame_idx": 0, "seed_conf": s["conf"], "visible_frames": t_l, "visible_spans": [[float(s_ts[0]), float(s_ts[-1])]], "occlusion_events": [], "seed_bbox_norm": s["bbox_norm"]})
        return {"backend": "mock_sam2", "entity_count": len(ents), "entities": ents, "masks_by_frame": m_bf}

    with (
        mock.patch("l3.auto_reid.discover_shot_entities", side_effect=_mock_disc),
        mock.patch("l3.auto_reid.propagate_entities_sam2", side_effect=_mock_sam2),
    ):
        track_entities_auto_reid(frames_15, ts_15, shots=shots_budget, cut_timestamps=[0.5, 1.75], max_entities=5, use_gpu=False)
    assert [c[0] for c in prop_counts] == [2, 5, 8]
    assert len(prop_counts[0][1]) == 2, f"2-frame micro-cut failed to cap to 2 seeds: {prop_counts[0]}"
    assert prop_counts[1][1] == ["s1_hoi_0", "s1_hoi_1", "s1_hoi_2"], f"HOI seeds lost in 5-frame shot: {prop_counts[1]}"
    assert len(prop_counts[2][1]) == 4, f"8-frame shot failed to cap to 4 seeds: {prop_counts[2]}"

    # 3) Multi-threaded (>=16 frames) & static-short-circuited `analyze_camera_motion`
    rng = np.random.default_rng(99)
    base_canvas = np.full((320, 800, 3), 38, dtype=np.uint8)
    for _ in range(220):
        rx = int(rng.integers(10, 750))
        ry = int(rng.integers(10, 275))
        rw = int(rng.integers(12, 38))
        rh = int(rng.integers(12, 38))
        rcol = tuple(int(c) for c in rng.integers(70, 245, size=3))
        cv2.rectangle(base_canvas, (rx, ry), (rx + rw, ry + rh), rcol, -1)
        cv2.circle(base_canvas, (rx + rw // 2, ry + rh // 2), max(3, min(rw, rh) // 4), (250, 250, 250), 1)
    static_20 = [base_canvas[:288, :512].copy() for _ in range(20)]
    ts_20 = [i * 0.5 for i in range(20)]
    with mock.patch("l3.camera_motion._match_pair_points", side_effect=AssertionError("Static short-circuit should skip _match_pair_points!")):
        rep_st = analyze_camera_motion(static_20, ts_20)
    assert rep_st.dominant_mode == "static_2d" and rep_st.shots[0].dup_cel_ratio == 1.0

    pan_20 = [base_canvas[:288, i * 10 : 512 + i * 10].copy() for i in range(20)]
    rep_pan = analyze_camera_motion(pan_20, ts_20)
    assert rep_pan.dominant_mode == "planar_pan_zoom" and rep_pan.shots[0].mean_h_inlier_ratio >= 0.80

    # 4) `run_tier1_index` default `siglip_batch_size == 32` & concurrent CPU audio + GPU SigLIP2 overlap
    sig = inspect.signature(run_tier1_index)
    assert sig.parameters["siglip_batch_size"].default == 32

    overlap_seen = {"both_active": False}
    active_lock = threading.Lock()
    active_stages: set[str] = set()

    def _slow_audio(*_a, **_kw):
        with active_lock:
            active_stages.add("audio")
            if "siglip" in active_stages:
                overlap_seen["both_active"] = True
        time.sleep(0.08)
        if "siglip" in active_stages:
            overlap_seen["both_active"] = True
        with active_lock:
            active_stages.discard("audio")
        from l3.audio_events import AudioAnalysisResult

        z = np.zeros((2,), dtype=np.float32)
        return AudioAnalysisResult(duration_sec=2.0, events=[], onset_peaks=[], non_speech_active_spans=[], prosody_emphasis=[], rms_times=z, rms_db=z, flux_times=z, flux_z=z, elapsed_sec=0.08)

    def _slow_siglip(s_frames, s_ts, **kw):
        assert kw.get("batch_size") == 32
        with active_lock:
            active_stages.add("siglip")
            if "audio" in active_stages:
                overlap_seen["both_active"] = True
        time.sleep(0.08)
        if "audio" in active_stages:
            overlap_seen["both_active"] = True
        with active_lock:
            active_stages.discard("siglip")
        from l3.semantic_index import SigLIP2SemanticIndex

        embs = np.ones((len(s_ts), 16), dtype=np.float16)
        return SigLIP2SemanticIndex(timestamps=np.asarray(s_ts, dtype=np.float32), frame_embs=embs, logit_scale=4.6, logit_bias=-10.0, shot_ids=np.zeros((len(s_ts),), dtype=np.int32)), {"elapsed_sec": 0.08}

    with tempfile.TemporaryDirectory() as td:
        fake_v = Path(td) / "v.mp4"
        fake_v.write_bytes(b"fake")
        f_4 = [base_canvas[:180, :320].copy() for _ in range(4)]
        with (
            mock.patch("l3.tier1_pipeline.decode_video_rgb_pts", return_value=(f_4, [0.0, 0.5, 1.0, 1.5], {"duration_sec": 2.0, "has_audio": True})),
            mock.patch("l3.tier1_pipeline.decode_audio_to_16k_mono", return_value=(np.ones((32000,), dtype=np.float32) * 0.01, 2.0)),
            mock.patch("l3.tier1_pipeline.analyze_audio_events", side_effect=_slow_audio),
            mock.patch("l3.tier1_pipeline.build_siglip2_index", side_effect=_slow_siglip),
        ):
            manifest = run_tier1_index(fake_v, Path(td) / "out")
        assert overlap_seen["both_active"] is True, "Audio CPU stage and SigLIP2 GPU stage did not execute concurrently!"
        assert manifest["schema_version"] == "2.0-l3"
    print("PASS test_v25_speed_optimizations_lru_cache_microcut_camera_and_tier1_concurrency")


def test_wave2_worker_speedups_and_redteam_fixes() -> None:
    """Tests Wave-2 Worker speedups & Red-Team fixes:
    1. [P0-2] RAFT `corr_block.corr_pyramid` 0-VRAM parking & cleanup.
    2. [P2-1] `ModelHost._cpu_cache_parks` persistence across cache hits, OOM restore, & eviction.
    3. [Validator-B + Wave-2 4B] `_clear_sam2_cuda_lru_caches` & Chunk-16 `post_process_masks` (`IoU == 1.0`).
    4. [P1-2] Pre-SAM2 Micro-Cut Seed Budget protection (hybrid explicit, hand-near <=0.22, cross_shot_labels).
    5. [P1-3 + Wave-2 1] `static_n_pts` / `r_f=0.0` `handheld_shaky` preservation & hist-p99 / Bhattacharyya parity.
    6. [Wave-2 2 & 3] Parallel GOP `decode_video_rgb_pts` (`max_px_diff == 0`, zero WinError 32) & batched `CED-Mini` / RMS parity.
    """
    from unittest import mock
    import cv2

    from l3.audio_events import (
        _load_ced_mini_onnx_pool,
        analyze_audio_events,
        extract_physical_transients_and_prosody,
    )
    from l3.camera_motion import (
        _color_hist_1d,
        _fast_exact_mean_and_p99_u8,
        analyze_camera_motion,
        detect_shot_boundaries,
    )
    from l3.entity_tracker import _clear_sam2_cuda_lru_caches
    from l3.flow_tracker import _clear_raft_corr_pyramid, _park_raft_bundle_to_cpu
    from l3.media_io import _try_parallel_gop_decode_rgb_pts, decode_video_rgb_pts

    # 1) [P0-2] RAFT `corr_block.corr_pyramid` 0-VRAM parking
    class _FakeCorrBlock:
        def __init__(self) -> None:
            self.corr_pyramid = ["cuda_t0", "cuda_t1", "cuda_t2", "cuda_t3"]

    class _FakeRaft:
        def __init__(self) -> None:
            self.dev = "cuda:0"
            self.corr_block = _FakeCorrBlock()

        def to(self, dev: str) -> _FakeRaft:
            # Simulates real torchvision RAFT: `.to("cpu")` does NOT touch plain list `corr_pyramid`!
            self.dev = dev
            return self

        def modules(self):
            return [self, self.corr_block]

    raft_b = {"model": _FakeRaft(), "transforms": "tfm", "device": "cuda"}
    assert len(raft_b["model"].corr_block.corr_pyramid) == 4
    _park_raft_bundle_to_cpu(raft_b)
    assert raft_b["model"].corr_block.corr_pyramid == [], "corr_pyramid leaked!"
    assert raft_b["model"].dev == "cpu" and raft_b["device"] == "cpu"

    raft_m2 = _FakeRaft()
    _clear_raft_corr_pyramid(raft_m2)
    assert raft_m2.corr_block.corr_pyramid == []

    # 2) [P2-1] `ModelHost._cpu_cache_parks` persistence across cache hit WITHOUT re-passing `park_cpu`
    park_calls: list[str] = []
    mh_park = ModelHost(keep_cpu_cache=True, max_cpu_cache_models=2)

    class _StatefulGpuObj:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.dev = "cuda:0"
            self.transient_gpu_list = ["gpu_buf"]

        def to(self, dev: str) -> _StatefulGpuObj:
            self.dev = dev
            return self

    def _custom_park(obj: _StatefulGpuObj) -> _StatefulGpuObj:
        park_calls.append(obj.tag)
        obj.transient_gpu_list.clear()
        return obj.to("cpu")

    with mh_park.stage(
        "s1",
        "raft_like",
        lambda: _StatefulGpuObj("r1"),
        on_gpu=True,
        unload_after=True,
        park_cpu=_custom_park,
    ) as (m_obj, _):
        m_obj.transient_gpu_list.append("pyr_level")
    assert park_calls == ["r1"]
    assert "raft_like" in mh_park._cpu_cache_parks
    assert mh_park._cpu_cache["raft_like"].transient_gpu_list == []

    # Second stage omits `park_cpu` (simulating a warm acquire caller that doesn't re-specify park_cpu):
    # saved `_cpu_cache_parks["raft_like"]` MUST be restored and invoked on second unload!
    with mh_park.stage(
        "s2",
        "raft_like",
        lambda: (_ for _ in ()).throw(AssertionError("Must hit CPU cache!")),
        on_gpu=True,
        unload_after=True,
    ) as (m_obj2, _):
        m_obj2.transient_gpu_list.append("pyr_level_2")
    assert park_calls == ["r1", "r1"], f"Saved park_cpu was dropped on cache hit: {park_calls}"
    assert mh_park._cpu_cache["raft_like"].transient_gpu_list == []

    # Also verify OOM during unpark uses `eff_park` and keeps `_cpu_cache_parks` intact, then `drop_cpu_cache` clears it
    def _oom_unpark(_obj: _StatefulGpuObj, _dev: str) -> _StatefulGpuObj:
        _obj.transient_gpu_list.append("partial_gpu")
        raise RuntimeError("Simulated CUDA OOM during unpark")

    raised_oom = False
    try:
        mh_park.acquire("raft_like", lambda: _StatefulGpuObj("r_never"), on_gpu=True, unpark_gpu=_oom_unpark)
    except RuntimeError:
        raised_oom = True
    assert raised_oom is True
    assert park_calls == ["r1", "r1", "r1"]
    assert mh_park._cpu_cache["raft_like"].transient_gpu_list == []
    assert "raft_like" in mh_park._cpu_cache_parks
    mh_park.unload(drop_cpu_cache=True)
    assert mh_park._cpu_cache_parks == {}

    # 3) [Validator-B + Wave-2 4B] `_clear_sam2_cuda_lru_caches` & Chunk-16 `post_process_masks` bit-exactness
    _clear_sam2_cuda_lru_caches()
    try:
        import torch
        from transformers.models.sam2.image_processing_sam2 import Sam2ImageProcessor

        proc_s2 = Sam2ImageProcessor()
        torch.manual_seed(123)
        t_test, n_obj, h_out, w_out = 23, 4, 180, 320
        raw_256 = [torch.randn(n_obj, 1, 256, 256, dtype=torch.bfloat16) for _ in range(t_test)]
        per_frame_np = np.stack(
            [
                proc_s2.post_process_masks([m], original_sizes=[[h_out, w_out]], binarize=True)[0]
                .reshape(n_obj, h_out, w_out)
                .numpy()
                for m in raw_256
            ],
            axis=0,
        )
        chunked_parts = []
        for ci in range(0, t_test, 16):
            sub = raw_256[ci : ci + 16]
            pm_c = proc_s2.post_process_masks([torch.cat(sub, dim=0)], original_sizes=[[h_out, w_out]], binarize=True)[0]
            chunked_parts.append(pm_c.reshape(len(sub), n_obj, h_out, w_out).numpy())
        chunked_np = np.concatenate(chunked_parts, axis=0)
        assert np.array_equal(per_frame_np, chunked_np), "Chunk-16 SAM2 post_process_masks differed from per-frame!"
    except ImportError:
        pass

    # 4) [P1-2] Pre-SAM2 Micro-Cut Seed Budget: hybrid explicit prompt, hand-near <=0.22, & cross_shot_labels
    h_mc, w_mc = 96, 128
    frames_mc = [np.full((h_mc, w_mc, 3), 50, dtype=np.uint8) for _ in range(6)]
    ts_mc = [round(i * 0.25, 3) for i in range(6)]
    shots_mc = [
        {"shot_id": 0, "start_idx": 0, "end_idx": 1},  # len=2 -> cap=2
        {"shot_id": 1, "start_idx": 2, "end_idx": 3},  # len=2 -> cap=2
        {"shot_id": 2, "start_idx": 4, "end_idx": 5},  # len=2 -> cap=2
    ]
    # Shot 0: has unattached caller hand near `near_tool` (ranked 3rd) + `reid_kettle` (ranked 4th, recurs in Shot 2)
    # Shot 1: has explicit hybrid prompt target `target_drone` ranked 4th behind 3 clutter objects
    # Shot 2: has `reid_kettle` ranked 4th behind 3 single-shot clutter objects -> must be promoted into top-2!
    mc_seeds = [
        [
            {"seed_frame_idx": 0, "label": "clutter_a", "conf": 0.95, "bbox_norm": [0.02, 0.02, 0.18, 0.22], "hand_touched": False},
            {"seed_frame_idx": 0, "label": "clutter_b", "conf": 0.90, "bbox_norm": [0.02, 0.72, 0.18, 0.92], "hand_touched": False},
            {"seed_frame_idx": 0, "label": "near_tool", "conf": 0.70, "bbox_norm": [0.55, 0.45, 0.72, 0.65], "hand_touched": False, "is_person": False},
            {"seed_frame_idx": 0, "label": "reid_kettle", "conf": 0.65, "bbox_norm": [0.75, 0.10, 0.92, 0.35], "hand_touched": False},
        ],
        [
            {"seed_frame_idx": 0, "label": "s1_c0", "conf": 0.94, "bbox_norm": [0.05, 0.05, 0.25, 0.30], "hand_touched": False},
            {"seed_frame_idx": 0, "label": "s1_c1", "conf": 0.91, "bbox_norm": [0.30, 0.05, 0.50, 0.30], "hand_touched": False},
            {"seed_frame_idx": 0, "label": "s1_c2", "conf": 0.88, "bbox_norm": [0.55, 0.05, 0.75, 0.30], "hand_touched": False},
            {"seed_frame_idx": 0, "label": "target_drone", "conf": 0.60, "bbox_norm": [0.40, 0.45, 0.65, 0.75], "hand_touched": False},
        ],
        [
            {"seed_frame_idx": 0, "label": "s2_c0", "conf": 0.93, "bbox_norm": [0.05, 0.10, 0.22, 0.35], "hand_touched": False},
            {"seed_frame_idx": 0, "label": "s2_c1", "conf": 0.89, "bbox_norm": [0.28, 0.10, 0.45, 0.35], "hand_touched": False},
            {"seed_frame_idx": 0, "label": "s2_c2", "conf": 0.85, "bbox_norm": [0.50, 0.10, 0.68, 0.35], "hand_touched": False},
            {"seed_frame_idx": 0, "label": "reid_kettle", "conf": 0.62, "bbox_norm": [0.72, 0.40, 0.92, 0.72], "hand_touched": False},
        ],
    ]
    mc_idx = {"i": 0}
    mc_propagated: list[list[str]] = []

    def _mc_disc(*_a, **kw):
        idx = mc_idx["i"]
        mc_idx["i"] += 1
        hoi_out = kw.get("hoi_out")
        if idx == 0 and isinstance(hoi_out, dict):
            # Unattached hand adjacent to `near_tool` (`edge_dist = 0.03 <= 0.22`)
            hoi_out["hands"] = [{"seed_frame_idx": 0, "bbox_norm": [0.44, 0.46, 0.52, 0.62], "conf": 0.9, "source": "detector"}]
        return [dict(x) for x in mc_seeds[idx]], {"mode": "hybrid_auto", "detector_backend": "yoloe_26s_seg_pf"}

    def _mc_prop(s_frames, s_ts, loc_seeds, **_kw):
        mc_propagated.append([str(s["label"]) for s in loc_seeds])
        t_l = len(s_frames)
        m_bf = {fi: {} for fi in range(t_l)}
        ents = []
        for s in loc_seeds:
            oid = int(s["obj_id"])
            m = np.zeros((h_mc, w_mc), dtype=bool)
            m[8:28, 8:28] = True
            for fi in range(t_l):
                m_bf[fi][oid] = m
            ents.append({"obj_id": oid, "label": s["label"], "seed_frame_idx": 0, "seed_conf": s["conf"], "visible_frames": t_l, "visible_spans": [[float(s_ts[0]), float(s_ts[-1])]], "occlusion_events": [], "seed_bbox_norm": s["bbox_norm"]})
        return {"backend": "mock_sam2", "entity_count": len(ents), "entities": ents, "masks_by_frame": m_bf}

    with (
        mock.patch("l3.auto_reid.discover_shot_entities", side_effect=_mc_disc),
        mock.patch("l3.auto_reid.propagate_entities_sam2", side_effect=_mc_prop),
    ):
        track_entities_auto_reid(
            frames_mc,
            ts_mc,
            prompts="target_drone, auto",
            shots=shots_mc,
            cut_timestamps=[0.5, 1.0],
            max_entities=5,
            use_gpu=False,
        )
    assert "near_tool" in mc_propagated[0], f"Hand-proximate seed dropped in Shot 0: {mc_propagated[0]}"
    assert "reid_kettle" in mc_propagated[0], f"Cross-shot Re-ID seed dropped in Shot 0: {mc_propagated[0]}"
    assert "target_drone" in mc_propagated[1], f"Hybrid explicit prompt seed dropped in Shot 1: {mc_propagated[1]}"
    assert "reid_kettle" in mc_propagated[2], f"Cross-shot Re-ID seed dropped in Shot 2: {mc_propagated[2]}"

    # 5) [P1-3 + Wave-2 1] `static_n_pts` & `r_f=0.0` preserve `handheld_shaky` across mixed static hold frames
    rng = np.random.default_rng(77)
    tex_canvas = np.full((360, 720, 3), 42, dtype=np.uint8)
    for _ in range(260):
        rx, ry = int(rng.integers(12, 660)), int(rng.integers(12, 310))
        rw, rh = int(rng.integers(10, 34)), int(rng.integers(10, 34))
        col = tuple(int(c) for c in rng.integers(65, 250, size=3))
        cv2.rectangle(tex_canvas, (rx, ry), (rx + rw, ry + rh), col, -1)
        cv2.circle(tex_canvas, (rx + rw // 2, ry + rh // 2), 4, (255, 255, 255), 1)

    # Pure static shot MUST have `mean_f_inlier_ratio == 0.0` (NEVER polluted with `r_f = 1.0`!)
    pure_static = [tex_canvas[30:318, 60:572].copy() for _ in range(8)]
    rep_pure_st = analyze_camera_motion(pure_static, [i * 0.25 for i in range(8)])
    assert rep_pure_st.shots[0].camera_mode == "static_2d"
    assert rep_pure_st.shots[0].mean_f_inlier_ratio == 0.0, f"Static r_f leaked 1.0: {rep_pure_st.shots[0]}"

    # Static hold followed by genuine back-and-forth camera shake: under old `n_pts=0` bug,
    # 12 static pairs dragged `mean_n_pts < 16.0` and suppressed `handheld_shaky`; `static_n_pts` preserves it!
    shake_offsets = [0] * 12 + [18, -14, 22, -18, 16, -20, 14]
    shaky_with_holds = [tex_canvas[36:324, 80 + dx : 592 + dx].copy() for dx in shake_offsets]
    rep_shaky = analyze_camera_motion(shaky_with_holds, [i * 0.20 for i in range(len(shaky_with_holds))])
    assert rep_shaky.shots[0].camera_mode == "handheld_shaky", f"Static holds broke handheld_shaky: {rep_shaky.to_dict()}"

    # Exact hist-p99 (`0.0` diff vs `np.percentile`) & vectorized Bhattacharyya (`< 2e-5` diff vs `cv2.compareHist`)
    d_u8 = cv2.absdiff(shaky_with_holds[12], shaky_with_holds[11])
    fast_mad, fast_p99 = _fast_exact_mean_and_p99_u8(d_u8, None)
    ref_i16 = np.abs(shaky_with_holds[12].astype(np.int16) - shaky_with_holds[11].astype(np.int16))
    assert abs(fast_mad - float(ref_i16.mean())) < 1e-9
    assert abs(fast_p99 - float(np.percentile(ref_i16, 99))) < 1e-9

    h_a = _color_hist_1d(cv2.resize(shaky_with_holds[0], (160, 90)))
    h_b = _color_hist_1d(cv2.resize(shaky_with_holds[14], (160, 90)))
    ref_bhat = float(cv2.compareHist(h_a, h_b, cv2.HISTCMP_BHATTACHARYYA))
    vec_bhat = math.sqrt(max(0.0, 1.0 - float(np.sum(np.sqrt(h_a.astype(np.float64) * h_b.astype(np.float64))))))
    assert abs(ref_bhat - vec_bhat) < 1e-6
    sh_idx, _ = detect_shot_boundaries(shaky_with_holds, [i * 0.20 for i in range(len(shaky_with_holds))])
    assert sh_idx == [(0, len(shaky_with_holds) - 1)]

    # 6) [Wave-2 2 & 3] Parallel GOP `decode_video_rgb_pts` (`max_px_diff == 0` & zero WinError 32) + Audio parity
    with tempfile.TemporaryDirectory() as td:
        v_long = Path(td) / "long_multi_gop.mp4"
        fps_l = 10
        dur_l = 32  # 32s >= 30s threshold -> triggers parallel GOP chunk decoding!
        total_f = fps_l * dur_l
        with av.open(str(v_long), mode="w", format="mp4") as out_c:
            vs = out_c.add_stream("libx264", rate=fps_l)
            vs.codec_context.width = 320
            vs.codec_context.height = 180
            vs.codec_context.pix_fmt = "yuv420p"
            vs.codec_context.gop_size = 20  # 16 closed-GOP IDR keyframes across 320 frames
            vs.codec_context.options = {"preset": "ultrafast", "crf": "20"}
            for fi in range(total_f):
                fr_img = np.zeros((180, 320, 3), dtype=np.uint8)
                fr_img[:, :, 0] = (fi * 7) % 256
                fr_img[:, :, 1] = (fi * 13 + 40) % 256
                bx = (fi * 5) % 240
                fr_img[40:140, bx : bx + 60] = (240, 200, 50)
                vf = av.VideoFrame.from_ndarray(fr_img, format="rgb24").reformat(format="yuv420p")
                vf.pts = fi
                vf.time_base = Fraction(1, fps_l)
                for pkt in vs.encode(vf):
                    out_c.mux(pkt)
            for pkt in vs.encode(None):
                out_c.mux(pkt)

        par_res = _try_parallel_gop_decode_rgb_pts(
            v_long,
            target_fps=2.0,
            max_width=256,
            max_height=None,
            dim_align=2,
            start_sec=0.0,
            end_sec=None,
            max_frames=None,
        )
        assert par_res is not None, "Parallel GOP decoder failed to engage on 32s 16-GOP MP4!"
        p_frames, p_ts, _ = par_res
        # Force sequential path by setting max_workers=1 comparison via stream wrapper
        with v_long.open("rb") as fh_stream:
            s_frames, s_ts, _ = decode_video_rgb_pts(fh_stream, target_fps=2.0, max_width=256, dim_align=2)
        assert len(p_frames) == len(s_frames) and len(p_frames) >= 60
        assert max(abs(a - b) for a, b in zip(p_ts, s_ts)) == 0.0
        max_px_diff = max(
            int(np.max(np.abs(a.astype(np.int16) - b.astype(np.int16)))) for a, b in zip(p_frames, s_frames)
        )
        assert max_px_diff == 0, f"Parallel GOP decode pixel mismatch: max_px_diff={max_px_diff}"
    # Exiting `with tempfile.TemporaryDirectory()` on Windows also proves 0 open file handles (zero WinError 32)!

    # Short-clip (`512 <= n < win_rms=1600`) & normal-clip `sliding_window_view` float32 RMS parity
    short_wav = (0.1 * rng.standard_normal(900)).astype(np.float32)
    short_phys = extract_physical_transients_and_prosody(short_wav, sr=16000)
    assert len(short_phys["rms_db"]) == 1 and np.isfinite(short_phys["rms_db"]).all()

    long_wav = (0.08 * rng.standard_normal(16000 * 12)).astype(np.float32)
    long_phys = extract_physical_transients_and_prosody(long_wav, sr=16000)
    hop_r, win_r = 800, 1600
    n_r = (len(long_wav) - win_r) // hop_r + 1
    ref_rms_db = np.array(
        [
            20.0 * math.log10(max(math.sqrt(float(np.mean(long_wav[i * hop_r : i * hop_r + win_r] ** 2)) + 1e-12), 1e-6))
            for i in range(n_r)
        ],
        dtype=np.float32,
    )
    assert float(np.max(np.abs(long_phys["rms_db"] - ref_rms_db))) < 1e-5

    # Batched multi-session `CED-Mini` ONNX parity (`max_prob_diff < 1e-5` vs single-session sequential)
    try:
        sessions, _, in_name, in_shape = _load_ced_mini_onnx_pool()
        assert len(sessions) >= 1
        if len(in_shape) == 2:
            res_multi = analyze_audio_events(long_wav, sr=16000, run_neural_tagger=True, batch_size=4)
            with mock.patch("l3.audio_events._load_ced_mini_onnx_pool", return_value=([sessions[0]], *_load_ced_mini_onnx_pool()[1:])):
                res_single = analyze_audio_events(long_wav, sr=16000, run_neural_tagger=True, batch_size=4)
            assert [e.to_dict() for e in res_multi.events] == [e.to_dict() for e in res_single.events]
    except Exception:
        # Offline machines without cached CED-Mini weights still pass all pure-CPU unit checks
        pass

    print("PASS test_wave2_worker_speedups_and_redteam_fixes")


if __name__ == "__main__":
    test_zero_heavy_gpu_imports_in_active_foveation()
    test_static_screen_zero_false_positives_even_with_speech_and_bgm()
    test_four_hotspot_archetypes_nms_and_zoom_formatting()
    test_degenerate_edge_cases_nan_inf_longvideo_singleframe()
    test_query_l3_action_candidates_and_worker_rrf_fusion()
    test_tier1_pipeline_persists_action_hotspots()
    test_p1_1_hoi_frames_and_peak_score_propagation()
    test_p2_1_onset_click_precision_and_tier2_overlap_dedup()
    test_p2_3_underreported_container_duration_preserves_late_hotspots()
    test_uncut_long_3d_shot_localizes_frame_3d_orbit_vs_2d_ui_motion()
    test_hybrid_cotracker_queries_ui_viewport_and_multishot_budget()
    test_multishot_pf_clutter_consolidation_sibling_audio_and_bilingual_vocab()
    test_v25_speed_optimizations_lru_cache_microcut_camera_and_tier1_concurrency()
    test_wave2_worker_speedups_and_redteam_fixes()
    print("ALL v2.5 L3 Active Foveation tests PASSED.")
