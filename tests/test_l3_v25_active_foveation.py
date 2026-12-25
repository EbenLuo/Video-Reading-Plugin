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
    print("ALL v2.5 L3 Active Foveation tests PASSED.")
