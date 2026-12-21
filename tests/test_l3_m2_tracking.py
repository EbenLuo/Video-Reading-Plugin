"""Offline unit & integration tests for M2 Tier-2 deep dynamic vision modules
(`flow_tracker.py`, `entity_tracker.py`, `tier2_pipeline.py`).

Runs deterministically on CPU (`use_gpu=False`) so CI/sandbox verifies all math, occlusion
event logic, overlays, and ClipBundle wiring without requiring GPU exclusivity.
"""

from __future__ import annotations

import math
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from l3.entity_tracker import (  # noqa: E402
    detect_entities_yoloe,
    has_explicit_prompts,
    parse_entity_prompts,
    propagate_entities_sam2,
)
from l3.flow_tracker import compute_dense_residual_flow, track_points_cotracker3  # noqa: E402
from l3.tier2_pipeline import run_tier2_window_analysis  # noqa: E402
from l3.worker import _sanitize_json, dispatch_request  # noqa: E402
from l3.model_host import ModelHost  # noqa: E402


def _make_pan_plus_moving_fg(n_frames: int = 16, h: int = 240, w: int = 424) -> tuple[list[np.ndarray], list[float]]:
    """Background pans left (-6 px/frame) while a textured foreground box moves right (+14 px/frame)."""
    rng = np.random.default_rng(77)
    bg = np.full((h, w + n_frames * 10 + 40, 3), 38, dtype=np.uint8)
    for _ in range(300):
        x = int(rng.integers(5, bg.shape[1] - 25))
        y = int(rng.integers(5, h - 25))
        col = tuple(int(c) for c in rng.integers(60, 210, 3))
        cv2.rectangle(bg, (x, y), (x + 14, y + 14), col, -1)

    frames: list[np.ndarray] = []
    ts: list[float] = []
    for i in range(n_frames):
        pan_x = i * 6
        f = bg[:, pan_x : pan_x + w].copy()
        fx = 40 + i * 14
        if fx + 54 < w:
            cv2.rectangle(f, (fx, 85), (fx + 54, 155), (245, 70, 50), -1)
            cv2.circle(f, (fx + 27, 120), 14, (255, 255, 255), 2)
        frames.append(f)
        ts.append(i * 0.25)
    return frames, ts


def test_dense_residual_flow_decoupling() -> None:
    frames, ts = _make_pan_plus_moving_fg(10)
    with tempfile.TemporaryDirectory() as td:
        ov = Path(td) / "flow_ov.jpg"
        res = compute_dense_residual_flow(frames, ts, use_gpu=False, overlay_path=ov)
        assert res["backend"] == "opencv_dis_cpu"
        assert res["pair_count"] == 9
        assert res["mean_camera_flow_px"] >= 3.5, f"Expected camera pan flow, got {res}"
        assert res["peak_residual_flow_px"] >= 3.0, f"Expected foreground residual peak, got {res}"
        assert len(res["proposals"]) >= 1, f"Expected >=1 moving foreground proposal: {res}"
        assert ov.exists() and ov.stat().st_size > 1000

    try:
        compute_dense_residual_flow(frames, ts[:-2], use_gpu=False)
        raise AssertionError("Mismatched timestamps must raise ValueError")
    except ValueError:
        pass


def test_point_tracking_camera_compensation() -> None:
    frames, ts = _make_pan_plus_moving_fg(12)
    with tempfile.TemporaryDirectory() as td:
        ov = Path(td) / "tracks_ov.jpg"
        ct = track_points_cotracker3(frames, ts, grid_size=10, use_gpu=False, overlay_path=ov)
        assert ct.backend == "opencv_lk_cpu"
        assert ct.frame_count == 12
        assert ct.track_count == 100
        assert ct.active_track_count >= 1, f"Expected active foreground tracks: {ct.to_dict()}"
        assert "right" in ct.dominant_direction, f"Expected rightward compensated motion, got {ct.dominant_direction}"
        assert ov.exists() and ov.stat().st_size > 1000


def test_entity_propagation_cross_occlusion_reentry() -> None:
    assert parse_entity_prompts("person, ball; 人物，cup, person") == ["person", "ball", "人物", "cup"]

    # Build 12-frame sequence where a distinct textured target disappears during frames 4..7 (occluded!)
    # and re-appears cleanly in frames 8..11 -> must emit 2 visible_spans and 1 occlusion_event!
    rng = np.random.default_rng(9)
    h, w = 240, 360
    target = rng.integers(80, 250, (56, 56, 3), dtype=np.uint8)
    cv2.rectangle(target, (0, 0), (55, 55), (255, 255, 255), 3)

    frames: list[np.ndarray] = []
    ts: list[float] = []
    for i in range(12):
        f = np.full((h, w, 3), 25, dtype=np.uint8)
        if i < 4 or i >= 8:
            x = 30 + i * 20
            f[90:146, x : x + 56] = target
        else:
            # Solid occluder covers the region completely
            cv2.rectangle(f, (60, 40), (260, 210), (15, 15, 20), -1)
        frames.append(f)
        ts.append(i * 0.25)

    seed = [{"obj_id": 1, "label": "box_target", "seed_frame_idx": 0, "bbox_px": [30.0, 90.0, 86.0, 146.0], "conf": 0.95}]
    with tempfile.TemporaryDirectory() as td:
        ov = Path(td) / "ent_ov.jpg"
        res = propagate_entities_sam2(frames, ts, seed, use_gpu=False, overlay_path=ov)
        assert res["entity_count"] == 1
        ent = res["entities"][0]
        assert len(ent["visible_spans"]) == 2, f"Expected 2 visible spans across occlusion, got {ent}"
        assert res["total_occlusion_reentries"] == 1 and len(ent["occlusion_events"]) == 1, f"Missed occlusion reentry: {ent}"
        occ = ent["occlusion_events"][0]
        assert occ["reappeared_t"] > occ["disappeared_t"]
        assert ent["direction"] == "right"
        assert ov.exists() and ov.stat().st_size > 1000


def test_tier2_pipeline_end_to_end_cpu() -> None:
    frames, _ = _make_pan_plus_moving_fg(20)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        vpath = tmp / "pan_fg.mp4"
        with av.open(str(vpath), mode="w", format="mp4", options={"movflags": "faststart"}) as out:
            s = out.add_stream("libx264", rate=10)
            s.codec_context.width = frames[0].shape[1]
            s.codec_context.height = frames[0].shape[0]
            s.codec_context.pix_fmt = "yuv420p"
            s.codec_context.options = {"preset": "ultrafast", "crf": "23"}
            for i, rgb in enumerate(frames):
                vf = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv420p")
                vf.pts = i
                vf.time_base = Fraction(1, 10)
                for p in s.encode(vf):
                    out.mux(p)
            for p in s.encode(None):
                out.mux(p)

        t2_dir = tmp / "tier2_out"
        res = run_tier2_window_analysis(
            vpath,
            t2_dir,
            0.0,
            2.0,
            analysis_fps=5.0,
            run_flow=True,
            run_entities=False,
            run_cotracker=True,
            export_bundle=True,
            include_slowmo=True,
            use_gpu=False,
        )
        assert (t2_dir / "l3_tier2.json").exists()
        assert res["dense_flow"]["overlay_path"] and Path(res["dense_flow"]["overlay_path"]).exists()
        assert res["point_tracking"]["overlay_path"] and Path(res["point_tracking"]["overlay_path"]).exists()
        cb = res["clip_bundle"]
        assert cb and Path(cb["clip_path"]).exists()
        assert Path(cb["slowmo_path"]).exists()
        assert Path(cb["contact_sheet_path"]).exists()
        assert Path(cb["sidecar_path"]).exists()


def test_m2_redteam_audit_regressions() -> None:
    """Covers P0/P1/P2 audit fixes: entity-guided cam compensation, static UI suppression,
    late seed_frame_idx, non-ASCII/CJK overlays, grayscale/RGBA frames, YOLOE failure fallback,
    and worker JSON sanitization / non-dict guard."""
    frames, ts = _make_pan_plus_moving_fg(12)
    h, w = frames[0].shape[:2]

    # 1. P0 #1: Custom foreground entity queries must NOT cancel their own motion via camera median!
    #    Anchor points on the moving box at frame 2 (late fi > 0) where fx = 40 + 2*14 = 68..122, y=85..155
    q_late = [
        (2, (68 + 27) / w, 120 / h),
        (2, (68 + 18) / w, 108 / h),
        (2, (68 + 36) / w, 132 / h),
    ]
    ct_ent = track_points_cotracker3(frames, ts, grid_size=0, query_points_norm=q_late, use_gpu=False)
    assert ct_ent.track_count == len(q_late), f"Support grid leaked into track_count: {ct_ent.track_count}"
    assert ct_ent.active_track_count >= 1, f"Entity foreground motion was cancelled! {ct_ent.to_dict()}"
    assert "right" in ct_ent.dominant_direction, f"Expected rightward foreground motion, got {ct_ent.dominant_direction}"

    # 2. P0 #5: Static UI chrome mask must suppress stationary UI panels from residual flow proposals!
    static_mask = np.zeros((h, w), dtype=bool)
    static_mask[:, :80] = True  # Left sidebar stays static while viewport pans
    ui_frames = []
    for f in frames[:8]:
        f_ui = f.copy()
        f_ui[:, :80] = (35, 35, 40)
        cv2.putText(f_ui, "MENU", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
        ui_frames.append(f_ui)
    res_ui = compute_dense_residual_flow(ui_frames, ts[:8], static_mask=static_mask, use_gpu=False)
    for prop in res_ui["proposals"]:
        cx = 0.5 * (prop["bbox_norm"][0] + prop["bbox_norm"][2])
        assert cx >= 80.0 / w - 0.02, f"Static UI chrome falsely proposed as moving foreground: {prop}"

    # 3. P1 #11 + P2 #17: Non-ASCII/CJK overlay path, CJK label, grayscale/RGBA input normalization
    gray_frames = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames[:6]]
    rgba_frames = [np.dstack([f, np.full((h, w, 1), 255, dtype=np.uint8)]) for f in frames[:6]]
    res_g = compute_dense_residual_flow(gray_frames, ts[:6], use_gpu=False)
    assert res_g["pair_count"] == 5
    with tempfile.TemporaryDirectory() as td:
        cjk_dir = Path(td) / "中文目录_测试"
        ov_ent = cjk_dir / "实体追踪.jpg"
        ov_fl = cjk_dir / "光流热图.jpg"
        ov_tr = cjk_dir / "轨迹图.jpg"
        compute_dense_residual_flow(rgba_frames, ts[:6], use_gpu=False, overlay_path=ov_fl)
        track_points_cotracker3(rgba_frames, ts[:6], grid_size=4, use_gpu=False, overlay_path=ov_tr)
        seed_cjk = [{"label": "移动物体", "seed_frame_idx": 0, "bbox_px": [40.0, 85.0, 94.0, 155.0]}]
        ent_res = propagate_entities_sam2(rgba_frames, ts[:6], seed_cjk, use_gpu=False, overlay_path=ov_ent)
        assert ov_fl.is_file() and ov_fl.stat().st_size > 1000
        assert ov_tr.is_file() and ov_tr.stat().st_size > 1000
        assert ov_ent.is_file() and ov_ent.stat().st_size > 1000
        assert ent_res["entities"][0]["seed_bbox_norm"] is not None
        assert "first_visible_frame_idx" in ent_res["entities"][0]

    # 4. P0 #1 helper: whitespace prompts must NOT count as explicit prompts
    assert has_explicit_prompts("   , ; ") is False
    assert has_explicit_prompts("person") is True

    # 5. P0 #6: detect_entities_yoloe gracefully degrades when loader fails
    import l3.entity_tracker as et_mod

    orig_loader = et_mod._load_yoloe_model
    try:
        et_mod._load_yoloe_model = lambda: (_ for _ in ()).throw(FileNotFoundError("missing yoloe weights"))
        seeds_err, meta_err = detect_entities_yoloe(frames[:3], prompts="person", use_gpu=False)
        assert seeds_err == [] and meta_err["backend"] == "yoloe_unavailable" and "missing" in meta_err["error"]
    finally:
        et_mod._load_yoloe_model = orig_loader

    # 6. P2 #17: tier2_pipeline rejects NaN/Inf bounds cleanly
    with tempfile.TemporaryDirectory() as td:
        try:
            run_tier2_window_analysis(Path(td) / "none.mp4", Path(td) / "out", float("nan"), 5.0, use_gpu=False)
            raise AssertionError("NaN start_sec must raise ValueError")
        except ValueError:
            pass

    # 7. P0 #3: worker dispatch_request rejects non-dict JSON/params & _sanitize_json strips NaN/Inf/Path/NumPy
    mh = ModelHost()
    resp_arr, stop_arr = dispatch_request(["not", "a", "dict"], mh)
    assert resp_arr["ok"] is False and stop_arr is False
    resp_bp, _ = dispatch_request({"id": "x", "method": "health", "params": [1, 2]}, mh)
    assert resp_bp["ok"] is False
    import json

    cleaned = _sanitize_json({"nan": float("nan"), "inf": float("inf"), "p": Path("a/b"), "np": np.float32(1.5)})
    s_json = json.dumps(cleaned, allow_nan=False)
    parsed = json.loads(s_json)
    assert parsed["nan"] is None and parsed["inf"] is None and parsed["p"] == str(Path("a/b")) and abs(parsed["np"] - 1.5) < 1e-4


if __name__ == "__main__":
    test_dense_residual_flow_decoupling()
    print("PASS test_dense_residual_flow_decoupling")
    test_point_tracking_camera_compensation()
    print("PASS test_point_tracking_camera_compensation")
    test_entity_propagation_cross_occlusion_reentry()
    print("PASS test_entity_propagation_cross_occlusion_reentry")
    test_tier2_pipeline_end_to_end_cpu()
    print("PASS test_tier2_pipeline_end_to_end_cpu")
    test_m2_redteam_audit_regressions()
    print("PASS test_m2_redteam_audit_regressions")
    print("ALL_L3_M2_TRACKING_TESTS_PASSED")
