"""Offline deterministic CPU unit & integration tests for v2.3 Prompt-Free Auto-Entity Discovery
(Motion-Salient + Hand-Object Interaction) and Multi-Shot Cross-Cut Re-ID (`server/l3/auto_reid.py`).
"""

from __future__ import annotations

import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from l3.auto_reid import (  # noqa: E402
    discover_shot_entities,
    track_entities_auto_reid,
)
from l3.camera_motion import analyze_camera_motion  # noqa: E402
from l3.entity_tracker import has_explicit_prompts  # noqa: E402
from l3.flow_tracker import compute_dense_residual_flow  # noqa: E402
from l3.tier2_pipeline import run_tier2_window_analysis  # noqa: E402
from utils import resolve_video_target  # noqa: E402
import video_reader_mcp  # noqa: E402


def _make_striped_patch(h: int, w: int, base_rgb: tuple[int, int, int], stripe_rgb: tuple[int, int, int], vertical: bool = True) -> np.ndarray:
    patch = np.zeros((h, w, 3), dtype=np.uint8)
    patch[:, :] = base_rgb
    step = max(4, min(h, w) // 6)
    if vertical:
        for x in range(0, w, step * 2):
            patch[:, x : min(w, x + step)] = stripe_rgb
    else:
        for y in range(0, h, step * 2):
            patch[y : min(h, y + step), :] = stripe_rgb
    cv2.rectangle(patch, (0, 0), (w - 1, h - 1), (245, 245, 245), 2)
    return patch


def _make_textured_bg(h: int, w: int, seed: int, base_rgb: tuple[int, int, int]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bg = np.full((h, w, 3), base_rgb, dtype=np.uint8)
    for _ in range(220):
        x = int(rng.integers(0, max(1, w - 18)))
        y = int(rng.integers(0, max(1, h - 18)))
        delta = rng.integers(-22, 23, size=3)
        col = tuple(int(np.clip(base_rgb[c] + delta[c], 10, 245)) for c in range(3))
        cv2.rectangle(bg, (x, y), (x + 12, y + 12), col, -1)
    return bg


def _make_pan_unknown_object(n_frames: int = 12, h: int = 240, w: int = 424) -> tuple[list[np.ndarray], list[float]]:
    bg = _make_textured_bg(h, w + n_frames * 10 + 40, seed=101, base_rgb=(42, 48, 56))
    obj = _make_striped_patch(60, 56, (235, 65, 50), (255, 210, 70), vertical=True)
    frames, ts = [], []
    for i in range(n_frames):
        f = bg[:, i * 6 : i * 6 + w].copy()
        fx = 36 + i * 16
        if fx + 56 < w:
            f[90:150, fx : fx + 56] = obj
        frames.append(f)
        ts.append(round(i * 0.25, 3))
    return frames, ts


def test_prompt_free_unknown_moving_object_discovery() -> None:
    assert has_explicit_prompts("auto") is False
    assert has_explicit_prompts("  auto , ") is False
    assert has_explicit_prompts("person") is True

    frames, ts = _make_pan_unknown_object(12)
    flow_res = compute_dense_residual_flow(frames, ts, use_gpu=False)
    assert len(flow_res.get("frame_proposals") or []) >= 4, f"Expected per-frame residual proposals: {flow_res}"

    with tempfile.TemporaryDirectory() as td:
        ov = Path(td) / "auto_ov.jpg"
        res = track_entities_auto_reid(
            frames,
            ts,
            prompts=None,
            flow_frame_proposals=flow_res["frame_proposals"],
            use_gpu=False,
            overlay_path=ov,
        )
        assert res["discovery_mode"] == "prompt_free_auto"
        assert res["entity_count"] >= 1, f"Failed to auto-discover unknown moving object: {res}"
        assert res["auto_discovered_count"] >= 1
        ent = res["entities"][0]
        assert ent["label"] == "moving_object"
        assert "motion" in ent["discovery_source"]
        assert "right" in ent["direction"], f"Expected rightward motion, got {ent}"
        assert ov.is_file() and ov.stat().st_size > 1000


def test_hand_object_interaction_discovery_and_priority() -> None:
    """Tests BOTH stationary unknown-object rescue adjacent to a hand AND hand-touched priority boost."""
    h, w = 240, 384
    bg = np.full((h, w, 3), (45, 50, 55), dtype=np.uint8)
    # Object A (left): vivid orange-red small unknown object touched by hand
    obj_a = _make_striped_patch(44, 44, (240, 85, 40), (255, 220, 90), vertical=False)
    # Object B (right): much larger static distractor far from hand
    obj_b = _make_striped_patch(76, 76, (60, 140, 220), (140, 200, 250), vertical=True)

    frames, ts = [], []
    for i in range(6):
        f = bg.copy()
        # Hand-like region immediately left of Object A: x=[54..102], y=[92..140]
        cv2.rectangle(f, (54, 92), (102, 140), (210, 170, 145), -1)
        # Object A directly adjacent at x=[106..150], y=[94..138]
        f[94:138, 106:150] = obj_a
        # Distractor Object B far away at x=[270..346], y=[80..156]
        f[80:156, 270:346] = obj_b
        frames.append(f)
        ts.append(round(i * 0.25, 3))

    hand_box_norm = [54 / w, 92 / h, 102 / w, 140 / h]
    seeds, meta = discover_shot_entities(
        frames,
        prompts=None,
        shot_flow_proposals=[],
        hand_boxes_by_frame={1: [hand_box_norm]},
        max_entities=3,
        use_gpu=False,
    )
    assert meta["mode"] == "prompt_free_auto"
    assert len(seeds) >= 1, f"Failed to rescue stationary unknown object adjacent to hand: {meta}"
    top = seeds[0]
    assert top["hand_touched"] is True
    assert top["label"] == "hand_manipulated_object"
    cx = 0.5 * (top["bbox_norm"][0] + top["bbox_norm"][2])
    assert 0.24 <= cx <= 0.44, f"Rescued box missed Object A near hand: {top}"


def test_cross_cut_reid_positive_and_aba_cutaway() -> None:
    """3-shot A -> B -> A sequence with hard cuts, background change, and position shift:
    Shot 0 (Obj A on dark forest) -> Shot 1 (Obj B on light sand) -> Shot 2 (Obj A on light sand, shifted).
    Must stitch Shot 0 & Shot 2 to the SAME Global ID and keep Shot 1 distinct!"""
    h, w = 240, 384
    bg_dark = _make_textured_bg(h, w, seed=11, base_rgb=(28, 52, 34))
    bg_sand = _make_textured_bg(h, w, seed=22, base_rgb=(195, 182, 150))
    bg_slate = _make_textured_bg(h, w, seed=33, base_rgb=(70, 75, 95))

    obj_a = _make_striped_patch(62, 58, (230, 50, 45), (255, 225, 70), vertical=True)
    obj_b = _make_striped_patch(62, 58, (40, 95, 235), (170, 230, 255), vertical=False)

    frames, ts = [], []
    # Shot 0 (frames 0..5): Obj A moving right on dark forest background
    for i in range(6):
        f = bg_dark.copy()
        x = 30 + i * 16
        f[85:147, x : x + 58] = obj_a
        frames.append(f)
        ts.append(round(i * 0.25, 3))
    # Shot 1 (frames 6..11): Cutaway to Obj B moving down-left on sand background
    for i in range(6):
        f = bg_sand.copy()
        x = 240 - i * 16
        f[50 + i * 8 : 112 + i * 8, x : x + 58] = obj_b
        frames.append(f)
        ts.append(round((6 + i) * 0.25, 3))
    # Shot 2 (frames 12..17): Cut back to Obj A on TOTALLY DIFFERENT slate background & right side!
    for i in range(6):
        f = bg_slate.copy()
        x = 220 + i * 14
        f[110:172, x : x + 58] = obj_a
        frames.append(f)
        ts.append(round((12 + i) * 0.25, 3))

    cam_rep = analyze_camera_motion(frames, ts, work_width=384)
    assert len(cam_rep.shots) == 3, f"Expected 3 detected shots, got {cam_rep.to_dict()}"
    flow_res = compute_dense_residual_flow(frames, ts, cut_timestamps=cam_rep.cut_timestamps, use_gpu=False)

    with tempfile.TemporaryDirectory() as td:
        ov = Path(td) / "reid_aba.jpg"
        res = track_entities_auto_reid(
            frames,
            ts,
            prompts=None,
            shots=[s.to_dict() for s in cam_rep.shots],
            cut_timestamps=cam_rep.cut_timestamps,
            flow_frame_proposals=flow_res["frame_proposals"],
            use_gpu=False,
            overlay_path=ov,
        )
        assert res["shot_count"] == 3
        assert res["entity_count"] == 2, f"Expected exactly 2 global entities (Obj A stitched 0->2 + Obj B in 1), got {res}"
        assert res["cross_cut_reid_count"] == 1, f"Expected 1 cross-cut Re-ID (Shot 0 -> Shot 2), got {res}"
        stitched = [e for e in res["entities"] if e["shot_ids_present"] == [0, 2]]
        distinct = [e for e in res["entities"] if e["shot_ids_present"] == [1]]
        assert len(stitched) == 1 and len(distinct) == 1, f"Bad shot grouping: {res['entities']}"
        ev = stitched[0]["cross_cut_reid_events"][0]
        assert ev["from_shot"] == 0 and ev["to_shot"] == 2 and ev["similarity"] >= 0.70
        assert ov.is_file() and ov.stat().st_size > 1000


def test_cross_cut_reid_two_object_swap_and_negative_control() -> None:
    """Verifies BOTH (1) 2-object left<->right swap across a hard cut keeps exact Global IDs with 0 swaps,
    and (2) 2 visually distinct objects at identical position across a cut produce 0 false merges."""
    h, w = 240, 384
    bg1 = _make_textured_bg(h, w, seed=41, base_rgb=(35, 42, 48))
    bg2 = _make_textured_bg(h, w, seed=42, base_rgb=(175, 165, 145))
    red_obj = _make_striped_patch(56, 54, (235, 45, 45), (255, 215, 65), vertical=True)
    grn_obj = _make_striped_patch(56, 54, (45, 200, 75), (210, 255, 140), vertical=False)
    blu_obj = _make_striped_patch(56, 54, (40, 85, 235), (160, 225, 255), vertical=False)

    # 1. Two-object swap across hard cut: Shot 0 (Red left, Green right) -> Shot 1 (Green left, Red right)
    frames_sw, ts_sw = [], []
    for i in range(6):
        f = bg1.copy()
        f[85:141, 30 + i * 8 : 84 + i * 8] = red_obj
        f[85:141, 290 - i * 8 : 344 - i * 8] = grn_obj
        frames_sw.append(f)
        ts_sw.append(round(i * 0.25, 3))
    for i in range(6):
        f = bg2.copy()
        # Positions SWAPPED across cut!
        f[85:141, 30 + i * 8 : 84 + i * 8] = grn_obj
        f[85:141, 290 - i * 8 : 344 - i * 8] = red_obj
        frames_sw.append(f)
        ts_sw.append(round((6 + i) * 0.25, 3))

    shots_sw = [
        {"shot_id": 0, "start_idx": 0, "end_idx": 5},
        {"shot_id": 1, "start_idx": 6, "end_idx": 11},
    ]
    seeds_sw = {
        0: [
            {"label": "moving_object", "seed_frame_idx": 0, "bbox_px": [30.0, 85.0, 84.0, 141.0]},
            {"label": "moving_object", "seed_frame_idx": 0, "bbox_px": [290.0, 85.0, 344.0, 141.0]},
        ],
        1: [
            {"label": "moving_object", "seed_frame_idx": 0, "bbox_px": [30.0, 85.0, 84.0, 141.0]},
            {"label": "moving_object", "seed_frame_idx": 0, "bbox_px": [290.0, 85.0, 344.0, 141.0]},
        ],
    }
    res_sw = track_entities_auto_reid(
        frames_sw,
        ts_sw,
        shots=shots_sw,
        cut_timestamps=[1.5],
        seed_overrides_by_shot=seeds_sw,
        use_gpu=False,
    )
    assert res_sw["entity_count"] == 2 and res_sw["cross_cut_reid_count"] == 2, f"Swap Re-ID failed: {res_sw}"
    # Red started on LEFT (start_cx < 0.35) and ended on RIGHT (end_cx > 0.60)
    # Green started on RIGHT (start_cx > 0.65) and ended on LEFT (end_cx < 0.40)
    for ent in res_sw["entities"]:
        sx = 0.5 * (ent["start_bbox_norm"][0] + ent["start_bbox_norm"][2])
        ex = 0.5 * (ent["end_bbox_norm"][0] + ent["end_bbox_norm"][2])
        assert abs(ex - sx) >= 0.40, f"ID switched instead of following swapped object! {ent}"

    # 2. Negative control: Red object in Shot 0 vs Blue object at IDENTICAL coords in Shot 1 -> 0 false merges!
    frames_neg, ts_neg = [], []
    for i in range(5):
        f = bg1.copy()
        f[90:146, 150:204] = red_obj
        frames_neg.append(f)
        ts_neg.append(round(i * 0.25, 3))
    for i in range(5):
        f = bg2.copy()
        f[90:146, 150:204] = blu_obj
        frames_neg.append(f)
        ts_neg.append(round((5 + i) * 0.25, 3))

    res_neg = track_entities_auto_reid(
        frames_neg,
        ts_neg,
        shots=[{"shot_id": 0, "start_idx": 0, "end_idx": 4}, {"shot_id": 1, "start_idx": 5, "end_idx": 9}],
        cut_timestamps=[1.25],
        seed_overrides_by_shot={
            0: [{"label": "moving_object", "seed_frame_idx": 0, "bbox_px": [150.0, 90.0, 204.0, 146.0]}],
            1: [{"label": "moving_object", "seed_frame_idx": 0, "bbox_px": [150.0, 90.0, 204.0, 146.0]}],
        },
        use_gpu=False,
    )
    assert res_neg["cross_cut_reid_count"] == 0 and res_neg["entity_count"] == 2, f"False merge on Red vs Blue! {res_neg}"


def test_tier2_end_to_end_prompt_free_and_mcp_formatting() -> None:
    """Runs full run_tier2_window_analysis(..., entity_prompts=None) on a 2-shot MP4 & formats MCP output."""
    h, w = 240, 384
    bg1 = _make_textured_bg(h, w, seed=61, base_rgb=(30, 48, 35))
    bg2 = _make_textured_bg(h, w, seed=62, base_rgb=(188, 175, 145))
    obj = _make_striped_patch(58, 54, (235, 60, 45), (255, 225, 80), vertical=True)
    frames = []
    for i in range(10):
        f = bg1.copy()
        f[85:143, 30 + i * 14 : 84 + i * 14] = obj
        frames.append(f)
    for i in range(10):
        f = bg2.copy()
        f[95:153, 210 + i * 10 : 264 + i * 10] = obj
        frames.append(f)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        vpath = tmp / "two_shot_auto.mp4"
        with av.open(str(vpath), mode="w", format="mp4", options={"movflags": "faststart"}) as out:
            s = out.add_stream("libx264", rate=10)
            s.codec_context.width = w
            s.codec_context.height = h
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

        t2 = run_tier2_window_analysis(
            vpath,
            tmp / "t2",
            0.0,
            2.0,
            entity_prompts=None,
            analysis_fps=5.0,
            run_flow=True,
            run_entities=True,
            run_cotracker=False,
            export_bundle=False,
            use_gpu=False,
        )
        ents = t2["entities_tracking"]
        assert ents["discovery_mode"] == "prompt_free_auto"
        assert ents["shot_count"] == 2
        assert ents["cross_cut_reid_count"] >= 1, f"Expected cross-cut Re-ID in Tier-2 E2E: {ents}"

        target = resolve_video_target("https://www.youtube.com/watch?v=v23reidtest")
        md = video_reader_mcp._format_l3_tier2_markdown(t2, target)
        assert "无提示自动实体发现" in md and "跨切镜保号" in md, f"Missing v2.3 fields in MCP markdown:\n{md}"


if __name__ == "__main__":
    test_prompt_free_unknown_moving_object_discovery()
    print("PASS test_prompt_free_unknown_moving_object_discovery")
    test_hand_object_interaction_discovery_and_priority()
    print("PASS test_hand_object_interaction_discovery_and_priority")
    test_cross_cut_reid_positive_and_aba_cutaway()
    print("PASS test_cross_cut_reid_positive_and_aba_cutaway")
    test_cross_cut_reid_two_object_swap_and_negative_control()
    print("PASS test_cross_cut_reid_two_object_swap_and_negative_control")
    test_tier2_end_to_end_prompt_free_and_mcp_formatting()
    print("PASS test_tier2_end_to_end_prompt_free_and_mcp_formatting")
    print("ALL_L3_V23_AUTO_REID_TESTS_PASSED")
