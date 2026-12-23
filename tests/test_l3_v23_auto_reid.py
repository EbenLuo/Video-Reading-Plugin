"""Offline deterministic CPU unit & red-team regression suite for v2.3 Prompt-Free Auto-Entity Discovery
(Motion-Salient + Hand-Object Interaction), Multi-Shot Cross-Cut Re-ID, and MCP Routing Hardening.
"""

from __future__ import annotations

import json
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

from l3.auto_reid import (  # noqa: E402
    _TrackletAppearance,
    _build_shot_ranges,
    _compute_appearance_similarity,
    _extract_tracklet_appearance,
    _solve_max_weight_bipartite,
    discover_motion_salient_seeds,
    discover_shot_entities,
    track_entities_auto_reid,
)
from l3.camera_motion import analyze_camera_motion  # noqa: E402
from l3.clip_bundle import export_clip_bundle  # noqa: E402
from l3.entity_tracker import has_explicit_prompts, parse_entity_prompts  # noqa: E402
from l3.flow_tracker import _extract_residual_proposals, compute_dense_residual_flow  # noqa: E402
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
    assert parse_entity_prompts("person, auto") == ["person"]
    assert "auto" not in parse_entity_prompts("auto")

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
    """Tests: (1) stationary unknown-object rescue adjacent to a hand, (2) TRUE priority boost over a
    larger competing moving distractor Object B, (3) 2 hands side-by-side do NOT hallucinate each other,
    and (4) malformed/NaN/OOB hand boxes never crash or hallucinate."""
    h, w = 240, 384
    bg = np.full((h, w, 3), (45, 50, 55), dtype=np.uint8)
    obj_a = _make_striped_patch(44, 44, (240, 85, 40), (255, 220, 90), vertical=False)
    obj_b = _make_striped_patch(76, 76, (60, 140, 220), (140, 200, 250), vertical=True)

    frames, ts = [], []
    for i in range(6):
        f = bg.copy()
        # Hand immediately left of Object A: x=[54..102], y=[92..140]
        cv2.rectangle(f, (54, 92), (102, 140), (210, 170, 145), -1)
        f[94:138, 106:150] = obj_a
        # Larger distractor Object B actively moving on the right side!
        bx = 240 + i * 8
        f[80:156, bx : bx + 76] = obj_b
        frames.append(f)
        ts.append(round(i * 0.25, 3))

    flow_res = compute_dense_residual_flow(frames, ts, use_gpu=False)
    hand_box_norm = [54 / w, 92 / h, 102 / w, 140 / h]
    seeds, meta = discover_shot_entities(
        frames,
        prompts=None,
        shot_flow_proposals=flow_res["frame_proposals"],
        hand_boxes_by_frame={1: [hand_box_norm]},
        max_entities=3,
        use_gpu=False,
    )
    assert meta["mode"] == "prompt_free_auto"
    assert len(seeds) >= 2, f"Expected BOTH hand-touched Object A and competing moving Object B: {seeds}"
    # Hand-touched Object A MUST outrank larger/faster distractor Object B!
    assert seeds[0]["hand_touched"] is True and seeds[1]["hand_touched"] is False, f"Priority failed: {seeds}"
    cx0 = 0.5 * (seeds[0]["bbox_norm"][0] + seeds[0]["bbox_norm"][2])
    assert 0.24 <= cx0 <= 0.46, f"Top hand-touched box missed Object A near hand: {seeds[0]}"

    # Pure stationary rescue (zero flow proposals): hand rescues stationary unlabeled Object A via local Lab contrast
    seeds_stat, _ = discover_shot_entities(
        [frames[0], frames[0]],
        prompts=None,
        shot_flow_proposals=[],
        hand_boxes_by_frame={0: [hand_box_norm]},
        max_entities=3,
        use_gpu=False,
    )
    assert len(seeds_stat) == 1 and seeds_stat[0]["label"] == "hand_manipulated_object" and seeds_stat[0]["hand_touched"] is True

    # 2 hands side-by-side with NO object -> must NOT mutually rescue each other as fake objects!
    f_two_hands = bg.copy()
    cv2.rectangle(f_two_hands, (90, 90), (138, 138), (210, 170, 145), -1)
    cv2.rectangle(f_two_hands, (148, 90), (196, 138), (210, 170, 145), -1)
    s_2h, _ = discover_shot_entities(
        [f_two_hands, f_two_hands],
        prompts=None,
        hand_boxes_by_frame={0: [[90 / w, 90 / h, 138 / w, 138 / h], [148 / w, 90 / h, 196 / w, 138 / h]]},
        use_gpu=False,
    )
    assert len(s_2h) == 0, f"Two hands mutually hallucinated fake objects: {s_2h}"

    # Malformed / NaN / out-of-range hand boxes must NOT crash or hallucinate!
    s_bad, _ = discover_shot_entities(
        [bg, bg],
        prompts=None,
        hand_boxes_by_frame={0: [[0.1, 0.2, 0.3], [float("nan"), 0.1, 0.3, 0.4], [-0.2, 0.0, 1.3, 1.1]]},
        use_gpu=False,
    )
    assert len(s_bad) == 0, f"Malformed/NaN/OOB hand boxes hallucinated seeds: {s_bad}"


def test_p0_flow_alignment_small_object_and_cut_straddle() -> None:
    """Red-team regressions for P0-1 (forward flow frame_idx=k), P0-2 (<4% small object),
    P0-5 (_straddles_cut post-cut first pair), P1-1 (max_entities=0), P2 (empty/1-frame keys)."""
    # 1. <2 frames early return has frame_proposals & max_boxes=0 returns []
    empty_fl = compute_dense_residual_flow([np.zeros((64, 64, 3), dtype=np.uint8)], [0.0], use_gpu=False)
    assert "frame_proposals" in empty_fl and empty_fl["frame_proposals"] == []
    assert _extract_residual_proposals(np.ones((64, 64), dtype=np.float32) * 10.0, max_boxes=0) == []
    assert _extract_residual_proposals(np.ones((64, 64), dtype=np.float32) * 10.0, max_boxes=-1) == []

    # 2. Small 1.5% moving object (36x36 on 384x240) MUST appear in frame_proposals (no p95>=1.8 blindness!)
    h, w = 240, 384
    bg = _make_textured_bg(h, w, seed=7, base_rgb=(40, 45, 50))
    small_obj = _make_striped_patch(36, 36, (245, 80, 40), (255, 230, 90), vertical=True)
    frames_sm, ts_sm = [], []
    for i in range(6):
        f = bg.copy()
        x = 30 + i * 24
        f[100:136, x : x + 36] = small_obj
        frames_sm.append(f)
        ts_sm.append(round(i * 0.25, 3))
    fl_sm = compute_dense_residual_flow(frames_sm, ts_sm, use_gpu=False)
    assert len(fl_sm["frame_proposals"]) >= 3, f"Small <2% object blind in frame_proposals! {fl_sm}"
    # Verify forward-flow frame alignment: proposal stamped frame_idx=0 matches frame 0 x=[30..66], NOT frame 1 x=[54..90]!
    p0 = fl_sm["frame_proposals"][0]
    assert p0["frame_idx"] == 0, f"Expected frame_idx=0 for first pair, got {p0}"
    b0 = p0["proposals"][0]["bbox_norm"]
    cx0 = 0.5 * (b0[0] + b0[2]) * w
    assert abs(cx0 - 48.0) < abs(cx0 - 72.0), f"Forward flow box misaligned to k+1 instead of k: cx={cx0}"

    # 3. _straddles_cut preserves first valid in-shot pair (s0 -> s0+1) on a 2-frame post-cut shot!
    frames_cut = frames_sm[:4] + [bg.copy(), bg.copy()]
    frames_cut[4][100:136, 180:216] = small_obj
    frames_cut[5][100:136, 206:242] = small_obj
    ts_cut = [round(i * 0.25, 3) for i in range(6)]
    fl_cut = compute_dense_residual_flow(frames_cut, ts_cut, cut_timestamps=[1.0], use_gpu=False)
    f_idxs = [fp["frame_idx"] for fp in fl_cut["frame_proposals"]]
    assert 4 in f_idxs and 3 not in f_idxs, f"_straddles_cut failed (expected 4 in, 3 out): {f_idxs}"

    # 4. max_entities=0 / max_seeds=0 MUST return 0 seeds!
    assert discover_motion_salient_seeds(frames_sm, fl_sm["frame_proposals"], max_seeds=0) == []
    s0, _ = discover_shot_entities(frames_sm, shot_flow_proposals=fl_sm["frame_proposals"], max_entities=0, use_gpu=False)
    assert s0 == []


def test_p0_reid_color_separation_nan_safety_shot_ranges_and_kinematics() -> None:
    """Red-team regressions for P0-ReID-1 (Black vs White, Red vs Blue, 0.5x darker red, hflip),
    P0-ReID-2 (non-ascending obj_id metadata swap), P0-ReID-3 (NaN/Inf sem_emb),
    P0-ReID-4 (_build_shot_ranges unsorted/gapped), P1-1 (cross-cut direction), P1-6 (trajectory_samples)."""
    h, w = 128, 128
    def _make_app(rgb_col: tuple[int, int, int], *, stripe: tuple[int, int, int] | None = None, label: str = "car", sem: np.ndarray | None = None, hflip: bool = False) -> _TrackletAppearance:
        f = np.full((h, w, 3), (120, 120, 120), dtype=np.uint8)
        patch = _make_striped_patch(64, 64, rgb_col, stripe or rgb_col, vertical=True)
        if hflip:
            patch = cv2.flip(patch, 1)
        f[32:96, 32:96] = patch
        m = np.zeros((h, w), dtype=bool)
        m[32:96, 32:96] = True
        app = _extract_tracklet_appearance([f], {0: {1: m}}, shot_id=0, local_oid=1, label=label, conf=0.9, discovery_source="yoloe", hand_touched=False)
        assert app is not None
        app.sem_emb = sem
        return app

    # 1. Color separation on CPU & with high-sem_cos (0.96) GPU simulation
    e_same = np.zeros((16,), dtype=np.float32); e_same[0] = 1.0
    e_96 = np.zeros((16,), dtype=np.float32); e_96[0] = 0.96; e_96[1] = math.sqrt(1.0 - 0.96 ** 2)

    a_blk = _make_app((22, 22, 24), stripe=(32, 32, 34), sem=e_same)
    a_wht = _make_app((235, 235, 238), stripe=(225, 225, 228), sem=e_96)
    a_red = _make_app((230, 40, 40), stripe=(250, 120, 60), sem=e_same)
    a_red_dark = _make_app((125, 24, 24), stripe=(138, 65, 34), sem=e_96)
    a_red_flip = _make_app((230, 40, 40), stripe=(250, 120, 60), sem=e_96, hflip=True)
    a_blu = _make_app((35, 75, 235), stripe=(80, 155, 250), sem=e_96)

    sim_bw, _, _ = _compute_appearance_similarity(a_blk, a_wht)
    sim_rb, _, _ = _compute_appearance_similarity(a_red, a_blu)
    sim_rw, _, _ = _compute_appearance_similarity(a_red, a_wht)
    sim_rdark, _, _ = _compute_appearance_similarity(a_red, a_red_dark)
    sim_rflip, _, _ = _compute_appearance_similarity(a_red, a_red_flip)
    assert sim_bw < 0.60, f"Black vs White false merge! sim={sim_bw}"
    assert sim_rb < 0.60, f"Red vs Blue false merge! sim={sim_rb}"
    assert sim_rw < 0.60, f"Red vs White false merge! sim={sim_rw}"
    assert sim_rdark >= 0.66, f"0.5x darker Red false split! sim={sim_rdark}"
    assert sim_rflip >= 0.85, f"HFlip Red false split! sim={sim_rflip}"

    # 2. NaN / Inf sem_emb NEVER yields 1.0 false match and NEVER degrades Hungarian!
    e_nan = e_same.copy(); e_nan[0] = float("nan")
    e_inf = e_same.copy(); e_inf[0] = float("inf")
    a_red_nan = _make_app((230, 40, 40), stripe=(250, 120, 60), sem=e_nan)
    a_red_inf = _make_app((230, 40, 40), stripe=(250, 120, 60), sem=e_inf)
    s_nan, sc_nan, _ = _compute_appearance_similarity(a_red_nan, a_blu)
    s_inf, sc_inf, _ = _compute_appearance_similarity(a_red_inf, a_blu)
    assert math.isfinite(s_nan) and sc_nan is None and s_nan < 0.60, f"NaN emb false merge! {s_nan}"
    assert math.isfinite(s_inf) and sc_inf is None and s_inf < 0.60, f"Inf emb false merge! {s_inf}"
    mat_nan = np.array([[0.90, 0.95], [0.85, float("nan")]], dtype=np.float32)
    assign = _solve_max_weight_bipartite(mat_nan)
    assert set(assign) == {(0, 1), (1, 0)}, f"Hungarian degraded on NaN entry: {assign}"

    # 3. _build_shot_ranges handles unsorted / gapped / non-contiguous shots with 100% frame coverage
    ranges = _build_shot_ranges(10, [{"shot_id": 20, "start_idx": 6, "end_idx": 9}, {"shot_id": 10, "start_idx": 0, "end_idx": 3}])
    covered = [fi for sh in ranges for fi in range(sh["start_idx"], sh["end_idx"] + 1)]
    assert covered == list(range(10)), f"Missing/duplicate frames in _build_shot_ranges: {ranges}"
    assert 10 in ranges[0]["orig_shot_ids"] and 20 in ranges[1]["orig_shot_ids"]

    # 4. Non-ascending obj_id=[10, 2] MUST NOT swap metadata + cross-cut direction MUST be intra-shot RIGHT
    #    + 15-frame 2-shot trajectory_samples MUST include Shot 1!
    bg1 = _make_textured_bg(240, 384, seed=51, base_rgb=(35, 42, 48))
    bg2 = _make_textured_bg(240, 384, seed=52, base_rgb=(175, 165, 145))
    red_o = _make_striped_patch(52, 50, (235, 45, 45), (255, 215, 65), vertical=True)
    blu_o = _make_striped_patch(52, 50, (40, 85, 235), (160, 225, 255), vertical=False)
    frames_15, ts_15 = [], []
    # Shot 0 (0..7): Red drives RIGHT (x=220..290); Blue static left
    for i in range(8):
        f = bg1.copy()
        f[80:132, 220 + i * 10 : 270 + i * 10] = red_o
        f[150:202, 30:80] = blu_o
        frames_15.append(f); ts_15.append(round(i * 0.25, 3))
    # Shot 1 (8..14): Hard cut — Red re-enters left and STILL drives RIGHT (x=30..90)!
    for i in range(7):
        f = bg2.copy()
        f[80:132, 30 + i * 10 : 80 + i * 10] = red_o
        frames_15.append(f); ts_15.append(round((8 + i) * 0.25, 3))

    res_meta = track_entities_auto_reid(
        frames_15,
        ts_15,
        shots=[{"shot_id": 10, "start_idx": 0, "end_idx": 7}, {"shot_id": 20, "start_idx": 8, "end_idx": 14}],
        cut_timestamps=[2.0],
        seed_overrides_by_shot={
            10: [
                {"obj_id": 10, "label": "red_car", "discovery_source": "SRC_RED_10", "hand_touched": True, "seed_frame_idx": 0, "bbox_px": [220.0, 80.0, 270.0, 132.0]},
                {"obj_id": 2, "label": "blue_box", "discovery_source": "SRC_BLUE_2", "hand_touched": False, "seed_frame_idx": 0, "bbox_px": [30.0, 150.0, 80.0, 202.0]},
            ],
            20: [
                {"obj_id": 9, "label": "red_car", "discovery_source": "SRC_RED_S1", "hand_touched": False, "seed_frame_idx": 0, "bbox_px": [30.0, 80.0, 80.0, 132.0]},
            ],
        },
        use_gpu=False,
    )
    by_lbl = {e["label"]: e for e in res_meta["entities"]}
    assert by_lbl["red_car"]["discovery_source"] == "SRC_RED_10" and by_lbl["red_car"]["hand_touched"] is True
    assert by_lbl["blue_box"]["discovery_source"] == "SRC_BLUE_2" and by_lbl["blue_box"]["hand_touched"] is False
    assert by_lbl["red_car"]["direction"] == "right", f"Cross-cut direction inverted! {by_lbl['red_car']}"
    traj_shots = {pt["shot_id"] for pt in by_lbl["red_car"]["trajectory_samples"]}
    assert traj_shots == {0, 1}, f"trajectory_samples dropped Shot 1! {by_lbl['red_car']['trajectory_samples']}"


def test_cross_cut_reid_positive_and_aba_cutaway() -> None:
    """3-shot A -> B -> A sequence with hard cuts, background change, and position shift."""
    h, w = 240, 384
    bg_dark = _make_textured_bg(h, w, seed=11, base_rgb=(28, 52, 34))
    bg_sand = _make_textured_bg(h, w, seed=22, base_rgb=(195, 182, 150))
    bg_slate = _make_textured_bg(h, w, seed=33, base_rgb=(70, 75, 95))

    obj_a = _make_striped_patch(62, 58, (230, 50, 45), (255, 225, 70), vertical=True)
    obj_b = _make_striped_patch(62, 58, (40, 95, 235), (170, 230, 255), vertical=False)

    frames, ts = [], []
    for i in range(6):
        f = bg_dark.copy(); x = 30 + i * 16; f[85:147, x : x + 58] = obj_a
        frames.append(f); ts.append(round(i * 0.25, 3))
    for i in range(6):
        f = bg_sand.copy(); x = 240 - i * 16; f[50 + i * 8 : 112 + i * 8, x : x + 58] = obj_b
        frames.append(f); ts.append(round((6 + i) * 0.25, 3))
    for i in range(6):
        f = bg_slate.copy(); x = 220 + i * 14; f[110:172, x : x + 58] = obj_a
        frames.append(f); ts.append(round((12 + i) * 0.25, 3))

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
        assert res["entity_count"] == 2, f"Expected 2 global entities (Obj A 0->2 + Obj B 1), got {res}"
        assert res["cross_cut_reid_count"] == 1
        stitched = [e for e in res["entities"] if e["shot_ids_present"] == [0, 2]]
        distinct = [e for e in res["entities"] if e["shot_ids_present"] == [1]]
        assert len(stitched) == 1 and len(distinct) == 1
        ev = stitched[0]["cross_cut_reid_events"][0]
        assert ev["from_shot"] == 0 and ev["to_shot"] == 2 and ev["skipped_shots"] == [1] and ev["cut_t"] >= ev["before_t"]
        assert ov.is_file() and ov.stat().st_size > 1000


def test_cross_cut_reid_two_object_swap_and_negative_control() -> None:
    """2-object left<->right swap across hard cut keeps Global IDs; Red vs Blue at identical coords -> 0 merges."""
    h, w = 240, 384
    bg1 = _make_textured_bg(h, w, seed=41, base_rgb=(35, 42, 48))
    bg2 = _make_textured_bg(h, w, seed=42, base_rgb=(175, 165, 145))
    red_obj = _make_striped_patch(56, 54, (235, 45, 45), (255, 215, 65), vertical=True)
    grn_obj = _make_striped_patch(56, 54, (45, 200, 75), (210, 255, 140), vertical=False)
    blu_obj = _make_striped_patch(56, 54, (40, 85, 235), (160, 225, 255), vertical=False)

    frames_sw, ts_sw = [], []
    for i in range(6):
        f = bg1.copy()
        f[85:141, 30 + i * 8 : 84 + i * 8] = red_obj
        f[85:141, 290 - i * 8 : 344 - i * 8] = grn_obj
        frames_sw.append(f); ts_sw.append(round(i * 0.25, 3))
    for i in range(6):
        f = bg2.copy()
        f[85:141, 30 + i * 8 : 84 + i * 8] = grn_obj
        f[85:141, 290 - i * 8 : 344 - i * 8] = red_obj
        frames_sw.append(f); ts_sw.append(round((6 + i) * 0.25, 3))

    res_sw = track_entities_auto_reid(
        frames_sw,
        ts_sw,
        shots=[{"shot_id": 0, "start_idx": 0, "end_idx": 5}, {"shot_id": 1, "start_idx": 6, "end_idx": 11}],
        cut_timestamps=[1.5],
        seed_overrides_by_shot={
            0: [
                {"label": "moving_object", "seed_frame_idx": 0, "bbox_px": [30.0, 85.0, 84.0, 141.0]},
                {"label": "moving_object", "seed_frame_idx": 0, "bbox_px": [290.0, 85.0, 344.0, 141.0]},
            ],
            1: [
                {"label": "moving_object", "seed_frame_idx": 0, "bbox_px": [30.0, 85.0, 84.0, 141.0]},
                {"label": "moving_object", "seed_frame_idx": 0, "bbox_px": [290.0, 85.0, 344.0, 141.0]},
            ],
        },
        use_gpu=False,
    )
    assert res_sw["entity_count"] == 2 and res_sw["cross_cut_reid_count"] == 2
    for ent in res_sw["entities"]:
        sx = 0.5 * (ent["start_bbox_norm"][0] + ent["start_bbox_norm"][2])
        ex = 0.5 * (ent["end_bbox_norm"][0] + ent["end_bbox_norm"][2])
        assert abs(ex - sx) >= 0.40

    frames_neg, ts_neg = [], []
    for i in range(5):
        f = bg1.copy(); f[90:146, 150:204] = red_obj
        frames_neg.append(f); ts_neg.append(round(i * 0.25, 3))
    for i in range(5):
        f = bg2.copy(); f[90:146, 150:204] = blu_obj
        frames_neg.append(f); ts_neg.append(round((5 + i) * 0.25, 3))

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
    assert res_neg["cross_cut_reid_count"] == 0 and res_neg["entity_count"] == 2


def test_tier2_end_to_end_mcp_routing_and_rfc8259_json() -> None:
    """Tests Tier-2 E2E prompt-free + MCP routing (`auto` never hijacks `l3_bundle`/`diff`),
    markdown salience sorting + 0-entity reporting, and strict RFC-8259 NaN-free JSON."""
    assert video_reader_mcp._parse_explicit_track_entities("") == []
    assert video_reader_mcp._parse_explicit_track_entities("auto") == []
    assert video_reader_mcp._parse_explicit_track_entities("auto, ; ") == []
    assert video_reader_mcp._parse_explicit_track_entities("person, auto, ball") == ["person", "ball"]

    h, w = 240, 384
    bg1 = _make_textured_bg(h, w, seed=61, base_rgb=(30, 48, 35))
    bg2 = _make_textured_bg(h, w, seed=62, base_rgb=(188, 175, 145))
    obj = _make_striped_patch(58, 54, (235, 60, 45), (255, 225, 80), vertical=True)
    frames = []
    for i in range(10):
        f = bg1.copy(); f[85:143, 30 + i * 14 : 84 + i * 14] = obj; frames.append(f)
    for i in range(10):
        f = bg2.copy(); f[95:153, 210 + i * 10 : 264 + i * 10] = obj; frames.append(f)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        vpath = tmp / "two_shot_auto.mp4"
        with av.open(str(vpath), mode="w", format="mp4", options={"movflags": "faststart"}) as out:
            s = out.add_stream("libx264", rate=10)
            s.codec_context.width = w; s.codec_context.height = h
            s.codec_context.pix_fmt = "yuv420p"; s.codec_context.options = {"preset": "ultrafast", "crf": "23"}
            for i, rgb in enumerate(frames):
                vf = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv420p")
                vf.pts = i; vf.time_base = Fraction(1, 10)
                for p in s.encode(vf):
                    out.mux(p)
            for p in s.encode(None):
                out.mux(p)

        # 1. Strict RFC-8259 JSON in ClipBundle even with NaN in audio_events!
        cb = export_clip_bundle(vpath, tmp / "cb_nan", 0.0, 1.0, audio_events=[{"group": "beep", "peak_prob": float("nan")}])
        raw_sc = Path(cb.sidecar_path).read_text(encoding="utf-8")
        assert "NaN" not in raw_sc and json.loads(raw_sc)["audio_events"][0]["peak_prob"] is None

        # 2. Tier-2 E2E prompt-free + schema 2.3 + compact flow (no frame_proposals bloat in l3_tier2.json!)
        t2 = run_tier2_window_analysis(
            vpath, tmp / "t2", 0.0, 2.0, entity_prompts=None, analysis_fps=5.0,
            run_flow=True, run_entities=True, run_cotracker=False, export_bundle=True, use_gpu=False,
        )
        assert t2["schema_version"] == "2.3-l3-tier2"
        assert "frame_proposals" not in t2["dense_flow"]
        sc_t2 = json.loads(Path(t2["clip_bundle"]["sidecar_path"]).read_text(encoding="utf-8"))
        assert "frame_proposals" not in (sc_t2["camera_motion"].get("dense_flow") or {})
        ents = t2["entities_tracking"]
        assert ents["discovery_mode"] == "prompt_free_auto" and ents["shot_count"] == 2 and ents["cross_cut_reid_count"] >= 1

        target = resolve_video_target("https://www.youtube.com/watch?v=v23reidtest")
        md = video_reader_mcp._format_l3_tier2_markdown(t2, target)
        assert "无提示自动实体发现" in md and "跨切镜保号" in md

        # 3. Markdown 0-entity reporting, bundle-only header (no `unknown`), and salience-sorted truncation (#7 hand_touched kept!)
        md_zero = video_reader_mcp._format_l3_tier2_markdown(
            {"window": {"start_sec": 0, "end_sec": 2}, "entities_tracking": {"discovery_mode": "prompt_free_auto", "backend": "no_entities_discovered", "entities": []}},
            target,
        )
        assert "0 个" in md_zero
        md_bundle = video_reader_mcp._format_l3_tier2_markdown(
            {"window": {"start_sec": 0, "end_sec": 2}, "clip_bundle": {"clip_path": "x.mp4"}, "telemetry": {"total_elapsed_sec": 0.5}},
            target,
        )
        assert "unknown" not in md_bundle and "x.mp4" in md_bundle
        fake_8 = [
            {"obj_id": i, "label": f"bg_{i}", "visible_ratio": 0.5, "direction": "stationary", "mean_area_pct": 2.0, "hand_touched": (i == 7)}
            for i in range(1, 9)
        ]
        md_8 = video_reader_mcp._format_l3_tier2_markdown(
            {"window": {"start_sec": 0, "end_sec": 2}, "entities_tracking": {"backend": "sam2", "entity_count": 8, "hand_interacted_count": 1, "entities": fake_8}},
            target,
        )
        assert "#7 `bg_7`" in md_8 and "其余 2 个" in md_8


if __name__ == "__main__":
    test_prompt_free_unknown_moving_object_discovery()
    print("PASS test_prompt_free_unknown_moving_object_discovery")
    test_hand_object_interaction_discovery_and_priority()
    print("PASS test_hand_object_interaction_discovery_and_priority")
    test_p0_flow_alignment_small_object_and_cut_straddle()
    print("PASS test_p0_flow_alignment_small_object_and_cut_straddle")
    test_p0_reid_color_separation_nan_safety_shot_ranges_and_kinematics()
    print("PASS test_p0_reid_color_separation_nan_safety_shot_ranges_and_kinematics")
    test_cross_cut_reid_positive_and_aba_cutaway()
    print("PASS test_cross_cut_reid_positive_and_aba_cutaway")
    test_cross_cut_reid_two_object_swap_and_negative_control()
    print("PASS test_cross_cut_reid_two_object_swap_and_negative_control")
    test_tier2_end_to_end_mcp_routing_and_rfc8259_json()
    print("PASS test_tier2_end_to_end_mcp_routing_and_rfc8259_json")
    print("ALL_L3_V23_AUTO_REID_TESTS_PASSED")
