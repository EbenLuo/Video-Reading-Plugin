"""Adversarial unit, geometry, offline-safety, and RTX 5070 VRAM-crash stress tests for v2.5 Pillar 2.5D.

Covers:
1. Aspect-Ratio & ViT-14 Token Budget Guard (`_compute_vit14_hw` & `_normalize_rgb_u8`).
2. Flat / Synthetic / NaN-Inf Disparity Auto-Abstain (`normalize_disparity_iqr` & `is_reliable_depth_map`).
3. 3D Depth-Layer HOI Gate (`evaluate_hoi_depth_consistency`): co-planar grip, deep-wall pass-by rejection,
   foreground occluder rejection, coarse wrist-box wall-bleed immunity, and foreshortened slanted object grip.
4. True 3D Z-Axis Kinematics vs 2D Optical Camera Zoom Decoupling (`compute_entity_3d_kinematics`):
   `approaching`, `receding`, and pure 1.0x->1.7x 2D optical `camera_zoom_only`.
5. Depth-Popout Foreground Seed Rescue (`discover_depth_popout_seeds`): motion-corroborated rescue,
   static protruding rock rejection, and existing box/mask deduplication.
6. Strict Offline Fallback Safety (`is_depth_model_cached` & `estimate_anchor_depths`).
7. Real GPU Execution + Forced Mid-Forward Crash Zero-VRAM-Leak Audit on RTX 5070.
"""

from __future__ import annotations

import gc
import math
import os
import sys
import tempfile
import types
import unittest
import weakref
from pathlib import Path
from typing import Any
from unittest import mock

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "server"))

from l3.depth_estimator import (  # noqa: E402
    DEPTH_MIN_WEIGHT_BYTES,
    _compute_vit14_hw,
    _normalize_rgb_u8,
    compute_entity_3d_kinematics,
    discover_depth_popout_seeds,
    estimate_anchor_depths,
    evaluate_hoi_depth_consistency,
    is_depth_model_cached,
    is_reliable_depth_map,
    normalize_disparity_iqr,
)
from l3.json_utils import dumps_strict_json, sanitize_json  # noqa: E402
from l3.model_host import ModelHost  # noqa: E402


def _host_active_key(mh: ModelHost) -> str | None:
    """Reads active model key/name across ModelHost API (`active_name` / `active_key`)."""
    val = getattr(mh, "active_name", None)
    if val is not None:
        return val
    return getattr(mh, "active_key", None)


def _make_multiplane_depth(h: int = 240, w: int = 320) -> np.ndarray:
    """Creates a reliable 3-plane 3D scene disparity map (sky=0.12, mid=0.42, near=0.78)."""
    dm = np.empty((h, w), dtype=np.float32)
    y1 = int(round(0.40 * h))
    y2 = int(round(0.73 * h))
    dm[:y1, :] = 0.12
    dm[y1:y2, :] = 0.42
    dm[y2:, :] = 0.78
    return dm


def _make_rich_textured_canvas(h: int, w: int, *, seed: int = 2026) -> np.ndarray:
    """Generates a deterministic, smooth multi-scale natural landmark RGB canvas for Pyramid-LK tracking."""
    rng = np.random.default_rng(seed)
    low = cv2.resize(
        rng.integers(50, 200, size=(12, 16, 3), dtype=np.uint8),
        (w, h),
        interpolation=cv2.INTER_CUBIC,
    )
    canvas = cv2.GaussianBlur(low, (31, 31), 8.0)

    # Stamp mid-scale natural scene structures (buildings/trees/rocks) across the field of view
    r_min = max(7, min(h, w) // 34)
    r_max = max(r_min + 4, min(h, w) // 17)
    for idx in range(52):
        cx = int(rng.integers(int(0.22 * w), max(int(0.23 * w), int(0.78 * w))))
        cy = int(rng.integers(int(0.22 * h), max(int(0.23 * h), int(0.78 * h))))
        rad = int(rng.integers(r_min, r_max))
        col = tuple(int(c) for c in rng.integers(20, 240, size=3))
        if idx % 3 == 0:
            cv2.circle(canvas, (cx, cy), rad, col, thickness=-1, lineType=cv2.LINE_AA)
        else:
            cv2.rectangle(canvas, (cx - rad, cy - rad), (cx + rad, cy + rad), col, thickness=-1)
    return cv2.GaussianBlur(canvas, (7, 7), 1.6)


def test_vit14_aspect_ratio_and_token_budget_guard() -> None:
    required_cases = [
        (1080, 1920),  # 16:9 landscape
        (1920, 1080),  # 9:16 vertical Shorts
        (1080, 1080),  # 1:1 square
        (400, 4000),   # ultra-wide 10:1
        (4000, 400),   # ultra-tall 1:10
        (4, 4),        # tiny 4x4
    ]
    adversarial_cases = [
        (-8, 0),
        (1, 1),
        (7, 5000),
        (5000, 7),
        (240, 320),
        (320, 240),
        (480, 854),
        (854, 480),
        (720, 1280),
        (1280, 720),
        (2160, 3840),
        (3840, 2160),
        (295, 519),
        (519, 295),
    ]
    for h, w in required_cases + adversarial_cases:
        nh, nw = _compute_vit14_hw(h, w)
        assert nh % 14 == 0 and nw % 14 == 0, f"Non-14-divisible output {(nh, nw)} for input {(h, w)}"
        assert nh >= 28 and nw >= 28, f"Below 28px minimum {(nh, nw)} for input {(h, w)}"
        assert max(nh, nw) <= 518, f"Long side exceeded 518: {(nh, nw)} for input {(h, w)}"
        assert min(nh, nw) <= 294, f"Short side exceeded 294: {(nh, nw)} for input {(h, w)}"
        patches = (nh // 14) * (nw // 14)
        assert patches <= 777, f"ViT-14 patch budget exceeded ({patches} > 777) for {(h, w)} -> {(nh, nw)}"
        if h >= 14 and w >= 14:
            if h > w:
                assert nh >= nw, f"Portrait orientation inverted: {(h, w)} -> {(nh, nw)}"
            elif w > h:
                assert nw >= nh, f"Landscape orientation inverted: {(h, w)} -> {(nh, nw)}"
            else:
                assert nh == nw, f"Square aspect distorted: {(h, w)} -> {(nh, nw)}"

    # Exact canonical targets for standard landscape, portrait, and square HD frames
    assert _compute_vit14_hw(1080, 1920) == (294, 518)
    assert _compute_vit14_hw(1920, 1080) == (518, 294)
    assert _compute_vit14_hw(1080, 1080) == (294, 294)
    assert _compute_vit14_hw(4, 4) == (28, 28)

    # RGB normalizer format & dtype resilience
    gray = np.full((32, 48), 127, dtype=np.uint8)
    rgba = np.full((32, 48, 4), 200, dtype=np.uint8)
    f32 = np.full((16, 16, 3), 310.0, dtype=np.float32)
    f32[:8, :, :] = -45.0
    g_rgb = _normalize_rgb_u8(gray)
    a_rgb = _normalize_rgb_u8(rgba)
    c_rgb = _normalize_rgb_u8(f32)
    assert g_rgb.shape == (32, 48, 3) and g_rgb.dtype == np.uint8 and np.all(g_rgb == 127)
    assert a_rgb.shape == (32, 48, 3) and a_rgb.dtype == np.uint8
    assert c_rgb.dtype == np.uint8 and int(c_rgb.min()) == 0 and int(c_rgb.max()) == 255

    for bad_frame in (None, np.zeros((0, 0, 3), dtype=np.uint8), np.zeros((16, 16, 2), dtype=np.uint8)):
        try:
            _normalize_rgb_u8(bad_frame)  # type: ignore[arg-type]
            raise AssertionError("Expected ValueError for invalid frame input")
        except ValueError:
            pass
    print("PASS test_vit14_aspect_ratio_and_token_budget_guard")


def test_flat_synthetic_nan_inf_disparity_auto_abstain() -> None:
    low_grad = np.tile(np.linspace(0.50, 0.54, 160, dtype=np.float32), (120, 1))
    mixed_nonfinite = np.full((120, 160), np.nan, dtype=np.float32)
    mixed_nonfinite[:40, :] = np.inf
    mixed_nonfinite[80:, :] = -np.inf

    unreliable_inputs = {
        "flat_zero": np.zeros((120, 160), dtype=np.float32),
        "flat_const": np.full((120, 160), 0.73, dtype=np.float32),
        "ultra_low_var_gradient": low_grad,
        "all_nan": np.full((120, 160), np.nan, dtype=np.float32),
        "all_pos_inf": np.full((120, 160), np.inf, dtype=np.float32),
        "all_neg_inf": np.full((120, 160), -np.inf, dtype=np.float32),
        "mixed_nan_inf": mixed_nonfinite,
    }
    for name, arr in unreliable_inputs.items():
        normed, st = normalize_disparity_iqr(arr)
        assert st["is_reliable"] is False, f"{name} must be marked unreliable: {st}"
        assert normed.shape == arr.shape and normed.dtype == np.float32
        assert np.isfinite(normed).all() and float(np.abs(normed).max()) == 0.0, f"{name} not zeroed"
        assert is_reliable_depth_map(normed) is False, f"normed {name} falsely passed reliability gate"
        assert is_reliable_depth_map(arr) is False, f"raw {name} falsely passed reliability gate"

    # Structural invalid checks on is_reliable_depth_map
    assert is_reliable_depth_map(None) is False
    assert is_reliable_depth_map(np.ones((64,), dtype=np.float32)) is False
    assert is_reliable_depth_map(np.ones((6, 6), dtype=np.float32)) is False

    # Genuine multi-plane 3D disparity with isolated NaN / +Inf / -Inf corruption
    raw_3d = _make_multiplane_depth(180, 240)
    raw_3d[130:170, 90:150] = 1.45  # near foreground object
    raw_3d[140:145, 110:115] = 5.20  # bright disparity spike to test [0.0, 4.5] upper clip
    raw_3d[5, 5] = np.nan
    raw_3d[50, 100] = np.inf
    raw_3d[160, 200] = -np.inf
    assert is_reliable_depth_map(raw_3d) is False, "Unsanitized NaN/Inf map must not pass raw check"

    clean_norm, st_ok = normalize_disparity_iqr(raw_3d)
    assert st_ok["is_reliable"] is True, f"Valid 3D multi-plane disparity rejected: {st_ok}"
    assert clean_norm.shape == (180, 240) and clean_norm.dtype == np.float32
    assert np.isfinite(clean_norm).all(), "Sanitized disparity still contains NaN/Inf"
    assert float(clean_norm.min()) >= 0.0 and float(clean_norm.max()) <= 4.5, (
        f"Sanitized disparity escaped [0.0, 4.5]: min={clean_norm.min()}, max={clean_norm.max()}"
    )
    assert is_reliable_depth_map(clean_norm) is True
    assert float(np.median(clean_norm[130:170, 90:150])) > float(np.median(clean_norm[80:110, :])) > float(
        np.median(clean_norm[:50, :])
    )
    print("PASS test_flat_synthetic_nan_inf_disparity_auto_abstain")


def test_hoi_3d_depth_layer_consistency_gate() -> None:
    h, w = 240, 320
    base_dm = _make_multiplane_depth(h, w)
    assert is_reliable_depth_map(base_dm) is True

    valid_hand = np.zeros((h, w), dtype=bool)
    valid_hand[110:134, 145:169] = True
    valid_obj = np.zeros((h, w), dtype=bool)
    valid_obj[118:165, 140:195] = True

    # 1. Safe abstention when depth is None, flat, or masks are empty
    r_none = evaluate_hoi_depth_consistency(None, valid_hand, valid_obj)
    assert r_none["available"] is False and r_none["plausible"] is True
    assert r_none["reason"] == "depth_unavailable_or_flat"

    r_flat = evaluate_hoi_depth_consistency(np.full((h, w), 0.5, dtype=np.float32), valid_hand, valid_obj)
    assert r_flat["available"] is False and r_flat["plausible"] is True
    assert r_flat["reason"] == "depth_unavailable_or_flat"

    r_eh = evaluate_hoi_depth_consistency(base_dm, np.zeros((h, w), dtype=bool), valid_obj)
    assert r_eh["available"] is False and r_eh["plausible"] is True and r_eh["reason"] == "empty_hand_mask"

    r_eo = evaluate_hoi_depth_consistency(base_dm, valid_hand, np.zeros((h, w), dtype=bool))
    assert r_eo["available"] is False and r_eo["plausible"] is True and r_eo["reason"] == "empty_obj_mask"

    # 2. Co-planar grip (hand_z ~ 0.56, obj_contact_z ~ 0.53)
    dm_cop = base_dm.copy()
    dm_cop[valid_obj] = 0.53
    dm_cop[valid_hand] = 0.56
    obj_only = valid_obj & (~valid_hand)
    r_cop = evaluate_hoi_depth_consistency(dm_cop, valid_hand, obj_only)
    assert r_cop["available"] is True and r_cop["plausible"] is True and r_cop["is_coplanar"] is True, r_cop
    assert abs(r_cop["hand_z"] - 0.56) <= 0.02 and abs(r_cop["obj_contact_z"] - 0.53) <= 0.02, r_cop

    # 3. Foreground hand passing in front of deeper back-wall cabinet (hand_z ~ 0.56, wall_z ~ 0.12)
    dm_wall = base_dm.copy()
    cab_mask = np.zeros((h, w), dtype=bool)
    cab_mask[40:120, 115:210] = True
    hand_fg = np.zeros((h, w), dtype=bool)
    hand_fg[78:102, 150:174] = True
    dm_wall[cab_mask] = 0.12
    dm_wall[hand_fg] = 0.56
    for cab_variant in (cab_mask & (~hand_fg), cab_mask):
        r_wall = evaluate_hoi_depth_consistency(dm_wall, hand_fg, cab_variant)
        assert r_wall["available"] is True and r_wall["plausible"] is False, r_wall
        assert r_wall["is_coplanar"] is False and r_wall["reason"] == "background_layer_behind_hand", r_wall

    # 4. Background bystander hand occluded behind closer foreground cart (hand_z ~ 0.32, cart_z ~ 1.15)
    dm_occ = base_dm.copy()
    bystander_hand = np.zeros((h, w), dtype=bool)
    bystander_hand[96:116, 148:168] = True
    fg_cart = np.zeros((h, w), dtype=bool)
    fg_cart[112:195, 115:215] = True
    dm_occ[bystander_hand] = 0.32
    dm_occ[fg_cart] = 1.15
    r_occ = evaluate_hoi_depth_consistency(dm_occ, bystander_hand & (~fg_cart), fg_cart)
    assert r_occ["available"] is True and r_occ["plausible"] is False, r_occ
    assert r_occ["is_coplanar"] is False and r_occ["reason"] == "foreground_occluder_in_front_of_hand", r_occ

    # 5. Coarse wrist box background-wall bleed immunity (45% wall at 0.08, 55% wrist at 0.62)
    dm_bleed = base_dm.copy()
    coarse_hand_box = np.zeros((h, w), dtype=bool)
    coarse_hand_box[70:90, 140:160] = True  # 20x20 = 400 px total
    wall_zone = np.zeros((h, w), dtype=bool)
    wall_zone[45:110, 90:149] = True  # overlaps left 9 cols (20*9 = 180 px = 45%) of coarse_hand_box
    person_mask = np.zeros((h, w), dtype=bool)
    person_mask[50:210, 149:230] = True  # covers right 11 cols (20*11 = 220 px = 55%) of coarse_hand_box

    dm_bleed[wall_zone] = 0.08
    dm_bleed[person_mask] = 0.62
    r_bleed = evaluate_hoi_depth_consistency(
        dm_bleed,
        coarse_hand_box,
        wall_zone & (~person_mask),
        person_mask=person_mask,
        hand_is_coarse_box=True,
    )
    assert r_bleed["hand_z"] >= 0.58, f"Coarse wrist box hand_z bled onto wall: {r_bleed}"
    assert r_bleed["available"] is True and r_bleed["plausible"] is False, r_bleed
    assert r_bleed["reason"] == "background_layer_behind_hand", r_bleed

    # Even without person_mask, p68 quantile on hand_is_coarse_box=True resists 45% background wall bleed
    r_bleed_nopm = evaluate_hoi_depth_consistency(
        dm_bleed,
        coarse_hand_box,
        wall_zone & (~person_mask),
        person_mask=None,
        hand_is_coarse_box=True,
    )
    assert r_bleed_nopm["hand_z"] >= 0.58 and r_bleed_nopm["plausible"] is False, r_bleed_nopm
    assert r_bleed_nopm["reason"] == "background_layer_behind_hand", r_bleed_nopm

    # 6. Perspective-foreshortened long slanted object (Z = 0.10 far end -> 0.85 near end, gripped at Z ~ 0.55)
    dm_slant = base_dm.copy()
    slanted_obj = np.zeros((h, w), dtype=bool)
    x_start, x_end = 20, 300
    # Make far section wide so any naive whole-object median/p60 would be ~0.24 (and fail vs hand_z=0.57!)
    slanted_obj[85:185, x_start:135] = True
    slanted_obj[115:152, 135:x_end] = True
    x_coords = np.arange(w, dtype=np.float32)[None, :]
    ramp_z = np.clip(0.10 + (x_coords - x_start) / float(x_end - x_start) * (0.85 - 0.10), 0.10, 0.85)
    ramp_grid = np.broadcast_to(ramp_z, (h, w))
    dm_slant[slanted_obj] = ramp_grid[slanted_obj]

    # Grip point where ramp_z == 0.55: x_grip = 20 + (0.45 / 0.75) * 280 = 188
    x_grip = 188
    grip_hand = np.zeros((h, w), dtype=bool)
    grip_hand[98:116, x_grip - 9 : x_grip + 9] = True
    dm_slant[grip_hand] = 0.57

    r_slant = evaluate_hoi_depth_consistency(dm_slant, grip_hand, slanted_obj & (~grip_hand))
    assert r_slant["available"] is True and r_slant["plausible"] is True and r_slant["is_coplanar"] is True, r_slant
    assert 0.50 <= r_slant["obj_contact_z"] <= 0.60, f"Local contact Z not measured near grip point: {r_slant}"
    print("PASS test_hoi_3d_depth_layer_consistency_gate")


def test_3d_kinematics_vs_2d_optical_camera_zoom_decoupling() -> None:
    h, w = 240, 320
    n_frames = 12
    shot_ranges = [{"shot_id": 0, "start_idx": 0, "end_idx": n_frames - 1}]

    # Shared static-camera multi-plane background (0.15 .. 0.55) + static textured RGB
    static_bg_rgb = _make_rich_textured_canvas(h, w, seed=101)
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    static_bg_disp = np.broadcast_to((0.15 + 0.40 * y_norm).astype(np.float32), (h, w)).copy()
    assert is_reliable_depth_map(static_bg_disp) is True

    def _run_true_3d_sequence(*, z_start: float, z_end: float, area_start: float, area_end: float) -> dict[str, Any]:
        frames_rgb: list[np.ndarray] = []
        masks_by_fi: dict[int, dict[int, np.ndarray]] = {}
        depths_by_fi: dict[int, np.ndarray] = {}
        cy, cx = h // 2 + 8, w // 2
        for fi in range(n_frames):
            alpha = fi / float(n_frames - 1)
            # Interpolate radius linearly so area scales smoothly from area_start to area_end
            target_area = (math.sqrt(area_start) * (1.0 - alpha) + math.sqrt(area_end) * alpha) ** 2
            rad_x = int(round(math.sqrt((target_area * h * w) / (math.pi * 0.82))))
            rad_y = max(8, int(round(0.82 * rad_x)))

            m = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(m, (cx, cy), (rad_x, rad_y), 0.0, 0.0, 360.0, 1, thickness=-1)
            mask_bool = m > 0

            dm = static_bg_disp.copy()
            z_cur = z_start + alpha * (z_end - z_start)
            dm[mask_bool] = z_cur

            rgb = static_bg_rgb.copy()
            rgb[mask_bool] = (220, 75, 45)

            frames_rgb.append(rgb)
            masks_by_fi[fi] = {1: mask_bool}
            depths_by_fi[fi] = dm

        kin = compute_entity_3d_kinematics(
            depths_by_fi,
            masks_by_fi,
            shot_ranges,
            frames_rgb=frames_rgb,
        )
        assert 1 in kin, f"Missing entity 1 kinematics: {kin}"
        return kin[1]

    # 1. True 3D approaching: disparity 0.25 -> 0.88, mask area 2.5% -> 14% on static camera
    k_app = _run_true_3d_sequence(z_start=0.25, z_end=0.88, area_start=0.025, area_end=0.14)
    assert k_app["direction_3d"] == "approaching", f"Expected approaching, got {k_app}"
    assert k_app["z_disp_norm"] > 0.20, f"Expected z_disp_norm > 0.20, got {k_app}"

    # 2. True 3D receding: disparity 0.88 -> 0.25, mask area 14% -> 2.5% on static camera
    k_rec = _run_true_3d_sequence(z_start=0.88, z_end=0.25, area_start=0.14, area_end=0.025)
    assert k_rec["direction_3d"] == "receding", f"Expected receding, got {k_rec}"
    assert k_rec["z_disp_norm"] < -0.20, f"Expected z_disp_norm < -0.20, got {k_rec}"

    # 3. Pure 2D Optical Camera Zoom (1.0x -> 1.7x crop & zoom-in, ~2.89x mask area growth, constant local protrusion)
    mh_hi, mw_hi = h * 2, w * 2  # 480x640 high-res master scene to avoid interpolation blur under 1.7x crop
    master_rgb = _make_rich_textured_canvas(mh_hi, mw_hi, seed=777)
    master_disp = np.empty((mh_hi, mw_hi), dtype=np.float32)

    # Horizon placed above optical center so both distant sky (0.10) and ground (0.50..0.60, local=0.56) stay in-frame at 1.7x
    horizon_y = int(round(0.40 * mh_hi))
    master_disp[:horizon_y, :] = 0.10
    gy = np.linspace(0.50, 0.60, mh_hi - horizon_y, dtype=np.float32)[:, None]
    master_disp[horizon_y:, :] = gy

    # Place stationary object on local ground (~0.56) near (cy=0.57*H, cx=0.50*W) with Z=0.62
    obj_cy = int(round(0.57 * mh_hi))
    obj_cx = mw_hi // 2
    # Equalize local ground ring around object cleanly to 0.56
    cv2.circle(master_disp, (obj_cx, obj_cy), 86, 0.56, thickness=-1)
    master_obj_u8 = np.zeros((mh_hi, mw_hi), dtype=np.uint8)
    cv2.ellipse(master_obj_u8, (obj_cx, obj_cy), (34, 26), 0.0, 0.0, 360.0, 255, thickness=-1)
    master_disp[master_obj_u8 > 0] = 0.62
    master_rgb[master_obj_u8 > 0] = (40, 195, 230)
    cv2.circle(master_rgb, (obj_cx - 10, obj_cy - 6), 6, (240, 220, 50), thickness=-1)

    zoom_rgb_frames: list[np.ndarray] = []
    zoom_masks: dict[int, dict[int, np.ndarray]] = {}
    zoom_depths: dict[int, np.ndarray] = {}

    cx_hi, cy_hi = mw_hi * 0.5, mh_hi * 0.5
    for fi in range(n_frames):
        alpha = fi / float(n_frames - 1)
        zoom = 1.0 + alpha * (1.7 - 1.0)  # 1.0x -> 1.7x
        crop_w = mw_hi / zoom
        crop_h = mh_hi / zoom
        x0 = cx_hi - 0.5 * crop_w
        y0 = cy_hi - 0.5 * crop_h

        # Exact affine mapping from output (w, h) back to master (mw_hi, mh_hi)
        sx = crop_w / float(w)
        sy = crop_h / float(h)
        M_inv = np.array([[sx, 0.0, x0], [0.0, sy, y0]], dtype=np.float32)

        f_rgb = cv2.warpAffine(
            master_rgb,
            M_inv,
            (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        f_disp = cv2.warpAffine(
            master_disp,
            M_inv,
            (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        f_mask = (
            cv2.warpAffine(
                master_obj_u8,
                M_inv,
                (w, h),
                flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            > 127
        )
        assert is_reliable_depth_map(f_disp) is True, f"Zoom frame {fi} depth became unreliable"
        zoom_rgb_frames.append(f_rgb)
        zoom_masks[fi] = {1: f_mask}
        zoom_depths[fi] = f_disp

    area_ratio = float(zoom_masks[n_frames - 1][1].mean()) / float(zoom_masks[0][1].mean())
    assert 2.65 <= area_ratio <= 3.15, f"Expected ~1.7^2=2.89x zoomed mask area growth, got {area_ratio:.3f}"

    kin_zoom = compute_entity_3d_kinematics(
        zoom_depths,
        zoom_masks,
        shot_ranges,
        frames_rgb=zoom_rgb_frames,
    )
    assert 1 in kin_zoom, f"Missing entity 1 in zoom test: {kin_zoom}"
    assert kin_zoom[1]["direction_3d"] == "camera_zoom_only", (
        f"Optical 2D camera zoom falsely classified as 3D motion: {kin_zoom[1]}"
    )
    print("PASS test_3d_kinematics_vs_2d_optical_camera_zoom_decoupling")


def test_depth_popout_foreground_seed_rescue() -> None:
    h, w = 240, 320
    shot_frames = [np.zeros((h, w, 3), dtype=np.uint8) for _ in range(3)]

    # Smooth slanted ground plane ramping from 0.10 (far top) to 0.75 (near bottom)
    y_ramp = np.linspace(0.10, 0.75, h, dtype=np.float32)[:, None]
    ground_dm = np.broadcast_to(y_ramp, (h, w)).copy()
    assert is_reliable_depth_map(ground_dm) is True

    # 1. Moving compact foreground object (+0.42 protrusion) WITH matching residual flow (4.5 px) -> rescued
    dm_mov = ground_dm.copy()
    ox0, oy0, ox1, oy1 = 148, 108, 172, 132  # 24x24 compact object (< 35px top-hat kernel, > min_px)
    dm_mov[oy0:oy1, ox0:ox1] += 0.42
    mov_bn = [ox0 / w, oy0 / h, ox1 / w, oy1 / h]
    flow_hit = [{"frame_idx": 1, "proposals": [{"bbox_norm": mov_bn, "mean_residual_px": 4.5}]}]

    rescued = discover_depth_popout_seeds(shot_frames, {1: dm_mov}, flow_hit)
    assert len(rescued) == 1, f"Expected 1 rescued depth-popout seed, got {rescued}"
    s0 = rescued[0]
    assert s0["discovery_source"] == "depth_popout+motion", s0
    assert s0["depth_popout"] >= 0.28, s0
    assert s0["motion_px"] == 4.5 and s0["seed_frame_idx"] == 1, s0

    # 2. Identical static rock (+0.45 protrusion) WITH negligible local flow (0.4 px) or distant flow -> 0 false positives
    dm_rock = ground_dm.copy()
    rx0, ry0, rx1, ry1 = 60, 108, 84, 132
    dm_rock[ry0:ry1, rx0:rx1] += 0.45
    rock_bn = [rx0 / w, ry0 / h, rx1 / w, ry1 / h]

    flow_low = [{"frame_idx": 1, "proposals": [{"bbox_norm": rock_bn, "mean_residual_px": 0.4}]}]
    assert discover_depth_popout_seeds(shot_frames, {1: dm_rock}, flow_low) == []

    flow_distant = [
        {
            "frame_idx": 1,
            "proposals": [{"bbox_norm": [235 / w, 165 / h, 275 / w, 200 / h], "mean_residual_px": 5.5}],
        }
    ]
    assert discover_depth_popout_seeds(shot_frames, {1: dm_rock}, flow_distant) == []

    # Combined scene with BOTH static +0.45 rock and moving +0.42 object rescues ONLY the moving object
    dm_both = ground_dm.copy()
    dm_both[ry0:ry1, rx0:rx1] += 0.45
    dm_both[oy0:oy1, ox0:ox1] += 0.42
    both_res = discover_depth_popout_seeds(shot_frames, {1: dm_both}, flow_hit)
    assert len(both_res) == 1, both_res
    cx_res = 0.5 * (both_res[0]["bbox_px"][0] + both_res[0]["bbox_px"][2])
    assert abs(cx_res - 160.0) <= 6.0, f"Rescued static rock instead of moving object: {both_res}"

    # 3. Already-covered existing_boxes_by_fi / existing_masks_by_fi -> deduplicated (0 duplicates)
    dup_by_box = discover_depth_popout_seeds(
        shot_frames,
        {1: dm_mov},
        flow_hit,
        existing_boxes_by_fi={1: [mov_bn]},
    )
    assert dup_by_box == [], f"Failed to deduplicate against existing_boxes_by_fi: {dup_by_box}"

    cov_mask = np.zeros((h, w), dtype=bool)
    cov_mask[oy0 - 2 : oy1 + 2, ox0 - 2 : ox1 + 2] = True
    dup_by_mask = discover_depth_popout_seeds(
        shot_frames,
        {1: dm_mov},
        flow_hit,
        existing_masks_by_fi={1: cov_mask},
    )
    assert dup_by_mask == [], f"Failed to deduplicate against existing_masks_by_fi: {dup_by_mask}"
    print("PASS test_depth_popout_foreground_seed_rescue")


def test_strict_offline_fallback_safety() -> None:
    # 1. Empty TemporaryDirectory -> is_depth_model_cached == False; truncated <20MB stub -> still False;
    #    weight-only >=20MB without config.json / preprocessor_config.json -> MUST return False (Auditor 2 P1-1)!
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        assert is_depth_model_cached(hf_home=td_path) is False

        snap_dir = td_path / "hub" / "models--depth-anything--Depth-Anything-V2-Small-hf" / "snapshots" / "stub"
        snap_dir.mkdir(parents=True, exist_ok=True)
        tiny_weight = snap_dir / "model.safetensors"
        tiny_weight.write_bytes(b"0" * 4096)
        assert is_depth_model_cached(hf_home=td_path) is False, "Truncated <20MB weight stub must not pass cache check"

        # Weight-only >=20MB file WITHOUT config.json & preprocessor_config.json MUST fail snapshot completeness!
        with open(tiny_weight, "wb") as wf:
            wf.seek(DEPTH_MIN_WEIGHT_BYTES + 1024)
            wf.write(b"\x00")
        assert is_depth_model_cached(hf_home=td_path) is False, (
            "Weight-only snapshot without config.json/preprocessor_config.json must return False"
        )

        # Partial config (config.json only, missing preprocessor_config.json) MUST still return False
        cfg_file = snap_dir / "config.json"
        cfg_file.write_bytes(b'{"model_type": "depth_anything"}')
        assert is_depth_model_cached(hf_home=td_path) is False, (
            "Snapshot missing preprocessor_config.json must return False"
        )

        # Adding valid preprocessor_config.json completes the offline HF snapshot -> returns True!
        preproc_file = snap_dir / "preprocessor_config.json"
        preproc_file.write_bytes(b'{"size": {"height": 518}}')
        assert is_depth_model_cached(hf_home=td_path) is True

    # 2. CPU / empty frame skips immediately
    d_empty, m_empty = estimate_anchor_depths([])
    assert d_empty == {} and m_empty["backend"] == "none"

    sample_rgb = [np.zeros((64, 64, 3), dtype=np.uint8)]
    d_cpu, m_cpu = estimate_anchor_depths(sample_rgb, use_gpu=False)
    assert d_cpu == {} and m_cpu["backend"] == "skipped_cpu"

    # Provide a lightweight fake CUDA-enabled torch module when running on CPU-only Host Python 3.13
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)  # type: ignore[attr-defined]

    # 3. Missing weights -> backend == "depth_weights_missing" with zero model load / network calls
    with (
        mock.patch.dict(sys.modules, {"torch": fake_torch}),
        mock.patch("l3.depth_estimator.is_depth_model_cached", return_value=False),
        mock.patch(
            "l3.depth_estimator._load_depth_bundle",
            side_effect=AssertionError("Must never attempt model load or network call when uncached"),
        ),
    ):
        d_miss, m_miss = estimate_anchor_depths(sample_rgb, use_gpu=True)
        assert d_miss == {} and m_miss["backend"] == "depth_weights_missing", m_miss

    # 4. Tiny 4x4 frame -> backend == "tiny_frame_skipped"
    tiny_4x4 = [np.zeros((4, 4, 3), dtype=np.uint8)]
    with (
        mock.patch.dict(sys.modules, {"torch": fake_torch}),
        mock.patch("l3.depth_estimator.is_depth_model_cached", return_value=True),
        mock.patch(
            "l3.depth_estimator._load_depth_bundle",
            side_effect=AssertionError("Tiny 4x4 frame must skip before loading GPU bundle"),
        ),
    ):
        d_tiny, m_tiny = estimate_anchor_depths(tiny_4x4, use_gpu=True)
        assert d_tiny == {} and m_tiny["backend"] == "tiny_frame_skipped", m_tiny
    print("PASS test_strict_offline_fallback_safety")


def test_real_gpu_execution_and_forced_crash_zero_vram_leak() -> None:
    require_gpu = os.environ.get("L3_REQUIRE_GPU", "").strip() == "1"
    try:
        import torch
    except Exception as exc:
        if require_gpu:
            raise AssertionError(f"L3_REQUIRE_GPU=1 but torch import failed: {exc}") from exc
        print("SKIP test_real_gpu_execution_and_forced_crash_zero_vram_leak (torch unavailable on host Python)")
        return

    if not torch.cuda.is_available():
        if require_gpu:
            raise AssertionError("L3_REQUIRE_GPU=1 but torch.cuda.is_available() is False")
        print("SKIP test_real_gpu_execution_and_forced_crash_zero_vram_leak (CUDA unavailable)")
        return

    if not is_depth_model_cached():
        if require_gpu:
            raise AssertionError("L3_REQUIRE_GPU=1 but Depth-Anything-V2-Small-hf weights are not cached")
        print("SKIP test_real_gpu_execution_and_forced_crash_zero_vram_leak (depth weights uncached)")
        return

    from transformers import DepthAnythingForDepthEstimation

    def _build_scene_rgb(h: int, w: int, seed: int) -> np.ndarray:
        img = _make_rich_textured_canvas(h, w, seed=seed)
        # Add strong perspective horizon + foreground objects so real Depth-Anything-V2 sees clear 3D geometry
        hy = int(0.38 * h)
        img[:hy, :] = np.clip(img[:hy, :].astype(np.int32) // 3 + np.array([150, 185, 235]), 0, 255).astype(np.uint8)
        cv2.rectangle(
            img,
            (int(0.32 * w), int(0.45 * h)),
            (int(0.68 * w), int(0.92 * h)),
            (215, 85, 55),
            thickness=-1,
        )
        return img

    f_16x9 = _build_scene_rgb(480, 854, seed=11)
    f_9x16 = _build_scene_rgb(854, 480, seed=22)
    f_gray = cv2.cvtColor(_build_scene_rgb(360, 640, seed=33), cv2.COLOR_RGB2GRAY)
    f_rgba = cv2.cvtColor(_build_scene_rgb(540, 540, seed=44), cv2.COLOR_RGB2RGBA)
    assert f_gray.ndim == 2 and f_rgba.shape[2] == 4

    mh = ModelHost(keep_cpu_cache=False)
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    # Part A: Real RTX 5070 mixed-aspect & mixed-channel single-batch execution
    batch_frames = [f_16x9, f_9x16, f_gray, f_rgba]
    depths, meta = estimate_anchor_depths(
        batch_frames,
        anchor_indices=[0, 1, 2, 3],
        batch_size=4,
        use_gpu=True,
        unload_after=True,
        host=mh,
    )
    assert meta["backend"] == "depth_anything_v2_small", f"Unexpected GPU backend: {meta}"
    assert set(depths.keys()) == {0, 1, 2, 3}, f"Missing anchor outputs: {depths.keys()}"
    assert depths[0].shape == (480, 854)
    assert depths[1].shape == (854, 480)
    assert depths[2].shape == (360, 640)
    assert depths[3].shape == (540, 540)
    for fi, d_arr in depths.items():
        assert d_arr.dtype == np.float32 and np.isfinite(d_arr).all(), f"Invalid output array at {fi}"
        assert float(d_arr.min()) >= 0.0 and float(d_arr.max()) <= 4.5, f"Out-of-range depth at {fi}"

    peak_res_mb = float(meta["vram_telemetry"]["torch_peak_reserved_mb"])
    assert 0.0 < peak_res_mb <= 420.0, f"Peak reserved VRAM exceeded 420 MB budget: {peak_res_mb:.1f} MB ({meta})"
    assert _host_active_key(mh) is None and mh._active_model is None, (
        f"ModelHost remained active after unload_after=True: {_host_active_key(mh)}"
    )

    # Also verify 9:16 portrait-led ViT batch (518x294 internal resize) stays within VRAM budget
    depths_p, meta_p = estimate_anchor_depths(
        [f_9x16],
        anchor_indices=[0],
        batch_size=4,
        use_gpu=True,
        unload_after=True,
        host=mh,
    )
    assert meta_p["backend"] == "depth_anything_v2_small" and depths_p[0].shape == (854, 480)
    assert float(meta_p["vram_telemetry"]["torch_peak_reserved_mb"]) <= 420.0
    assert _host_active_key(mh) is None and mh._active_model is None

    # Part B: Forced Mid-Forward Crash Zero-VRAM-Leak Audit (64 MB CUDA allocation + RuntimeError)
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline_mb = float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0)

    captured_wrefs: list[weakref.ReferenceType[Any]] = []
    mid_crash_alloc_mb: list[float] = []

    def _simulated_mid_forward_crash(self: Any, *args: Any, **kwargs: Any) -> Any:
        captured_wrefs.append(weakref.ref(self))
        transient_64mb = torch.empty((16, 1024, 1024), device="cuda", dtype=torch.float32)
        transient_64mb.fill_(3.14159)
        mid_crash_alloc_mb.append(float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0))
        raise RuntimeError("simulated mid-forward OOM/crash")

    with mock.patch.object(DepthAnythingForDepthEstimation, "forward", _simulated_mid_forward_crash):
        crash_depths, crash_meta = estimate_anchor_depths(
            [f_16x9, f_9x16],
            anchor_indices=[0, 1],
            use_gpu=True,
            unload_after=True,
            host=mh,
        )

    assert len(mid_crash_alloc_mb) == 1 and mid_crash_alloc_mb[0] >= baseline_mb + 64.0, (
        f"64 MB crash tensor was not allocated on CUDA: baseline={baseline_mb:.2f} MB, mid={mid_crash_alloc_mb}"
    )
    assert crash_depths == {}, f"Expected empty depths dict after crash, got {crash_depths.keys()}"
    assert crash_meta["backend"] == "depth_failed", f"Expected depth_failed backend, got {crash_meta}"
    assert "simulated mid-forward OOM/crash" in str(crash_meta.get("error", "")), crash_meta
    assert _host_active_key(mh) is None and mh._active_model is None, (
        f"ModelHost leaked active key after crash: {_host_active_key(mh)}"
    )

    gc.collect()
    torch.cuda.synchronize()
    after_mb = float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0)
    assert after_mb <= baseline_mb + 2.0, (
        f"CUDA memory leak after forced mid-forward crash: baseline={baseline_mb:.2f} MB, after={after_mb:.2f} MB"
    )

    # Audit weakref + full Python GC heap to prove ZERO DepthAnything parameters or buffers remain on CUDA
    for wref in captured_wrefs:
        inst = wref()
        if inst is not None:
            cuda_tensors = [
                t.shape for t in list(inst.parameters()) + list(inst.buffers()) if getattr(t, "is_cuda", False)
            ]
            assert not cuda_tensors, f"Captured DepthAnything instance retained CUDA tensors: {cuda_tensors}"

    live_cuda_params = 0
    for obj in gc.get_objects():
        if type(obj) is DepthAnythingForDepthEstimation:
            for t in list(obj.parameters()) + list(obj.buffers()):
                if getattr(t, "is_cuda", False):
                    live_cuda_params += 1
    assert live_cuda_params == 0, f"Found {live_cuda_params} leaked DepthAnything parameters/buffers on CUDA"
    print(
        f"PASS test_real_gpu_execution_and_forced_crash_zero_vram_leak "
        f"(peak_reserved={peak_res_mb:.1f} MB, baseline={baseline_mb:.2f} MB -> after_crash={after_mb:.2f} MB)"
    )


def test_redteam_v25_geometry_mcp_and_schema_regressions() -> None:
    # 1. Mixed-resolution `compute_entity_3d_kinematics` across 2 shots (`Shot 0: 100x120`, `Shot 1: 120x100`)
    #    -> zero IndexError / ValueError (Auditor 1 P0-1)
    shot_ranges_mixed = [
        {"shot_id": 0, "start_idx": 0, "end_idx": 3},
        {"shot_id": 1, "start_idx": 4, "end_idx": 7},
    ]
    mixed_rgb: list[np.ndarray] = []
    mixed_depths: dict[int, np.ndarray] = {}
    mixed_masks: dict[int, dict[int, np.ndarray]] = {}

    bg0_rgb = _make_rich_textured_canvas(100, 120, seed=301)
    bg0_dm = _make_multiplane_depth(100, 120)
    for fi in range(4):
        alpha = fi / 3.0
        rad = int(round(8 + 11 * alpha))
        m_u8 = np.zeros((100, 120), dtype=np.uint8)
        cv2.circle(m_u8, (60, 56), rad, 1, thickness=-1)
        mb = m_u8 > 0
        dm = bg0_dm.copy()
        dm[mb] = 0.25 + 0.62 * alpha
        rgb = bg0_rgb.copy()
        rgb[mb] = (225, 80, 50)
        mixed_rgb.append(rgb)
        mixed_depths[fi] = dm
        mixed_masks[fi] = {1: mb}

    bg1_rgb = _make_rich_textured_canvas(120, 100, seed=302)
    bg1_dm = _make_multiplane_depth(120, 100)
    for fi in range(4, 8):
        alpha = (fi - 4) / 3.0
        rad = int(round(8 + 11 * alpha))
        m_u8 = np.zeros((120, 100), dtype=np.uint8)
        cv2.circle(m_u8, (50, 66), rad, 1, thickness=-1)
        mb = m_u8 > 0
        dm = bg1_dm.copy()
        dm[mb] = 0.26 + 0.62 * alpha
        rgb = bg1_rgb.copy()
        rgb[mb] = (225, 80, 50)
        mixed_rgb.append(rgb)
        mixed_depths[fi] = dm
        mixed_masks[fi] = {1: mb}

    kin_mixed = compute_entity_3d_kinematics(
        mixed_depths,
        mixed_masks,
        shot_ranges_mixed,
        frames_rgb=mixed_rgb,
    )
    assert 1 in kin_mixed, f"Expected entity 1 in mixed-resolution kinematics: {kin_mixed}"
    assert kin_mixed[1]["direction_3d"] == "approaching", f"Expected approaching across mixed shots: {kin_mixed[1]}"
    assert math.isfinite(kin_mixed[1]["mean_rel_depth"]) and math.isfinite(kin_mixed[1]["z_disp_norm"])

    # 2. Soft float `(0.0, 1.0)` masks, negative logit `-5.0` masks, 3D `(H, W, 1)` masks,
    #    and 1-pixel downsampled masks in `evaluate_hoi_depth_consistency` (Auditor 1 P0-2)
    h, w = 240, 320
    dm_hoi = _make_multiplane_depth(h, w)
    hand_bool = np.zeros((h, w), dtype=bool)
    hand_bool[110:134, 145:169] = True
    obj_bool = np.zeros((h, w), dtype=bool)
    obj_bool[118:165, 140:195] = True
    dm_hoi[obj_bool] = 0.53
    dm_hoi[hand_bool] = 0.56
    obj_only_bool = obj_bool & (~hand_bool)

    # 2a. Soft float (0.0, 1.0) probability masks (including half-res requiring resize!)
    soft_hand_half = cv2.resize(hand_bool.astype(np.float32) * 0.75, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
    soft_obj_half = cv2.resize(
        obj_only_bool.astype(np.float32) * 0.80, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST
    )
    r_soft = evaluate_hoi_depth_consistency(dm_hoi, soft_hand_half, soft_obj_half)
    assert r_soft["available"] is True and r_soft["plausible"] is True, f"Soft float mask failed: {r_soft}"

    # 2b. Negative logit `-5.0` masks MUST abstain cleanly instead of wrapping to uint8(251)!
    neg_logits_low = np.full((60, 80), -5.0, dtype=np.float32)
    neg_logits_full = np.full((h, w), -5.0, dtype=np.float32)
    for neg_m in (neg_logits_low, neg_logits_full):
        r_neg_h = evaluate_hoi_depth_consistency(dm_hoi, neg_m, obj_only_bool)
        assert r_neg_h["available"] is False and r_neg_h["plausible"] is True, (
            f"Negative logit hand mask wrapped instead of abstaining: {r_neg_h}"
        )
        r_neg_o = evaluate_hoi_depth_consistency(dm_hoi, hand_bool, neg_m)
        assert r_neg_o["available"] is False and r_neg_o["plausible"] is True, (
            f"Negative logit object mask wrapped instead of abstaining: {r_neg_o}"
        )

    # 2c. 3D `(H, W, 1)` masks (same-res and resized) -> zero IndexError
    r_3d = evaluate_hoi_depth_consistency(
        dm_hoi,
        hand_bool[:, :, None],
        obj_only_bool[:, :, None],
        person_mask=hand_bool[:, :, None],
        contact_zone_mask=cv2.dilate(hand_bool.astype(np.uint8), np.ones((15, 15), np.uint8))[:, :, None],
    )
    assert r_3d["available"] is True and r_3d["plausible"] is True, f"3D (H,W,1) mask failed: {r_3d}"

    # 2d. 1-pixel high-res mask that vanishes under INTER_NEAREST downsampling -> zero IndexError
    one_px_hi = np.zeros((h * 4, w * 4), dtype=bool)
    one_px_hi[1, 1] = True  # misses every nearest-neighbor sample center at 4x downsample
    r_1px_h = evaluate_hoi_depth_consistency(dm_hoi, one_px_hi, obj_only_bool)
    r_1px_o = evaluate_hoi_depth_consistency(dm_hoi, hand_bool, one_px_hi)
    assert isinstance(r_1px_h["plausible"], bool) and isinstance(r_1px_o["plausible"], bool)

    # 3. `1080x1920` full-HD `discover_depth_popout_seeds` with a compact `100x100` protruding moving object
    #    + `float16` depth map -> rescues 1 seed with `(1080, 1920)` `_mask` and scaled `bbox_px` (Auditor 1 P0-5, P1-1)
    h_hd, w_hd = 1080, 1920
    hd_frames = [np.zeros((h_hd, w_hd, 3), dtype=np.uint8) for _ in range(2)]
    y_ramp_hd = np.linspace(0.10, 0.75, h_hd, dtype=np.float32)[:, None]
    dm_hd = np.broadcast_to(y_ramp_hd, (h_hd, w_hd)).copy()
    ox0_hd, oy0_hd, ox1_hd, oy1_hd = 910, 490, 1010, 590  # compact 100x100 object (~0.48% of 1080p frame)
    dm_hd[oy0_hd:oy1_hd, ox0_hd:ox1_hd] += 0.45
    dm_hd_f16 = dm_hd.astype(np.float16)
    bn_hd = [ox0_hd / w_hd, oy0_hd / h_hd, ox1_hd / w_hd, oy1_hd / h_hd]
    flow_hd = [{"frame_idx": 0, "proposals": [{"bbox_norm": bn_hd, "mean_residual_px": 5.2}]}]

    seeds_hd = discover_depth_popout_seeds(hd_frames, {0: dm_hd_f16}, flow_hd)
    assert len(seeds_hd) == 1, f"Expected 1 rescued 1080p float16 depth-popout seed, got {len(seeds_hd)}: {seeds_hd}"
    seed0_hd = seeds_hd[0]
    assert seed0_hd["_mask"].shape == (h_hd, w_hd) and seed0_hd["_mask"].dtype == bool, (
        f"Expected (1080, 1920) bool _mask, got {seed0_hd['_mask'].shape} {seed0_hd['_mask'].dtype}"
    )
    bx_hd = seed0_hd["bbox_px"]
    cx_hd = 0.5 * (bx_hd[0] + bx_hd[2])
    cy_hd = 0.5 * (bx_hd[1] + bx_hd[3])
    bw_hd = bx_hd[2] - bx_hd[0]
    bh_hd = bx_hd[3] - bx_hd[1]
    assert abs(cx_hd - 960.0) <= 24.0 and abs(cy_hd - 540.0) <= 24.0, f"Unscaled 1080p bbox_px center: {bx_hd}"
    assert 65.0 <= bw_hd <= 140.0 and 65.0 <= bh_hd <= 140.0, f"Unscaled 1080p bbox_px size: {bx_hd}"

    # 4. `2.5x` pure optical center zoom with `camera_shots=[{"shot_id": 0, "camera_mode": "zoom_in",
    #    "mean_log_scale": math.log(2.5)}]` -> `direction_3d == "camera_zoom_only"` (Auditor 1 P1-3)
    zh, zw = 240, 320
    n_zf = 12
    mh_3x, mw_3x = zh * 3, zw * 3  # 720x960 master scene supporting clean 1.0x -> 2.5x center crop
    master25_rgb = _make_rich_textured_canvas(mh_3x, mw_3x, seed=925)
    master25_disp = np.empty((mh_3x, mw_3x), dtype=np.float32)
    hy_3x = int(round(0.45 * mh_3x))
    master25_disp[:hy_3x, :] = 0.10
    master25_disp[hy_3x:, :] = np.linspace(0.50, 0.60, mh_3x - hy_3x, dtype=np.float32)[:, None]

    obj25_cy = int(round(0.54 * mh_3x))
    obj25_cx = mw_3x // 2
    cv2.circle(master25_disp, (obj25_cx, obj25_cy), 105, 0.55, thickness=-1)
    master25_obj = np.zeros((mh_3x, mw_3x), dtype=np.uint8)
    cv2.ellipse(master25_obj, (obj25_cx, obj25_cy), (38, 28), 0.0, 0.0, 360.0, 255, thickness=-1)
    master25_disp[master25_obj > 0] = 0.62
    master25_rgb[master25_obj > 0] = (50, 200, 235)

    z25_rgb: list[np.ndarray] = []
    z25_masks: dict[int, dict[int, np.ndarray]] = {}
    z25_depths: dict[int, np.ndarray] = {}
    for fi in range(n_zf):
        alpha = fi / float(n_zf - 1)
        zoom = 1.0 + alpha * (2.5 - 1.0)
        cw_z = mw_3x / zoom
        ch_z = mh_3x / zoom
        x0_z = 0.5 * mw_3x - 0.5 * cw_z
        y0_z = 0.5 * mh_3x - 0.5 * ch_z
        m_inv_25 = np.array([[cw_z / zw, 0.0, x0_z], [0.0, ch_z / zh, y0_z]], dtype=np.float32)
        z25_rgb.append(
            cv2.warpAffine(
                master25_rgb,
                m_inv_25,
                (zw, zh),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
        )
        f_d25 = cv2.warpAffine(
            master25_disp,
            m_inv_25,
            (zw, zh),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        f_m25 = (
            cv2.warpAffine(
                master25_obj,
                m_inv_25,
                (zw, zh),
                flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            > 127
        )
        assert is_reliable_depth_map(f_d25) is True
        z25_depths[fi] = f_d25
        z25_masks[fi] = {1: f_m25}

    cam_shots_25 = [{"shot_id": 0, "camera_mode": "zoom_in", "mean_log_scale": math.log(2.5)}]
    shot_ranges_25 = [{"shot_id": 0, "start_idx": 0, "end_idx": n_zf - 1}]
    kin_z25_cam = compute_entity_3d_kinematics(
        z25_depths,
        z25_masks,
        shot_ranges_25,
        camera_shots=cam_shots_25,
        frames_rgb=None,
    )
    assert kin_z25_cam[1]["direction_3d"] == "camera_zoom_only", (
        f"2.5x optical zoom via camera_shots misclassified: {kin_z25_cam[1]}"
    )
    kin_z25_rgb = compute_entity_3d_kinematics(
        z25_depths,
        z25_masks,
        shot_ranges_25,
        camera_shots=cam_shots_25,
        frames_rgb=z25_rgb,
    )
    assert kin_z25_rgb[1]["direction_3d"] == "camera_zoom_only", (
        f"2.5x optical zoom with frames_rgb misclassified: {kin_z25_rgb[1]}"
    )

    # 5. `_format_l3_tier2_markdown` with `z_disp_norm=None`, `"nan"`, `True`, and `visible_ratio=None`
    #    -> zero crash, zero `+nan`, zero contradictory `ΔZ=+0.00` (Auditor 4 P2-2)
    try:
        import mcp as _real_mcp  # noqa: F401

        extra_mods: dict[str, Any] = {}
    except ModuleNotFoundError:
        fake_mcp = types.ModuleType("mcp")
        fake_mcp_srv = types.ModuleType("mcp.server")
        fake_fastmcp = types.ModuleType("mcp.server.fastmcp")

        class _StubFastMCP:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def tool(self, *args: Any, **kwargs: Any) -> Any:
                return lambda fn: fn

        fake_fastmcp.FastMCP = _StubFastMCP  # type: ignore[attr-defined]
        fake_mcp_srv.MCPServer = _StubFastMCP  # type: ignore[attr-defined]
        fake_mcp_srv.fastmcp = fake_fastmcp  # type: ignore[attr-defined]
        fake_mcp.server = fake_mcp_srv  # type: ignore[attr-defined]
        extra_mods = {"mcp": fake_mcp, "mcp.server": fake_mcp_srv, "mcp.server.fastmcp": fake_fastmcp}

    with mock.patch.dict(sys.modules, extra_mods):
        import utils as vr_utils
        import video_reader_mcp as vr_mcp

        target = vr_utils.resolve_video_target("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        malformed_t2 = {
            "window": {"start_sec": 10.0, "end_sec": 20.0},
            "entities_tracking": {
                "discovery_mode": "prompt_free_auto",
                "backend": "sam2.1_hiera_tiny",
                "depth_backend": "depth_anything_v2_small",
                "entities": [
                    {
                        "obj_id": 1,
                        "label": "train",
                        "visible_ratio": None,
                        "direction": "right",
                        "direction_3d": "approaching",
                        "z_disp_norm": None,
                        "mean_area_pct": None,
                        "occlusion_events": [{"disappeared_t": None, "reappeared_t": "nan"}],
                        "cross_cut_reid_events": [{"from_shot": 0, "to_shot": 1, "cut_t": None, "similarity": 0.91}],
                    },
                    {
                        "obj_id": 2,
                        "label": "soccerball",
                        "visible_ratio": "nan",
                        "direction": "up",
                        "direction_3d": "receding",
                        "z_disp_norm": "nan",
                        "mean_area_pct": "nan",
                    },
                    {
                        "obj_id": 3,
                        "label": "dog",
                        "visible_ratio": True,
                        "direction": "down",
                        "direction_3d": "approaching",
                        "z_disp_norm": True,
                        "mean_area_pct": True,
                    },
                    {
                        "obj_id": 4,
                        "label": "car",
                        "visible_ratio": 0.75,
                        "direction": "left",
                        "direction_3d": "approaching",
                        "z_disp_norm": 0.34,
                        "mean_area_pct": 12.5,
                    },
                ],
            },
        }
        md_out = vr_mcp._format_l3_tier2_markdown(malformed_t2, target)
        assert "+nan" not in md_out.lower() and "-nan" not in md_out.lower() and "nan%" not in md_out.lower(), md_out
        assert "ΔZ=+0.00" not in md_out and "ΔZ=-0.00" not in md_out and "ΔZ=+1.00" not in md_out, md_out
        assert "ΔZ=+0.34" in md_out and "3D纵深 **逼近镜头**" in md_out and "3D纵深 **远离镜头**" in md_out, md_out

    # 6. `json_utils.sanitize_json(np.float64(1.25))` is exact `float` (`type(...) is float`) and `NaN` -> `None`
    f64_clean = sanitize_json(np.float64(1.25))
    assert type(f64_clean) is float and f64_clean == 1.25, f"Expected exact float, got {type(f64_clean)}"
    assert sanitize_json(np.float64("nan")) is None
    assert sanitize_json(np.float64("inf")) is None
    assert sanitize_json(float("nan")) is None
    nested_san = sanitize_json({"a": np.float64(2.5), "b": [np.float32("nan"), np.int64(7)]})
    assert type(nested_san["a"]) is float and nested_san["b"] == [None, 7] and type(nested_san["b"][1]) is int
    assert '"a": 2.5' in dumps_strict_json(nested_san)
    print("PASS test_redteam_v25_geometry_mcp_and_schema_regressions")


def test_cycle2_composite_union_wrist_capsule_and_multianchor_z_regressions() -> None:
    from l3.auto_reid import _deduplicate_shot_propagated_tracks
    from l3.hoi_detector import _build_hand_contact_mask

    # 1. Post-SAM2 composite union track pruning (`U ≈ B ∪ C`):
    #    - `oid=1` (`moped`, `open_vocab_pf=True`) encloses disjoint `oid=2` (`motorcycle`) + `oid=3` (`person`).
    #    - `_deduplicate_shot_propagated_tracks` MUST prune `moped` while keeping BOTH `motorcycle` and `person`,
    #      and MUST NOT prune `oid=4` (`boat`) containing two `is_person=True` passengers (`oid=5`, `oid=6`)!
    h_c, w_c = 120, 160
    m_bike = np.zeros((h_c, w_c), dtype=bool)
    m_bike[60:95, 30:85] = True
    m_rider = np.zeros((h_c, w_c), dtype=bool)
    m_rider[25:62, 42:75] = True
    m_union = np.logical_or(m_bike, m_rider)

    m_boat = np.zeros((h_c, w_c), dtype=bool)
    m_boat[55:105, 95:155] = True
    m_p1 = np.zeros((h_c, w_c), dtype=bool)
    m_p1[60:92, 98:122] = True
    m_p2 = np.zeros((h_c, w_c), dtype=bool)
    m_p2[60:92, 128:152] = True

    prop_c = {
        "entities": [
            {"obj_id": 1, "label": "moped", "visible_frames": 3, "seed_conf": 0.91},
            {"obj_id": 2, "label": "motorcycle", "visible_frames": 3, "seed_conf": 0.79},
            {"obj_id": 3, "label": "person", "visible_frames": 3, "seed_conf": 0.84},
            {"obj_id": 4, "label": "boat", "visible_frames": 3, "seed_conf": 0.88},
            {"obj_id": 5, "label": "person", "visible_frames": 3, "seed_conf": 0.81},
            {"obj_id": 6, "label": "person", "visible_frames": 3, "seed_conf": 0.80},
        ],
        "entity_count": 6,
        "masks_by_frame": {
            fi_k: {
                1: m_union.copy(),
                2: m_bike.copy(),
                3: m_rider.copy(),
                4: m_boat.copy(),
                5: m_p1.copy(),
                6: m_p2.copy(),
            }
            for fi_k in range(3)
        },
    }
    seed_map_c = {
        1: {"label": "moped", "conf": 0.91, "open_vocab_pf": True, "is_person": False, "discovery_source": "motion+yoloe", "motion_px": 5.4},
        2: {"label": "motorcycle", "conf": 0.79, "open_vocab_pf": True, "is_person": False, "discovery_source": "yoloe_generic", "motion_px": 0.0},
        3: {"label": "person", "conf": 0.84, "open_vocab_pf": True, "is_person": True, "discovery_source": "yoloe_generic", "motion_px": 0.0},
        4: {"label": "boat", "conf": 0.88, "open_vocab_pf": True, "is_person": False, "discovery_source": "yoloe_generic", "motion_px": 0.0},
        5: {"label": "person", "conf": 0.81, "open_vocab_pf": True, "is_person": True, "discovery_source": "yoloe_generic", "motion_px": 0.0},
        6: {"label": "person", "conf": 0.80, "open_vocab_pf": True, "is_person": True, "discovery_source": "yoloe_generic", "motion_px": 0.0},
    }
    _deduplicate_shot_propagated_tracks(prop_c, seed_map_c)
    surviving_oids = {int(e["obj_id"]) for e in prop_c["entities"]}
    assert 1 not in surviving_oids, f"Composite union 'moped' should be pruned: {surviving_oids}"
    assert {2, 3, 4, 5, 6}.issubset(surviving_oids), f"Atomic tracks + boat with 2 people must survive: {surviving_oids}"
    assert "motion" in seed_map_c[2]["discovery_source"] and seed_map_c[2]["motion_px"] == 5.4

    # 2. `_build_hand_contact_mask` wrist-to-palm capsule continuity (NaN-safe):
    hd_pw = {
        "source": "pose_wrist",
        "bbox_px": [82.0, 50.0, 106.0, 74.0],
        "wrist_px": [60.0, 62.0],
        "palm_px": [94.0, 62.0],
        "landmarks_px": None,
    }
    m_pw = _build_hand_contact_mask(hd_pw, 120, 160, dilate_px=0)
    assert bool(m_pw[62, 60]) and bool(m_pw[62, 75]) and bool(m_pw[62, 94]), "Wrist-to-palm capsule must bridge wrist -> palm"
    hd_nan = {"source": "pose_wrist", "bbox_px": [82.0, 50.0, 106.0, 74.0], "wrist_px": [float("nan"), 62.0], "palm_px": [94.0, 62.0]}
    m_nan = _build_hand_contact_mask(hd_nan, 120, 160, dilate_px=0)
    assert bool(m_nan[62, 94])

    # 3. Multi-anchor Z-kinematics end-frame partial occluder resilience (`7x` area shrinkage on static camera):
    h_z, w_z = 160, 240
    base_d = _make_multiplane_depth(h_z, w_z)
    depths_rec: dict[int, np.ndarray] = {}
    masks_rec: dict[int, dict[int, np.ndarray]] = {}
    radii_by_fi = {0: 32, 6: 20, 9: 15, 11: 12}  # ~7.1x area collapse from fi=0 -> fi=11
    z_by_fi = {0: 0.72, 6: 0.61, 9: 0.56, 11: 0.595}  # fi=11 grazed by foreground occluder (dz_end ~ -0.122, fi=9 dz ~ -0.155)
    for fi_z in range(12):
        r_cur = int(round(32 - (20 * fi_z / 11.0)))
        m_u8 = np.zeros((h_z, w_z), dtype=np.uint8)
        cv2.circle(m_u8, (120, 95), r_cur, 1, thickness=-1)
        masks_rec[fi_z] = {1: m_u8 > 0}
        if fi_z in radii_by_fi:
            dm_cur = base_d.copy()
            dm_cur[m_u8 > 0] = z_by_fi[fi_z]
            depths_rec[fi_z] = dm_cur
    kin_rec = compute_entity_3d_kinematics(
        depths_rec,
        masks_rec,
        [{"shot_id": 0, "start_idx": 0, "end_idx": 11}],
        camera_shots=[{"shot_id": 0, "camera_mode": "static", "mean_scale_delta": 0.0}],
    )
    assert kin_rec[1]["direction_3d"] == "receding" and kin_rec[1]["z_disp_norm"] < 0.0, kin_rec[1]

    # 4. Spacetime-aligned `discover_motion_salient_seeds` `_boxes_by_fi` tracking across camera pan:
    from l3.auto_reid import discover_motion_salient_seeds

    pan_frames = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(10)]
    flow_props_pan = [
        {"frame_idx": 0, "proposals": [{"bbox_norm": [0.40, 0.35, 0.60, 0.65], "mean_residual_px": 6.5, "area_pct": 6.0}]},
        {"frame_idx": 2, "proposals": [{"bbox_norm": [0.32, 0.35, 0.52, 0.65], "mean_residual_px": 6.8, "area_pct": 6.0}]},
        {"frame_idx": 5, "proposals": [{"bbox_norm": [0.20, 0.35, 0.40, 0.65], "mean_residual_px": 7.0, "area_pct": 6.0}]},
        {"frame_idx": 8, "proposals": [{"bbox_norm": [0.08, 0.35, 0.28, 0.65], "mean_residual_px": 6.4, "area_pct": 6.0}]},
    ]
    m_seeds = discover_motion_salient_seeds(pan_frames, flow_props_pan, max_seeds=3)
    assert len(m_seeds) == 1 and isinstance(m_seeds[0].get("_boxes_by_fi"), dict), m_seeds
    assert set(m_seeds[0]["_boxes_by_fi"].keys()) == {0, 2, 5, 8}
    assert m_seeds[0]["_boxes_by_fi"][8][2] < 0.35 and m_seeds[0]["_boxes_by_fi"][0][0] > 0.35
    print("PASS test_cycle2_composite_union_wrist_capsule_and_multianchor_z_regressions")


def test_speed_optimizations_cpu_cache_ultralytics_and_flow_grid() -> None:
    from l3.depth_estimator import _cleanup_depth_bundle
    from l3.entity_tracker import _cleanup_sam2_bundle, _cleanup_ultralytics_model
    from l3.flow_tracker import _cleanup_raft_bundle, _decouple_camera_flow, _decouple_camera_flow_with_mag

    # 1. `ModelHost(keep_cpu_cache=True)` MUST preserve dict bundles across `cleanup` callbacks (`loader` called ONCE),
    #    while `had_error=True` MUST NOT cache the failed bundle and MUST clear it!
    mh_c = ModelHost(keep_cpu_cache=True, max_cpu_cache_models=2)
    load_cnt = {"depth": 0, "sam2": 0}

    class _FakeModule:
        def __init__(self, dev: str = "cuda:0") -> None:
            self.device = dev

        def to(self, dev: Any) -> _FakeModule:
            self.device = str(dev)
            return self

        def parameters(self) -> list[Any]:
            return []

    def _fake_depth_loader() -> dict[str, Any]:
        load_cnt["depth"] += 1
        return {"model": _FakeModule("cuda:0"), "processor": "proc_d"}

    def _fake_sam2_loader() -> dict[str, Any]:
        load_cnt["sam2"] += 1
        return {"model": _FakeModule("cuda:0"), "processor": "proc_s"}

    with mh_c.stage("s_d1", "depth_m", _fake_depth_loader, on_gpu=True, unload_after=True, cleanup=_cleanup_depth_bundle) as (b1, _):
        assert b1["model"].device == "cuda:0"
    assert "depth_m" in mh_c._cpu_cache and mh_c._cpu_cache["depth_m"]["model"].device == "cpu"
    assert mh_c._cpu_cache["depth_m"]["processor"] == "proc_d"

    with mh_c.stage("s_d2", "depth_m", _fake_depth_loader, on_gpu=True, unload_after=True, cleanup=_cleanup_depth_bundle) as (b2, _):
        assert load_cnt["depth"] == 1, f"Expected CPU cache hit (1 load), got {load_cnt['depth']}"
        assert b2["model"].device == "cuda:0" and b2["processor"] == "proc_d"

    with mh_c.stage("s_s1", "sam2_m", _fake_sam2_loader, on_gpu=True, unload_after=True, cleanup=_cleanup_sam2_bundle):
        pass
    with mh_c.stage("s_s2", "sam2_m", _fake_sam2_loader, on_gpu=True, unload_after=True, cleanup=_cleanup_sam2_bundle):
        assert load_cnt["sam2"] == 1

    # Error inside stage MUST evict & clear dict bundle rather than caching corrupted state
    err_bundle_ref: dict[str, Any] = {}
    try:
        with mh_c.stage("s_err", "err_m", lambda: {"model": _FakeModule("cuda:0")}, on_gpu=True, unload_after=True) as (be, _):
            err_bundle_ref = be
            raise RuntimeError("simulated error")
    except RuntimeError:
        pass
    assert "err_m" not in mh_c._cpu_cache and len(err_bundle_ref) == 0

    # 2. Ultralytics wrapper migration preserves fused `predictor` instead of setting `predictor = None`
    class _FakePredictor:
        def __init__(self) -> None:
            self.model = _FakeModule("cuda:0")
            self.device: Any = "cuda:0"
            self.results: Any = ["stale"]
            self.batch: Any = "stale_batch"

    class _FakeInnerModel(_FakeModule):
        def __init__(self) -> None:
            super().__init__("cuda:0")
            self.pe = _FakeModule("cuda:0")

    class _FakeUltralyticsYOLO:
        def __init__(self) -> None:
            self.model = _FakeInnerModel()
            self.predictor: _FakePredictor | None = _FakePredictor()
            self.overrides = {"task": "segment"}

        def to(self, dev: Any) -> _FakeUltralyticsYOLO:
            # Mirrors real Ultralytics YOLO.to(), which wipes self.predictor = None!
            self.predictor = None
            self.model.to(dev)
            return self

    u_obj = _FakeUltralyticsYOLO()
    _cleanup_ultralytics_model(u_obj)
    assert u_obj.predictor is not None, "_cleanup_ultralytics_model must preserve fused predictor"
    assert u_obj.model.device == "cpu" and u_obj.model.pe.device == "cpu" and u_obj.predictor.model.device == "cpu"
    assert u_obj.predictor.results is None and u_obj.predictor.batch is None

    mh_c._move_to_device(u_obj, "cuda:0", strict=True)
    assert u_obj.predictor is not None, "ModelHost._move_to_device wiped Ultralytics predictor!"
    assert u_obj.model.device == "cuda:0" and u_obj.model.pe.device == "cuda:0" and u_obj.predictor.model.device == "cuda:0"

    # 3. Cached coordinate grid `_decouple_camera_flow_with_mag` matches `_decouple_camera_flow` bit-identically
    rng = np.random.default_rng(42)
    fake_flow = rng.normal(3.0, 1.2, size=(96, 128, 2)).astype(np.float32)
    r1, cm1, rm1 = _decouple_camera_flow(fake_flow)
    r2, cm2, rm2, rmag2 = _decouple_camera_flow_with_mag(fake_flow)
    assert np.allclose(r1, r2) and abs(cm1 - cm2) < 1e-6 and abs(rm1 - rm2) < 1e-6
    assert np.allclose(rmag2, np.hypot(r1[..., 0], r1[..., 1]))

    # 4. `_cleanup_raft_bundle` MUST clear `corr_block.corr_pyramid` (unregistered CUDA list) while preserving bundle
    class _FakeCorrBlock:
        def __init__(self) -> None:
            self.corr_pyramid = ["cuda_tensor_1", "cuda_tensor_2"]

    class _FakeRaft(_FakeModule):
        def __init__(self) -> None:
            super().__init__("cuda:0")
            self.corr_block = _FakeCorrBlock()

    raft_b = {"model": _FakeRaft(), "transforms": "tfm"}
    _cleanup_raft_bundle(raft_b)
    assert raft_b["model"].corr_block.corr_pyramid == [] and raft_b["model"].device == "cpu" and raft_b["transforms"] == "tfm"
    print("PASS test_speed_optimizations_cpu_cache_ultralytics_and_flow_grid")


class TestL3V25Depth25D(unittest.TestCase):
    """unittest.TestCase entrypoints mirroring top-level test functions."""

    def test_01_vit14_aspect_ratio_and_token_budget_guard(self) -> None:
        test_vit14_aspect_ratio_and_token_budget_guard()

    def test_02_flat_synthetic_nan_inf_disparity_auto_abstain(self) -> None:
        test_flat_synthetic_nan_inf_disparity_auto_abstain()

    def test_03_hoi_3d_depth_layer_consistency_gate(self) -> None:
        test_hoi_3d_depth_layer_consistency_gate()

    def test_04_3d_kinematics_vs_2d_optical_camera_zoom_decoupling(self) -> None:
        test_3d_kinematics_vs_2d_optical_camera_zoom_decoupling()

    def test_05_depth_popout_foreground_seed_rescue(self) -> None:
        test_depth_popout_foreground_seed_rescue()

    def test_06_strict_offline_fallback_safety(self) -> None:
        test_strict_offline_fallback_safety()

    def test_07_real_gpu_execution_and_forced_crash_zero_vram_leak(self) -> None:
        test_real_gpu_execution_and_forced_crash_zero_vram_leak()

    def test_08_redteam_v25_geometry_mcp_and_schema_regressions(self) -> None:
        test_redteam_v25_geometry_mcp_and_schema_regressions()

    def test_09_cycle2_composite_union_wrist_capsule_and_multianchor_z_regressions(self) -> None:
        test_cycle2_composite_union_wrist_capsule_and_multianchor_z_regressions()

    def test_10_speed_optimizations_cpu_cache_ultralytics_and_flow_grid(self) -> None:
        test_speed_optimizations_cpu_cache_ultralytics_and_flow_grid()


if __name__ == "__main__":
    test_vit14_aspect_ratio_and_token_budget_guard()
    test_flat_synthetic_nan_inf_disparity_auto_abstain()
    test_hoi_3d_depth_layer_consistency_gate()
    test_3d_kinematics_vs_2d_optical_camera_zoom_decoupling()
    test_depth_popout_foreground_seed_rescue()
    test_strict_offline_fallback_safety()
    test_real_gpu_execution_and_forced_crash_zero_vram_leak()
    test_redteam_v25_geometry_mcp_and_schema_regressions()
    test_cycle2_composite_union_wrist_capsule_and_multianchor_z_regressions()
    test_speed_optimizations_cpu_cache_ultralytics_and_flow_grid()
    print("ALL_L3_V25_DEPTH_25D_TESTS_PASSED")
