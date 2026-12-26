"""Pillar 2 v2.4: Open-World 4,585-Class Prompt-Free Auto-Entity Discovery, Real-Video Dual-Regime HOI
& Shot-Aware Cross-Cut Visual Re-Identification (SAM 2.1 + SigLIP2 FG Patch-Token/Lab-HSV Hungarian Stitching).

v2.4 architecture upgrades (zero regressions on v2.2/v2.3):
1. Native 4,585-class Prompt-Free discovery via `yoloe-26s-seg-pf.pt` (LRPC, zero MobileCLIP in PF mode,
   returning instance pixel masks; gracefully falls back to `yoloe-11s-seg.pt` + 26 super-prompts when offline).
2. Real-Video Dual-Regime Hand-Object Interaction (HOI):
   - MediaPipe `HandLandmarker` (21-pt 3D hand skeleton, CPU 0 MB VRAM) + `yolo26n-pose.pt` (`elbow->wrist`
     extrapolation + 256x256 wrist-crop refinement + geometric person identification).
   - Pixel-mask boundary proximity HOI tagging (handles held objects inside `person` bboxes!) + `SAM 2.1`
     positive/negative mask-offset rescue for unseen held objects (CPU Lab fallback retained for offline tests).
3. Illumination-aware, flip-invariant, 2D Hue/Sat/Lab smoothed + SigLIP 2 foreground patch-token spatial
   matching (`sym_maxsim` + `p25_maxsim` + `fg_mean_cos`) with macro-class safety for 4,585-class labels.
4. Post-SAM2 intra-shot mask IoU/containment deduplication (`<1 ms` CPU) + closure-safe 0-byte CUDA cleanup.
"""

from __future__ import annotations

import copy
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .camera_motion import _normalize_rgb_u8
from .depth_estimator import (
    compute_entity_3d_kinematics,
    discover_depth_popout_seeds,
    estimate_anchor_depths,
    evaluate_hoi_depth_consistency,
)
from .entity_tracker import (
    _box_iou,
    _direction_label,
    _render_entities_overlay,
    detect_entities_yoloe,
    detect_entities_yoloe_pf,
    discover_sam2_grid_seeds,
    has_auto_prompt_token,
    has_explicit_prompts,
    parse_entity_prompts,
    propagate_entities_sam2,
)
from .hoi_detector import (
    _build_hand_contact_mask,
    detect_hands_and_poses,
    is_candidate_person,
    is_candidate_wear_or_anatomy,
    rescue_held_objects_sam2_batch,
)
from .model_host import ModelHost, get_model_host
from .semantic_index import encode_siglip2_crops_with_masks, encode_siglip2_images

logger = logging.getLogger("video_reader.l3.auto_reid")

AUTO_DISCOVERY_PROMPTS = [
    "hand",
    "person",
    "vehicle",
    "aircraft",
    "watercraft",
    "car",
    "boat",
    "truck",
    "bicycle",
    "motorcycle",
    "animal",
    "dog",
    "horse",
    "bird",
    "ball",
    "toy",
    "tool",
    "equipment",
    "cup",
    "bottle",
    "box",
    "phone",
    "laptop",
    "robot",
    "bag",
    "book",
]

GENERIC_ENTITY_LABELS = {
    "moving_object",
    "hand_manipulated_object",
    "sam2_auto_object",
    "depth_foreground_object",
    "unknown_object",
    "object",
}

_COMPATIBLE_LABEL_GROUPS: tuple[set[str], ...] = (
    {"vehicle", "car", "truck", "bus", "van", "suv", "sedan", "coupe", "minivan", "pickup", "jeep", "taxi", "cab", "automobile", "automobile make"},
    {"watercraft", "boat", "ship", "kayak", "sailboat", "yacht", "canoe", "ferry"},
    {"bicycle", "motorcycle", "bike", "scooter", "moped", "motorbike", "vehicle"},
    {"animal", "dog", "cat", "kitten", "puppy", "bird", "swan", "duck", "goose", "eagle", "horse", "pony", "stallion", "mare", "cow", "sheep", "bear", "red panda", "wildlife"},
    {"tool", "equipment", "wrench", "screwdriver", "hammer", "pliers", "knife", "scissors"},
    {"cup", "mug", "bottle", "glass", "bowl"},
    {"phone", "smartphone", "laptop", "screen", "tablet", "monitor"},
)


def _are_labels_compatible(la: str, lb: str) -> bool:
    a = (la or "").strip().lower()
    b = (lb or "").strip().lower()
    if not a or not b or a == b:
        return True
    if a in GENERIC_ENTITY_LABELS or b in GENERIC_ENTITY_LABELS:
        return True
    for grp in _COMPATIBLE_LABEL_GROUPS:
        if a in grp and b in grp:
            return True
    return False


def _sanitize_box_norm(raw: Any, *, min_side: float = 1e-3) -> list[float] | None:
    """Strictly validates & clamps a normalized `[x0, y0, x1, y1]` box into `[0, 1]`."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        vals = [float(v) for v in raw]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in vals):
        return None
    x0 = max(0.0, min(1.0, vals[0]))
    y0 = max(0.0, min(1.0, vals[1]))
    x1 = max(0.0, min(1.0, vals[2]))
    y1 = max(0.0, min(1.0, vals[3]))
    if (x1 - x0) < min_side or (y1 - y0) < min_side:
        return None
    return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]


def _box_center(b: list[float]) -> tuple[float, float]:
    return (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))


def _box_area(b: list[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _box_containment(inner: list[float], outer: list[float]) -> float:
    ix0 = max(inner[0], outer[0])
    iy0 = max(inner[1], outer[1])
    ix1 = min(inner[2], outer[2])
    iy1 = min(inner[3], outer[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    return inter / max(1e-6, _box_area(inner))


def _expand_box_norm(b: list[float], frac: float = 0.06, min_pad: float = 0.01) -> list[float]:
    bw = max(1e-4, b[2] - b[0])
    bh = max(1e-4, b[3] - b[1])
    px = max(min_pad, bw * frac)
    py = max(min_pad, bh * frac)
    return [
        round(max(0.0, b[0] - px), 4),
        round(max(0.0, b[1] - py), 4),
        round(min(1.0, b[2] + px), 4),
        round(min(1.0, b[3] + py), 4),
    ]


def _box_edge_distance(a: list[float], b: list[float]) -> float:
    dx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    return math.hypot(dx, dy)


def _norm_to_px(bn: list[float], h: int, w: int) -> list[float]:
    return [
        round(max(0.0, min(float(w - 1), bn[0] * w)), 2),
        round(max(0.0, min(float(h - 1), bn[1] * h)), 2),
        round(max(2.0, min(float(w), bn[2] * w)), 2),
        round(max(2.0, min(float(h), bn[3] * h)), 2),
    ]


def _spans_overlap_or_near(span_a: tuple[int, int], span_b: tuple[int, int], gap: int = 3) -> bool:
    return not (span_a[1] + gap < span_b[0] or span_b[1] + gap < span_a[0])


def _merge_peak_vram(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregates multiple per-shot `ModelHost` telemetry dicts into peak VRAM + cumulative elapsed stats."""
    valid = [r for r in (reports or []) if isinstance(r, dict) and r]
    if not valid:
        return {}
    if len(valid) == 1:
        return dict(valid[0])
    peak_alloc = max(float(r.get("torch_peak_alloc_mb") or 0.0) for r in valid)
    peak_res = max(float(r.get("torch_peak_reserved_mb") or 0.0) for r in valid)
    peak_proc = max(float(r.get("nvml_proc_peak_mb") or 0.0) for r in valid)
    peak_dev = max(float(r.get("nvml_device_peak_mb") or 0.0) for r in valid)
    bef_proc = min(float(r.get("nvml_proc_before_mb") or 0.0) for r in valid)
    bef_dev = min(float(r.get("nvml_device_before_mb") or 0.0) for r in valid)
    non_empty_models = {
        m for m in (str(r.get("model_name") or "").strip() for r in valid) if m
    }
    max_stage_delta = max(float(r.get("nvml_device_delta_mb") or 0.0) for r in valid)
    if len(non_empty_models) <= 1:
        peak_delta = max(max_stage_delta, max(0.0, peak_dev - bef_dev))
    else:
        peak_delta = max_stage_delta
    tot_elapsed = sum(float(r.get("elapsed_sec") or 0.0) for r in valid)
    tot_frames = sum(int(r.get("frames") or 0) for r in valid)
    tot_ents = sum(int(r.get("entities") or 0) for r in valid)
    out = dict(valid[-1])
    out.update(
        {
            "elapsed_sec": round(tot_elapsed, 3),
            "nvml_proc_before_mb": round(bef_proc, 1),
            "nvml_proc_peak_mb": round(peak_proc, 1),
            "nvml_device_before_mb": round(bef_dev, 1),
            "nvml_device_peak_mb": round(peak_dev, 1),
            "nvml_device_delta_mb": round(peak_delta, 1),
            "torch_peak_alloc_mb": round(peak_alloc, 1),
            "torch_peak_reserved_mb": round(peak_res, 1),
            "shots_aggregated": len(valid),
        }
    )
    if tot_frames > 0:
        out["frames"] = tot_frames
    if tot_ents > 0:
        out["entities"] = tot_ents
    return out


# ---------------------------------------------------------------------------
# Part 1: Prompt-Free Motion-Salient + Hand-Object Interaction Discovery
# ---------------------------------------------------------------------------
def discover_motion_salient_seeds(
    shot_frames: list[np.ndarray],
    shot_flow_proposals: list[dict[str, Any]],
    *,
    max_seeds: int = 5,
    min_area_pct: float = 0.20,
    max_area_pct: float = 60.0,
) -> list[dict[str, Any]]:
    """Clusters camera-decoupled residual flow blobs temporally within one shot into clean seeds.

    Discovers arbitrary moving foreground objects with ZERO text prompts — even out-of-vocabulary
    or abstract objects completely unknown to object detectors.
    """
    n_frames = len(shot_frames)
    max_seeds_i = int(max_seeds)
    if n_frames < 2 or max_seeds_i <= 0 or not shot_flow_proposals:
        return []
    h, w = shot_frames[0].shape[:2]

    entries: list[dict[str, Any]] = []
    for item in sorted(shot_flow_proposals, key=lambda x: int(x.get("frame_idx", 0))):
        fi = int(item.get("frame_idx", 0))
        if fi < 0 or fi >= n_frames:
            continue
        b_margin = float(item.get("border_margin_norm") or 0.02)
        for p in item.get("proposals") or []:
            bn = _sanitize_box_norm(p.get("bbox_norm"))
            if bn is None:
                continue
            raw_area = p.get("area_pct")
            try:
                area_val = float(raw_area) if raw_area is not None else float("nan")
            except (TypeError, ValueError):
                area_val = float("nan")
            area_pct = area_val if (math.isfinite(area_val) and area_val > 0.0) else (_box_area(bn) * 100.0)
            if not math.isfinite(area_pct) or area_pct < min_area_pct or area_pct > max_area_pct:
                continue
            rmag = float(p.get("mean_residual_px") or 0.0)
            if not math.isfinite(rmag) or rmag < 1.8:
                continue
            entries.append(
                {
                    "fi": fi,
                    "bbox_norm": bn,
                    "area_pct": area_pct,
                    "rmag": rmag,
                    "border_margin_norm": b_margin,
                }
            )
    if not entries:
        return []

    # Constant-velocity-aware temporal clustering across frames in the shot
    clusters: list[list[dict[str, Any]]] = []
    for ent in entries:
        best_ci = -1
        best_score = -1.0
        cx, cy = _box_center(ent["bbox_norm"])
        for ci, cl in enumerate(clusters):
            last = cl[-1]
            dt = ent["fi"] - last["fi"]
            if dt <= 0 or dt > 3:
                continue
            iou = _box_iou(ent["bbox_norm"], last["bbox_norm"])
            lcx, lcy = _box_center(last["bbox_norm"])
            # Extrapolate predicted center when >= 2 points exist (handles fast >0.18/frame objects!)
            if len(cl) >= 2:
                prev = cl[-2]
                pdt = max(1, last["fi"] - prev["fi"])
                pcx, pcy = _box_center(prev["bbox_norm"])
                vx = (lcx - pcx) / float(pdt)
                vy = (lcy - pcy) / float(pdt)
                pred_cx = lcx + vx * dt
                pred_cy = lcy + vy * dt
                cdist = min(math.hypot(cx - lcx, cy - lcy), math.hypot(cx - pred_cx, cy - pred_cy))
            else:
                cdist = math.hypot(cx - lcx, cy - lcy)

            max_jump = min(0.28, 0.22 * dt) if len(cl) >= 2 else min(0.28, 0.21 * dt)
            if iou >= 0.12 or cdist <= max_jump:
                link_s = iou + max(0.0, 0.55 - cdist)
                if link_s > best_score:
                    best_score = link_s
                    best_ci = ci
        if best_ci >= 0:
            clusters[best_ci].append(ent)
        else:
            clusters.append([ent])

    def _border_sides(b: list[float], margin_norm: float) -> int:
        thr = max(0.025, min(0.16, float(margin_norm) + 0.01))
        return int(b[0] <= thr) + int(b[1] <= thr) + int(b[2] >= 1.0 - thr) + int(b[3] >= 1.0 - thr)

    seeds: list[dict[str, Any]] = []
    min_persist = 2 if n_frames >= 4 else 1
    for cl in clusters:
        uniq_frames = sorted({e["fi"] for e in cl})
        max_rmag = max(e["rmag"] for e in cl)
        mean_rmag = float(np.mean([e["rmag"] for e in cl]))
        if len(uniq_frames) < min_persist and (max_rmag < 10.0 or (n_frames >= 6 and max_rmag < 14.0)):
            continue

        def _rep_score(e: dict[str, Any]) -> float:
            bs = _border_sides(e["bbox_norm"], e["border_margin_norm"])
            border_pen = 0.45 if bs >= 2 else (0.80 if bs == 1 else 1.0)
            max_ok_mag = 90.0 if bs == 0 else 65.0
            mag_use = min(e["rmag"], 25.0) if e["rmag"] <= max_ok_mag else 1.0
            return mag_use * math.sqrt(max(0.2, e["area_pct"])) * border_pen

        rep = max(cl, key=_rep_score)
        rep_borders = _border_sides(rep["bbox_norm"], rep["border_margin_norm"])
        # Reject projective homography corner blowups (>85px residual touching suppressed borders, or >120px anywhere)
        if (mean_rmag > 85.0 and rep_borders >= 1) or mean_rmag > 140.0:
            continue
        padded_bn = _expand_box_norm(rep["bbox_norm"], frac=0.06, min_pad=0.01)
        persist_ratio = len(uniq_frames) / float(max(1, min(n_frames - 1, 8)))
        clamped_mag = min(mean_rmag, 25.0)
        border_mult = 0.35 if rep_borders >= 2 else (0.72 if rep_borders == 1 else 1.0)
        salience = clamped_mag * math.sqrt(max(0.25, rep["area_pct"])) * (1.0 + 1.2 * persist_ratio) * border_mult
        conf = min(0.95, 0.42 + 0.045 * clamped_mag + 0.15 * min(1.0, persist_ratio))
        by_fi_box: dict[int, tuple[float, list[float]]] = {}
        for e_cl in cl:
            e_fi_i = int(e_cl["fi"])
            e_rm = float(e_cl["rmag"])
            prev_b = by_fi_box.get(e_fi_i)
            if prev_b is None or e_rm > prev_b[0]:
                by_fi_box[e_fi_i] = (e_rm, _expand_box_norm(e_cl["bbox_norm"], frac=0.06, min_pad=0.01))
        seeds.append(
            {
                "seed_frame_idx": int(rep["fi"]),
                "motion_frame_span": [int(uniq_frames[0]), int(uniq_frames[-1])],
                "label": "moving_object",
                "conf": round(float(conf), 4),
                "bbox_norm": padded_bn,
                "bbox_px": _norm_to_px(padded_bn, h, w),
                "area_norm": round(_box_area(padded_bn), 4),
                "discovery_source": "motion_salient",
                "motion_px": round(mean_rmag, 2),
                "motion_frames": len(uniq_frames),
                "border_sides": rep_borders,
                "hand_touched": False,
                "_salience": float(salience),
                "_boxes_by_fi": {k_fi: v_tup[1] for k_fi, v_tup in by_fi_box.items()},
            }
        )

    seeds.sort(key=lambda s: -s["_salience"])
    # Temporal-aware IoU deduplication: merge spatially overlapping clusters ONLY when their
    # active frame spans overlap/are adjacent (or both are persistent border noise), preserving
    # distinct later objects that pass through the same region many frames apart!
    kept: list[dict[str, Any]] = []
    for s in seeds:
        if len(kept) >= max_seeds_i:
            break
        s_span = tuple(s["motion_frame_span"])
        is_dup = False
        for k in kept:
            k_span = tuple(k["motion_frame_span"])
            iou = _box_iou(s["bbox_norm"], k["bbox_norm"])
            if iou >= 0.42 and (_spans_overlap_or_near(s_span, k_span, gap=4) or (s["border_sides"] >= 1 and k["border_sides"] >= 1)):
                is_dup = True
                break
        if not is_dup:
            kept.append(s)
    return kept


def _rescue_hand_adjacent_object(
    frame_rgb: np.ndarray,
    hand_bn: list[float],
    fi: int,
    *,
    exclude_boxes_norm: list[list[float]] | None = None,
) -> dict[str, Any] | None:
    """Rescues an unlabeled/stationary object directly adjacent to a detected hand via local Lab contrast.

    Hardened against 2-hand mutual rescue, patterned-table false positives, and person sleeve/torso grabs.
    """
    norm_rgb = _normalize_rgb_u8(frame_rgb)
    h, w = norm_rgb.shape[:2]
    zone_bn = _expand_box_norm(hand_bn, frac=0.60, min_pad=0.06)
    zx0, zy0, zx1, zy1 = [int(round(v)) for v in _norm_to_px(zone_bn, h, w)]
    hx0, hy0, hx1, hy1 = [int(round(v)) for v in _norm_to_px(hand_bn, h, w)]
    if zx1 - zx0 < 16 or zy1 - zy0 < 16:
        return None

    patch = norm_rgb[zy0:zy1, zx0:zx1]
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(np.float32)
    ph, pw = lab.shape[:2]

    border_mask = np.zeros((ph, pw), dtype=bool)
    b_t = min(3, max(1, min(ph, pw) // 8))
    border_mask[:b_t, :] = True
    border_mask[-b_t:, :] = True
    border_mask[:, :b_t] = True
    border_mask[:, -b_t:] = True

    # Mask out the current hand AND all other hands / enclosing person / existing objects on this frame!
    excl_mask = np.zeros((ph, pw), dtype=bool)
    all_excl = [hand_bn] + list(exclude_boxes_norm or [])
    for eb in all_excl:
        ex0, ey0, ex1, ey1 = [int(round(v)) for v in _norm_to_px(eb, h, w)]
        rx0, ry0 = max(0, ex0 - zx0), max(0, ey0 - zy0)
        rx1, ry1 = min(pw, ex1 - zx0), min(ph, ey1 - zy0)
        if rx1 > rx0 and ry1 > ry0:
            excl_mask[ry0:ry1, rx0:rx1] = True

    bg_pix = lab[border_mask & (~excl_mask)]
    if bg_pix.shape[0] < 12:
        bg_pix = lab[border_mask]
    if bg_pix.shape[0] < 8:
        return None

    bg_med = np.median(bg_pix, axis=0)
    # Reject heavily textured / patterned tables via robust MAD (immune to a single object crossing one zone edge!)
    bg_mad = 1.4826 * float(np.mean(np.median(np.abs(bg_pix - bg_med[None, :]), axis=0)))
    if bg_mad > 18.0:
        return None
    dist = np.linalg.norm(lab - bg_med[None, None, :], axis=-1)
    dist[excl_mask] = 0.0
    non_excl = dist[~excl_mask]
    if non_excl.size < 25:
        return None
    thr = max(24.0, float(np.percentile(non_excl, 78)))
    fg = ((dist >= thr) & (~excl_mask)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
    num_cc, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)

    best_cand: dict[str, Any] | None = None
    best_score = -1.0
    min_pix = max(32, int(0.003 * h * w))
    max_pix = int(0.25 * h * w)
    for cc in range(1, num_cc):
        area = int(stats[cc, cv2.CC_STAT_AREA])
        if area < min_pix or area > max_pix:
            continue
        cx0 = zx0 + int(stats[cc, cv2.CC_STAT_LEFT])
        cy0 = zy0 + int(stats[cc, cv2.CC_STAT_TOP])
        cw = int(stats[cc, cv2.CC_STAT_WIDTH])
        ch = int(stats[cc, cv2.CC_STAT_HEIGHT])
        cand_bn = [
            round(cx0 / float(w), 4),
            round(cy0 / float(h), 4),
            round((cx0 + cw) / float(w), 4),
            round((cy0 + ch) / float(h), 4),
        ]
        if any(_box_iou(cand_bn, eb) >= 0.45 for eb in all_excl):
            continue
        gap = _box_edge_distance(cand_bn, hand_bn)
        if gap > 0.07:
            continue
        contrast = float(dist[cy0 - zy0 : cy0 - zy0 + ch, cx0 - zx0 : cx0 - zx0 + cw].mean())
        sc = contrast * math.sqrt(area) / (1.0 + 8.0 * gap)
        if sc > best_score:
            best_score = sc
            padded_bn = _expand_box_norm(cand_bn, frac=0.05, min_pad=0.008)
            best_cand = {
                "seed_frame_idx": int(fi),
                "label": "hand_manipulated_object",
                "conf": round(min(0.85, 0.48 + contrast / 180.0), 4),
                "bbox_norm": padded_bn,
                "bbox_px": _norm_to_px(padded_bn, h, w),
                "area_norm": round(_box_area(padded_bn), 4),
                "discovery_source": "hand_contact_local",
                "motion_px": 0.0,
                "motion_frames": 0,
                "hand_touched": True,
                "hand_contact_frame_idx": int(fi),
            }
    return best_cand


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def annotate_hand_object_interactions(
    shot_frames: list[np.ndarray],
    candidates: list[dict[str, Any]],
    hand_dets: list[dict[str, Any]],
    *,
    poses_by_frame: dict[int, list[dict[str, Any]]] | None = None,
    depth_maps_by_frame: dict[int, np.ndarray] | None = None,
    use_gpu: bool = False,
    host: ModelHost | None = None,
    vram_out: list[dict[str, Any]] | None = None,
    defer_sam2_out: dict[str, Any] | None = None,
    extra_person_masks_by_frame: dict[int, np.ndarray] | None = None,
    extra_existing_masks_by_frame: dict[int, np.ndarray] | None = None,
    scene_masks_by_frame: dict[int, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Tags candidates touched/manipulated by hands (pixel-mask proximity first, bbox fallback) and
    rescues unseen held objects via SAM 2.1 mask-offset prompting (GPU) or Lab contrast (CPU fallback)."""
    if not hand_dets or not shot_frames:
        return candidates

    h, w = _normalize_rgb_u8(shot_frames[0]).shape[:2]
    eff_gpu = bool(use_gpu and _cuda_available())

    # Sanitize all hand boxes first (guards NaN, malformed, out-of-range boxes & corrupt bbox_px!)
    clean_hands: list[dict[str, Any]] = []
    for hdet in hand_dets:
        try:
            h_fi = int(hdet.get("seed_frame_idx", 0))
        except (TypeError, ValueError):
            continue
        if h_fi < 0 or h_fi >= len(shot_frames):
            continue
        h_bn = _sanitize_box_norm(hdet.get("bbox_norm"))
        if h_bn is None:
            continue
        ch = dict(hdet)
        ch["seed_frame_idx"] = h_fi
        ch["bbox_norm"] = h_bn
        raw_bpx = ch.get("bbox_px")
        bpx_ok = (
            isinstance(raw_bpx, (list, tuple))
            and len(raw_bpx) == 4
            and all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in raw_bpx)
            and float(raw_bpx[2]) > float(raw_bpx[0])
            and float(raw_bpx[3]) > float(raw_bpx[1])
        )
        if not bpx_ok:
            ch["bbox_px"] = _norm_to_px(h_bn, h, w)
        ch.setdefault("source", "detector")
        clean_hands.append(ch)
    if not clean_hands:
        return candidates

    # Pre-build union person & existing non-person pixel masks per frame (for GPU SAM 2.1 rescue & limb gating),
    # seeded FIRST from pre-dedup raw anchor masks so `dt <= 6` cross-anchor dedup never leaves anchors unmasked!
    person_masks_by_frame: dict[int, np.ndarray] = {}
    existing_masks_by_frame: dict[int, np.ndarray] = {}
    for m_src, m_dst in (
        (extra_person_masks_by_frame, person_masks_by_frame),
        (extra_existing_masks_by_frame, existing_masks_by_frame),
    ):
        if not m_src:
            continue
        for fi_k, arr in m_src.items():
            if arr is None or not isinstance(arr, np.ndarray) or not arr.any():
                continue
            arr_hw = (cv2.resize(arr.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0) if arr.shape != (h, w) else arr.copy()
            prev = m_dst.get(int(fi_k))
            m_dst[int(fi_k)] = arr_hw if prev is None else np.logical_or(prev, arr_hw)
    # Also include known filtered scene/architecture masks in `existing_masks_by_frame` so SAM 2.1 rescue
    # never wastes GPU passes trying to segment a known wall/road/floor slab!
    scene_norm_by_frame: dict[int, np.ndarray] = {}
    if scene_masks_by_frame:
        for fi_k, s_arr in scene_masks_by_frame.items():
            if s_arr is None or not isinstance(s_arr, np.ndarray) or not s_arr.any():
                continue
            s_hw = (cv2.resize(s_arr.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0) if s_arr.shape != (h, w) else s_arr.copy()
            scene_norm_by_frame[int(fi_k)] = s_hw
            prev_e = existing_masks_by_frame.get(int(fi_k))
            existing_masks_by_frame[int(fi_k)] = s_hw.copy() if prev_e is None else np.logical_or(prev_e, s_hw)
    for cand in candidates:
        try:
            c_fi = int(cand.get("seed_frame_idx", 0))
        except (TypeError, ValueError):
            continue
        c_m = cand.get("_mask")
        if c_m is None or not isinstance(c_m, np.ndarray) or not c_m.any():
            continue
        if c_m.shape != (h, w):
            c_m = cv2.resize(c_m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        is_p = bool(cand.get("is_person")) or is_candidate_person(cand, (poses_by_frame or {}).get(c_fi), frame_hw=(h, w))
        if is_p:
            prev_p = person_masks_by_frame.get(c_fi)
            person_masks_by_frame[c_fi] = c_m.copy() if prev_p is None else np.logical_or(prev_p, c_m)
        elif not is_candidate_wear_or_anatomy(cand):
            prev_e = existing_masks_by_frame.get(c_fi)
            existing_masks_by_frame[c_fi] = c_m.copy() if prev_e is None else np.logical_or(prev_e, c_m)

    rescued: list[dict[str, Any]] = []
    unmatched_gpu_hands: list[dict[str, Any]] = []
    # Track distinct `pose_wrist` contacts per candidate (needed for large/wide ridden/held objects
    # such as motorcycles/bicycles/strollers vs single-frame background bench pass-bys!)
    pw_contacts_by_cand: dict[int, list[tuple[int, str, int]]] = {}
    n_pose_wrist_frames = len({int(h["seed_frame_idx"]) for h in clean_hands if str(h.get("source") or "") == "pose_wrist"})

    for h_idx, hdet in enumerate(clean_hands):
        h_fi = hdet["seed_frame_idx"]
        h_bn = hdet["bbox_norm"]
        h_src = str(hdet.get("source") or "detector")
        d_fi = (depth_maps_by_frame or {}).get(h_fi)
        is_pose_only = h_src == "pose_wrist"
        if is_pose_only:
            # Coarse pose wrist extrapolation (when MediaPipe saw no fingers): NaN-safe confidence check!
            # In single-anchor close-ups where the person's torso/face is cropped off-frame (e.g. partial arm
            # holding a foreground subject), allow pose_conf >= 0.45 (strictly gated below by conf>=0.72 + motion + core_ov).
            try:
                w_cf_v = float(hdet.get("conf", 0.0))
                p_cf_v = float(hdet.get("pose_conf", 1.0))
            except (TypeError, ValueError):
                continue
            min_pose_cf = 0.45 if n_pose_wrist_frames <= 1 else 0.60
            if (not math.isfinite(w_cf_v)) or w_cf_v < 0.65:
                continue
            if (not math.isfinite(p_cf_v)) or p_cf_v < min_pose_cf:
                continue

        zone_bn = _expand_box_norm(h_bn, frac=0.35 if is_pose_only else 0.50, min_pad=0.03 if is_pose_only else 0.05)
        h_core_mask = _build_hand_contact_mask(hdet, h, w, dilate_px=2)
        h_core_area = max(1, int(h_core_mask.sum()))
        diag = math.hypot(h, w)
        contact_dil = max(8, int(round(0.014 * diag))) if is_pose_only else None
        h_contact_mask = _build_hand_contact_mask(hdet, h, w, dilate_px=contact_dil)
        h_contact_area = max(1, int(h_contact_mask.sum()))

        # Collect all valid hits for THIS single hand so 2D/3D occlusion competition can prevent a hand
        # gripping a dynamic or co-planar foreground object from also tagging a static wall/cabinet behind it!
        hand_hits: list[tuple[int, dict[str, Any], int, int, bool, bool]] = []
        for cand_i, cand in enumerate(candidates):
            c_bn = _sanitize_box_norm(cand.get("bbox_norm"))
            if c_bn is None:
                continue
            c_lbl = str(cand.get("label", "")).lower()
            if c_lbl == "hand" or is_candidate_wear_or_anatomy(cand):
                continue

            # True temporal overlap check (eliminates 23-frame stale tagging!)
            c_span = cand.get("motion_frame_span")
            if isinstance(c_span, (list, tuple)) and len(c_span) == 2:
                in_time = (int(c_span[0]) - 2) <= h_fi <= (int(c_span[1]) + 2)
            else:
                in_time = abs(int(cand.get("seed_frame_idx", 0)) - h_fi) <= 2
            if not in_time:
                continue

            c_is_person = bool(cand.get("is_person")) or is_candidate_person(cand, (poses_by_frame or {}).get(h_fi), frame_hw=(h, w))
            # Never flag a person touching their own hand (works for 4,585-class person aliases too!)
            if c_is_person:
                continue

            c_bs_raw = cand.get("border_sides")
            c_bs = (
                int(c_bs_raw)
                if c_bs_raw is not None
                else (int(c_bn[0] <= 0.02) + int(c_bn[1] <= 0.02) + int(c_bn[2] >= 0.98) + int(c_bn[3] >= 0.98))
            )
            c_bw = c_bn[2] - c_bn[0]
            c_bh = c_bn[3] - c_bn[1]
            c_conf = float(cand.get("conf") or 0.0)
            c_mot = float(cand.get("motion_px") or 0.0)
            c_is_dyn = (c_mot >= 1.5) or ("motion" in str(cand.get("discovery_source") or ""))

            c_mask = cand.get("_mask")
            if c_mask is not None and isinstance(c_mask, np.ndarray) and c_mask.any():
                if c_mask.shape != (h, w):
                    c_mask = cv2.resize(c_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                c_area_px = max(1, int(c_mask.sum()))
                core_ov = int(np.logical_and(c_mask, h_core_mask).sum())
                overlap_px = int(np.logical_and(c_mask, h_contact_mask).sum())
                # Bounded hand-self rejection: requires 0.30*h_core <= c_area <= 1.8*h_core so tiny gripped
                # objects (key/coin/chess piece) inside a hand hull are NOT mistakenly relabeled as "hand"!
                if (core_ov / float(c_area_px) >= 0.70 and (0.30 * h_core_area <= c_area_px <= 1.8 * h_core_area)) or (
                    c_lbl in ("moving_object", "depth_foreground_object")
                    and overlap_px / float(c_area_px) >= 0.78
                    and c_area_px <= 1.8 * h_contact_area
                ):
                    cand["label"] = "hand"
                    continue
                if overlap_px >= max(6, int(0.00005 * h * w)):
                    c_area_n = c_area_px / float(max(1, h * w))
                    # Physical plausibility across ALL hand sources (including MediaPipe):
                    # - Close-up non-border subjects (<=1 border) may span up to 34%; >=2 borders capped at 10%!
                    # - Reject low-conf (<0.32) hallucinated RAM++ labels (e.g. `0.197 "blessing"` stage lights).
                    max_area_ok = 0.34 if c_bs <= 1 else 0.28
                    if c_area_n > max_area_ok or c_bs >= 3 or (c_bs >= 2 and c_area_n >= 0.10):
                        continue
                    if c_lbl not in GENERIC_ENTITY_LABELS and c_conf < 0.32:
                        continue
                    is_coplanar = False
                    if h_src != "caller_override" and d_fi is not None:
                        ev_d = evaluate_hoi_depth_consistency(
                            d_fi,
                            h_core_mask,
                            c_mask,
                            contact_zone_mask=h_contact_mask,
                            person_mask=person_masks_by_frame.get(h_fi),
                            hand_is_coarse_box=not bool(hdet.get("landmarks_px")),
                        )
                        if ev_d["available"] and not ev_d["plausible"]:
                            continue
                        is_coplanar = bool(ev_d.get("is_coplanar"))
                    if is_pose_only:
                        if c_bs >= 2 or c_conf < 0.45 or (c_conf < 0.55 and c_mot < 1.5):
                            continue
                        is_large_or_wide = c_area_n > 0.12 or c_bw >= 0.50 or c_bh >= 0.50
                        if is_large_or_wide:
                            # Large/wide object under coarse `pose_wrist` only: require strong semantic conf >= 0.55
                            # AND multi-wrist / multi-frame contact (>=2 contacts), EXCEPT close-up single-anchor
                            # high-conf dynamic foreground subjects directly overlapping the wrist core!
                            if c_conf < 0.55:
                                continue
                            recs = pw_contacts_by_cand.setdefault(cand_i, [])
                            recs.append((h_fi, h_src, overlap_px))
                            closeup_single_ok = (
                                n_pose_wrist_frames <= 1
                                and c_bs <= 1
                                and c_conf >= 0.72
                                and c_is_dyn
                                and core_ov >= max(100, int(0.0007 * h * w))
                            )
                            if len(recs) < 2 and not closeup_single_ok:
                                continue
                    hand_hits.append((cand_i, cand, core_ov, overlap_px, c_is_dyn, is_coplanar))
                continue

            # Box-only candidate (e.g. optical-flow `motion_salient` or CPU test candidate without pixel mask)
            c_area_n = float(cand.get("area_norm") or _box_area(c_bn))
            if c_area_n > 0.28 or c_bs >= 3 or (c_bs >= 2 and c_area_n >= 0.10):
                continue
            if c_lbl not in GENERIC_ENTITY_LABELS and c_conf < 0.32:
                continue
            cx0, cy0, cx1, cy1 = [int(round(v)) for v in _norm_to_px(c_bn, h, w)]
            cx0, cy0 = max(0, cx0), max(0, cy0)
            cx1, cy1 = min(w, max(cx0 + 1, cx1)), min(h, max(cy0 + 1, cy1))
            if c_lbl in ("moving_object", "depth_foreground_object"):
                if _box_iou(c_bn, h_bn) >= 0.45 or _box_containment(h_bn, c_bn) >= 0.72:
                    cand["label"] = "hand"
                    continue
                if is_pose_only and int(cand.get("motion_frames") or 0) < 2:
                    continue
                # Guard against tagging a person's OWN moving arm/torso/legs (including inverted poses like breakdance!)
                p_m_cur = person_masks_by_frame.get(h_fi)
                if p_m_cur is not None and p_m_cur.any() and float(p_m_cur[cy0:cy1, cx0:cx1].mean()) >= 0.45:
                    continue
                # Also guard against box-only `moving_object` subparts contained inside ANY existing semantic mask
                # OR known filtered scene/architecture/terrain mask (eliminates camera-parallax wall/floor FPs!)
                e_m_cur = existing_masks_by_frame.get(h_fi)
                if e_m_cur is not None and e_m_cur.any() and float(e_m_cur[cy0:cy1, cx0:cx1].mean()) >= 0.55:
                    continue
                s_m_cur = scene_norm_by_frame.get(h_fi)
                if s_m_cur is not None and s_m_cur.any() and float(s_m_cur[cy0:cy1, cx0:cx1].mean()) >= 0.45:
                    continue
                if any(_box_containment(c_bn, p_d["bbox_norm"]) >= 0.72 for p_d in (poses_by_frame or {}).get(h_fi) or []):
                    continue
            if _box_iou(c_bn, h_bn) >= 0.55:
                continue
            if _box_iou(c_bn, zone_bn) > 0.0 or _box_edge_distance(c_bn, h_bn) <= (0.03 if is_pose_only else 0.06):
                if is_pose_only and (
                    c_bs >= 2
                    or c_area_n > 0.12
                    or c_bw >= 0.50
                    or c_bh >= 0.50
                    or (c_conf < 0.55 and c_mot < 2.0)
                ):
                    continue
                is_coplanar = False
                if h_src != "caller_override" and d_fi is not None:
                    box_m = np.zeros((h, w), dtype=bool)
                    box_m[cy0:cy1, cx0:cx1] = True
                    if int(box_m.sum()) > int(1.8 * h_core_area):
                        box_m_no_hand = np.logical_and(box_m, ~h_core_mask)
                        if int(box_m_no_hand.sum()) >= 24:
                            box_m = box_m_no_hand
                    ev_d = evaluate_hoi_depth_consistency(
                        d_fi,
                        h_core_mask,
                        box_m,
                        contact_zone_mask=h_contact_mask,
                        person_mask=person_masks_by_frame.get(h_fi),
                        hand_is_coarse_box=not bool(hdet.get("landmarks_px")),
                        max_bg_z_gap=0.30,
                    )
                    if ev_d["available"] and not ev_d["plausible"]:
                        continue
                    is_coplanar = bool(ev_d.get("is_coplanar"))
                box_ov = int(round(_box_iou(c_bn, h_bn) * 1000))
                hand_hits.append((cand_i, cand, box_ov, max(10, box_ov), c_is_dyn, is_coplanar))

        # Per-hand 2D/3D occlusion disambiguation: when a single non-override hand strongly grips a dynamic or
        # co-planar foreground object (`core_ov >= 12`) AND merely grazes a background/enclosing static object,
        # suppress the secondary static graze!
        if len(hand_hits) >= 2 and h_src != "caller_override":
            hand_hits.sort(
                key=lambda x: (
                    1 if (x[4] and x[2] >= 12) else 0,
                    1 if (x[5] and x[2] >= 12) else 0,
                    x[2],
                    x[3],
                ),
                reverse=True,
            )
            best_hit = hand_hits[0]
            if (best_hit[4] or best_hit[5]) and best_hit[2] >= 12:
                best_core = max(1, best_hit[2])
                best_ov = max(1, best_hit[3])
                best_is_dyn = bool(best_hit[4])
                best_cand_d = best_hit[1]
                best_m_arr = best_cand_d.get("_mask")
                best_area_n = (
                    float((best_m_arr > 0).mean())
                    if (best_m_arr is not None and isinstance(best_m_arr, np.ndarray) and best_m_arr.any())
                    else float(best_cand_d.get("area_norm") or _box_area(best_cand_d["bbox_norm"]))
                )
                filtered_hits: list[tuple[int, dict[str, Any], int, int, bool, bool]] = []
                for ht in hand_hits:
                    if ht is best_hit or ht[4]:
                        filtered_hits.append(ht)
                        continue
                    ht_cand_d = ht[1]
                    ht_m_arr = ht_cand_d.get("_mask")
                    ht_area_n = (
                        float((ht_m_arr > 0).mean())
                        if (ht_m_arr is not None and isinstance(ht_m_arr, np.ndarray) and ht_m_arr.any())
                        else float(ht_cand_d.get("area_norm") or _box_area(ht_cand_d["bbox_norm"]))
                    )
                    # Reject static enclosing container/van/shelf (`>= 2.2x` area) around a dynamic gripped object!
                    if best_is_dyn and best_area_n > 0.0 and ht_area_n >= 2.2 * best_area_n:
                        continue
                    if (not best_is_dyn and ht[5]) or (
                        ht[2] >= int(0.65 * best_core) and ht[3] >= int(0.65 * best_ov)
                    ):
                        filtered_hits.append(ht)
                hand_hits = filtered_hits

        matched_any = bool(hand_hits)
        h_det_score = float(hdet.get("conf") or hdet.get("score") or 0.75)
        h_det_score = min(1.0, max(0.05, h_det_score if math.isfinite(h_det_score) else 0.75))
        for _, cand, _, _, _, _ in hand_hits:
            cand["hand_touched"] = True
            if cand.get("hand_contact_source") != "caller_override" or h_src == "caller_override":
                cand["hand_contact_frame_idx"] = h_fi
                cand["hand_contact_source"] = h_src
            h_fset = set(cand.get("hand_contact_frames") or [])
            h_fset.add(int(h_fi))
            cand["hand_contact_frames"] = sorted(h_fset)
            cand["hoi_score"] = max(float(cand.get("hoi_score") or 0.0), h_det_score)
            if "mediapipe" in h_src:
                cand["hand_contact_has_mp"] = True
            src = str(cand.get("discovery_source") or "yoloe_pf")
            if "hand" not in src:
                cand["discovery_source"] = f"{src}+hand_interaction"

        if not matched_any:
            if eff_gpu:
                unmatched_gpu_hands.append(hdet)
            else:
                # Offline CPU fallback: local Lab contrast rescue (preserves full CPU test coverage!)
                excl_boxes: list[list[float]] = [
                    oh["bbox_norm"]
                    for oi, oh in enumerate(clean_hands)
                    if oi != h_idx and abs(oh["seed_frame_idx"] - h_fi) <= 2
                ]
                for c in candidates:
                    if abs(int(c.get("seed_frame_idx", 0)) - h_fi) <= 2:
                        cb = _sanitize_box_norm(c.get("bbox_norm"))
                        if cb is not None and (bool(c.get("is_person")) or str(c.get("label", "")).lower() in ("person", "hand")):
                            excl_boxes.append(cb)
                local_obj = _rescue_hand_adjacent_object(
                    shot_frames[h_fi], h_bn, h_fi, exclude_boxes_norm=excl_boxes
                )
                if local_obj is not None:
                    if not any(_box_iou(local_obj["bbox_norm"], r["bbox_norm"]) >= 0.45 for r in rescued):
                        rescued.append(local_obj)

    if eff_gpu and unmatched_gpu_hands:
        if defer_sam2_out is not None:
            # Multi-shot caller batches SAM 2.1 HOI rescue ONCE after all warm YOLOE-PF shots finish!
            defer_sam2_out["unmatched_hands"] = unmatched_gpu_hands
            defer_sam2_out["person_masks_by_frame"] = person_masks_by_frame
            defer_sam2_out["existing_masks_by_frame"] = existing_masks_by_frame
            defer_sam2_out["depth_maps_by_frame"] = dict(depth_maps_by_frame or {})
        else:
            sam_rescued, sam_res_meta = rescue_held_objects_sam2_batch(
                shot_frames,
                unmatched_gpu_hands,
                person_masks_by_frame=person_masks_by_frame,
                existing_masks_by_frame=existing_masks_by_frame,
                depth_maps_by_frame=depth_maps_by_frame,
                host=host,
            )
            if vram_out is not None and isinstance(sam_res_meta, dict) and sam_res_meta.get("vram_telemetry"):
                vram_out.append(sam_res_meta["vram_telemetry"])
            for ro in sam_rescued:
                if not any(_box_iou(ro["bbox_norm"], r["bbox_norm"]) >= 0.45 for r in rescued):
                    rescued.append(ro)

    return candidates + rescued


def discover_shot_entities(
    shot_frames: list[np.ndarray],
    *,
    prompts: str | list[str] | None = None,
    shot_flow_proposals: list[dict[str, Any]] | None = None,
    hand_boxes_by_frame: dict[int, list[list[float]]] | None = None,
    max_entities: int = 5,
    conf_thresh: float = 0.22,
    use_gpu: bool = True,
    host: ModelHost | None = None,
    unload_yoloe_after: bool = True,
    precomputed_hands_poses: tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]], dict[str, Any]] | None = None,
    precomputed_depth_maps: tuple[dict[int, np.ndarray], dict[str, Any]] | None = None,
    hoi_out: dict[str, Any] | None = None,
    defer_sam2_out: dict[str, Any] | None = None,
    multi_shot_clutter_guard: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Discovers entity seed boxes inside a single shot (explicit-prompt, hybrid, OR 4,585-class prompt-free auto)."""
    n_frames = len(shot_frames)
    max_ents = int(max_entities)
    if n_frames == 0 or max_ents <= 0:
        return [], {"mode": "none", "detections": 0, "selected": 0}
    h, w = shot_frames[0].shape[:2]

    # Prioritize peak-motion frame `p_fi` BEFORE capping to 3 anchors so late-shot peaks are never dropped!
    ordered_anchors: list[int] = [0]
    if shot_flow_proposals:
        peak_item = max(shot_flow_proposals, key=lambda x: float(x.get("p95_px") or 0.0))
        p_fi = max(0, min(n_frames - 1, int(peak_item.get("frame_idx", 0))))
        if p_fi not in ordered_anchors:
            ordered_anchors.append(p_fi)
    for cand_fi in (n_frames // 2, (2 * n_frames) // 3):
        if len(ordered_anchors) >= 3:
            break
        if 0 <= cand_fi < n_frames and cand_fi not in ordered_anchors:
            ordered_anchors.append(cand_fi)
    anchor_list = sorted(ordered_anchors[:3])

    explicit = has_explicit_prompts(prompts)
    want_auto_hybrid = has_auto_prompt_token(prompts)

    if explicit and not want_auto_hybrid:
        clean_prompts = parse_entity_prompts(prompts)
        y_seeds, y_meta = detect_entities_yoloe(
            shot_frames,
            prompts=clean_prompts,
            anchor_indices=anchor_list,
            conf_thresh=conf_thresh,
            max_entities=max_ents,
            use_gpu=use_gpu,
            host=host,
            unload_after=unload_yoloe_after,
            reserve_hands=False,
        )
        for s in y_seeds:
            s.setdefault("discovery_source", "explicit_prompt")
            s.setdefault("hand_touched", False)
            s.setdefault("motion_px", 0.0)
        meta_exp: dict[str, Any] = {
            "mode": "explicit_prompt",
            "detector_backend": y_meta.get("backend"),
            "yoloe_meta": y_meta,
            "motion_candidates": 0,
            "hand_detections": 0,
            "selected": len(y_seeds[:max_ents]),
        }
        if precomputed_depth_maps is not None:
            meta_exp["depth_meta"] = precomputed_depth_maps[1]
        return y_seeds[:max_ents], meta_exp

    # --- Prompt-Free Auto-Discovery (2.5D Depth + 4,585-class YOLOE-PF + Motion + Real-Video HOI) or Hybrid Mode ---
    s_depth_maps: dict[int, np.ndarray] = {}
    depth_meta: dict[str, Any] = {"backend": "none", "anchors": anchor_list, "reliable_anchors": 0}
    if precomputed_depth_maps is not None:
        s_depth_maps, depth_meta = precomputed_depth_maps
    elif use_gpu and (not explicit or want_auto_hybrid):
        # Run Depth-Anything-V2 BEFORE loading YOLOE-PF so warm YOLOE-PF is never evicted mid-loop!
        s_depth_maps, depth_meta = estimate_anchor_depths(
            shot_frames,
            anchor_list,
            use_gpu=use_gpu,
            unload_after=True,
            host=host,
        )

    motion_seeds = discover_motion_salient_seeds(
        shot_frames,
        shot_flow_proposals or [],
        max_seeds=max(max_ents + 2, 6),
    )

    y_all: list[dict[str, Any]] = []
    y_meta: dict[str, Any] = {"backend": "skipped_cpu"}
    pf_aux_masks: dict[str, Any] = {}
    used_pf_model = False
    static_conf_floor = max(0.24, float(conf_thresh))

    if use_gpu:
        if not explicit:
            # Prefer native 4,585-class Prompt-Free `yoloe-26s-seg-pf.pt` (zero MobileCLIP, outputs pixel masks!)
            pf_query_floor = min(0.20 if multi_shot_clutter_guard else 0.18, static_conf_floor)
            pf_dets, pf_meta = detect_entities_yoloe_pf(
                shot_frames,
                anchor_indices=anchor_list,
                conf_thresh=pf_query_floor,
                max_entities=max(16, max_ents * 3),
                use_gpu=use_gpu,
                host=host,
                unload_after=unload_yoloe_after,
                return_masks=True,
                aux_masks_out=pf_aux_masks,
            )
            if pf_meta.get("backend") not in ("yoloe_pf_unavailable", "yoloe_pf_failed", "none"):
                y_all = pf_dets
                y_meta = pf_meta
                used_pf_model = True

        if not used_pf_model:
            # Hybrid explicit+auto OR offline fallback when `-pf.pt` weights are not cached locally
            yoloe_prompt_bank = (
                list(dict.fromkeys(parse_entity_prompts(prompts) + ["hand"]))
                if explicit
                else AUTO_DISCOVERY_PROMPTS
            )
            query_conf_floor = static_conf_floor if explicit else min(0.15, static_conf_floor)
            y_all, y_meta = detect_entities_yoloe(
                shot_frames,
                prompts=yoloe_prompt_bank,
                anchor_indices=anchor_list,
                conf_thresh=query_conf_floor,
                max_entities=max(12, max_ents * 3),
                use_gpu=use_gpu,
                host=host,
                unload_after=unload_yoloe_after,
                reserve_hands=True,
                return_masks=True,
            )

    # Dual-Regime Real-Video Hand & Pose Detection (MediaPipe 21-pt CPU + YOLO26n-Pose wrists/person alignment)
    poses_by_frame: dict[int, list[dict[str, Any]]] = {}
    hoi_meta: dict[str, Any] = {"backend": "none", "hands": 0, "poses": 0}
    hand_dets: list[dict[str, Any]] = [
        {**d, "source": "yoloe_hand"}
        for d in y_all
        if str(d.get("label", "")).lower() == "hand" and float(d.get("conf", 0.0)) >= max(0.25, float(conf_thresh))
    ]
    if precomputed_hands_poses is not None:
        det_hands, poses_by_frame, hoi_meta = precomputed_hands_poses
        hand_dets.extend(det_hands)
    elif use_gpu and (not hand_boxes_by_frame):
        det_hands, poses_by_frame, hoi_meta = detect_hands_and_poses(
            shot_frames,
            anchor_indices=anchor_list,
            use_gpu=use_gpu,
            host=host,
            unload_pose_after=True,
        )
        hand_dets.extend(det_hands)

    if hand_boxes_by_frame:
        for raw_h_fi, boxes in hand_boxes_by_frame.items():
            try:
                h_fi_i = int(raw_h_fi)
            except (TypeError, ValueError):
                continue
            if 0 <= h_fi_i < n_frames:
                for raw_bn in boxes or []:
                    bn_f = _sanitize_box_norm(raw_bn)
                    if bn_f is None:
                        continue
                    hand_dets.append(
                        {
                            "seed_frame_idx": h_fi_i,
                            "label": "hand",
                            "source": "caller_override",
                            "conf": 0.95,
                            "bbox_norm": bn_f,
                            "bbox_px": _norm_to_px(bn_f, h, w),
                            "area_norm": round(_box_area(bn_f), 4),
                        }
                    )

    if hoi_out is not None:
        hoi_out["hands"] = list(hand_dets)
        hoi_out["poses_by_frame"] = poses_by_frame
        hoi_out["hoi_meta"] = hoi_meta
        if pf_aux_masks.get("scene_masks_by_frame"):
            hoi_out["scene_masks_by_frame"] = pf_aux_masks["scene_masks_by_frame"]

    # Tag `is_person` via pose+label alignment and `is_wear_or_anatomy` (NEVER globally delete standalone objects;
    # worn garments/body-parts are only skipped for HOI and suppressed when worn ON a detected person in Step 4b!)
    y_objs: list[dict[str, Any]] = []
    for d in y_all:
        lbl_l = str(d.get("label", "")).lower()
        if lbl_l == "hand":
            continue
        d_fi = int(d.get("seed_frame_idx", 0))
        d["is_person"] = is_candidate_person(d, poses_by_frame.get(d_fi), frame_hw=(h, w))
        d["is_wear_or_anatomy"] = is_candidate_wear_or_anatomy(d)
        if d["is_person"] and float(d.get("conf", 0.0)) < static_conf_floor:
            continue
        y_objs.append(d)

    # Pre-SAM2 open-vocab composite union de-bloating (`U ≈ B ∪ C` on the same anchor frame, e.g.
    # bloated `tractor ∪ trailer load` enclosing both tight `tractor` and `load`, or `moped` enclosing
    # `motorcycle` + `rider`): preserves atomic components while preventing bloated group boxes from
    # hijacking `motion_seeds` fusion.
    if len(y_objs) >= 3:
        objs_by_fi: dict[int, list[int]] = {}
        for idx_y, d_y in enumerate(y_objs):
            objs_by_fi.setdefault(int(d_y.get("seed_frame_idx", 0)), []).append(idx_y)
        drop_composite_y: set[int] = set()
        for fi_grp, idxs_fi in objs_by_fi.items():
            if len(idxs_fi) < 3:
                continue
            for ui in idxs_fi:
                du = y_objs[ui]
                if not du.get("open_vocab_pf") or du.get("is_person"):
                    continue
                bu = _sanitize_box_norm(du.get("bbox_norm"))
                if bu is None:
                    continue
                mu = du.get("_mask")
                has_mu = mu is not None and isinstance(mu, np.ndarray) and mu.any()
                u_area = float((mu > 0).mean()) if has_mu else float(du.get("area_norm") or _box_area(bu))
                if u_area < 0.025:
                    continue
                subs: list[tuple[int, float, bool]] = []
                for si in idxs_fi:
                    if si == ui:
                        continue
                    ds = y_objs[si]
                    if ds.get("is_wear_or_anatomy") or float(ds.get("conf", 0.0)) < 0.24:
                        continue
                    bs = _sanitize_box_norm(ds.get("bbox_norm"))
                    if bs is None:
                        continue
                    ms_m = ds.get("_mask")
                    has_ms = ms_m is not None and isinstance(ms_m, np.ndarray) and ms_m.any()
                    s_area = float((ms_m > 0).mean()) if has_ms else float(ds.get("area_norm") or _box_area(bs))
                    if not (0.15 * u_area <= s_area < 0.85 * u_area):
                        continue
                    if has_mu and has_ms and mu.shape == ms_m.shape:
                        cont_su = float(np.logical_and(mu > 0, ms_m > 0).sum()) / float(max(1, int((ms_m > 0).sum())))
                    else:
                        cont_su = _box_containment(bs, bu)
                    if cont_su >= 0.75:
                        subs.append((si, s_area, bool(ds.get("is_person"))))
                if len(subs) >= 2:
                    is_comp_u = False
                    for i_a in range(len(subs)):
                        si_a, area_a, isp_a = subs[i_a]
                        da = y_objs[si_a]
                        ma = da.get("_mask")
                        has_ma = ma is not None and isinstance(ma, np.ndarray) and ma.any()
                        for i_b in range(i_a + 1, len(subs)):
                            si_b, area_b, isp_b = subs[i_b]
                            if isp_a and isp_b:
                                continue
                            db = y_objs[si_b]
                            mb = db.get("_mask")
                            has_mb = mb is not None and isinstance(mb, np.ndarray) and mb.any()
                            if has_ma and has_mb and ma.shape == mb.shape:
                                inter_ab = float(np.logical_and(ma > 0, mb > 0).sum())
                                union_ab = float(np.logical_or(ma > 0, mb > 0).sum())
                                iou_ab = inter_ab / max(1.0, union_ab)
                                if has_mu and mu.shape == ma.shape:
                                    cov_u = float(
                                        np.logical_and(mu > 0, np.logical_or(ma > 0, mb > 0)).sum()
                                    ) / float(max(1, int((mu > 0).sum())))
                                else:
                                    cov_u = (area_a + area_b) / u_area
                            else:
                                iou_ab = _box_iou(da["bbox_norm"], db["bbox_norm"])
                                cov_u = (area_a + area_b) / u_area
                            if iou_ab < 0.20 and cov_u >= 0.55:
                                is_comp_u = True
                                break
                        if is_comp_u:
                            break
                    if is_comp_u:
                        drop_composite_y.add(ui)
        if drop_composite_y:
            y_objs = [d_y for idx_y, d_y in enumerate(y_objs) if idx_y not in drop_composite_y]

    # Helper: check if a low-confidence YOLOE candidate (0.15 <= conf < 0.24) is corroborated by raw per-frame residual flow
    def _flow_corroboration_px(yd: dict[str, Any]) -> float:
        if not shot_flow_proposals:
            return 0.0
        y_fi = int(yd.get("seed_frame_idx", 0))
        y_bn = _sanitize_box_norm(yd.get("bbox_norm"))
        if y_bn is None:
            return 0.0
        y_b_area = max(1e-5, _box_area(y_bn))
        best_rmag = 0.0
        for fp in shot_flow_proposals:
            if abs(int(fp.get("frame_idx", -99)) - y_fi) > 2:
                continue
            for p in fp.get("proposals") or []:
                p_bn = _sanitize_box_norm(p.get("bbox_norm"))
                if p_bn is None:
                    continue
                rmag = float(p.get("mean_residual_px") or 0.0)
                if rmag < 2.1:
                    continue
                p_b_area = _box_area(p_bn)
                if (
                    _box_iou(y_bn, p_bn) >= 0.22
                    or _box_containment(y_bn, p_bn) >= 0.50
                    or (_box_containment(p_bn, y_bn) >= 0.60 and p_b_area >= 0.25 * y_b_area)
                ):
                    best_rmag = max(best_rmag, rmag)
        return best_rmag

    # 3. Cross-fuse motion-salient proposals with YOLOE detections using SPACETIME-ALIGNED per-frame boxes
    #    (`ms["_boxes_by_fi"][y_fi]`), preventing a static fence/wall at `fi=9` that panned into `fi=0`'s old
    #    coordinates from stealing `motion+yoloe` away from the actual moving object at `fi=9`!
    pf_conf_guard = max(0.28, static_conf_floor) if (used_pf_model and multi_shot_clutter_guard) else 0.0
    eff_static_floor = max(0.28, static_conf_floor) if (used_pf_model and multi_shot_clutter_guard) else static_conf_floor
    fused: list[dict[str, Any]] = []
    used_y: set[int] = set()
    for ms in motion_seeds:
        best_yi = -1
        best_ov = 0.0
        ms_boxes_bf = ms.get("_boxes_by_fi") if isinstance(ms.get("_boxes_by_fi"), dict) else {}
        ms_rep_fi = int(ms["seed_frame_idx"])
        for yi, yd in enumerate(y_objs):
            if yi in used_y:
                continue
            if pf_conf_guard > 0.0 and float(yd.get("conf", 0.0)) < pf_conf_guard:
                continue
            y_fi = int(yd["seed_frame_idx"])
            ms_b_at_y: list[float] | None = None
            if ms_boxes_bf:
                if y_fi in ms_boxes_bf:
                    ms_b_at_y = ms_boxes_bf[y_fi]
                else:
                    near_ks = [k_fi for k_fi in ms_boxes_bf.keys() if abs(int(k_fi) - y_fi) <= 1]
                    if near_ks:
                        best_k = min(near_ks, key=lambda k_fi: abs(int(k_fi) - y_fi))
                        ms_b_at_y = ms_boxes_bf[best_k]
            elif abs(y_fi - ms_rep_fi) <= 2:
                ms_b_at_y = ms["bbox_norm"]
            if ms_b_at_y is None:
                continue
            ms_area = max(1e-5, _box_area(ms_b_at_y))
            iou = _box_iou(ms_b_at_y, yd["bbox_norm"])
            yd_area = max(1e-5, _box_area(yd["bbox_norm"]))
            area_ratio = min(ms_area, yd_area) / max(ms_area, yd_area)
            cont = _box_containment(ms_b_at_y, yd["bbox_norm"])
            cont_w = 0.52 if (yd_area > 1.85 * ms_area and not yd.get("is_person")) else 0.75
            ov = iou if area_ratio < 0.25 else max(iou, cont_w * cont)
            ov_weighted = ov * (0.50 + 0.50 * float(yd.get("conf", 0.5)))
            if ov >= 0.30 and ov_weighted > best_ov:
                best_ov = ov_weighted
                best_yi = yi
        if best_yi >= 0:
            used_y.add(best_yi)
            yd = y_objs[best_yi]
            merged = dict(yd)
            merged["discovery_source"] = "motion+yoloe"
            merged["motion_px"] = float(ms.get("motion_px", 0.0))
            merged["motion_frames"] = int(ms.get("motion_frames", 0))
            merged["motion_frame_span"] = ms.get("motion_frame_span")
            merged["border_sides"] = int(ms.get("border_sides", 0))
            merged["hand_touched"] = False
            fused.append(merged)
        else:
            fused.append(ms)

    has_primary_cands = bool(fused) or any(float(y_objs[yi].get("conf", 0.0)) >= eff_static_floor for yi in range(len(y_objs)) if yi not in used_y)
    for yi, yd in enumerate(y_objs):
        if yi in used_y:
            continue
        y_conf = float(yd.get("conf", 0.0))
        if y_conf >= eff_static_floor:
            cand = dict(yd)
            cand["discovery_source"] = "yoloe_generic"
            cand["motion_px"] = 0.0
            cand["motion_frames"] = 0
            cand["hand_touched"] = False
            fused.append(cand)
        elif not yd.get("is_person"):
            flow_rmag = _flow_corroboration_px(yd) if (pf_conf_guard <= 0.0 or y_conf >= pf_conf_guard) else 0.0
            if flow_rmag >= 1.8:
                cand = dict(yd)
                cand["discovery_source"] = "motion+yoloe"
                cand["motion_px"] = round(flow_rmag, 2)
                cand["motion_frames"] = 1
                cand["hand_touched"] = False
                fused.append(cand)
            elif not has_primary_cands and (not multi_shot_clutter_guard or y_conf >= 0.20):
                cand = dict(yd)
                cand["discovery_source"] = "yoloe_generic"
                cand["motion_px"] = 0.0
                cand["motion_frames"] = 0
                cand["hand_touched"] = False
                fused.append(cand)

    # Build complete per-anchor pre-dedup person & foreground masks (eliminates RT1 P2-1 anchor-dedup blind spot!)
    extra_p_masks_bf: dict[int, np.ndarray] = {}
    extra_e_masks_bf: dict[int, np.ndarray] = {}
    for raw_fi, raw_items in (pf_aux_masks.get("raw_fg_by_frame") or {}).items():
        p_on_fi = poses_by_frame.get(int(raw_fi))
        for item in raw_items:
            im = item.get("_mask")
            if im is None or not isinstance(im, np.ndarray) or not im.any():
                continue
            if is_candidate_person(item, p_on_fi, frame_hw=(h, w)):
                prev = extra_p_masks_bf.get(int(raw_fi))
                extra_p_masks_bf[int(raw_fi)] = im.copy() if prev is None else np.logical_or(prev, im)
            elif not is_candidate_wear_or_anatomy(item):
                prev = extra_e_masks_bf.get(int(raw_fi))
                extra_e_masks_bf[int(raw_fi)] = im.copy() if prev is None else np.logical_or(prev, im)

    # 3b. 2.5D Depth-Popout Foreground Seed Rescue (prompt-free auto mode, corroborated by residual flow!)
    depth_popout_count = 0
    if (not explicit) and s_depth_maps and shot_flow_proposals:
        ex_boxes_bf: dict[int, list[list[float]]] = {}
        ex_masks_bf: dict[int, np.ndarray] = {}
        for m_dict in (
            extra_p_masks_bf,
            extra_e_masks_bf,
            pf_aux_masks.get("scene_masks_by_frame") or {},
        ):
            for fi_k, m_arr in m_dict.items():
                if m_arr is not None and isinstance(m_arr, np.ndarray) and m_arr.any():
                    m_hw = (
                        cv2.resize(m_arr.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                        if m_arr.shape[:2] != (h, w)
                        else (m_arr > 0)
                    )
                    prev_m = ex_masks_bf.get(int(fi_k))
                    ex_masks_bf[int(fi_k)] = m_hw if prev_m is None else np.logical_or(prev_m, m_hw)
        for fc in fused:
            fc_fi = int(fc.get("seed_frame_idx", 0))
            fc_bn = _sanitize_box_norm(fc.get("bbox_norm"))
            if fc_bn is not None:
                ex_boxes_bf.setdefault(fc_fi, []).append(fc_bn)
            fc_m = fc.get("_mask")
            if fc_m is not None and isinstance(fc_m, np.ndarray) and fc_m.any():
                fc_hw = (
                    cv2.resize(fc_m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                    if fc_m.shape[:2] != (h, w)
                    else (fc_m > 0)
                )
                prev_m = ex_masks_bf.get(fc_fi)
                ex_masks_bf[fc_fi] = fc_hw if prev_m is None else np.logical_or(prev_m, fc_hw)
        anchor_set_pop = set(anchor_list)
        pop_depth_maps = {fi_d: dm_d for fi_d, dm_d in s_depth_maps.items() if int(fi_d) in anchor_set_pop} or s_depth_maps
        pop_seeds = discover_depth_popout_seeds(
            shot_frames,
            pop_depth_maps,
            shot_flow_proposals,
            existing_boxes_by_fi=ex_boxes_bf,
            existing_masks_by_fi=ex_masks_bf,
            max_seeds=2,
        )
        for ps in pop_seeds:
            ps_fi = int(ps.get("seed_frame_idx", 0))
            ps["is_person"] = is_candidate_person(ps, poses_by_frame.get(ps_fi), frame_hw=(h, w))
            if ps["is_person"]:
                continue
            ps["is_wear_or_anatomy"] = False
            fused.append(ps)
            depth_popout_count += 1

    # 4. Pixel-Mask & 3D Depth-Layer Hand-Object Interaction tagging & SAM 2.1 / CPU held-object rescue
    hoi_rescue_vrams: list[dict[str, Any]] = []
    fused = annotate_hand_object_interactions(
        shot_frames,
        fused,
        hand_dets,
        poses_by_frame=poses_by_frame,
        depth_maps_by_frame=s_depth_maps,
        use_gpu=use_gpu,
        host=host,
        vram_out=hoi_rescue_vrams,
        defer_sam2_out=defer_sam2_out,
        extra_person_masks_by_frame=extra_p_masks_bf,
        extra_existing_masks_by_frame=extra_e_masks_bf,
        scene_masks_by_frame=pf_aux_masks.get("scene_masks_by_frame"),
    )

    # Drop any candidate relabeled as bare "hand" by hand-self rejection (unless user explicitly asked for "hand")
    explicit_wants_hand = bool(explicit and any(p.strip().lower() == "hand" for p in parse_entity_prompts(prompts)))
    if not explicit_wants_hand:
        fused = [c for c in fused if str(c.get("label") or "").strip().lower() != "hand"]

    # 4b. Mask-containment sub-part suppression:
    #     - Suppresses worn clothing/anatomy (`c.is_wear_or_anatomy`) ONLY when worn ON a detected person
    #       (>=60% inside a person mask or >=70% inside a pose box), preserving standalone watches/shoes/glasses!
    #     - Suppresses tiny mechanical sub-parts (<22% area, >=78% inside a non-person foreground object).
    #     - NEVER suppresses hand-touched objects or external objects held in front of a person!
    if len(fused) >= 2:
        pruned_fused: list[dict[str, Any]] = []
        for ci, c in enumerate(fused):
            if c.get("hand_touched"):
                pruned_fused.append(c)
                continue
            c_fi = int(c.get("seed_frame_idx", 0))
            cm = c.get("_mask")
            c_is_wear = bool(c.get("is_wear_or_anatomy"))
            # Drop worn clothing/anatomy that sits directly ON a detected person's pose box or mask
            if c_is_wear:
                c_bn_w = _sanitize_box_norm(c.get("bbox_norm"))
                if c_bn_w is not None and any(
                    _box_containment(c_bn_w, p_d["bbox_norm"]) >= 0.70 for p_d in (poses_by_frame.get(c_fi) or [])
                ):
                    continue
            if cm is None or not isinstance(cm, np.ndarray) or not cm.any():
                pruned_fused.append(c)
                continue
            c_area_px = max(1, int(cm.sum()))
            is_subpart = False
            for oi, o in enumerate(fused):
                if oi == ci or int(o.get("seed_frame_idx", -99)) != c_fi:
                    continue
                om = o.get("_mask")
                if om is None or not isinstance(om, np.ndarray) or not om.any():
                    continue
                o_area_px = int(om.sum())
                if o.get("is_person"):
                    # Only suppress worn garments/body-parts ON the person; NEVER suppress held objects!
                    if c_is_wear and c_area_px < 0.75 * o_area_px:
                        if float(np.logical_and(cm, om).sum()) / float(c_area_px) >= 0.60:
                            is_subpart = True
                            break
                    continue
                if not used_pf_model:
                    continue
                if int(o.get("border_sides") or 0) >= 2 and float(o.get("area_norm") or 0.0) >= 0.15:
                    continue
                if c_area_px >= 0.22 * o_area_px:
                    continue
                if float(o.get("conf", 0.0)) < float(c.get("conf", 0.0)):
                    continue
                if float(np.logical_and(cm, om).sum()) / float(c_area_px) >= 0.78:
                    is_subpart = True
                    break
            if not is_subpart:
                pruned_fused.append(c)
        fused = pruned_fused

    # 5. Dynamic salience ranking:
    #    verified hand+object > motion+yoloe > local/SAM2 hand rescue > interior motion_salient / salient yoloe_generic
    def _rank_score(c: dict[str, Any]) -> float:
        src = str(c.get("discovery_source") or "")
        is_rescue = src in ("hand_contact_local", "hand_contact_sam2")
        hand_b = 2.6 if (c.get("hand_touched") and not is_rescue) else (2.1 if is_rescue else 0.0)
        m_px = float(c.get("motion_px") or 0.0)
        m_fr = int(c.get("motion_frames") or 0)
        conf = float(c.get("conf") or 0.5)
        area = float(c.get("area_norm") or _box_area(c["bbox_norm"]))
        b = c["bbox_norm"]
        # Reuse pre-padding border_sides if available so padding doesn't double-penalize interior boxes!
        b_sides = (
            int(c["border_sides"])
            if "border_sides" in c
            else (int(b[0] <= 0.025) + int(b[1] <= 0.025) + int(b[2] >= 0.975) + int(b[3] >= 0.975))
        )

        if is_rescue:
            mot_b = 0.0
            sem_b = 0.45 * conf
        elif "motion+yoloe" in src:
            raw_mot_b = 1.9 * min(1.0, m_px / 6.0) + 0.55 * min(1.0, m_fr / 4.0)
            conf_cred = min(1.0, max(0.30, (conf - 0.15) / 0.30))
            if m_fr <= 1 and conf < 0.28:
                conf_cred *= 0.65
            mot_b = raw_mot_b * conf_cred
            sem_b = 0.85 * conf
        elif "depth_popout+motion" in src:
            mot_b = 1.60 * min(1.0, m_px / 6.0) + 0.45 * min(1.0, float(c.get("depth_popout") or 0.0))
            sem_b = 0.45 * conf
        elif src == "motion_salient":
            mot_b = 1.35 * min(1.0, m_px / 6.0) + 0.45 * min(1.0, m_fr / 4.0)
            sem_b = 0.15 * conf
            if b_sides >= 2:
                mot_b *= 0.45
            elif b_sides == 1:
                mot_b *= 0.78
        else:
            mot_b = 0.0
            cx, cy = _box_center(b)
            center_prior = max(0.0, 0.35 - 0.5 * math.hypot(cx - 0.5, cy - 0.5))
            sem_b = 1.15 * conf + center_prior + (0.25 * math.sqrt(min(0.35, area)))

        small_pen = 0.0 if (c.get("hand_touched") or m_px >= 2.0 or conf >= 0.65) else -0.15
        area_b = 0.18 if (0.01 <= area <= 0.45) else (small_pen if area < 0.006 else 0.0)
        return hand_b + mot_b + sem_b + area_b

    fused.sort(key=lambda c: -_rank_score(c))

    has_semantic_cands = any(
        str(c.get("discovery_source") or "")
        not in ("motion_salient", "depth_popout+motion", "hand_contact_local", "hand_contact_sam2")
        for c in fused
    )
    max_pure_motion = max(1, max_ents - 3) if has_semantic_cands else max_ents
    pure_motion_used = 0

    def _is_static_spectator_person(c: dict[str, Any]) -> bool:
        return (
            (not explicit)
            and (bool(c.get("is_person")) or str(c.get("label") or "").lower() == "person")
            and str(c.get("discovery_source") or "") == "yoloe_generic"
            and float(c.get("motion_px") or 0.0) <= 0.0
            and (not c.get("hand_touched"))
        )

    has_non_static_person = any(not _is_static_spectator_person(c) for c in fused)
    max_static_person = min(2, max(1, max_ents - 2)) if has_non_static_person else max_ents
    static_person_used = 0

    selected: list[dict[str, Any]] = []
    for c in fused:
        if len(selected) >= max_ents:
            break
        src = str(c.get("discovery_source") or "")
        if src == "motion_salient" and (not c.get("hand_touched")) and pure_motion_used >= max_pure_motion:
            continue
        if _is_static_spectator_person(c) and static_person_used >= max_static_person:
            continue
        c_span = c.get("motion_frame_span")
        c_span_t = (int(c_span[0]), int(c_span[1])) if (isinstance(c_span, (list, tuple)) and len(c_span) == 2) else (int(c["seed_frame_idx"]), int(c["seed_frame_idx"]))
        is_dup = False
        for s in selected:
            s_span = s.get("motion_frame_span")
            s_span_t = (int(s_span[0]), int(s_span[1])) if (isinstance(s_span, (list, tuple)) and len(s_span) == 2) else (int(s["seed_frame_idx"]), int(s["seed_frame_idx"]))
            iou = _box_iou(c["bbox_norm"], s["bbox_norm"])
            if iou >= 0.48 and (_spans_overlap_or_near(c_span_t, s_span_t, gap=4) or int(c.get("motion_frames", 0)) == 0):
                is_dup = True
                break
        if is_dup:
            continue
        c.pop("_salience", None)
        c.pop("_boxes_by_fi", None)
        c.pop("_mask", None)
        selected.append(c)
        if src == "motion_salient" and (not c.get("hand_touched")):
            pure_motion_used += 1
        if _is_static_spectator_person(c):
            static_person_used += 1

    # Zero-seed SAM 2.1 automatic point-grid objectness fallback (strictly when YOLOE + optical flow return 0 seeds;
    # in multi-shot deferred mode, caller runs grid fallback AFTER Step 1c SAM 2.1 HOI rescue to avoid model thrashing!)
    grid_meta: dict[str, Any] | None = None
    if not selected and use_gpu and (not explicit) and defer_sam2_out is None:
        if not unload_yoloe_after and host is not None:
            host.unload()
        g_seeds, grid_meta = discover_sam2_grid_seeds(
            shot_frames[0],
            seed_frame_idx=0,
            grid_n=6,
            max_seeds=min(3, max_ents),
            host=host,
        )
        selected.extend(g_seeds[:max_ents])

    meta_out: dict[str, Any] = {
        "mode": "hybrid_auto" if explicit else "prompt_free_auto",
        "detector_backend": y_meta.get("backend"),
        "yoloe_meta": y_meta,
        "hoi_meta": hoi_meta,
        "depth_meta": depth_meta,
        "motion_candidates": len(motion_seeds),
        "depth_popout_candidates": depth_popout_count,
        "hand_detections": len(hand_dets),
        "hand_interacted_seeds": sum(1 for s in selected if s.get("hand_touched")),
        "selected": len(selected),
    }
    if grid_meta is not None:
        meta_out["sam2_grid_fallback"] = grid_meta
    if hoi_rescue_vrams:
        meta_out["hoi_rescue_vram_telemetry"] = _merge_peak_vram(hoi_rescue_vrams)
    return selected, meta_out


# ---------------------------------------------------------------------------
# Part 2: Foreground-Masked Visual Appearance + Hungarian Cross-Cut Re-ID
# ---------------------------------------------------------------------------
@dataclass
class _TrackletAppearance:
    shot_id: int
    local_oid: int
    label: str
    conf: float
    discovery_source: str
    hand_touched: bool
    crops_rgb: list[np.ndarray]
    hs_hist: np.ndarray        # L2-normalized sqrt 2D HS histogram (chromatic pixels)
    ab_hist: np.ndarray        # L2-normalized sqrt Lab a+b chrominance histogram
    l_hist: np.ndarray         # L2-normalized sqrt Lab L luminance histogram (separated from a+b!)
    split_ab_hist: np.ndarray  # L2-normalized sqrt top/bottom Lab a+b histogram
    split_l_hist: np.ndarray   # L2-normalized sqrt top/bottom Lab L histogram
    hog_hist: np.ndarray       # L2-normalized 4-bin flip-invariant folded gradient orientation histogram
    chroma_ratio: float
    mean_l_norm: float         # Mean Lab L normalized to [0, 1] (black ~0.08 vs white ~0.94)
    mean_area_pct: float = 0.0
    sem_emb: np.ndarray | None = None
    fg_sem_emb: np.ndarray | None = None
    fg_patch_tokens: np.ndarray | None = None
    crops_masks: list[np.ndarray] = field(default_factory=list)
    open_vocab_pf: bool = False
    is_person: bool = False


def _smooth_1d_linear(v: np.ndarray) -> np.ndarray:
    """Applies a gentle 3-tap `[0.25, 0.50, 0.25]` linear kernel to eliminate hard-bin exposure cliffs."""
    if v.size < 3:
        return v
    out = 0.50 * v
    out[1:] += 0.25 * v[:-1]
    out[0] += 0.25 * v[0]
    out[:-1] += 0.25 * v[1:]
    out[-1] += 0.25 * v[-1]
    return out


def _extract_tracklet_appearance(
    shot_frames: list[np.ndarray],
    masks_by_frame: dict[int, dict[int, np.ndarray]],
    *,
    shot_id: int,
    local_oid: int,
    label: str,
    conf: float,
    discovery_source: str,
    hand_touched: bool,
    max_samples: int = 3,
) -> _TrackletAppearance | None:
    """Extracts background-neutralized RGB crops + decoupled Lab-L / Lab-ab / HS / flip-invariant HOG."""
    if not shot_frames:
        return None
    h, w = shot_frames[0].shape[:2]
    min_vis_pixels = max(16, int(0.0005 * h * w))
    scored_frames: list[tuple[float, int, np.ndarray]] = []
    max_area = 0
    for fi, f_dict in masks_by_frame.items():
        if fi < 0 or fi >= len(shot_frames):
            continue
        m_raw = f_dict.get(local_oid)
        if m_raw is None:
            continue
        m = np.asarray(m_raw, dtype=bool)
        area = int(m.sum())
        if area < min_vis_pixels:
            continue
        if area > max_area:
            max_area = area
        scored_frames.append((float(area), fi, m))

    if not scored_frames:
        return None

    true_mean_area_pct = float(np.mean([100.0 * item[0] / float(max(1, h * w)) for item in scored_frames]))
    good = [item for item in scored_frames if item[0] >= 0.50 * max_area]
    good.sort(key=lambda x: x[1])
    if len(good) > max_samples:
        pick_idxs = np.linspace(0, len(good) - 1, max_samples).round().astype(int).tolist()
        chosen = [good[i] for i in pick_idxs]
    else:
        chosen = good

    crops_rgb: list[np.ndarray] = []
    crops_masks: list[np.ndarray] = []
    hs_acc = np.zeros((12 * 6,), dtype=np.float32)
    ab_acc = np.zeros((16 + 16,), dtype=np.float32)
    l_acc = np.zeros((12,), dtype=np.float32)
    split_ab_acc = np.zeros((2 * (12 + 12),), dtype=np.float32)
    split_l_acc = np.zeros((2 * 8,), dtype=np.float32)
    hog_acc = np.zeros((4,), dtype=np.float32)
    chroma_ratios: list[float] = []
    mean_ls: list[float] = []
    area_pcts: list[float] = []

    for _, fi, m_bool in chosen:
        rgb = _normalize_rgb_u8(shot_frames[fi])
        if m_bool.shape != (h, w):
            m_bool = cv2.resize(m_bool.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        ys, xs = np.where(m_bool)
        if ys.size < min_vis_pixels:
            continue
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        pad_x = max(2, int(round(0.04 * (x1 - x0))))
        pad_y = max(2, int(round(0.04 * (y1 - y0))))
        cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
        cx1, cy1 = min(w, x1 + pad_x), min(h, y1 + pad_y)

        crop = rgb[cy0:cy1, cx0:cx1].copy()
        crop_m = m_bool[cy0:cy1, cx0:cx1]

        # Reject pitch-black / zero-contrast fade shadow patches that would falsely Re-ID across dark fades
        fg_rgb_vals = crop[crop_m].astype(np.float32)
        if float(np.mean(fg_rgb_vals)) < 10.0 and float(np.std(fg_rgb_vals)) < 5.0:
            continue

        area_pcts.append(100.0 * float(ys.size) / float(max(1, h * w)))
        soft_crop = crop.astype(np.float32)
        soft_crop[~crop_m] = soft_crop[~crop_m] * 0.20 + 128.0 * 0.80
        soft_u8 = np.clip(soft_crop, 0, 255).astype(np.uint8)
        # Pad tiny slivers with neutral gray rather than stretching 1x512 -> 32x5461!
        sh, sw = soft_u8.shape[:2]
        aligned_m = crop_m.copy()
        if sh < 32 or sw < 32:
            if max(sh, sw) / float(max(1, min(sh, sw))) > 6.0:
                th, tw = max(32, min(512, sh)), max(32, min(512, sw))
                if sh > 512 or sw > 512:
                    sc = 512.0 / float(max(sh, sw))
                    n_w, n_h = max(1, int(round(sw * sc))), max(1, int(round(sh * sc)))
                    soft_u8 = cv2.resize(soft_u8, (n_w, n_h), interpolation=cv2.INTER_AREA)
                    aligned_m = cv2.resize(aligned_m.astype(np.uint8), (n_w, n_h), interpolation=cv2.INTER_NEAREST) > 0
                    sh, sw = soft_u8.shape[:2]
                    th, tw = max(32, sh), max(32, sw)
                padded = np.full((th, tw, 3), 128, dtype=np.uint8)
                padded_m = np.zeros((th, tw), dtype=bool)
                oy, ox = (th - sh) // 2, (tw - sw) // 2
                padded[oy : oy + sh, ox : ox + sw] = soft_u8
                padded_m[oy : oy + sh, ox : ox + sw] = aligned_m
                soft_u8 = padded
                aligned_m = padded_m
            else:
                scale = min(4.0, max(32.0 / max(1, sh), 32.0 / max(1, sw)))
                nw_c = min(512, max(32, int(round(sw * scale))))
                nh_c = min(512, max(32, int(round(sh * scale))))
                soft_u8 = cv2.resize(soft_u8, (nw_c, nh_c), interpolation=cv2.INTER_CUBIC)
                aligned_m = cv2.resize(aligned_m.astype(np.uint8), (nw_c, nh_c), interpolation=cv2.INTER_NEAREST) > 0
        crops_rgb.append(soft_u8)
        crops_masks.append(aligned_m)

        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
        eff_m = crop_m
        box_area_px = max(1, (x1 - x0) * (y1 - y0))
        fill_ratio = float(crop_m.sum()) / float(box_area_px)
        if fill_ratio >= 0.95 and (~crop_m).sum() >= 16:
            bg_ring_lab = lab[~crop_m].astype(np.float32)
            bg_med = np.median(bg_ring_lab, axis=0)
            fg_dist = np.linalg.norm(lab.astype(np.float32) - bg_med[None, None, :], axis=-1)
            refined = crop_m & (fg_dist >= 22.0)
            if int(refined.sum()) >= max(min_vis_pixels, int(0.18 * int(crop_m.sum()))):
                eff_m = refined

        fg_hsv = hsv[eff_m]
        fg_lab = lab[eff_m]
        mean_ls.append(float(np.mean(fg_lab[:, 0])) / 255.0)

        chroma_mask = (fg_hsv[:, 1] >= 28) & (fg_hsv[:, 2] >= 28)
        chroma_ratios.append(float(np.mean(chroma_mask)))
        if int(chroma_mask.sum()) >= 10:
            ch_h = fg_hsv[chroma_mask, 0].astype(np.float32)
            ch_s = fg_hsv[chroma_mask, 1].astype(np.float32)
            h2d, _, _ = np.histogram2d(ch_h, ch_s, bins=[12, 6], range=[[0, 180], [0, 256]])
            h2d_f = h2d.astype(np.float32)
            # Circular 3-tap smoothing across Hue (axis=0, wrapping 0 <-> 180 where Red sits)
            # + linear 3-tap smoothing across Saturation (axis=1, curing S=211 vs S=229 white-balance bin cliffs!)
            h2d_h = 0.50 * h2d_f + 0.25 * np.roll(h2d_f, 1, axis=0) + 0.25 * np.roll(h2d_f, -1, axis=0)
            h2d_smooth = 0.50 * h2d_h
            h2d_smooth[:, 1:] += 0.25 * h2d_h[:, :-1]
            h2d_smooth[:, 0] += 0.25 * h2d_h[:, 0]
            h2d_smooth[:, :-1] += 0.25 * h2d_h[:, 1:]
            h2d_smooth[:, -1] += 0.25 * h2d_h[:, -1]
            h2d_flat = h2d_smooth.ravel()
            s_tot = float(h2d_flat.sum())
            if s_tot > 0:
                hs_acc += h2d_flat / s_tot

        la_h, _ = np.histogram(fg_lab[:, 1], bins=16, range=(0, 256))
        lb_h, _ = np.histogram(fg_lab[:, 2], bins=16, range=(0, 256))
        ll_h, _ = np.histogram(fg_lab[:, 0], bins=12, range=(0, 256))
        ab_acc += np.concatenate(
            [
                _smooth_1d_linear(la_h.astype(np.float32) / max(1.0, float(la_h.sum()))),
                _smooth_1d_linear(lb_h.astype(np.float32) / max(1.0, float(lb_h.sum()))),
            ]
        )
        l_acc += _smooth_1d_linear(ll_h.astype(np.float32) / max(1.0, float(ll_h.sum())))

        mid_y = max(1, crop.shape[0] // 2)
        top_lab = lab[:mid_y, :][eff_m[:mid_y, :]]
        bot_lab = lab[mid_y:, :][eff_m[mid_y:, :]] if mid_y < crop.shape[0] else fg_lab
        if top_lab.shape[0] < 6:
            top_lab = fg_lab
        if bot_lab.shape[0] < 6:
            bot_lab = fg_lab
        ab_parts, l_parts = [], []
        for sub_l in (top_lab, bot_lab):
            sa, _ = np.histogram(sub_l[:, 1], bins=12, range=(0, 256))
            sb, _ = np.histogram(sub_l[:, 2], bins=12, range=(0, 256))
            sl, _ = np.histogram(sub_l[:, 0], bins=8, range=(0, 256))
            ab_parts.extend(
                [
                    _smooth_1d_linear(sa.astype(np.float32) / max(1.0, float(sa.sum()))),
                    _smooth_1d_linear(sb.astype(np.float32) / max(1.0, float(sb.sum()))),
                ]
            )
            l_parts.append(_smooth_1d_linear(sl.astype(np.float32) / max(1.0, float(sl.sum()))))
        split_ab_acc += np.concatenate(ab_parts)
        split_l_acc += np.concatenate(l_parts)

        # Horizontal-flip-invariant folded gradient orientation histogram (maps θ and 180-θ into [0, 90])
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
        ang_folded = np.minimum(ang, 180.0 - ang)  # [0, 90] -> invariant to horizontal flip!
        hog_h, _ = np.histogram(ang_folded[eff_m], bins=4, range=(0.0, 90.0), weights=mag[eff_m])
        h_sum = float(hog_h.sum())
        if h_sum > 1e-4:
            hog_acc += hog_h.astype(np.float32) / h_sum

    if not crops_rgb:
        return None

    def _sqrt_l2(v: np.ndarray) -> np.ndarray:
        sv = np.sqrt(np.maximum(0.0, v))
        nrm = float(np.linalg.norm(sv))
        return sv / nrm if nrm > 1e-8 else sv

    def _l2(v: np.ndarray) -> np.ndarray:
        nrm = float(np.linalg.norm(v))
        return v / nrm if nrm > 1e-8 else v

    return _TrackletAppearance(
        shot_id=shot_id,
        local_oid=local_oid,
        label=label,
        conf=conf,
        discovery_source=discovery_source,
        hand_touched=hand_touched,
        crops_rgb=crops_rgb,
        hs_hist=_sqrt_l2(hs_acc),
        ab_hist=_sqrt_l2(ab_acc),
        l_hist=_sqrt_l2(l_acc),
        split_ab_hist=_sqrt_l2(split_ab_acc),
        split_l_hist=_sqrt_l2(split_l_acc),
        hog_hist=_l2(hog_acc),
        chroma_ratio=float(np.mean(chroma_ratios)) if chroma_ratios else 0.0,
        mean_l_norm=float(np.mean(mean_ls)) if mean_ls else 0.5,
        mean_area_pct=true_mean_area_pct if area_pcts else 0.0,
        crops_masks=crops_masks,
    )


def _compute_appearance_similarity(
    a: _TrackletAppearance,
    b: _TrackletAppearance,
) -> tuple[float, float | None, float]:
    """Computes illumination-aware, chroma/luminance-decoupled + foreground patch-token cross-cut similarity."""
    ab_sim = float(np.dot(a.ab_hist, b.ab_hist))
    l_sim = float(np.dot(a.l_hist, b.l_hist))
    split_ab_sim = float(np.dot(a.split_ab_hist, b.split_ab_hist))
    split_l_sim = float(np.dot(a.split_l_hist, b.split_l_hist))
    hs_norm_ok = float(np.linalg.norm(a.hs_hist)) > 0.1 and float(np.linalg.norm(b.hs_hist)) > 0.1
    hs_sim = float(np.dot(a.hs_hist, b.hs_hist)) if hs_norm_ok else 0.0

    max_chroma = max(a.chroma_ratio, b.chroma_ratio)
    chroma_gap = abs(a.chroma_ratio - b.chroma_ratio)
    luma_gap = abs(a.mean_l_norm - b.mean_l_norm)

    if max_chroma >= 0.25:
        if hs_norm_ok:
            # Illumination-tolerant chromatic match: HS + Lab a/b carry 85% weight, L carries 15%
            # so 0.5x darker red & warm-shifted red STILL match, while red vs blue fails sharply!
            color_sim = 0.50 * hs_sim + 0.25 * ab_sim + 0.15 * split_ab_sim + 0.10 * l_sim
        else:
            # One object is chromatic while the other is purely achromatic (e.g. red car vs white/black car)!
            color_sim = 0.35 * ab_sim + 0.35 * l_sim
    else:
        # Both objects are achromatic: combine smoothed L histograms with continuous luma closeness so
        # mild 0.6x-1.4x exposure/shadow shifts don't suffer bin-edge cliffs while Black vs White still fails!
        luma_close = max(0.0, 1.0 - 1.6 * luma_gap)
        color_sim = 0.42 * l_sim + 0.18 * split_l_sim + 0.28 * luma_close + 0.12 * ab_sim
        if luma_gap >= 0.35:
            color_sim *= max(0.25, 1.0 - 0.90 * luma_gap)

    # Apply chroma_gap penalty UNCONDITIONALLY (OUTSIDE `if hs_norm_ok`!) so chromatic vs pure white/black is penalized!
    if chroma_gap >= 0.45:
        color_sim *= max(0.35, 1.0 - 0.70 * chroma_gap)

    hog_ok = float(np.linalg.norm(a.hog_hist)) > 0.1 and float(np.linalg.norm(b.hog_hist)) > 0.1
    hog_sim = float(np.dot(a.hog_hist, b.hog_hist)) if hog_ok else color_sim
    color_tex_sim = float(np.clip(0.84 * color_sim + 0.16 * hog_sim, 0.0, 1.0))

    sem_cos: float | None = None
    sem_valid = (
        a.sem_emb is not None
        and b.sem_emb is not None
        and np.isfinite(a.sem_emb).all()
        and np.isfinite(b.sem_emb).all()
    )
    if sem_valid:
        raw_cos = float(np.dot(a.sem_emb, b.sem_emb))
        if math.isfinite(raw_cos):
            sem_cos = float(np.clip(raw_cos, -1.0, 1.0))

    fg_mean_cos: float | None = None
    if (
        a.fg_sem_emb is not None
        and b.fg_sem_emb is not None
        and np.isfinite(a.fg_sem_emb).all()
        and np.isfinite(b.fg_sem_emb).all()
    ):
        rc_fg = float(np.dot(a.fg_sem_emb, b.fg_sem_emb))
        if math.isfinite(rc_fg):
            fg_mean_cos = float(np.clip(rc_fg, -1.0, 1.0))

    sym_maxsim: float | None = None
    p25_maxsim: float | None = None
    if (
        a.fg_patch_tokens is not None
        and b.fg_patch_tokens is not None
        and a.fg_patch_tokens.ndim == 2
        and b.fg_patch_tokens.ndim == 2
        and len(a.fg_patch_tokens) > 0
        and len(b.fg_patch_tokens) > 0
        and np.isfinite(a.fg_patch_tokens).all()
        and np.isfinite(b.fg_patch_tokens).all()
    ):
        s_mat = a.fg_patch_tokens @ b.fg_patch_tokens.T
        max_a = s_mat.max(axis=1)
        max_b = s_mat.max(axis=0)
        sym_v = 0.5 * (float(max_a.mean()) + float(max_b.mean()))
        p25_v = 0.5 * (float(np.percentile(max_a, 25)) + float(np.percentile(max_b, 25)))
        if math.isfinite(sym_v) and math.isfinite(p25_v):
            sym_maxsim = float(np.clip(sym_v, -1.0, 1.0))
            p25_maxsim = float(np.clip(p25_v, -1.0, 1.0))

    if sem_cos is not None:
        sem_cal = float(np.clip((sem_cos - 0.60) / 0.40, 0.0, 1.0))
        if sym_maxsim is not None and p25_maxsim is not None:
            patch_cal = float(np.clip((sym_maxsim - 0.55) / 0.35, 0.0, 1.0))
            p25_cal = float(np.clip((p25_maxsim - 0.50) / 0.35, 0.0, 1.0))
            fg_cal = float(np.clip(((fg_mean_cos if fg_mean_cos is not None else sem_cos) - 0.72) / 0.28, 0.0, 1.0))
            sem_eff_cal = 0.30 * sem_cal + 0.35 * patch_cal + 0.20 * p25_cal + 0.15 * fg_cal
        else:
            sem_eff_cal = sem_cal
        fused = 0.56 * sem_eff_cal + 0.44 * color_tex_sim

        # Dual-channel gates (NO `sem_cos >= 0.94` bypass for opposite colors or black vs white!)
        if sem_cos < 0.82:
            fused = min(fused, 0.54)
        # Fine-grained local part-correspondence gate: separates same-class different instances (`motorbike` vs
        # `scooter-black`, rider A vs B) while allowing genuine 3D pose turns (`scooter-board`) when FG+color agree!
        strong_pose_invariant_match = (
            (fg_mean_cos is not None and fg_mean_cos >= 0.935)
            or (fg_mean_cos is not None and fg_mean_cos >= 0.88 and sem_cos >= 0.875 and color_tex_sim >= 0.855)
        )
        if (
            sym_maxsim is not None
            and p25_maxsim is not None
            and sym_maxsim < 0.735
            and p25_maxsim < 0.675
            and not strong_pose_invariant_match
        ):
            fused = min(fused, 0.60)
        # Opposite hues (red car vs blue car) -> unconditionally reject!
        if max_chroma >= 0.25 and hs_norm_ok and hs_sim < 0.36:
            fused = min(fused, 0.52)
        # Vivid chromatic vs pure achromatic (red car vs white/black car) -> unconditionally reject!
        if chroma_gap >= 0.50:
            fused = min(fused, 0.52)
        # Opposite achromatic luminance (black/dark-gray vs white) -> unconditionally reject!
        if max_chroma < 0.25 and luma_gap >= 0.36:
            fused = min(fused, 0.50)
        # General color floor (rescued for genuine chromatic OR moderate achromatic exposure/shadow shifts!)
        hue_preserved = (max_chroma >= 0.25 and hs_norm_ok and hs_sim >= 0.56 and ab_sim >= 0.60)
        achromatic_exposure_ok = (max_chroma < 0.25 and luma_gap <= 0.33 and ab_sim >= 0.75)
        if color_tex_sim < 0.58 and not ((hue_preserved or achromatic_exposure_ok) and sem_cos >= 0.88):
            fused = min(fused, 0.58)
        # Tiny low-res background specks (<1.2% area) need strong proof across cuts
        if min(a.mean_area_pct, b.mean_area_pct) < 1.2 and (sem_cos < 0.92 or color_tex_sim < 0.72):
            fused = min(fused, 0.56)
    else:
        fused = color_tex_sim

    la, lb = a.label.strip().lower(), b.label.strip().lower()
    if a.open_vocab_pf and b.open_vocab_pf:
        # In 4,585-class PF mode, fine-grained RAM++ synonyms can jitter across cuts (`sedan` vs `coupe`,
        # `swan` vs `goose`, `pony` vs `horse`): enforce macro person-vs-non-person separation, and let
        # SigLIP 2 foreground patch-tokens + color govern non-person visual identity!
        if a.is_person != b.is_person:
            fused = max(0.0, fused - 0.25)
        elif la == lb or _are_labels_compatible(la, lb):
            fused = min(1.0, fused + 0.02)
    elif la not in GENERIC_ENTITY_LABELS and lb not in GENERIC_ENTITY_LABELS:
        if la == lb:
            fused = min(1.0, fused + 0.02)
        elif (not _are_labels_compatible(la, lb)) and min(a.conf, b.conf) >= 0.45:
            fused = max(0.0, fused - 0.25)

    if not math.isfinite(fused):
        fused = 0.0
    return float(np.clip(fused, 0.0, 1.0)), (round(sem_cos, 4) if sem_cos is not None else None), round(color_tex_sim, 4)


def _solve_max_weight_bipartite(sim_mat: np.ndarray) -> list[tuple[int, int]]:
    """Exact 1-to-1 maximum-weight bipartite assignment with strict NaN/Inf sanitization."""
    if sim_mat.size == 0:
        return []
    clean = np.nan_to_num(np.asarray(sim_mat, dtype=np.float64), nan=-1.0, posinf=1.0, neginf=-1.0)
    try:
        from scipy.optimize import linear_sum_assignment

        r_ind, c_ind = linear_sum_assignment(-clean)
        return [(int(r), int(c)) for r, c in zip(r_ind, c_ind)]
    except Exception:
        used_r: set[int] = set()
        used_c: set[int] = set()
        pairs: list[tuple[int, int]] = []
        flat_order = np.argsort(-clean.ravel())
        ncols = clean.shape[1]
        for idx in flat_order:
            r, c = divmod(int(idx), ncols)
            if r not in used_r and c not in used_c:
                used_r.add(r)
                used_c.add(c)
                pairs.append((r, c))
        return pairs


def _build_shot_ranges(
    n_frames: int,
    shots: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Normalizes shot summaries into sorted, gapless, full-coverage `[0..n_frames-1]` ranges.

    Preserves `orig_shot_ids` so `seed_overrides_by_shot` works even after sorting/merging/renumbering.
    """
    if n_frames <= 0:
        return []
    if not shots or len(shots) <= 1:
        orig_id = int(shots[0].get("shot_id", 0)) if (shots and len(shots) == 1) else 0
        return [{"shot_id": 0, "start_idx": 0, "end_idx": n_frames - 1, "orig_shot_ids": [orig_id]}]

    valid_raw: list[tuple[int, int, int]] = []
    for idx, sh in enumerate(shots):
        raw_s0 = int(sh.get("start_idx", 0))
        raw_s1 = int(sh.get("end_idx", n_frames - 1))
        orig_id = int(sh.get("shot_id", idx))
        if raw_s1 < raw_s0 or raw_s1 < 0 or raw_s0 >= n_frames:
            continue
        s0 = max(0, min(n_frames - 1, raw_s0))
        s1 = max(s0, min(n_frames - 1, raw_s1))
        valid_raw.append((s0, s1, orig_id))

    if not valid_raw:
        return [{"shot_id": 0, "start_idx": 0, "end_idx": n_frames - 1, "orig_shot_ids": [0]}]

    valid_raw.sort(key=lambda x: (x[0], x[1]))
    cleaned: list[dict[str, Any]] = []
    for s0, s1, orig_id in valid_raw:
        if cleaned and s0 <= cleaned[-1]["end_idx"]:
            s0 = cleaned[-1]["end_idx"] + 1
            if s0 > s1:
                cleaned[-1]["orig_shot_ids"].append(orig_id)
                continue
        cleaned.append({"start_idx": s0, "end_idx": s1, "orig_shot_ids": [orig_id]})

    # Close any leading, interior, or trailing gaps so NO frame is ever silently dropped!
    cleaned[0]["start_idx"] = 0
    for i in range(1, len(cleaned)):
        if cleaned[i]["start_idx"] > cleaned[i - 1]["end_idx"] + 1:
            cleaned[i]["start_idx"] = cleaned[i - 1]["end_idx"] + 1
    cleaned[-1]["end_idx"] = n_frames - 1

    # Merge tiny 1-frame flash transitions cleanly into their neighboring real shot
    merged: list[dict[str, Any]] = []
    for sh in cleaned:
        is_tiny = (sh["end_idx"] - sh["start_idx"] + 1) < 2
        if is_tiny and merged and (merged[-1]["end_idx"] - merged[-1]["start_idx"] + 1) >= 2:
            merged[-1]["end_idx"] = sh["end_idx"]
            merged[-1]["orig_shot_ids"].extend(sh["orig_shot_ids"])
        else:
            merged.append(sh)

    # Fold any leading 1-frame flash(es) into the first multi-frame shot
    while len(merged) >= 2 and (merged[0]["end_idx"] - merged[0]["start_idx"] + 1) < 2:
        merged[1]["start_idx"] = merged[0]["start_idx"]
        merged[1]["orig_shot_ids"] = merged[0]["orig_shot_ids"] + merged[1]["orig_shot_ids"]
        merged.pop(0)
    # Also fold trailing 1-frame flash if present
    while len(merged) >= 2 and (merged[-1]["end_idx"] - merged[-1]["start_idx"] + 1) < 2:
        merged[-2]["end_idx"] = merged[-1]["end_idx"]
        merged[-2]["orig_shot_ids"].extend(merged[-1]["orig_shot_ids"])
        merged.pop()

    for new_sid, sh in enumerate(merged):
        sh["shot_id"] = new_sid
        sh["orig_shot_ids"] = list(dict.fromkeys(sh["orig_shot_ids"]))
    return merged


def _deduplicate_shot_propagated_tracks(
    prop: dict[str, Any],
    seed_map: dict[int, dict[str, Any]],
) -> None:
    """Post-SAM2 intra-shot mask IoU & containment deduplication (<1 ms CPU).

    Eliminates duplicate tracks when distant anchor frames seed the same object twice (e.g. `horse` #1 & #2
    at 0.944 IoU, `truck` & `car` on `classic-car` at 0.970 IoU) AND absorbs unlabeled `moving_object`
    sub-part clones contained inside a tracked semantic entity (e.g. dog hindquarters 98.9% inside `dog`).
    """
    ents = [e for e in (prop.get("entities") or []) if int(e.get("visible_frames", 0)) >= 1]
    s_masks = prop.get("masks_by_frame") or {}
    if len(ents) <= 1 or not s_masks:
        return

    # Pass 0: Prune multi-entity composite union tracks (`U ≈ B ∪ C`, e.g. `moped = motorcycle ∪ rider`
    # or `bloated tractor = tight tractor ∪ trailer load`) BEFORE pairwise track absorption so bloated
    # composite unions neither outrank nor `logical_or`-corrupt their clean atomic entity tracks!
    if len(ents) >= 3:
        area_by_oid_fi: dict[int, dict[int, int]] = {}
        for fi_k, f_dict in s_masks.items():
            for oid_k, m_arr in f_dict.items():
                if m_arr is not None and isinstance(m_arr, np.ndarray):
                    cnt_k = int(m_arr.sum())
                    if cnt_k > 0:
                        area_by_oid_fi.setdefault(int(oid_k), {})[int(fi_k)] = cnt_k

        composite_union_oids: set[int] = set()
        for eu in ents:
            oid_u = int(eu["obj_id"])
            sd_u = seed_map.get(oid_u) or {}
            if not sd_u.get("open_vocab_pf") or sd_u.get("is_person"):
                continue
            if str(sd_u.get("hand_contact_source") or "") == "caller_override":
                continue
            if str(sd_u.get("discovery_source") or "") in ("hand_contact_sam2", "hand_contact_local", "override"):
                continue
            u_frames = area_by_oid_fi.get(oid_u) or {}
            if not u_frames:
                continue
            vis_u = len(u_frames)
            comp_subs: list[tuple[int, set[int], bool]] = []
            for es in ents:
                oid_s = int(es["obj_id"])
                if oid_s == oid_u or oid_s in composite_union_oids:
                    continue
                sd_s = seed_map.get(oid_s) or {}
                lbl_s = str(es.get("label") or sd_s.get("label") or "").strip().lower()
                if is_candidate_wear_or_anatomy({"label": lbl_s}) or sd_s.get("is_wear_or_anatomy"):
                    continue
                s_frames = area_by_oid_fi.get(oid_s) or {}
                shared_su = set(u_frames.keys()) & set(s_frames.keys())
                min_co_su = 1 if min(vis_u, len(s_frames)) <= 2 else 2
                if len(shared_su) < min_co_su:
                    continue
                conts_s: list[float] = []
                ratios_s: list[float] = []
                for fi_c in shared_su:
                    mu = s_masks[fi_c][oid_u]
                    ms_m = s_masks[fi_c][oid_s]
                    inter_su = float(np.logical_and(mu, ms_m).sum())
                    conts_s.append(inter_su / float(max(1, s_frames[fi_c])))
                    ratios_s.append(float(s_frames[fi_c]) / float(max(1, u_frames[fi_c])))
                if float(np.mean(conts_s)) >= 0.75 and (0.15 <= float(np.mean(ratios_s)) <= 0.85):
                    comp_subs.append((oid_s, shared_su, bool(sd_s.get("is_person"))))

            if len(comp_subs) >= 2:
                matched_pair: tuple[int, int] | None = None
                for idx_a in range(len(comp_subs)):
                    oid_ca, sh_a, isp_a = comp_subs[idx_a]
                    for idx_b in range(idx_a + 1, len(comp_subs)):
                        oid_cb, sh_b, isp_b = comp_subs[idx_b]
                        if isp_a and isp_b:
                            continue
                        co_abc = sh_a & sh_b
                        if not co_abc:
                            continue
                        ious_ab: list[float] = []
                        covs_u: list[float] = []
                        for fi_c in co_abc:
                            mu = s_masks[fi_c][oid_u]
                            ma = s_masks[fi_c][oid_ca]
                            mb = s_masks[fi_c][oid_cb]
                            inter_ab = float(np.logical_and(ma, mb).sum())
                            union_ab_m = np.logical_or(ma, mb)
                            union_ab_cnt = float(union_ab_m.sum())
                            ious_ab.append(inter_ab / max(1.0, union_ab_cnt))
                            covs_u.append(float(np.logical_and(mu, union_ab_m).sum()) / float(max(1, u_frames[fi_c])))
                        if float(np.mean(ious_ab)) < 0.20 and float(np.mean(covs_u)) >= 0.55:
                            matched_pair = (oid_ca, oid_cb)
                            break
                    if matched_pair is not None:
                        break
                if matched_pair is not None:
                    composite_union_oids.add(oid_u)
                    if "motion" in str(sd_u.get("discovery_source") or ""):
                        u_mot_px = float(sd_u.get("motion_px") or 0.0)
                        for comp_oid in matched_pair:
                            sd_c = seed_map.get(comp_oid)
                            if sd_c is not None and not sd_c.get("is_person"):
                                src_c = str(sd_c.get("discovery_source") or "")
                                if src_c.startswith("yoloe_generic"):
                                    sd_c["discovery_source"] = src_c.replace("yoloe_generic", "motion+yoloe", 1)
                                if u_mot_px > float(sd_c.get("motion_px") or 0.0):
                                    sd_c["motion_px"] = u_mot_px

        if composite_union_oids:
            ents = [e for e in ents if int(e["obj_id"]) not in composite_union_oids]
            for c_oid in composite_union_oids:
                seed_map.pop(c_oid, None)
            for f_dict in s_masks.values():
                for c_oid in composite_union_oids:
                    f_dict.pop(c_oid, None)
            prop["entities"] = sorted(ents, key=lambda e: int(e["obj_id"]))
            prop["entity_count"] = len(prop["entities"])
            if len(ents) <= 1:
                return

    def _track_priority(e: dict[str, Any]) -> tuple[int, int, float]:
        oid = int(e["obj_id"])
        sd = seed_map.get(oid) or {}
        lbl = str(e.get("label") or sd.get("label") or "").strip().lower()
        is_specific = 0 if lbl in GENERIC_ENTITY_LABELS else 1
        is_hand = 1 if sd.get("hand_touched") else 0
        vis = float(e.get("visible_frames") or 0)
        conf = float(e.get("seed_conf") or sd.get("conf") or 0.5)
        return (is_specific, is_hand, vis * (0.20 + 0.80 * conf))

    ordered = sorted(ents, key=_track_priority, reverse=True)
    kept: list[dict[str, Any]] = []
    dropped_oids: set[int] = set()

    for eb in ordered:
        oid_b = int(eb["obj_id"])
        sd_b = seed_map.get(oid_b) or {}
        lbl_b = str(eb.get("label") or sd_b.get("label") or "").strip().lower()
        b_is_generic = lbl_b in GENERIC_ENTITY_LABELS
        vis_b = int(eb.get("visible_frames") or 0)
        merged_into_a: int | None = None
        merge_union = False

        for ea in kept:
            oid_a = int(ea["obj_id"])
            sd_a = seed_map.get(oid_a) or {}
            lbl_a = str(ea.get("label") or sd_a.get("label") or "").strip().lower()
            ious: list[float] = []
            conts_b_in_a: list[float] = []
            for f_dict in s_masks.values():
                ma = f_dict.get(oid_a)
                mb = f_dict.get(oid_b)
                if ma is None or mb is None:
                    continue
                b_cnt = int(mb.sum())
                a_cnt = int(ma.sum())
                if a_cnt <= 0 or b_cnt <= 0:
                    continue
                inter = float(np.logical_and(ma, mb).sum())
                union = float(a_cnt + b_cnt - inter)
                ious.append(inter / max(1.0, union))
                conts_b_in_a.append(inter / float(max(1, b_cnt)))
            min_co = 1 if vis_b <= 2 else 2
            if len(ious) < min_co:
                continue
            mean_iou = float(np.mean(ious))
            max_iou = float(np.max(ious))
            mean_cont_b = float(np.mean(conts_b_in_a))

            same_or_compat_dup = (mean_iou >= 0.55) and (
                _are_labels_compatible(lbl_a, lbl_b) or b_is_generic or (lbl_a in GENERIC_ENTITY_LABELS)
            )
            # Open-world 4,585-class synonym & subpart deduplication: different anchor frames frequently label
            # the EXACT same physical object with neighbor tags (`bungee` vs `air line`, `saddlebag` vs `backpack`
            # vs `mountaineering bag`). Require matching `is_person` role so a person NEVER absorbs a held object!
            a_is_p = bool(sd_a.get("is_person"))
            b_is_p = bool(sd_b.get("is_person"))
            both_pf_same_role = bool(sd_a.get("open_vocab_pf") and sd_b.get("open_vocab_pf") and (a_is_p == b_is_p))
            pf_synonym_dup = both_pf_same_role and (
                mean_iou >= 0.50 or ((not a_is_p) and mean_cont_b >= 0.78 and mean_iou >= 0.25)
            )
            # Absorb generic `moving_object` subparts contained inside a semantic track (e.g. moving limbs/torso
            # of an inverted breakdancer). NEVER absorb SAM2/CPU rescued `hand_manipulated_object` or
            # `sam2_auto_object` (or caller-override hand targets) held in front of a person's chest!
            b_hc_src = str(sd_b.get("hand_contact_source") or "")
            b_caller_hand = bool(sd_b.get("hand_touched")) and b_hc_src == "caller_override"
            b_is_rescued = lbl_b in ("hand_manipulated_object", "sam2_auto_object")
            generic_subpart_dup = b_is_generic and (not b_is_rescued) and (
                (lbl_b in ("moving_object", "depth_foreground_object") and (not b_caller_hand) and mean_cont_b >= 0.78)
                or ((not sd_b.get("hand_touched")) and (mean_cont_b >= 0.65 or max_iou >= 0.52))
            )
            extreme_mask_dup = mean_iou >= 0.72
            if same_or_compat_dup or pf_synonym_dup or generic_subpart_dup or extreme_mask_dup:
                merged_into_a = oid_a
                merge_union = (mean_iou >= 0.55) or (pf_synonym_dup and mean_iou >= 0.35)
                absorbed_generic_subpart = bool(
                    lbl_b in ("moving_object", "depth_foreground_object")
                    and (not b_caller_hand)
                    and mean_cont_b >= 0.78
                    and mean_iou < 0.55
                )
                break

        if merged_into_a is not None:
            dropped_oids.add(oid_b)
            sd_a = seed_map.get(merged_into_a)
            if sd_a is not None:
                if sd_b.get("is_person") and mean_iou >= 0.55:
                    sd_a["is_person"] = True
                # Never copy `hand_touched` onto a person or from an absorbed body-limb `moving_object` subpart!
                if (
                    sd_b.get("hand_touched")
                    and not sd_a.get("is_person")
                    and not absorbed_generic_subpart
                ):
                    if not sd_a.get("hand_touched"):
                        sd_a["hand_touched"] = True
                        if sd_b.get("hand_contact_source"):
                            sd_a["hand_contact_source"] = sd_b.get("hand_contact_source")
                        if sd_b.get("hand_contact_frame_idx") is not None:
                            sd_a["hand_contact_frame_idx"] = sd_b.get("hand_contact_frame_idx")
                        src_a = str(sd_a.get("discovery_source") or "yoloe_pf")
                        if "hand" not in src_a:
                            sd_a["discovery_source"] = f"{src_a}+hand_interaction"
                    elif (
                        sd_b.get("hand_contact_source") == "caller_override"
                        and sd_a.get("hand_contact_source") != "caller_override"
                    ):
                        sd_a["hand_contact_source"] = "caller_override"
                        sd_a["hand_contact_frame_idx"] = sd_b.get("hand_contact_frame_idx")
                    merged_hf = set(sd_a.get("hand_contact_frames") or []) | set(sd_b.get("hand_contact_frames") or [])
                    if merged_hf:
                        sd_a["hand_contact_frames"] = sorted(merged_hf)
                    if sd_b.get("hoi_score") is not None or sd_b.get("hand_score") is not None:
                        b_hs = float(sd_b.get("hoi_score") or sd_b.get("hand_score") or 0.0)
                        sd_a["hoi_score"] = max(float(sd_a.get("hoi_score") or 0.0), b_hs)
                    if sd_b.get("hand_contact_has_mp"):
                        sd_a["hand_contact_has_mp"] = True
                if "motion" in str(sd_b.get("discovery_source", "")) and "motion" not in str(sd_a.get("discovery_source", "")):
                    src_a_m = str(sd_a.get("discovery_source") or "")
                    if src_a_m.startswith("yoloe_generic"):
                        sd_a["discovery_source"] = src_a_m.replace("yoloe_generic", "motion+yoloe", 1)
            for f_dict in s_masks.values():
                mb = f_dict.pop(oid_b, None)
                if merge_union and mb is not None and mb.any():
                    ma = f_dict.get(merged_into_a)
                    f_dict[merged_into_a] = mb if ma is None else np.logical_or(ma, mb)
        else:
            kept.append(eb)

    if dropped_oids:
        kept.sort(key=lambda e: int(e["obj_id"]))
        prop["entities"] = kept
        prop["entity_count"] = len(kept)


# ---------------------------------------------------------------------------
# Part 3: End-to-End Prompt-Free Auto-Discovery + Multi-Shot Cross-Cut Re-ID
# ---------------------------------------------------------------------------
def track_entities_auto_reid(
    frames_rgb: list[np.ndarray],
    timestamps: list[float],
    *,
    prompts: str | list[str] | None = None,
    shots: list[dict[str, Any]] | None = None,
    camera_shots: list[dict[str, Any]] | None = None,
    cut_timestamps: list[float] | None = None,
    flow_frame_proposals: list[dict[str, Any]] | None = None,
    hand_boxes_by_frame: dict[int, list[list[float]]] | None = None,
    seed_overrides_by_shot: dict[int, list[dict[str, Any]]] | None = None,
    conf_thresh: float = 0.22,
    max_entities: int = 5,
    reid_thresh_gpu: float = 0.66,
    reid_thresh_cpu: float = 0.64,
    use_gpu: bool = True,
    host: ModelHost | None = None,
    overlay_path: str | Path | None = None,
    return_masks: bool = False,
) -> dict[str, Any]:
    """Unified v2.5 Pillar-2 tracker: 2.5D Depth, 4,585-class Prompt-Free Discovery, 3D HOI & Cross-Cut Re-ID."""
    if len(frames_rgb) != len(timestamps):
        raise ValueError(f"frames_rgb length ({len(frames_rgb)}) != timestamps length ({len(timestamps)})")
    t0 = time.perf_counter()
    t_len = len(frames_rgb)
    if t_len == 0 or int(max_entities) <= 0:
        empty_early: dict[str, Any] = {
            "backend": "none",
            "detector_backend": "none",
            "hoi_backend": "none",
            "depth_backend": "none",
            "shot_backends": {},
            "discovery_mode": "none",
            "reid_backend": "none",
            "entity_count": 0,
            "entities": [],
            "shot_count": 0,
            "total_occlusion_reentries": 0,
            "cross_cut_reid_count": 0,
            "hand_interacted_count": 0,
            "auto_discovered_count": 0,
            "overlay_path": None,
            "detection_meta": {
                "mode": "none",
                "detector_backend": "none",
                "hoi_backend": "none",
                "depth_backend": "none",
                "shots": [],
                "vram_telemetry": {},
                "stage_vram_telemetry": {},
            },
            "reid_vram_telemetry": {},
            "elapsed_sec": 0.0,
            "vram_telemetry": {},
        }
        if return_masks:
            empty_early["masks_by_frame"] = {}
        return empty_early

    norm_frames = [_normalize_rgb_u8(f) for f in frames_rgb]
    h, w = norm_frames[0].shape[:2]
    mh = host or get_model_host()
    shot_ranges = _build_shot_ranges(t_len, shots)
    shot_by_id = {int(sh["shot_id"]): sh for sh in shot_ranges}
    n_shots = len(shot_ranges)
    explicit = has_explicit_prompts(prompts)
    want_hybrid = explicit and has_auto_prompt_token(prompts)
    discovery_mode = "hybrid_auto" if want_hybrid else ("explicit_prompt" if explicit else "prompt_free_auto")

    shot_ids_by_frame = [0] * t_len
    for sh in shot_ranges:
        for fi in range(sh["start_idx"], sh["end_idx"] + 1):
            shot_ids_by_frame[fi] = int(sh["shot_id"])

    # Step 1: Discover seeds for EVERY shot with 3 clean serial warm stages (ZERO model thrashing!):
    #   (1a) warm `yolo26n-pose.pt` + MediaPipe across all non-overridden shots lacking shot-local caller hands
    #   (1b) warm `yoloe-26s-seg-pf.pt` (or `yoloe-11s-seg.pt`) across all shots
    #   (1c) single batched `p2_sam2_hoi_rescue` pass for any deferred unmatched hands on multi-shot clips
    per_shot_seeds: dict[int, list[dict[str, Any]]] = {}
    per_shot_det_meta: list[dict[str, Any]] = []
    det_vram_reports: list[dict[str, Any]] = []
    stage_vram_by_name: dict[str, list[dict[str, Any]]] = {}

    def _record_det_vram(stage_key: str, vr: dict[str, Any] | None) -> None:
        if vr:
            det_vram_reports.append(vr)
            stage_vram_by_name.setdefault(stage_key, []).append(vr)

    def _match_override_for_shot(sh_d: dict[str, Any]) -> list[dict[str, Any]] | None:
        if seed_overrides_by_shot is None:
            return None
        matched_orig: list[dict[str, Any]] = []
        hit_orig = False
        for orig_sid in sh_d.get("orig_shot_ids") or []:
            if orig_sid in seed_overrides_by_shot:
                hit_orig = True
                matched_orig.extend(seed_overrides_by_shot[orig_sid] or [])
        if hit_orig:
            return matched_orig
        if shots is None and int(sh_d["shot_id"]) in seed_overrides_by_shot:
            return seed_overrides_by_shot[int(sh_d["shot_id"])]
        return None

    def _shot_caller_hands(s0_i: int, s1_i: int) -> dict[int, list[list[float]]] | None:
        if not hand_boxes_by_frame:
            return None
        tmp_h: dict[int, list[list[float]]] = {}
        for raw_gfi, boxes in hand_boxes_by_frame.items():
            try:
                gfi_i = int(raw_gfi)
            except (TypeError, ValueError):
                continue
            if s0_i <= gfi_i <= s1_i:
                tmp_h[gfi_i - s0_i] = boxes
        return tmp_h or None

    def _compute_shot_local_anchors(s0_i: int, s1_i: int) -> list[int]:
        s_len = max(1, s1_i - s0_i + 1)
        anc: list[int] = [0]
        s_flow_tmp = [
            fp
            for fp in (flow_frame_proposals or [])
            if s0_i <= int(fp.get("frame_idx", -1)) < s1_i
        ]
        if s_flow_tmp:
            pk = max(s_flow_tmp, key=lambda x: float(x.get("p95_px") or 0.0))
            p_fi = max(0, min(s_len - 1, int(pk.get("frame_idx", s0_i)) - s0_i))
            if p_fi not in anc:
                anc.append(p_fi)
        for c_fi in (s_len // 2, (2 * s_len) // 3):
            if len(anc) >= 3:
                break
            if 0 <= c_fi < s_len and c_fi not in anc:
                anc.append(c_fi)
        return sorted(anc[:3])

    shot_anchors_by_sid: dict[int, list[int]] = {
        int(sh["shot_id"]): _compute_shot_local_anchors(int(sh["start_idx"]), int(sh["end_idx"]))
        for sh in shot_ranges
    }
    global_anchor_set: set[int] = set()
    for sh in shot_ranges:
        sid_a = int(sh["shot_id"])
        s0_a = int(sh["start_idx"])
        s1_a = int(sh["end_idx"])
        s_len_a = max(1, s1_a - s0_a + 1)
        for l_fi in shot_anchors_by_sid[sid_a]:
            global_anchor_set.add(s0_a + int(l_fi))
        global_anchor_set.add(s1_a)
        ov_anc_list = _match_override_for_shot(sh)
        if ov_anc_list:
            for raw_ov in ov_anc_list:
                if not isinstance(raw_ov, dict):
                    continue
                try:
                    sf_ov = (
                        int(float(raw_ov.get("seed_frame_idx", 0)))
                        if raw_ov.get("seed_frame_idx") is not None
                        else 0
                    )
                except (TypeError, ValueError, OverflowError):
                    sf_ov = 0
                clamped_seed_fi = max(0, min(s_len_a - 1, sf_ov))
                global_anchor_set.add(s0_a + clamped_seed_fi)
    all_global_anchors = sorted(g_fi for g_fi in global_anchor_set if 0 <= g_fi < t_len)

    # Step 1.0: Single batched GPU pass of Depth-Anything-V2 across all shot anchors (ZERO model thrashing!)
    global_depth_maps: dict[int, np.ndarray] = {}
    depth_meta_top: dict[str, Any] = {"backend": "none", "anchors": [], "reliable_anchors": 0, "vram_telemetry": {}}
    if use_gpu and all_global_anchors:
        global_depth_maps, depth_meta_top = estimate_anchor_depths(
            norm_frames,
            all_global_anchors,
            batch_size=4,
            use_gpu=use_gpu,
            unload_after=True,
            host=mh,
        )
        _record_det_vram("p2_depth_anything_v2", depth_meta_top.get("vram_telemetry"))
    depth_backend_top = str(depth_meta_top.get("backend") or "none")

    # Step 1a: Pre-run dual-regime hand/pose detection across all shots that need it (keeps yolo26n-pose warm!)
    precomp_hoi_by_shot: dict[int, tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]], dict[str, Any]]] = {}
    shot_hoi_by_sid: dict[int, tuple[Any, ...]] = {}
    if use_gpu and (not explicit or want_hybrid):
        pose_shots: list[tuple[int, dict[str, Any]]] = []
        for sh in shot_ranges:
            sid = int(sh["shot_id"])
            s0, s1 = int(sh["start_idx"]), int(sh["end_idx"])
            if _match_override_for_shot(sh) is not None or _shot_caller_hands(s0, s1) is not None:
                continue
            pose_shots.append((sid, sh))
        if pose_shots:
            try:
                for p_idx, (sid, sh) in enumerate(pose_shots):
                    s0, s1 = int(sh["start_idx"]), int(sh["end_idx"])
                    s_frames = norm_frames[s0 : s1 + 1]
                    is_last_h = p_idx == (len(pose_shots) - 1)
                    h_d, p_bf, h_m = detect_hands_and_poses(
                        s_frames,
                        anchor_indices=shot_anchors_by_sid[sid],
                        use_gpu=use_gpu,
                        host=mh,
                        unload_pose_after=is_last_h,
                    )
                    precomp_hoi_by_shot[sid] = (h_d, p_bf, h_m)
                    shot_hoi_by_sid[sid] = (h_d, p_bf, h_m)
                    _record_det_vram("p2_yolo_pose_hoi", h_m.get("vram_telemetry"))
            finally:
                if len(pose_shots) >= 2:
                    mh.unload()

    deferred_sam2_by_shot: dict[int, dict[str, Any]] = {}
    defer_sam2_multi = bool(use_gpu and n_shots >= 2 and (not explicit or want_hybrid))

    try:
        for idx_sh, sh in enumerate(shot_ranges):
            sid = int(sh["shot_id"])
            s0, s1 = int(sh["start_idx"]), int(sh["end_idx"])
            s_frames = norm_frames[s0 : s1 + 1]

            override_seeds = _match_override_for_shot(sh)
            if override_seeds is not None:
                s_seeds: list[dict[str, Any]] = []
                for raw_ov in override_seeds:
                    if not isinstance(raw_ov, dict):
                        continue
                    s = dict(raw_ov)
                    bn_clean = _sanitize_box_norm(s.get("bbox_norm")) if "bbox_norm" in s else None
                    bx_clean: list[float] | None = None
                    if "bbox_px" in s and isinstance(s["bbox_px"], (list, tuple)) and len(s["bbox_px"]) == 4:
                        try:
                            vp = [float(v) for v in s["bbox_px"]]
                            if all(math.isfinite(v) for v in vp):
                                x0 = max(0.0, min(float(w - 1), vp[0]))
                                y0 = max(0.0, min(float(h - 1), vp[1]))
                                x1 = max(0.0, min(float(w), vp[2]))
                                y1 = max(0.0, min(float(h), vp[3]))
                                if (x1 - x0) >= 1.0 and (y1 - y0) >= 1.0:
                                    bx_clean = [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]
                        except (TypeError, ValueError):
                            bx_clean = None
                    if bn_clean is None and bx_clean is not None:
                        bn_clean = [
                            round(bx_clean[0] / w, 4),
                            round(bx_clean[1] / h, 4),
                            round(bx_clean[2] / w, 4),
                            round(bx_clean[3] / h, 4),
                        ]
                    elif bx_clean is None and bn_clean is not None:
                        bx_clean = _norm_to_px(bn_clean, h, w)
                    if bn_clean is None or bx_clean is None:
                        continue
                    # Sanitize seed_frame_idx and conf so malformed overrides never crash propagation!
                    try:
                        sf_v = int(float(s.get("seed_frame_idx", 0))) if s.get("seed_frame_idx") is not None else 0
                    except (TypeError, ValueError, OverflowError):
                        sf_v = 0
                    try:
                        cf_v = float(s.get("conf", 1.0)) if s.get("conf") is not None else 1.0
                        if not math.isfinite(cf_v):
                            cf_v = 1.0
                    except (TypeError, ValueError):
                        cf_v = 1.0
                    s["seed_frame_idx"] = max(0, min(len(s_frames) - 1, sf_v))
                    s["conf"] = cf_v
                    s["bbox_norm"] = bn_clean
                    s["bbox_px"] = bx_clean
                    s.setdefault("discovery_source", "override")
                    s.setdefault("hand_touched", False)
                    s_seeds.append(s)
                per_shot_seeds[sid] = s_seeds
                per_shot_det_meta.append({"shot_id": sid, "mode": "override", "selected": len(s_seeds)})
                ov_hands = _shot_caller_hands(s0, s1)
                if ov_hands:
                    ov_hd_list: list[dict[str, Any]] = []
                    for h_fi_l, boxes in ov_hands.items():
                        for raw_bn in boxes or []:
                            bn_f = _sanitize_box_norm(raw_bn)
                            if bn_f is not None:
                                ov_hd_list.append(
                                    {
                                        "seed_frame_idx": int(h_fi_l),
                                        "label": "hand",
                                        "source": "caller_override",
                                        "conf": 0.95,
                                        "bbox_norm": bn_f,
                                        "bbox_px": _norm_to_px(bn_f, h, w),
                                        "area_norm": round(_box_area(bn_f), 4),
                                    }
                                )
                    if ov_hd_list:
                        shot_hoi_by_sid[sid] = (ov_hd_list, {}, {"backend": "caller_override", "hands": len(ov_hd_list), "poses": 0})
                continue

            # Forward flow F_{k -> k+1} is stamped on frame `k`: include strictly `s0 <= gfi < s1`!
            s_flow: list[dict[str, Any]] = []
            for fp in flow_frame_proposals or []:
                gfi = int(fp.get("frame_idx", -1))
                if s0 <= gfi < s1:
                    remapped = dict(fp)
                    remapped["frame_idx"] = gfi - s0
                    s_flow.append(remapped)

            s_hands = _shot_caller_hands(s0, s1)
            s_depth_maps = {gfi - s0: dm for gfi, dm in global_depth_maps.items() if s0 <= gfi <= s1}
            is_last_shot = idx_sh == (n_shots - 1)
            hoi_capture: dict[str, Any] = {}
            defer_capture: dict[str, Any] | None = {} if defer_sam2_multi else None
            s_seeds, s_meta = discover_shot_entities(
                s_frames,
                prompts=prompts,
                shot_flow_proposals=s_flow,
                hand_boxes_by_frame=s_hands,
                max_entities=max_entities,
                conf_thresh=conf_thresh,
                use_gpu=use_gpu,
                host=mh,
                unload_yoloe_after=is_last_shot,
                precomputed_hands_poses=precomp_hoi_by_shot.get(sid),
                precomputed_depth_maps=(s_depth_maps, depth_meta_top),
                hoi_out=hoi_capture,
                defer_sam2_out=defer_capture,
                multi_shot_clutter_guard=(n_shots >= 3),
            )
            if s_hands and not hoi_capture.get("hands"):
                ov_hd_list_exp: list[dict[str, Any]] = []
                for h_fi_l, boxes in s_hands.items():
                    if not (0 <= int(h_fi_l) < len(s_frames)):
                        continue
                    for raw_bn in boxes or []:
                        bn_f = _sanitize_box_norm(raw_bn)
                        if bn_f is not None:
                            ov_hd_list_exp.append(
                                {
                                    "seed_frame_idx": int(h_fi_l),
                                    "label": "hand",
                                    "source": "caller_override",
                                    "conf": 0.95,
                                    "bbox_norm": bn_f,
                                    "bbox_px": _norm_to_px(bn_f, h, w),
                                    "area_norm": round(_box_area(bn_f), 4),
                                }
                            )
                if ov_hd_list_exp:
                    hoi_capture["hands"] = ov_hd_list_exp
                    if not hoi_capture.get("hoi_meta"):
                        hoi_capture["hoi_meta"] = {
                            "backend": "caller_override",
                            "hands": len(ov_hd_list_exp),
                            "poses": len(hoi_capture.get("poses_by_frame") or {}),
                        }
            if hoi_capture.get("hands") or hoi_capture.get("poses_by_frame"):
                shot_hoi_by_sid[sid] = (
                    hoi_capture.get("hands") or [],
                    hoi_capture.get("poses_by_frame") or {},
                    hoi_capture.get("hoi_meta") or {},
                    hoi_capture.get("scene_masks_by_frame") or {},
                )
            if defer_capture and defer_capture.get("unmatched_hands"):
                deferred_sam2_by_shot[sid] = defer_capture
            per_shot_seeds[sid] = s_seeds
            s_meta["shot_id"] = sid
            per_shot_det_meta.append(s_meta)
            if not global_depth_maps:
                _record_det_vram("p2_depth_anything_v2", (s_meta.get("depth_meta") or {}).get("vram_telemetry"))
            _record_det_vram("p2_yoloe_detect", (s_meta.get("yoloe_meta") or {}).get("vram_telemetry"))
            if sid not in precomp_hoi_by_shot:
                _record_det_vram("p2_yolo_pose_hoi", (s_meta.get("hoi_meta") or {}).get("vram_telemetry"))
            _record_det_vram("p2_sam2_grid_fallback", (s_meta.get("sam2_grid_fallback") or {}).get("vram_telemetry"))
            _record_det_vram("p2_sam2_hoi_rescue", s_meta.get("hoi_rescue_vram_telemetry"))
    finally:
        if use_gpu and n_shots >= 2:
            mh.unload()

    # Step 1c: Single batched SAM 2.1 HOI rescue + deferred zero-seed grid fallback (ZERO model thrashing!)
    det_meta_by_sid = {int(m["shot_id"]): m for m in per_shot_det_meta if "shot_id" in m}
    need_grid_check = bool(defer_sam2_multi and use_gpu and (not explicit))
    if deferred_sam2_by_shot or need_grid_check:
        sam2_img_kept_warm = False
        try:
            if deferred_sam2_by_shot:
                global_unmatched: list[dict[str, Any]] = []
                global_p_masks: dict[int, np.ndarray] = {}
                global_e_masks: dict[int, np.ndarray] = {}
                fi_to_sid_s0: dict[int, tuple[int, int]] = {}
                for sid, dcap in deferred_sam2_by_shot.items():
                    sh_d = shot_by_id[sid]
                    s0 = int(sh_d["start_idx"])
                    for hd in dcap.get("unmatched_hands") or []:
                        g_hd = dict(hd)
                        g_fi = s0 + int(hd["seed_frame_idx"])
                        g_hd["seed_frame_idx"] = g_fi
                        global_unmatched.append(g_hd)
                        fi_to_sid_s0[g_fi] = (sid, s0)
                    for l_fi, pm in (dcap.get("person_masks_by_frame") or {}).items():
                        global_p_masks[s0 + int(l_fi)] = pm
                    for l_fi, em in (dcap.get("existing_masks_by_frame") or {}).items():
                        global_e_masks[s0 + int(l_fi)] = em
                has_empty_shots_pre = need_grid_check and any(
                    (not per_shot_seeds.get(int(sh["shot_id"]))) and (_match_override_for_shot(sh) is None)
                    for sh in shot_ranges
                )
                sam2_img_kept_warm = has_empty_shots_pre
                sam_rescued_all, sam_res_meta = rescue_held_objects_sam2_batch(
                    norm_frames,
                    global_unmatched,
                    person_masks_by_frame=global_p_masks,
                    existing_masks_by_frame=global_e_masks,
                    depth_maps_by_frame=global_depth_maps,
                    shot_ids_by_frame=shot_ids_by_frame,
                    unload_after=(not has_empty_shots_pre),
                    host=mh,
                )
                _record_det_vram("p2_sam2_hoi_rescue", sam_res_meta.get("vram_telemetry"))
                if sam_res_meta.get("vram_telemetry"):
                    for sid_d in deferred_sam2_by_shot.keys():
                        dm_d = det_meta_by_sid.get(sid_d)
                        if dm_d is not None and not dm_d.get("hoi_rescue_vram_telemetry"):
                            dm_d["hoi_rescue_vram_telemetry"] = sam_res_meta["vram_telemetry"]
                modified_sids: set[int] = set()
                for ro in sam_rescued_all:
                    g_fi = int(ro["seed_frame_idx"])
                    if g_fi not in fi_to_sid_s0:
                        continue
                    sid, s0 = fi_to_sid_s0[g_fi]
                    ro_clean = dict(ro)
                    l_fi_ro = g_fi - s0
                    ro_clean["seed_frame_idx"] = l_fi_ro
                    ro_clean["hand_contact_frame_idx"] = l_fi_ro
                    ro_clean.pop("_mask", None)
                    cur_seeds = per_shot_seeds.get(sid) or []
                    is_dup_s = any(
                        abs(int(s.get("seed_frame_idx", 0)) - l_fi_ro) <= 6
                        and _box_iou(ro_clean["bbox_norm"], s["bbox_norm"]) >= 0.45
                        for s in cur_seeds
                    )
                    if not is_dup_s:
                        if len(cur_seeds) < int(max_entities):
                            # Place after existing verified semantic hand seeds, ahead of non-hand seeds
                            insert_at = 0
                            while insert_at < len(cur_seeds) and cur_seeds[insert_at].get("hand_touched"):
                                insert_at += 1
                            cur_seeds.insert(insert_at, ro_clean)
                            modified_sids.add(sid)
                        else:
                            non_hand_idxs = [i for i, s in enumerate(cur_seeds) if not s.get("hand_touched")]
                            if non_hand_idxs:
                                cur_seeds[non_hand_idxs[-1]] = ro_clean
                                modified_sids.add(sid)
                        per_shot_seeds[sid] = cur_seeds
                for sid_m in modified_sids:
                    dm = det_meta_by_sid.get(sid_m)
                    if dm is not None:
                        c_s = per_shot_seeds.get(sid_m) or []
                        dm["selected"] = len(c_s)
                        dm["hand_interacted_seeds"] = sum(1 for s in c_s if s.get("hand_touched"))

            # Deferred multi-shot zero-seed SAM 2.1 point-grid fallback (runs AFTER HOI rescue, reusing warm Sam2Model!)
            if need_grid_check:
                empty_sids = [
                    int(sh["shot_id"])
                    for sh in shot_ranges
                    if not per_shot_seeds.get(int(sh["shot_id"]))
                    and _match_override_for_shot(sh) is None
                ]
                for ei, esid in enumerate(empty_sids):
                    sh_e = shot_by_id[esid]
                    e_s0 = int(sh_e["start_idx"])
                    is_last_e = ei == len(empty_sids) - 1
                    g_seeds, g_meta = discover_sam2_grid_seeds(
                        norm_frames[e_s0],
                        seed_frame_idx=0,
                        grid_n=6,
                        max_seeds=min(3, int(max_entities)),
                        unload_after=is_last_e,
                        host=mh,
                    )
                    sam2_img_kept_warm = not is_last_e
                    _record_det_vram("p2_sam2_grid_fallback", g_meta.get("vram_telemetry"))
                    if g_seeds:
                        per_shot_seeds[esid] = g_seeds[: int(max_entities)]
                        dm = det_meta_by_sid.get(esid)
                        if dm is not None:
                            dm["selected"] = len(per_shot_seeds[esid])
                            dm["sam2_grid_fallback"] = g_meta
        finally:
            if sam2_img_kept_warm:
                mh.unload()

    merged_det_vram = _merge_peak_vram(det_vram_reports)
    stage_vram_summary = {k: _merge_peak_vram(v) for k, v in stage_vram_by_name.items() if v}

    det_backends_seen = list(
        dict.fromkeys(
            str(m.get("detector_backend") or (m.get("yoloe_meta") or {}).get("backend") or "")
            for m in per_shot_det_meta
            if m.get("detector_backend") or (m.get("yoloe_meta") or {}).get("backend")
        )
    )
    detector_backend_top = "+".join(det_backends_seen) if det_backends_seen else "none"
    hoi_backends_seen = list(
        dict.fromkeys(
            str((m.get("hoi_meta") or {}).get("backend") or "")
            for m in per_shot_det_meta
            if (m.get("hoi_meta") or {}).get("backend") and (m.get("hoi_meta") or {}).get("backend") != "none"
        )
    )
    hoi_backend_top = "+".join(hoi_backends_seen) if hoi_backends_seen else "none"

    if not any(per_shot_seeds.values()):
        no_ent_ret: dict[str, Any] = {
            "backend": "no_entities_discovered",
            "detector_backend": detector_backend_top,
            "hoi_backend": hoi_backend_top,
            "depth_backend": depth_backend_top,
            "shot_backends": {},
            "discovery_mode": discovery_mode,
            "reid_backend": "none",
            "entity_count": 0,
            "entities": [],
            "shot_count": n_shots,
            "total_occlusion_reentries": 0,
            "cross_cut_reid_count": 0,
            "hand_interacted_count": 0,
            "auto_discovered_count": 0,
            "overlay_path": None,
            "detection_meta": {
                "mode": discovery_mode,
                "detector_backend": detector_backend_top,
                "hoi_backend": hoi_backend_top,
                "depth_backend": depth_backend_top,
                "shots": per_shot_det_meta,
                "vram_telemetry": merged_det_vram,
                "stage_vram_telemetry": stage_vram_summary,
            },
            "reid_vram_telemetry": {},
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "vram_telemetry": {},
        }
        if return_masks:
            no_ent_ret["masks_by_frame"] = {fi: {} for fi in range(t_len)}
        return no_ent_ret

    # Step 2: Run SAM 2.1 propagation per shot (keep SAM 2.1 warm across shots, unload ONCE after last shot!)
    # Pre-SAM2 Micro-Cut Seed Budget on >=3-shot prompt-free/hybrid clips: caps non-HOI seeds by shot length
    # (`shot_len <= 3` -> 2, `4..6` -> 3, `>=7` -> min(max_entities, 4)) while ALWAYS protecting:
    # (a) all `hand_touched` HOI seeds, (b) explicit user prompt labels in `hybrid_auto`,
    # (c) hand-proximate non-person seeds (`edge_dist <= 0.22`) when unattached hands exist in `shot_hoi_by_sid`,
    # and (d) specific labels recurring across >=2 distinct shots (`cross_shot_labels`, preserving `A -> B -> A` Re-ID!).
    if n_shots >= 3 and discovery_mode != "explicit_prompt" and seed_overrides_by_shot is None:
        max_e_cap = max(1, int(max_entities))
        explicit_lbls_b: set[str] = (
            {p.strip().lower() for p in parse_entity_prompts(prompts) if p.strip()}
            if discovery_mode == "hybrid_auto"
            else set()
        )
        shots_by_specific_lbl: dict[str, set[int]] = {}
        for sid_c, seeds_c in per_shot_seeds.items():
            for sc in seeds_c or []:
                lbl_c = str(sc.get("label") or "").strip().lower()
                if lbl_c and lbl_c not in GENERIC_ENTITY_LABELS:
                    shots_by_specific_lbl.setdefault(lbl_c, set()).add(int(sid_c))
        cross_shot_labels: set[str] = {
            lbl_c for lbl_c, sids_c in shots_by_specific_lbl.items() if len(sids_c) >= 2
        }

        for sh_b in shot_ranges:
            sid_b = int(sh_b["shot_id"])
            cur_s_b = per_shot_seeds.get(sid_b) or []
            if not cur_s_b:
                continue
            sh_len_b = max(1, int(sh_b["end_idx"]) - int(sh_b["start_idx"]) + 1)
            shot_cap_b = 2 if sh_len_b <= 3 else (3 if sh_len_b <= 6 else min(max_e_cap, 4))
            if len(cur_s_b) <= shot_cap_b:
                continue
            hoi_s_b = [s for s in cur_s_b if s.get("hand_touched")][:max_e_cap]
            other_s_b = [s for s in cur_s_b if not s.get("hand_touched")]

            sh_hoi_tup_b = shot_hoi_by_sid.get(sid_b)
            sh_hand_boxes_b: list[list[float]] = []
            if sh_hoi_tup_b and len(sh_hoi_tup_b) >= 1:
                for hd_b in sh_hoi_tup_b[0] or []:
                    if isinstance(hd_b, dict):
                        hd_bn = _sanitize_box_norm(hd_b.get("bbox_norm"))
                        if hd_bn is not None:
                            sh_hand_boxes_b.append(hd_bn)
            has_unattached_hands_b = False
            if sh_hand_boxes_b:
                hoi_boxes_b = [
                    bn_h
                    for hs in hoi_s_b
                    for bn_h in [_sanitize_box_norm(hs.get("bbox_norm"))]
                    if bn_h is not None
                ]
                has_unattached_hands_b = any(
                    not any(_box_edge_distance(bn_h, hd_bn) <= 0.12 for bn_h in hoi_boxes_b)
                    for hd_bn in sh_hand_boxes_b
                )

            protected_s_b: list[dict[str, Any]] = list(hoi_s_b)
            after_explicit_b: list[dict[str, Any]] = []
            for s in other_s_b:
                lbl_s = str(s.get("label") or "").strip().lower()
                if explicit_lbls_b and lbl_s in explicit_lbls_b and len(protected_s_b) < max_e_cap:
                    protected_s_b.append(s)
                else:
                    after_explicit_b.append(s)

            remaining_other_b: list[dict[str, Any]] = []
            person_nouns_b = {"person", "man", "woman", "boy", "girl", "human", "child", "people"}
            for s in after_explicit_b:
                lbl_s = str(s.get("label") or "").strip().lower()
                is_hand_near = False
                if (
                    has_unattached_hands_b
                    and not s.get("is_person")
                    and lbl_s not in person_nouns_b
                    and len(protected_s_b) < max_e_cap
                ):
                    s_bn = _sanitize_box_norm(s.get("bbox_norm"))
                    if s_bn is not None:
                        is_hand_near = any(_box_edge_distance(s_bn, hd_bn) <= 0.22 for hd_bn in sh_hand_boxes_b)
                if is_hand_near:
                    protected_s_b.append(s)
                else:
                    remaining_other_b.append(s)

            remaining_other_b.sort(
                key=lambda s: 0 if (str(s.get("label") or "").strip().lower() in cross_shot_labels) else 1
            )
            rem_b = max(0, shot_cap_b - len(protected_s_b))
            keep_ids_b = {id(s) for s in protected_s_b} | {id(s) for s in remaining_other_b[:rem_b]}
            capped_b = [s for s in cur_s_b if id(s) in keep_ids_b]
            per_shot_seeds[sid_b] = capped_b
            dm_b = det_meta_by_sid.get(sid_b)
            if dm_b is not None:
                dm_b["pre_sam2_budget_capped_from"] = len(cur_s_b)
                dm_b["selected"] = len(capped_b)

    # Assign deterministic contiguous shot-local `obj_id = 1..K` so `seed_by_local_oid` NEVER swaps metadata!
    shot_prop_results: dict[int, dict[str, Any]] = {}
    shot_seed_maps: dict[int, dict[int, dict[str, Any]]] = {}
    sam_vram_reports: list[dict[str, Any]] = []
    shot_backends: dict[int, str] = {}
    try:
        active_sids = [int(sh["shot_id"]) for sh in shot_ranges if per_shot_seeds.get(int(sh["shot_id"]))]
        for sh in shot_ranges:
            sid = int(sh["shot_id"])
            raw_seeds = per_shot_seeds.get(sid) or []
            if not raw_seeds:
                continue
            s0, s1 = int(sh["start_idx"]), int(sh["end_idx"])
            s_frames = norm_frames[s0 : s1 + 1]
            s_ts = timestamps[s0 : s1 + 1]
            is_last_active = sid == active_sids[-1]

            local_seeds: list[dict[str, Any]] = []
            seed_map: dict[int, dict[str, Any]] = {}
            for local_oid, orig_seed in enumerate(raw_seeds, start=1):
                s_copy = dict(orig_seed)
                s_copy["obj_id"] = local_oid
                s_copy["_orig_discovery_source"] = str(orig_seed.get("discovery_source") or "")
                local_seeds.append(s_copy)
                seed_map[local_oid] = s_copy
            shot_seed_maps[sid] = seed_map

            prop = propagate_entities_sam2(
                s_frames,
                s_ts,
                local_seeds,
                use_gpu=use_gpu,
                host=mh,
                overlay_path=None,
                return_masks=True,
                unload_after=is_last_active,
            )
            active_prop_oids = {int(e["obj_id"]) for e in (prop.get("entities") or [])}
            for k_oid in list(seed_map.keys()):
                if k_oid not in active_prop_oids:
                    seed_map.pop(k_oid, None)
            _deduplicate_shot_propagated_tracks(prop, seed_map)

            # Post-SAM2 multi-frame pixel-mask HOI, backdrop-slab & 3D kinematic verification (<2 ms CPU):
            # Runs uniformly for auto/hybrid AND caller `hand_boxes_by_frame` (including CPU tests!);
            # Pass 1 ALWAYS runs when poses exist (even if 0 hands!), correcting `is_person` & clearing false HOI.
            sh_hoi_tup = shot_hoi_by_sid.get(sid)
            if sh_hoi_tup is not None:
                sh_hands, sh_poses_bf, _ = sh_hoi_tup[:3]
                sh_scene_masks = sh_hoi_tup[3] if len(sh_hoi_tup) >= 4 else {}
                s_masks_prop = prop.get("masks_by_frame") or {}
                if s_masks_prop and (sh_hands or sh_poses_bf):
                    sh_h, sh_w = s_frames[0].shape[:2]
                    diag_sh = math.hypot(sh_h, sh_w)
                    n_pw_raw_anchors = len(
                        {
                            int(hd.get("seed_frame_idx", -1))
                            for hd in sh_hands
                            if str(hd.get("source") or "") == "pose_wrist"
                            and 0 <= int(hd.get("seed_frame_idx", -1)) < len(s_frames)
                        }
                    )
                    min_pose_cf_post = 0.45 if n_pw_raw_anchors <= 1 else 0.60
                    valid_h_masks: list[tuple[int, dict[str, Any], np.ndarray, np.ndarray, int, bool]] = []
                    for hd in sh_hands:
                        try:
                            h_fi = int(hd.get("seed_frame_idx", -1))
                        except (TypeError, ValueError):
                            continue
                        if not (0 <= h_fi < len(s_frames)):
                            continue
                        h_src = str(hd.get("source") or "detector")
                        is_pw = h_src == "pose_wrist"
                        if is_pw:
                            try:
                                w_cf_v = float(hd.get("conf", 0.0))
                                p_cf_v = float(hd.get("pose_conf", 1.0))
                            except (TypeError, ValueError):
                                continue
                            if (not math.isfinite(w_cf_v)) or w_cf_v < 0.65 or (not math.isfinite(p_cf_v)) or p_cf_v < min_pose_cf_post:
                                continue
                        hc = _build_hand_contact_mask(hd, sh_h, sh_w, dilate_px=2)
                        hcon = _build_hand_contact_mask(
                            hd, sh_h, sh_w, dilate_px=(max(8, int(round(0.014 * diag_sh))) if is_pw else None)
                        )
                        valid_h_masks.append((h_fi, hd, hc, hcon, max(1, int(hc.sum())), is_pw))

                    def _clear_hoi_flags(sd_x: dict[str, Any]) -> None:
                        sd_x["hand_touched"] = False
                        sd_x.pop("hand_contact_source", None)
                        sd_x.pop("hand_contact_frame_idx", None)
                        sd_x.pop("hand_contact_frames", None)
                        sd_x.pop("hand_contact_has_mp", None)
                        sd_x.pop("hoi_score", None)
                        sd_x.pop("hand_score", None)
                        sd_x["discovery_source"] = str(sd_x.get("discovery_source") or "").replace("+hand_interaction", "")

                    ent_by_loid: dict[int, dict[str, Any]] = {}
                    blocked_oids: set[int] = set()
                    # Per-entity cached trajectory stats (centroid + bbox per visible frame) for Pass 1b & Pass 3
                    ent_centroids: dict[int, dict[int, tuple[float, float]]] = {}
                    ent_bboxes: dict[int, dict[int, list[float]]] = {}

                    for ent_p in prop.get("entities") or []:
                        l_oid = int(ent_p["obj_id"])
                        ent_by_loid[l_oid] = ent_p
                        sd_p = seed_map.get(l_oid)
                        if sd_p is None:
                            continue
                        lbl_p = str(ent_p.get("label") or sd_p.get("label") or "").strip().lower()
                        hc_src_p = str(sd_p.get("hand_contact_source") or "")
                        is_protected_hoi = hc_src_p == "caller_override" or str(sd_p.get("discovery_source") or "") == "hand_contact_sam2"

                        # Compute per-frame mask geometry & centroids ONCE per entity
                        areas_all: list[float] = []
                        n_bs3 = 0
                        n_bs2_10 = 0
                        n_wide_strip = 0
                        c_map: dict[int, tuple[float, float]] = {}
                        b_map: dict[int, list[float]] = {}
                        for fi_m, f_dict in s_masks_prop.items():
                            pm_f = f_dict.get(l_oid)
                            if pm_f is None or not isinstance(pm_f, np.ndarray) or not pm_f.any():
                                continue
                            if pm_f.shape != (sh_h, sh_w):
                                pm_f = cv2.resize(pm_f.astype(np.uint8), (sh_w, sh_h), interpolation=cv2.INTER_NEAREST) > 0
                            ys_f, xs_f = np.where(pm_f)
                            if ys_f.size == 0:
                                continue
                            a_f = float(ys_f.size) / float(max(1, sh_h * sh_w))
                            bn_f = [
                                float(xs_f.min()) / sh_w,
                                float(ys_f.min()) / sh_h,
                                float(xs_f.max() + 1) / sh_w,
                                float(ys_f.max() + 1) / sh_h,
                            ]
                            c_map[int(fi_m)] = (float(xs_f.mean()) / sh_w, float(ys_f.mean()) / sh_h)
                            b_map[int(fi_m)] = bn_f
                            areas_all.append(a_f)
                            bs_f = int(bn_f[0] <= 0.03) + int(bn_f[1] <= 0.03) + int(bn_f[2] >= 0.97) + int(bn_f[3] >= 0.97)
                            bw_f = bn_f[2] - bn_f[0]
                            bh_f = bn_f[3] - bn_f[1]
                            if bs_f >= 3:
                                n_bs3 += 1
                            if bs_f >= 2 and a_f >= 0.10:
                                n_bs2_10 += 1
                            if bs_f >= 1 and bw_f >= 0.72 and bh_f >= 0.28 and a_f >= 0.14:
                                n_wide_strip += 1
                        ent_centroids[l_oid] = c_map
                        ent_bboxes[l_oid] = b_map

                        # Pass 1: Bidirectional area-weighted pose-anchor vote for `is_person` BEFORE area skip:
                        # Prevents a ridden/held object (motorcycle/bicycle/horse) from being falsely flipped to
                        # `is_person=True` on a single tiny distant frame (`1.4%`) AND reverses single-frame false
                        # `is_person=True` seed tags when larger/multi-anchor frames prove it is NOT a person!
                        lbl_is_person_word = is_candidate_person({"label": lbl_p}, None)
                        if (not lbl_is_person_word) and sh_poses_bf:
                            person_area_sum = 0.0
                            non_person_area_sum = 0.0
                            for p_fi, p_list in sh_poses_bf.items():
                                if not p_list:
                                    continue
                                pm_pf = (s_masks_prop.get(p_fi) or {}).get(l_oid)
                                if pm_pf is None or not isinstance(pm_pf, np.ndarray) or not pm_pf.any():
                                    continue
                                if pm_pf.shape != (sh_h, sh_w):
                                    pm_pf = cv2.resize(pm_pf.astype(np.uint8), (sh_w, sh_h), interpolation=cv2.INTER_NEAREST) > 0
                                bn_pf = b_map.get(int(p_fi))
                                if bn_pf is None:
                                    ys_pp, xs_pp = np.where(pm_pf)
                                    bn_pf = [float(xs_pp.min()) / sh_w, float(ys_pp.min()) / sh_h, float(xs_pp.max() + 1) / sh_w, float(ys_pp.max() + 1) / sh_h]
                                area_pf = float(pm_pf.mean())
                                if is_candidate_person({"label": lbl_p, "bbox_norm": bn_pf, "_mask": pm_pf}, p_list, frame_hw=(sh_h, sh_w)):
                                    person_area_sum += area_pf
                                else:
                                    non_person_area_sum += area_pf
                            if (person_area_sum + non_person_area_sum) > 0.0:
                                if person_area_sum >= non_person_area_sum:
                                    sd_p["is_person"] = True
                                    if sd_p.get("hand_touched"):
                                        _clear_hoi_flags(sd_p)
                                else:
                                    sd_p["is_person"] = False

                        # Pass 1b: Global multi-frame backdrop/wall/ground slab guard + scene-parallax/transient `moving_object` guard.
                        # Runs on ALL auto tracks (including Pre-SAM2 `hand_touched` tracks whose SAM2 mask bled into a backdrop!)
                        vis_ratio_p = float(ent_p.get("visible_frames") or 0) / float(max(1, len(s_frames)))
                        is_scene_parallax_mo = False
                        if lbl_p in ("moving_object", "depth_foreground_object") and sh_scene_masks:
                            scene_ovs: list[float] = []
                            for sc_fi, sc_m in sh_scene_masks.items():
                                pm_sc = (s_masks_prop.get(int(sc_fi)) or {}).get(l_oid)
                                if pm_sc is None or not isinstance(pm_sc, np.ndarray) or not pm_sc.any():
                                    continue
                                if pm_sc.shape != (sh_h, sh_w):
                                    pm_sc = cv2.resize(pm_sc.astype(np.uint8), (sh_w, sh_h), interpolation=cv2.INTER_NEAREST) > 0
                                sc_hw = (cv2.resize(sc_m.astype(np.uint8), (sh_w, sh_h), interpolation=cv2.INTER_NEAREST) > 0) if sc_m.shape != (sh_h, sh_w) else sc_m
                                scene_ovs.append(float(np.logical_and(pm_sc, sc_hw).sum()) / float(max(1, int(pm_sc.sum()))))
                            if scene_ovs and float(np.mean(scene_ovs)) >= 0.45:
                                is_scene_parallax_mo = True

                        n_vis_a = max(1, len(areas_all))
                        med_area_a = float(np.median(areas_all)) if areas_all else 0.0
                        is_backdrop_slab = (not is_protected_hoi) and bool(areas_all) and (
                            med_area_a > 0.34
                            or (n_bs3 / float(n_vis_a)) >= 0.50
                            or (n_bs2_10 / float(n_vis_a)) >= 0.55
                            or (n_wide_strip / float(n_vis_a)) >= 0.55
                        )
                        if is_backdrop_slab or is_scene_parallax_mo or sd_p.get("is_person") or lbl_p == "hand" or is_candidate_wear_or_anatomy({"label": lbl_p}):
                            blocked_oids.add(l_oid)
                            if sd_p.get("hand_touched") and not is_protected_hoi:
                                _clear_hoi_flags(sd_p)
                        elif (
                            sd_p.get("hand_touched")
                            and lbl_p in ("moving_object", "depth_foreground_object")
                            and hc_src_p == "pose_wrist"
                            and vis_ratio_p < 0.30
                        ):
                            _clear_hoi_flags(sd_p)

                    # Pass 2: Post-SAM2 per-hand pixel contact, 3D depth-layer & occlusion disambiguation across all anchor hands
                    if valid_h_masks:
                        sh_person_masks_bf: dict[int, np.ndarray] = {}
                        person_loids = [oid_k for oid_k, sd_k in seed_map.items() if sd_k.get("is_person")]
                        if person_loids:
                            for fi_pm, f_dict_pm in s_masks_prop.items():
                                u_pm: np.ndarray | None = None
                                for p_oid in person_loids:
                                    m_p = f_dict_pm.get(p_oid)
                                    if m_p is None or not isinstance(m_p, np.ndarray) or not m_p.any():
                                        continue
                                    m_p_hw = (
                                        cv2.resize(m_p.astype(np.uint8), (sh_w, sh_h), interpolation=cv2.INTER_NEAREST) > 0
                                        if m_p.shape != (sh_h, sh_w)
                                        else (m_p > 0)
                                    )
                                    u_pm = m_p_hw.copy() if u_pm is None else np.logical_or(u_pm, m_p_hw)
                                if u_pm is not None:
                                    sh_person_masks_bf[int(fi_pm)] = u_pm

                        n_pw_frames_post = len({h_fi for h_fi, _, _, _, _, is_pw in valid_h_masks if is_pw})
                        pw_large_hits_by_oid: dict[int, list[tuple[int, str]]] = {}
                        touched_frames_by_oid: dict[int, set[int]] = {}
                        touched_mp_by_oid: dict[int, bool] = {}
                        touch_events_by_oid: dict[int, list[tuple[int, dict[str, Any]]]] = {}
                        competition_suppressed_oids: set[int] = set()
                        depth_rejected_oids: set[int] = set()

                        for h_fi, hd, hc, hcon, hc_area, is_pw in valid_h_masks:
                            h_src_cur = str(hd.get("source") or "detector")
                            d_post = global_depth_maps.get(s0 + h_fi)
                            per_hand_hits: list[tuple[int, int, int, bool, bool, bool]] = []
                            for l_oid, ent_p in ent_by_loid.items():
                                if l_oid in blocked_oids:
                                    continue
                                sd_p = seed_map.get(l_oid)
                                if sd_p is None:
                                    continue
                                lbl_p = str(ent_p.get("label") or sd_p.get("label") or "").strip().lower()
                                c_conf_p = float(ent_p.get("seed_conf", sd_p.get("conf", 0.5)))
                                c_mot_p = float(sd_p.get("motion_px") or 0.0)
                                if lbl_p not in GENERIC_ENTITY_LABELS and c_conf_p < 0.32:
                                    continue
                                pm_fi = (s_masks_prop.get(h_fi) or {}).get(l_oid)
                                if pm_fi is None or not isinstance(pm_fi, np.ndarray) or not pm_fi.any():
                                    continue
                                if pm_fi.shape != (sh_h, sh_w):
                                    pm_fi = cv2.resize(pm_fi.astype(np.uint8), (sh_w, sh_h), interpolation=cv2.INTER_NEAREST) > 0
                                m_area_px = max(1, int(pm_fi.sum()))
                                m_area_n = m_area_px / float(max(1, sh_h * sh_w))
                                bn_fi = ent_bboxes.get(l_oid, {}).get(h_fi)
                                if bn_fi is None:
                                    ys_p, xs_p = np.where(pm_fi)
                                    bn_fi = [float(xs_p.min()) / sh_w, float(ys_p.min()) / sh_h, float(xs_p.max() + 1) / sh_w, float(ys_p.max() + 1) / sh_h]
                                bs_fi = int(bn_fi[0] <= 0.02) + int(bn_fi[1] <= 0.02) + int(bn_fi[2] >= 0.98) + int(bn_fi[3] >= 0.98)
                                max_area_fi = 0.34 if bs_fi <= 1 else 0.28
                                if m_area_n > max_area_fi or bs_fi >= 3 or (bs_fi >= 2 and m_area_n >= 0.10):
                                    continue
                                # Bounded hand-self rejection (preserves tiny held objects < 0.30*h_core)
                                core_ov = int(np.logical_and(pm_fi, hc).sum())
                                if core_ov / float(m_area_px) >= 0.70 and (0.30 * hc_area <= m_area_px <= 1.8 * hc_area):
                                    continue
                                ov_px = int(np.logical_and(pm_fi, hcon).sum())
                                if ov_px < max(6, int(0.00005 * sh_h * sh_w)):
                                    continue

                                is_coplanar_p = False
                                if h_src_cur != "caller_override" and d_post is not None:
                                    ev_d_post = evaluate_hoi_depth_consistency(
                                        d_post,
                                        hc,
                                        pm_fi,
                                        contact_zone_mask=hcon,
                                        person_mask=sh_person_masks_bf.get(h_fi),
                                        hand_is_coarse_box=not bool(hd.get("landmarks_px")),
                                    )
                                    if ev_d_post["available"] and not ev_d_post["plausible"]:
                                        depth_rejected_oids.add(l_oid)
                                        continue
                                    is_coplanar_p = bool(ev_d_post.get("is_coplanar"))

                                vis_ratio_p = float(ent_p.get("visible_frames") or 0) / float(max(1, len(s_frames)))
                                c_map_o = ent_centroids.get(l_oid) or {}
                                disp_o = 0.0
                                if len(c_map_o) >= 2:
                                    f_keys = sorted(c_map_o.keys())
                                    disp_o = math.hypot(
                                        c_map_o[f_keys[-1]][0] - c_map_o[f_keys[0]][0],
                                        c_map_o[f_keys[-1]][1] - c_map_o[f_keys[0]][1],
                                    )
                                is_dyn_p = (
                                    (c_mot_p >= 1.5)
                                    or ("motion" in str(sd_p.get("discovery_source") or ""))
                                    or (disp_o >= 0.18)
                                )

                                pw_pending_large = False
                                if is_pw:
                                    bw_fi = bn_fi[2] - bn_fi[0]
                                    bh_fi = bn_fi[3] - bn_fi[1]
                                    if (
                                        bs_fi >= 2
                                        or c_conf_p < 0.45
                                        or (c_conf_p < 0.55 and c_mot_p < 1.5)
                                        or (lbl_p in ("moving_object", "depth_foreground_object") and vis_ratio_p < 0.30)
                                    ):
                                        continue
                                    is_large_wide_p = m_area_n > 0.12 or bw_fi >= 0.50 or bh_fi >= 0.50
                                    if is_large_wide_p:
                                        if c_conf_p < 0.55:
                                            continue
                                        closeup_single_p = (
                                            n_pw_frames_post <= 1
                                            and bs_fi <= 1
                                            and c_conf_p >= 0.72
                                            and is_dyn_p
                                            and core_ov >= max(100, int(0.0007 * sh_h * sh_w))
                                        )
                                        if not closeup_single_p:
                                            pw_large_hits_by_oid.setdefault(l_oid, []).append((h_fi, h_src_cur))
                                            if len(pw_large_hits_by_oid[l_oid]) < 2:
                                                pw_pending_large = True
                                per_hand_hits.append((l_oid, core_ov, ov_px, is_dyn_p, pw_pending_large, is_coplanar_p, m_area_n))

                            # Per-hand 2D/3D occlusion disambiguation across propagated masks:
                            # When a single hand strongly grips a dynamic or co-planar foreground object (`core_ov >= 12`),
                            # suppress secondary background / larger static enclosing containers grazed behind it!
                            surviving_hits = per_hand_hits
                            if len(per_hand_hits) >= 2 and h_src_cur != "caller_override":
                                ranked_h = sorted(
                                    per_hand_hits,
                                    key=lambda x: (
                                        1 if (x[3] and x[1] >= 12) else 0,
                                        1 if (x[5] and x[1] >= 12) else 0,
                                        x[1],
                                        x[2],
                                    ),
                                    reverse=True,
                                )
                                best_h = ranked_h[0]
                                if (best_h[3] or best_h[5]) and best_h[1] >= 12:
                                    best_c_ov = max(1, best_h[1])
                                    best_o_ov = max(1, best_h[2])
                                    best_is_dyn_p = bool(best_h[3])
                                    best_area_p = float(best_h[6])
                                    surviving_hits = []
                                    for ht in ranked_h:
                                        if ht is best_h or ht[3]:
                                            surviving_hits.append(ht)
                                            continue
                                        # Reject static enclosing container/van/shelf (`>= 2.2x` area) around a dynamic gripped object!
                                        if best_is_dyn_p and best_area_p > 0.0 and float(ht[6]) >= 2.2 * best_area_p:
                                            competition_suppressed_oids.add(ht[0])
                                            continue
                                        if (not best_is_dyn_p and ht[5]) or (
                                            ht[1] >= int(0.65 * best_c_ov) and ht[2] >= int(0.65 * best_o_ov)
                                        ):
                                            surviving_hits.append(ht)
                                        else:
                                            competition_suppressed_oids.add(ht[0])

                            for l_oid, _, _, _, pw_pending, _, _ in surviving_hits:
                                touched_frames_by_oid.setdefault(l_oid, set()).add(h_fi)
                                if "mediapipe" in h_src_cur:
                                    touched_mp_by_oid[l_oid] = True
                                touch_events_by_oid.setdefault(l_oid, []).append((h_fi, hd))
                                sd_p = seed_map.get(l_oid)
                                if sd_p is not None:
                                    if not pw_pending:
                                        hd_sc = float(hd.get("conf") or hd.get("score") or 0.75)
                                        hd_sc = min(1.0, max(0.05, hd_sc if math.isfinite(hd_sc) else 0.75))
                                        sd_p["hoi_score"] = max(float(sd_p.get("hoi_score") or 0.0), hd_sc)
                                    if (not sd_p.get("hand_touched")) and (not pw_pending):
                                        sd_p["hand_touched"] = True
                                        sd_p["hand_contact_frame_idx"] = h_fi
                                        sd_p["hand_contact_source"] = h_src_cur
                                        src_p = str(sd_p.get("discovery_source") or "yoloe_pf")
                                        if "hand" not in src_p:
                                            sd_p["discovery_source"] = f"{src_p}+hand_interaction"
                                    elif (
                                        sd_p.get("hand_touched")
                                        and h_src_cur == "caller_override"
                                        and sd_p.get("hand_contact_source") != "caller_override"
                                    ):
                                        sd_p["hand_contact_source"] = "caller_override"
                                        sd_p["hand_contact_frame_idx"] = h_fi

                        # Clear Pre-SAM2 `hand_touched` if an auto track lost per-hand competition or failed 3D depth
                        # consistency with 0 surviving touches (even `hand_contact_sam2` if depth-rejected as background wall!).
                        for l_oid in (competition_suppressed_oids | depth_rejected_oids):
                            if l_oid not in touched_frames_by_oid:
                                sd_p = seed_map.get(l_oid)
                                if sd_p is not None and sd_p.get("hand_touched"):
                                    hc_s = str(sd_p.get("hand_contact_source") or "")
                                    if hc_s == "caller_override":
                                        continue
                                    is_sam2_rescue = str(sd_p.get("discovery_source") or "") == "hand_contact_sam2"
                                    if (l_oid in depth_rejected_oids) or (not is_sam2_rescue):
                                        _clear_hoi_flags(sd_p)

                        # Pass 3: 3D Kinematic Consistency Gate (rejects 2D depth-occlusion pass-bys!)
                        hand_anchor_frames = sorted({h_fi for h_fi, _, _, _, _, _ in valid_h_masks})
                        hands_by_fi: dict[int, list[dict[str, Any]]] = {}
                        for h_fi, hd, _, _, _, _ in valid_h_masks:
                            hands_by_fi.setdefault(h_fi, []).append(hd)
                        person_oids = [
                            oid_x for oid_x, sd_x in seed_map.items() if sd_x.get("is_person") and ent_centroids.get(oid_x)
                        ]

                        for l_oid, ent_p in ent_by_loid.items():
                            sd_p = seed_map.get(l_oid)
                            if sd_p is None or not sd_p.get("hand_touched"):
                                continue
                            hc_s = str(sd_p.get("hand_contact_source") or "")
                            if hc_s == "caller_override" or str(sd_p.get("discovery_source") or "") == "hand_contact_sam2":
                                continue
                            t_frames = set(touched_frames_by_oid.get(l_oid) or []) | set(sd_p.get("hand_contact_frames") or [])
                            sd_p["hand_contact_frames"] = sorted(t_frames)
                            if touched_mp_by_oid.get(l_oid):
                                sd_p["hand_contact_has_mp"] = True

                            if len(hand_anchor_frames) >= 2 and len(t_frames) >= 1:
                                ref_fi = min(t_frames)
                                c_map_o = ent_centroids.get(l_oid) or {}
                                b_map_o = ent_bboxes.get(l_oid) or {}
                                has_mot_src = "motion" in str(sd_p.get("discovery_source") or "")

                                # 3a. Divergent person-object trajectory check (pure 3D kinematics, multi-person handoff safe!):
                                # Evaluates EVERY touching person across `evs_o` so a two-person handoff (Worker B hands box
                                # to Worker A at t=0 and walks away while Worker A carries box forward!) is NEVER falsely
                                # rejected when at least one touching person moves consistently with the object!
                                rel_drift_exceeded = False
                                evs_o = touch_events_by_oid.get(l_oid) or []
                                person_refs: list[tuple[int, list[float]]] = []
                                seen_p_refs: set[tuple[int, tuple[float, ...]]] = set()
                                for e_fi, e_hd in evs_o:
                                    e_fi_i = int(e_fi)
                                    cand_pbn = e_hd.get("person_bbox_norm")
                                    if cand_pbn is None and sh_poses_bf.get(e_fi_i):
                                        ref_hb = e_hd.get("bbox_norm") or b_map_o.get(e_fi_i)
                                        if ref_hb is not None:
                                            best_pd = min(
                                                sh_poses_bf[e_fi_i],
                                                key=lambda pd: _box_edge_distance(ref_hb, pd["bbox_norm"]),
                                            )
                                            if _box_edge_distance(ref_hb, best_pd["bbox_norm"]) <= 0.12:
                                                cand_pbn = best_pd["bbox_norm"]
                                    if cand_pbn is not None:
                                        rk = (e_fi_i, tuple(round(float(v), 3) for v in cand_pbn))
                                        if rk not in seen_p_refs:
                                            seen_p_refs.add(rk)
                                            person_refs.append((e_fi_i, list(cand_pbn)))

                                if not person_refs and sh_poses_bf.get(ref_fi):
                                    ref_hb = b_map_o.get(ref_fi)
                                    if ref_hb is not None:
                                        best_pd = min(
                                            sh_poses_bf[ref_fi],
                                            key=lambda pd: _box_edge_distance(ref_hb, pd["bbox_norm"]),
                                        )
                                        if _box_edge_distance(ref_hb, best_pd["bbox_norm"]) <= 0.12:
                                            person_refs.append((ref_fi, list(best_pd["bbox_norm"])))

                                cand_trajs: list[dict[int, tuple[float, float]]] = []
                                matched_p_oids_seen: set[int] = set()
                                for p_ref_fi, p_bn_ref in person_refs:
                                    best_p_oid = None
                                    best_p_iou = 0.0
                                    for p_oid in person_oids:
                                        p_b_at = ent_bboxes.get(p_oid, {}).get(p_ref_fi)
                                        if p_b_at is not None:
                                            iv = _box_iou(p_bn_ref, p_b_at)
                                            if iv > best_p_iou:
                                                best_p_iou = iv
                                                best_p_oid = p_oid
                                    if best_p_oid is not None and best_p_iou >= 0.30:
                                        if best_p_oid not in matched_p_oids_seen:
                                            matched_p_oids_seen.add(best_p_oid)
                                            cand_trajs.append(ent_centroids.get(best_p_oid) or {})
                                    else:
                                        p_traj_tmp: dict[int, tuple[float, float]] = {}
                                        ref_cx = 0.5 * (p_bn_ref[0] + p_bn_ref[2])
                                        ref_cy = 0.5 * (p_bn_ref[1] + p_bn_ref[3])
                                        p_traj_tmp[p_ref_fi] = (ref_cx, ref_cy)
                                        for a_fi, p_list in sh_poses_bf.items():
                                            if a_fi == p_ref_fi or not p_list:
                                                continue
                                            if len(p_list) == 1:
                                                pb = p_list[0]["bbox_norm"]
                                                p_traj_tmp[a_fi] = (0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3]))
                                            else:
                                                near_p = min(
                                                    p_list,
                                                    key=lambda pd: math.hypot(
                                                        0.5 * (pd["bbox_norm"][0] + pd["bbox_norm"][2]) - ref_cx,
                                                        0.5 * (pd["bbox_norm"][1] + pd["bbox_norm"][3]) - ref_cy,
                                                    ),
                                                )
                                                pb = near_p["bbox_norm"]
                                                if math.hypot(0.5 * (pb[0] + pb[2]) - ref_cx, 0.5 * (pb[1] + pb[3]) - ref_cy) <= 0.35:
                                                    p_traj_tmp[a_fi] = (0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3]))
                                        cand_trajs.append(p_traj_tmp)

                                med_bw_o = float(np.median([b[2] - b[0] for b in b_map_o.values()])) if b_map_o else 0.0
                                med_bh_o = float(np.median([b[3] - b[1] for b in b_map_o.values()])) if b_map_o else 0.0
                                cand_diverged_flags: list[bool] = []
                                for p_traj in cand_trajs:
                                    shared_fs = sorted(set(c_map_o.keys()) & set(p_traj.keys()))
                                    if len(shared_fs) >= 2 and (shared_fs[-1] - shared_fs[0]) >= 4:
                                        f_lo, f_hi = shared_fs[0], shared_fs[-1]
                                        dx_o = c_map_o[f_hi][0] - c_map_o[f_lo][0]
                                        dy_o = c_map_o[f_hi][1] - c_map_o[f_lo][1]
                                        dx_p = p_traj[f_hi][0] - p_traj[f_lo][0]
                                        dy_p = p_traj[f_hi][1] - p_traj[f_lo][1]
                                        rel_drift = math.hypot(dx_o - dx_p, dy_o - dy_p)
                                        disp_o_mag = math.hypot(dx_o, dy_o)
                                        disp_p_mag = math.hypot(dx_p, dy_p)
                                        dot_op = dx_o * dx_p + dy_o * dy_p
                                        cos_op = dot_op / max(1e-6, disp_o_mag * disp_p_mag)
                                        div_this = False
                                        if len(t_frames) == 1 and rel_drift >= 0.22:
                                            div_this = True
                                        elif (
                                            rel_drift >= 0.28
                                            and disp_o_mag >= 0.12
                                            and disp_p_mag >= 0.12
                                            and cos_op <= -0.35
                                        ):
                                            div_this = True
                                        elif (
                                            (not has_mot_src)
                                            and rel_drift >= 0.24
                                            and disp_o_mag >= 0.20
                                            and disp_p_mag <= 0.10
                                            and dot_op <= 0.01
                                            and (med_bw_o >= 0.50 or med_bh_o >= 0.50)
                                        ):
                                            div_this = True
                                        cand_diverged_flags.append(div_this)
                                if cand_diverged_flags and all(cand_diverged_flags):
                                    rel_drift_exceeded = True

                                # 3b. Static background abandoned / single-anchor pass-by (e.g. hands briefly cross
                                # static wall flowers/post while hands are >=18% (1-anchor) or >=32% (<=2-anchor) away elsewhere!)
                                static_passby = False
                                if (not rel_drift_exceeded) and len(hand_anchor_frames) >= 3 and len(t_frames) <= 2:
                                    f_all_o = sorted(c_map_o.keys())
                                    full_disp_o = (
                                        math.hypot(
                                            c_map_o[f_all_o[-1]][0] - c_map_o[f_all_o[0]][0],
                                            c_map_o[f_all_o[-1]][1] - c_map_o[f_all_o[0]][1],
                                        )
                                        if len(f_all_o) >= 2
                                        else 0.0
                                    )
                                    if (not has_mot_src) and full_disp_o < 0.06:
                                        other_min_dists: list[float] = []
                                        for oth_fi in hand_anchor_frames:
                                            if oth_fi in t_frames:
                                                continue
                                            ob_oth = b_map_o.get(oth_fi)
                                            h_oth = hands_by_fi.get(oth_fi) or []
                                            if ob_oth is not None and h_oth:
                                                other_min_dists.append(
                                                    min(_box_edge_distance(ob_oth, ohd["bbox_norm"]) for ohd in h_oth)
                                                )
                                        dist_thr_s = 0.18 if len(t_frames) == 1 else 0.32
                                        if other_min_dists and max(other_min_dists) >= dist_thr_s:
                                            static_passby = True

                                if rel_drift_exceeded or static_passby:
                                    _clear_hoi_flags(sd_p)

                    # Prune phantom rescue tracks whose `hand_touched` was rejected post-SAM2 (e.g. 3D depth wall
                    # rejection, backdrop bleed, person overlap, or kinematic divergence) so self-contradictory
                    # `"hand_manipulated_object"` (`hand_touched=False`) entities never leak out!
                    phantom_rescue_oids = {
                        int(l_oid_chk)
                        for l_oid_chk, sd_chk in list(seed_map.items())
                        if (not sd_chk.get("hand_touched"))
                        and (
                            str(sd_chk.get("label") or "") == "hand_manipulated_object"
                            or str(sd_chk.get("_orig_discovery_source") or sd_chk.get("discovery_source") or "")
                            in ("hand_contact_sam2", "hand_contact_local")
                        )
                    }
                    if phantom_rescue_oids:
                        prop["entities"] = [
                            e_chk
                            for e_chk in (prop.get("entities") or [])
                            if int(e_chk["obj_id"]) not in phantom_rescue_oids
                        ]
                        prop["entity_count"] = len(prop["entities"])
                        for r_oid in phantom_rescue_oids:
                            seed_map.pop(r_oid, None)
                        for f_dict_p in s_masks_prop.values():
                            for r_oid in phantom_rescue_oids:
                                f_dict_p.pop(r_oid, None)

            shot_prop_results[sid] = prop
            if prop.get("backend"):
                shot_backends[sid] = str(prop["backend"])
            if prop.get("vram_telemetry"):
                sam_vram_reports.append(prop["vram_telemetry"])
    finally:
        if use_gpu and n_shots >= 2:
            mh.unload()

    merged_sam_vram = _merge_peak_vram(sam_vram_reports)
    uniq_backends = list(dict.fromkeys(b for b in shot_backends.values() if b and b != "none"))
    if not uniq_backends:
        sam_backend = "none"
    elif len(uniq_backends) == 1:
        sam_backend = uniq_backends[0]
    else:
        sam_backend = "+".join(uniq_backends)

    # Step 3: Foreground-masked appearance extraction + Cross-Cut Hungarian Re-ID
    reid_backend = "single_shot_direct"
    reid_vram_report: dict[str, Any] = {}
    global_masks_by_frame: dict[int, dict[int, np.ndarray]] = {fi: {} for fi in range(t_len)}
    global_meta: dict[int, dict[str, Any]] = {}
    next_gid = 1

    def _cut_t_between(prev_shot_id: int, cur_shot_id: int, before_t: float) -> float:
        cur_sh = shot_by_id[int(cur_shot_id)]
        cur_s0 = int(cur_sh["start_idx"])
        t_bound = float(timestamps[cur_s0])
        t_prev_edge = float(timestamps[max(0, cur_s0 - 1)])
        lo_t = max(before_t, t_prev_edge)
        if cut_timestamps:
            in_window = [float(ct) for ct in cut_timestamps if (lo_t - 1e-3) <= float(ct) <= (t_bound + 1e-3)]
            if in_window:
                return round(max(in_window), 3)
        return round(max(before_t, t_bound), 3)

    def _extract_seed_hoi_stats(seed_d: dict[str, Any], ent_d: dict[str, Any], ht: bool) -> tuple[int, float]:
        if not ht:
            return 0, 0.0
        raw_hcf = seed_d.get("hand_contact_frames")
        if isinstance(raw_hcf, (list, tuple, set)):
            hf_cnt = len(raw_hcf)
        elif raw_hcf is not None:
            try:
                hf_cnt = int(float(raw_hcf))
            except (TypeError, ValueError):
                hf_cnt = 0
        else:
            try:
                hf_cnt = int(float(seed_d.get("hoi_frames") or 0))
            except (TypeError, ValueError):
                hf_cnt = 0
        hf_cnt = max(1, hf_cnt)

        raw_pk = (
            seed_d.get("hoi_peak_score")
            or seed_d.get("hoi_score")
            or seed_d.get("hand_score")
            or ent_d.get("seed_conf")
            or seed_d.get("conf")
            or 0.75
        )
        try:
            pk_sc = float(raw_pk)
            if not math.isfinite(pk_sc) or pk_sc <= 0.0:
                pk_sc = 0.75
        except (TypeError, ValueError):
            pk_sc = 0.75
        return hf_cnt, min(1.0, max(0.05, pk_sc))

    if n_shots <= 1:
        sh = shot_ranges[0]
        sid = int(sh["shot_id"])
        prop = shot_prop_results.get(sid) or {}
        seed_map = shot_seed_maps.get(sid) or {}
        s_masks = prop.get("masks_by_frame") or {}
        for ent_d in prop.get("entities") or []:
            if int(ent_d.get("visible_frames", 0)) < 1:
                continue
            local_oid = int(ent_d["obj_id"])
            seed_d = seed_map.get(local_oid) or {}
            gid = next_gid
            next_gid += 1
            for fi_local, f_dict in s_masks.items():
                if local_oid in f_dict:
                    global_masks_by_frame[int(sh["start_idx"]) + int(fi_local)][gid] = f_dict[local_oid]
            ht_s = bool(seed_d.get("hand_touched", False))
            seg_hf_cnt, seg_hoi_pk = _extract_seed_hoi_stats(seed_d, ent_d, ht_s)
            global_meta[gid] = {
                "label": str(ent_d.get("label") or seed_d.get("label") or f"obj_{gid}"),
                "conf": float(ent_d.get("seed_conf", seed_d.get("conf", 1.0))),
                "seed_frame_idx": int(sh["start_idx"]) + int(ent_d.get("seed_frame_idx", 0)),
                "seed_bbox_norm": ent_d.get("seed_bbox_norm"),
                "discovery_source": str(seed_d.get("discovery_source") or discovery_mode),
                "hand_touched": ht_s,
                "hand_contact_source": seed_d.get("hand_contact_source") if ht_s else None,
                "hand_contact_frame_idx": (
                    int(sh["start_idx"]) + int(seed_d["hand_contact_frame_idx"])
                    if (ht_s and seed_d.get("hand_contact_frame_idx") is not None)
                    else None
                ),
                "_hand_contact_frame_count": seg_hf_cnt,
                "_hoi_peak_score": seg_hoi_pk,
                "_hand_contact_has_mp": bool(seed_d.get("hand_contact_has_mp")) if ht_s else False,
                "shot_ids_present": [sid],
                "occlusion_events": list(ent_d.get("occlusion_events") or []),
                "cross_cut_reid_events": [],
            }
    else:
        shot_tracklets: dict[int, list[tuple[dict[str, Any], dict[str, Any], _TrackletAppearance]]] = {}
        all_crops: list[np.ndarray] = []
        all_crop_masks: list[np.ndarray | None] = []
        crop_slices: list[tuple[_TrackletAppearance, int, int]] = []

        for sh in shot_ranges:
            sid = int(sh["shot_id"])
            prop = shot_prop_results.get(sid) or {}
            seed_map = shot_seed_maps.get(sid) or {}
            s_masks = prop.get("masks_by_frame") or {}
            s_frames = norm_frames[int(sh["start_idx"]) : int(sh["end_idx"]) + 1]
            t_list: list[tuple[dict[str, Any], dict[str, Any], _TrackletAppearance]] = []
            for ent_d in prop.get("entities") or []:
                if int(ent_d.get("visible_frames", 0)) < 1:
                    continue
                local_oid = int(ent_d["obj_id"])
                seed_d = seed_map.get(local_oid) or {}
                app = _extract_tracklet_appearance(
                    s_frames,
                    s_masks,
                    shot_id=sid,
                    local_oid=local_oid,
                    label=str(ent_d.get("label") or seed_d.get("label") or "moving_object"),
                    conf=float(ent_d.get("seed_conf", seed_d.get("conf", 1.0))),
                    discovery_source=str(seed_d.get("discovery_source") or discovery_mode),
                    hand_touched=bool(seed_d.get("hand_touched", False)),
                )
                if app is None:
                    continue
                app.open_vocab_pf = bool(seed_d.get("open_vocab_pf", False))
                app.is_person = bool(seed_d.get("is_person", False)) or is_candidate_person({"label": app.label}, None)
                c_start = len(all_crops)
                all_crops.extend(app.crops_rgb)
                if len(app.crops_masks) == len(app.crops_rgb):
                    all_crop_masks.extend(app.crops_masks)
                else:
                    all_crop_masks.extend([None] * len(app.crops_rgb))
                crop_slices.append((app, c_start, len(all_crops)))
                t_list.append((ent_d, seed_d, app))
            shot_tracklets[sid] = t_list

        # Skip loading SigLIP 2 unless >= 2 shots actually have tracklets to Re-ID against each other!
        active_tracklet_shots = sum(1 for tl in shot_tracklets.values() if tl)
        siglip_used = False
        if use_gpu and all_crops and active_tracklet_shots >= 2:
            try:
                import torch

                if torch.cuda.is_available():
                    crop_embs, fg_mean_embs, fg_tok_lists, reid_vram_report = encode_siglip2_crops_with_masks(
                        all_crops,
                        all_crop_masks,
                        max_num_patches=128,
                        batch_size=16,
                        use_gpu=True,
                        host=mh,
                        unload_after=True,
                    )
                    if len(crop_embs) == len(all_crops):
                        for app, c0, c1 in crop_slices:
                            mean_e = np.mean(crop_embs[c0:c1], axis=0).astype(np.float32)
                            if np.isfinite(mean_e).all():
                                nrm = float(np.linalg.norm(mean_e))
                                app.sem_emb = (mean_e / nrm) if nrm > 1e-8 else None
                            else:
                                app.sem_emb = None
                            if len(fg_mean_embs) == len(all_crops):
                                fg_e = np.mean(fg_mean_embs[c0:c1], axis=0).astype(np.float32)
                                if np.isfinite(fg_e).all():
                                    fnrm = float(np.linalg.norm(fg_e))
                                    app.fg_sem_emb = (fg_e / fnrm) if fnrm > 1e-8 else None
                            if len(fg_tok_lists) == len(all_crops):
                                valid_toks = [t for t in fg_tok_lists[c0:c1] if t is not None and len(t) > 0 and np.isfinite(t).all()]
                                if valid_toks:
                                    cat_toks = np.concatenate(valid_toks, axis=0).astype(np.float32)
                                    if len(cat_toks) > 256:
                                        sub_idx = np.linspace(0, len(cat_toks) - 1, 256).round().astype(int)
                                        cat_toks = cat_toks[sub_idx]
                                    app.fg_patch_tokens = cat_toks
                        siglip_used = True
            except Exception as exc:
                siglip_err_msg = str(exc)
                logger.warning("SigLIP 2 crop Re-ID unavailable (%s); falling back to CPU Lab/HSV/HOG Re-ID", siglip_err_msg)
            else:
                siglip_err_msg = None
            if siglip_err_msg is not None:
                import gc

                gc.collect()
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

        if active_tracklet_shots < 2:
            reid_backend = "single_active_shot_direct"
        else:
            reid_backend = "siglip2_masked+hsv_lab_hungarian" if siglip_used else "cpu_hsv_lab_hog_hungarian"
        eff_thresh = float(reid_thresh_gpu) if siglip_used else float(reid_thresh_cpu)

        gallery_proto: dict[int, _TrackletAppearance] = {}
        gallery_last_shot: dict[int, int] = {}
        gallery_last_t: dict[int, float] = {}

        for sh in shot_ranges:
            sid = int(sh["shot_id"])
            s0 = int(sh["start_idx"])
            t_list = shot_tracklets.get(sid) or []
            if not t_list:
                continue
            prop = shot_prop_results[sid]
            s_masks = prop.get("masks_by_frame") or {}

            matched_map: dict[int, tuple[int, float, float | None, float]] = {}
            if gallery_proto:
                gids_ordered = sorted(gallery_proto.keys())
                sim_mat = np.zeros((len(gids_ordered), len(t_list)), dtype=np.float32)
                detail_mat: dict[tuple[int, int], tuple[float, float | None, float]] = {}
                for gi, gid in enumerate(gids_ordered):
                    for ti, (_, _, app_cur) in enumerate(t_list):
                        s_val, sem_c, col_s = _compute_appearance_similarity(gallery_proto[gid], app_cur)
                        # Zero out infeasible sub-threshold edges BEFORE solving bipartite assignment so two
                        # sub-threshold non-matches (e.g. 0.55 + 0.50 > 0.95 + 0.05) NEVER steal a true 0.95 match!
                        sim_mat[gi, ti] = s_val if s_val >= eff_thresh else 0.0
                        detail_mat[(gi, ti)] = (s_val, sem_c, col_s)
                for gi, ti in _solve_max_weight_bipartite(sim_mat):
                    s_val, sem_c, col_s = detail_mat[(gi, ti)]
                    if s_val >= eff_thresh:
                        matched_map[ti] = (gids_ordered[gi], s_val, sem_c, col_s)

            for ti, (ent_d, seed_d, app_cur) in enumerate(t_list):
                local_oid = app_cur.local_oid
                spans = ent_d.get("visible_spans") or []
                first_t_cur = float(spans[0][0]) if spans else float(timestamps[s0])
                last_t_cur = float(spans[-1][1]) if spans else float(timestamps[int(sh["end_idx"])])
                seg_hf_cnt, seg_hoi_pk = _extract_seed_hoi_stats(seed_d, ent_d, bool(app_cur.hand_touched))

                if ti in matched_map:
                    gid, s_val, sem_c, col_s = matched_map[ti]
                    prev_sid = gallery_last_shot[gid]
                    prev_t = gallery_last_t[gid]
                    gm = global_meta[gid]
                    gm["shot_ids_present"].append(sid)
                    if app_cur.hand_touched:
                        gm["_hand_contact_frame_count"] = int(gm.get("_hand_contact_frame_count") or 0) + seg_hf_cnt
                        gm["_hoi_peak_score"] = max(float(gm.get("_hoi_peak_score") or 0.0), seg_hoi_pk)
                        if seed_d.get("hand_contact_has_mp"):
                            gm["_hand_contact_has_mp"] = True
                        if not gm["hand_touched"]:
                            gm["hand_touched"] = True
                            if "hand" not in str(gm["discovery_source"]):
                                gm["discovery_source"] = f"{gm['discovery_source']}+hand_interaction"
                    if gm["label"].lower() in GENERIC_ENTITY_LABELS and app_cur.label.lower() not in GENERIC_ENTITY_LABELS:
                        gm["label"] = app_cur.label
                        gm["conf"] = max(gm["conf"], app_cur.conf)
                    gm["occlusion_events"].extend(list(ent_d.get("occlusion_events") or []))
                    reid_ev: dict[str, Any] = {
                        "from_shot": int(prev_sid),
                        "to_shot": int(sid),
                        "cut_t": _cut_t_between(prev_sid, sid, prev_t),
                        "before_t": round(prev_t, 3),
                        "after_t": round(first_t_cur, 3),
                        "similarity": round(float(s_val), 4),
                        "sem_sim": sem_c,
                        "color_sim": col_s,
                        "backend": reid_backend,
                    }
                    if sid - prev_sid > 1:
                        reid_ev["skipped_shots"] = list(range(prev_sid + 1, sid))
                    gm["cross_cut_reid_events"].append(reid_ev)

                    # Only EMA-update prototype on confident matches (prevents gallery poisoning by borderline matches!)
                    proto = gallery_proto[gid]
                    proto.label = gm["label"]
                    proto.conf = max(proto.conf, gm["conf"])
                    proto.open_vocab_pf = bool(proto.open_vocab_pf or app_cur.open_vocab_pf)
                    proto.is_person = bool(proto.is_person or app_cur.is_person)
                    gm["is_person"] = bool(gm.get("is_person") or app_cur.is_person)
                    gm["open_vocab_pf"] = bool(gm.get("open_vocab_pf") or app_cur.open_vocab_pf)
                    if app_cur.hand_touched and (
                        gm.get("hand_contact_source") is None
                        or (
                            seed_d.get("hand_contact_source") == "caller_override"
                            and gm.get("hand_contact_source") != "caller_override"
                        )
                    ):
                        gm["hand_contact_source"] = seed_d.get("hand_contact_source")
                        if seed_d.get("hand_contact_frame_idx") is not None:
                            gm["hand_contact_frame_idx"] = s0 + int(seed_d["hand_contact_frame_idx"])
                    if s_val >= eff_thresh + 0.06:
                        for attr_h in ("hs_hist", "ab_hist", "l_hist", "split_ab_hist", "split_l_hist", "hog_hist"):
                            merged_h = getattr(proto, attr_h) * 0.65 + getattr(app_cur, attr_h) * 0.35
                            n_h = float(np.linalg.norm(merged_h))
                            setattr(proto, attr_h, (merged_h / n_h) if n_h > 1e-8 else merged_h)
                        proto.chroma_ratio = 0.65 * proto.chroma_ratio + 0.35 * app_cur.chroma_ratio
                        proto.mean_l_norm = 0.65 * proto.mean_l_norm + 0.35 * app_cur.mean_l_norm
                        proto.mean_area_pct = 0.65 * proto.mean_area_pct + 0.35 * app_cur.mean_area_pct
                        if proto.sem_emb is not None and app_cur.sem_emb is not None:
                            comb = proto.sem_emb * 0.65 + app_cur.sem_emb * 0.35
                            n_sem = float(np.linalg.norm(comb))
                            proto.sem_emb = (comb / n_sem) if n_sem > 1e-8 else comb
                        if proto.fg_sem_emb is not None and app_cur.fg_sem_emb is not None:
                            fcomb = proto.fg_sem_emb * 0.65 + app_cur.fg_sem_emb * 0.35
                            nf_sem = float(np.linalg.norm(fcomb))
                            proto.fg_sem_emb = (fcomb / nf_sem) if nf_sem > 1e-8 else fcomb
                        if proto.fg_patch_tokens is not None and app_cur.fg_patch_tokens is not None:
                            pt_cat = np.concatenate([proto.fg_patch_tokens, app_cur.fg_patch_tokens], axis=0)
                            if len(pt_cat) > 256:
                                p_idx = np.linspace(0, len(pt_cat) - 1, 256).round().astype(int)
                                pt_cat = pt_cat[p_idx]
                            proto.fg_patch_tokens = pt_cat
                else:
                    gid = next_gid
                    next_gid += 1
                    gallery_proto[gid] = copy.copy(app_cur)
                    global_meta[gid] = {
                        "label": app_cur.label,
                        "conf": app_cur.conf,
                        "seed_frame_idx": s0 + int(ent_d.get("seed_frame_idx", 0)),
                        "seed_bbox_norm": ent_d.get("seed_bbox_norm"),
                        "discovery_source": app_cur.discovery_source,
                        "hand_touched": app_cur.hand_touched,
                        "hand_contact_source": seed_d.get("hand_contact_source") if app_cur.hand_touched else None,
                        "hand_contact_frame_idx": (
                            s0 + int(seed_d["hand_contact_frame_idx"])
                            if (app_cur.hand_touched and seed_d.get("hand_contact_frame_idx") is not None)
                            else None
                        ),
                        "_hand_contact_frame_count": seg_hf_cnt,
                        "_hoi_peak_score": seg_hoi_pk,
                        "_hand_contact_has_mp": bool(seed_d.get("hand_contact_has_mp")) if app_cur.hand_touched else False,
                        "is_person": bool(app_cur.is_person),
                        "open_vocab_pf": bool(app_cur.open_vocab_pf),
                        "shot_ids_present": [sid],
                        "occlusion_events": list(ent_d.get("occlusion_events") or []),
                        "cross_cut_reid_events": [],
                    }

                gallery_last_shot[gid] = sid
                gallery_last_t[gid] = last_t_cur
                for fi_local, f_dict in s_masks.items():
                    if local_oid in f_dict:
                        global_masks_by_frame[s0 + int(fi_local)][gid] = f_dict[local_oid]

    # Step 4: Summarize unified global entities with physically valid INTRA-SHOT 2D & 3D Z-axis kinematics!
    kin3d_by_gid = (
        compute_entity_3d_kinematics(
            global_depth_maps,
            global_masks_by_frame,
            shot_ranges,
            camera_shots=(camera_shots if camera_shots is not None else shots),
            frames_rgb=norm_frames,
        )
        if global_depth_maps
        else {}
    )
    min_vis_pixels = max(16, int(0.0005 * h * w))
    entities_out: list[dict[str, Any]] = []
    id_to_label: dict[int, str] = {}
    total_reentries = 0
    total_cross_cut_reids = 0

    for gid in sorted(global_meta.keys()):
        gm = global_meta[gid]
        vis_flags: list[bool] = []
        centroids: list[tuple[float, float] | None] = []
        bboxes_norm: list[list[float] | None] = []
        areas_pct: list[float] = []

        for fi in range(t_len):
            m = global_masks_by_frame[fi].get(gid)
            if m is not None and int(m.sum()) >= min_vis_pixels:
                ys, xs = np.where(m)
                cx = float(xs.mean()) / w
                cy = float(ys.mean()) / h
                bn = [
                    round(float(xs.min()) / w, 4),
                    round(float(ys.min()) / h, 4),
                    round(float(xs.max() + 1) / w, 4),
                    round(float(ys.max() + 1) / h, 4),
                ]
                vis_flags.append(True)
                centroids.append((cx, cy))
                bboxes_norm.append(bn)
                areas_pct.append(100.0 * float(m.sum()) / float(h * w))
            else:
                vis_flags.append(False)
                centroids.append(None)
                bboxes_norm.append(None)
                areas_pct.append(0.0)

        visible_spans: list[list[float]] = []
        span_start: int | None = None
        for fi, v in enumerate(vis_flags):
            if v:
                if span_start is None:
                    span_start = fi
                elif shot_ids_by_frame[fi] != shot_ids_by_frame[fi - 1]:
                    visible_spans.append([round(float(timestamps[span_start]), 3), round(float(timestamps[fi - 1]), 3)])
                    span_start = fi
            else:
                if span_start is not None:
                    visible_spans.append([round(float(timestamps[span_start]), 3), round(float(timestamps[fi - 1]), 3)])
                    span_start = None
        if span_start is not None:
            visible_spans.append([round(float(timestamps[span_start]), 3), round(float(timestamps[t_len - 1]), 3)])

        vis_idxs = [fi for fi, v in enumerate(vis_flags) if v]
        per_shot_motion: list[dict[str, Any]] = []
        if vis_idxs:
            f_first, f_last = vis_idxs[0], vis_idxs[-1]
            start_b, end_b = bboxes_norm[f_first], bboxes_norm[f_last]
            mean_area = float(np.mean([areas_pct[i] for i in vis_idxs]))
            # Compute physically valid displacement strictly WITHIN each shot (never across hard cuts!)
            by_s: dict[int, list[int]] = {}
            for fi in vis_idxs:
                by_s.setdefault(shot_ids_by_frame[fi], []).append(fi)
            sum_dx, sum_dy = 0.0, 0.0
            for s_id_k in sorted(by_s.keys()):
                s_vis = by_s[s_id_k]
                c_s0, c_s1 = centroids[s_vis[0]], centroids[s_vis[-1]]
                sdx = (c_s1[0] - c_s0[0]) if (c_s0 and c_s1) else 0.0
                sdy = (c_s1[1] - c_s0[1]) if (c_s0 and c_s1) else 0.0
                sum_dx += sdx
                sum_dy += sdy
                per_shot_motion.append(
                    {
                        "shot_id": int(s_id_k),
                        "disp_norm": [round(sdx, 4), round(sdy, 4)],
                        "direction": _direction_label(sdx, sdy),
                    }
                )
            dx, dy = sum_dx, sum_dy
        else:
            f_first = gm["seed_frame_idx"]
            dx = dy = 0.0
            start_b = end_b = None
            mean_area = 0.0

        # Evenly spaced trajectory samples across the full visible timeline (covers Shot 0 AND Shot 1+!)
        traj_samples: list[dict[str, Any]] = []
        if vis_idxs:
            sample_pos = np.linspace(0, len(vis_idxs) - 1, min(8, len(vis_idxs))).round().astype(int).tolist()
            for sp in sample_pos:
                fi = vis_idxs[sp]
                c = centroids[fi]
                traj_samples.append(
                    {
                        "t": round(float(timestamps[fi]), 3),
                        "shot_id": int(shot_ids_by_frame[fi]),
                        "pos": [round(c[0], 3), round(c[1], 3)] if c else None,
                        "area_pct": round(areas_pct[fi], 2),
                    }
                )

        occ_ev = gm["occlusion_events"]
        reid_ev = gm["cross_cut_reid_events"]
        total_reentries += len(occ_ev)
        total_cross_cut_reids += len(reid_ev)

        lbl_display = gm["label"] + (" [hand]" if gm["hand_touched"] and "hand" not in gm["label"].lower() else "")
        id_to_label[gid] = lbl_display

        ent_rec: dict[str, Any] = {
            "obj_id": gid,
            "label": gm["label"],
            "discovery_source": gm["discovery_source"],
            "hand_touched": gm["hand_touched"],
            "shot_ids_present": sorted(set(int(s) for s in gm["shot_ids_present"])),
            "seed_frame_idx": int(gm["seed_frame_idx"]),
            "first_visible_frame_idx": int(f_first),
            "seed_conf": round(float(gm["conf"]), 4),
            "visible_frames": len(vis_idxs),
            "total_frames": t_len,
            "visible_ratio": round(len(vis_idxs) / float(max(1, t_len)), 3),
            "visible_spans": visible_spans,
            "occlusion_events": occ_ev,
            "cross_cut_reid_events": reid_ev,
            "seed_bbox_norm": gm["seed_bbox_norm"] or start_b,
            "start_bbox_norm": start_b,
            "end_bbox_norm": end_b,
            "centroid_disp_norm": [round(dx, 4), round(dy, 4)],
            "direction": _direction_label(dx, dy),
            "per_shot_motion": per_shot_motion,
            "mean_area_pct": round(mean_area, 2),
            "trajectory_samples": traj_samples,
        }
        if gid in kin3d_by_gid:
            k3d = kin3d_by_gid[gid]
            ent_rec["mean_rel_depth"] = k3d["mean_rel_depth"]
            ent_rec["z_disp_norm"] = k3d["z_disp_norm"]
            ent_rec["direction_3d"] = k3d["direction_3d"]
        if gm["hand_touched"]:
            ent_rec["hoi_frames"] = max(1, int(gm.get("_hand_contact_frame_count") or 1))
            ent_rec["hoi_peak_score"] = round(float(gm.get("_hoi_peak_score") or 0.75), 3)
            if gm.get("hand_contact_source"):
                ent_rec["hand_contact_source"] = str(gm["hand_contact_source"])
            if gm.get("hand_contact_frame_idx") is not None:
                ent_rec["hand_contact_frame_idx"] = int(gm["hand_contact_frame_idx"])
        entities_out.append(ent_rec)

    # Step 4b: Re-rank single-shot auto/hybrid entities after Post-SAM2 HOI upgrades & kinematic clearing
    # so actively manipulated multi-frame / moving foreground objects rise naturally to Rank-1 (`obj_id = 1..K`).
    if n_shots == 1 and discovery_mode != "explicit_prompt" and len(entities_out) >= 2:
        def _final_rank_key(e_d: dict[str, Any]) -> tuple[int, int, float, float, float]:
            oid_e = int(e_d["obj_id"])
            gm_e = global_meta.get(oid_e) or {}
            is_ht = 1 if e_d.get("hand_touched") else 0
            is_spec = 0 if str(e_d.get("label") or "").strip().lower() in GENERIC_ENTITY_LABELS else 1
            vis_r = float(e_d.get("visible_ratio") or 0.0)
            hoi_strength = 0.0
            if is_ht:
                n_hf = int(gm_e.get("_hand_contact_frame_count") or 1)
                has_mp = 1 if gm_e.get("_hand_contact_has_mp") else 0
                cd = e_d.get("centroid_disp_norm") or [0.0, 0.0]
                disp_m = math.hypot(float(cd[0]), float(cd[1]))
                is_mot = 1 if (disp_m >= 0.08 or "motion" in str(e_d.get("discovery_source") or "")) else 0
                hoi_strength = float(min(3, n_hf)) + 0.8 * float(is_mot) + 0.4 * float(has_mp)
            return (is_ht, is_spec if is_ht else 0, round(vis_r >= 0.30, 1), round(hoi_strength, 2), -float(oid_e))

        reordered = sorted(entities_out, key=_final_rank_key, reverse=True)
        if [e["obj_id"] for e in reordered] != [e["obj_id"] for e in entities_out]:
            old_to_new = {int(e["obj_id"]): idx for idx, e in enumerate(reordered, start=1)}
            new_masks_bf: dict[int, dict[int, np.ndarray]] = {}
            for fi_m, f_dict in global_masks_by_frame.items():
                new_masks_bf[fi_m] = {old_to_new[oid_m]: m_arr for oid_m, m_arr in f_dict.items() if oid_m in old_to_new}
            global_masks_by_frame = new_masks_bf
            new_id_to_lbl: dict[int, str] = {}
            for new_oid, e_d in enumerate(reordered, start=1):
                old_oid = int(e_d["obj_id"])
                e_d["obj_id"] = new_oid
                new_id_to_lbl[new_oid] = id_to_label.get(old_oid, str(e_d["label"]))
            id_to_label = new_id_to_lbl
            entities_out = reordered
    elif (
        n_shots >= 2
        and discovery_mode != "explicit_prompt"
        and seed_overrides_by_shot is None
        and len(entities_out) >= 2
    ):
        # Multi-shot post-Re-ID clutter pruning & global top-K consolidation (100% NO-OP on single-shot clips!):
        # Unconditionally preserves ALL verified HOI, Cross-Cut Re-ID, 3D Z-moving/depth-rescued entities, and #1
        # protagonist per active shot, while pruning unmatched/untouched single-shot RAM++ low-conf hallucinations,
        # 1-frame flashes, bleed slabs, and stationary background props.
        shot_len_by_id = {
            int(sh["shot_id"]): max(1, int(sh["end_idx"]) - int(sh["start_idx"]) + 1)
            for sh in shot_ranges
        }
        filtered_ms: list[dict[str, Any]] = []
        for e_m in entities_out:
            oid_m = int(e_m["obj_id"])
            gm_m = global_meta.get(oid_m) or {}
            is_ht_m = bool(e_m.get("hand_touched"))
            reid_cnt_m = len(e_m.get("cross_cut_reid_events") or [])
            lbl_m = str(e_m.get("label") or "").strip().lower()
            src_m = str(e_m.get("discovery_source") or "")
            dir3d_m = str(e_m.get("direction_3d") or "")
            conf_m = float(e_m.get("seed_conf") or 0.0)
            vis_f_m = int(e_m.get("visible_frames") or 0)
            area_pct_m = float(e_m.get("mean_area_pct") or 0.0)
            sids_m = [int(s) for s in (e_m.get("shot_ids_present") or [0])]
            prim_sid_m = sids_m[0] if sids_m else 0
            sh_len_m = shot_len_by_id.get(prim_sid_m, max(1, vis_f_m))
            sh_vis_r_m = vis_f_m / float(max(1, sh_len_m))
            psm_m = e_m.get("per_shot_motion") or []
            max_sh_disp_m = max(
                (math.hypot(float(m["disp_norm"][0]), float(m["disp_norm"][1])) for m in psm_m if m.get("disp_norm")),
                default=math.hypot(*[float(x) for x in (e_m.get("centroid_disp_norm") or [0.0, 0.0])]),
            )
            is_person_m = bool(gm_m.get("is_person")) or is_candidate_person({"label": lbl_m}, None)
            has_3d_z_m = dir3d_m in ("approaching", "receding") or ("depth" in src_m)

            if reid_cnt_m == 0 and vis_f_m <= 1 and sh_len_m >= 2 and src_m != "hand_contact_sam2":
                if (not is_ht_m) or (lbl_m in ("moving_object", "depth_foreground_object") and max_sh_disp_m < 0.01):
                    continue

            if is_ht_m or reid_cnt_m >= 1 or (has_3d_z_m and area_pct_m < 40.0 and sh_vis_r_m >= 0.45):
                filtered_ms.append(e_m)
                continue

            if area_pct_m >= 52.0 or ((not is_person_m) and area_pct_m >= 40.0):
                continue
            if (not is_person_m) and (sh_vis_r_m < 0.45 or (sh_len_m <= 2 and conf_m < 0.75)):
                continue
            if (not is_person_m) and (lbl_m not in GENERIC_ENTITY_LABELS) and conf_m < 0.52:
                continue
            if (not is_person_m) and src_m == "yoloe_generic" and max_sh_disp_m < 0.045:
                continue

            filtered_ms.append(e_m)

        if not filtered_ms:
            filtered_ms = entities_out[: max(1, int(max_entities))]

        def _ms_salience(e_s: dict[str, Any]) -> tuple[int, int, float]:
            oid_s = int(e_s["obj_id"])
            gm_s = global_meta.get(oid_s) or {}
            is_ht_s = 1 if e_s.get("hand_touched") else 0
            reid_cnt_s = len(e_s.get("cross_cut_reid_events") or [])
            has_reid_s = 1 if reid_cnt_s >= 1 else 0
            lbl_s = str(e_s.get("label") or "").strip().lower()
            src_s = str(e_s.get("discovery_source") or "")
            conf_s = float(e_s.get("seed_conf") or 0.5)
            vis_f_s = int(e_s.get("visible_frames") or 1)
            sids_s = [int(s) for s in (e_s.get("shot_ids_present") or [0])]
            sh_len_sum = sum(shot_len_by_id.get(s, 4) for s in sids_s)
            sh_vis_r_s = min(1.0, vis_f_s / float(max(1, sh_len_sum)))
            is_spec_s = 0 if lbl_s in GENERIC_ENTITY_LABELS else 1
            is_p_s = bool(gm_s.get("is_person")) or is_candidate_person({"label": lbl_s}, None)
            bx_s = e_s.get("seed_bbox_norm") or e_s.get("start_bbox_norm") or [0.2, 0.2, 0.8, 0.8]
            b_sides_s = int(bx_s[0] <= 0.025) + int(bx_s[1] <= 0.025) + int(bx_s[2] >= 0.975) + int(bx_s[3] >= 0.975)

            base_s = conf_s * (0.45 + 0.55 * sh_vis_r_s)
            if is_ht_s:
                base_s += 1.5 + 0.4 * float(is_spec_s) + 0.25 * min(3, int(e_s.get("hoi_frames") or 1))
            if has_reid_s:
                base_s += 1.2 + 0.3 * reid_cnt_s
            if is_p_s:
                base_s *= 1.18
            if "motion" in src_s or "depth" in src_s:
                base_s *= 1.12
            if str(e_s.get("direction_3d") or "") in ("approaching", "receding"):
                base_s *= 1.08
            if (not is_ht_s) and (not has_reid_s) and (not is_p_s) and b_sides_s >= 2:
                base_s *= 0.68
            dur_w = min(1.15, 0.72 + 0.43 * (sh_len_sum / 6.0))
            return (is_ht_s, has_reid_s, round(base_s * dur_w, 5))

        ranked_ms = sorted(filtered_ms, key=_ms_salience, reverse=True)
        global_cap = max(int(max_entities) + 1, min(int(max_entities) + 3, n_shots + 3))

        kept_oids_ms: set[int] = set()
        kept_ms: list[dict[str, Any]] = []

        for e_r in ranked_ms:
            if e_r.get("hand_touched") or len(e_r.get("cross_cut_reid_events") or []) >= 1:
                kept_oids_ms.add(int(e_r["obj_id"]))
                kept_ms.append(e_r)

        min_protag_shot_len = 2 if n_shots <= 3 else 4
        for sid_p in sorted(shot_len_by_id.keys()):
            if len(kept_ms) >= global_cap and n_shots >= 4:
                break
            if shot_len_by_id[sid_p] < min_protag_shot_len:
                continue
            if any(sid_p in (e_k.get("shot_ids_present") or []) for e_k in kept_ms):
                continue
            for e_r in ranked_ms:
                oid_r = int(e_r["obj_id"])
                if oid_r not in kept_oids_ms and sid_p in (e_r.get("shot_ids_present") or []):
                    kept_oids_ms.add(oid_r)
                    kept_ms.append(e_r)
                    break

        per_shot_ns: dict[int, int] = {}
        for e_k in kept_ms:
            if not e_k.get("hand_touched") and not (e_k.get("cross_cut_reid_events") or []):
                for s_k in e_k.get("shot_ids_present") or []:
                    per_shot_ns[int(s_k)] = per_shot_ns.get(int(s_k), 0) + 1

        max_per_shot_ns = 2 if n_shots >= 3 else int(max_entities)
        for e_r in ranked_ms:
            if len(kept_ms) >= global_cap:
                break
            oid_r = int(e_r["obj_id"])
            if oid_r in kept_oids_ms:
                continue
            sids_r = [int(s) for s in (e_r.get("shot_ids_present") or [0])]
            if any(per_shot_ns.get(s_r, 0) >= max_per_shot_ns for s_r in sids_r):
                continue
            kept_oids_ms.add(oid_r)
            kept_ms.append(e_r)
            for s_r in sids_r:
                per_shot_ns[s_r] = per_shot_ns.get(s_r, 0) + 1

        kept_ms.sort(key=_ms_salience, reverse=True)
        old_to_new_ms = {int(e_k["obj_id"]): idx for idx, e_k in enumerate(kept_ms, start=1)}
        new_masks_ms: dict[int, dict[int, np.ndarray]] = {}
        for fi_m, f_dict in global_masks_by_frame.items():
            new_masks_ms[fi_m] = {old_to_new_ms[oid_m]: m_arr for oid_m, m_arr in f_dict.items() if oid_m in old_to_new_ms}
        global_masks_by_frame = new_masks_ms
        new_lbls_ms: dict[int, str] = {}
        for new_oid, e_k in enumerate(kept_ms, start=1):
            old_oid = int(e_k["obj_id"])
            e_k["obj_id"] = new_oid
            new_lbls_ms[new_oid] = id_to_label.get(old_oid, str(e_k["label"]))
        id_to_label = new_lbls_ms
        entities_out = kept_ms
        total_reentries = sum(len(e_k.get("occlusion_events") or []) for e_k in entities_out)
        total_cross_cut_reids = sum(len(e_k.get("cross_cut_reid_events") or []) for e_k in entities_out)

    saved_overlay: str | None = None
    if overlay_path is not None and entities_out:
        saved_overlay = str(
            _render_entities_overlay(
                norm_frames,
                timestamps,
                global_masks_by_frame,
                id_to_label,
                Path(overlay_path),
                max_tiles=max(6, min(9, n_shots * 2)),
                shot_ids_by_frame=shot_ids_by_frame if n_shots >= 2 else None,
            ).resolve()
        )

    out_dict: dict[str, Any] = {
        "backend": sam_backend,
        "detector_backend": detector_backend_top,
        "hoi_backend": hoi_backend_top,
        "depth_backend": depth_backend_top,
        "shot_backends": shot_backends,
        "discovery_mode": discovery_mode,
        "reid_backend": reid_backend,
        "shot_count": n_shots,
        "entity_count": len(entities_out),
        "entities": entities_out,
        "total_occlusion_reentries": total_reentries,
        "cross_cut_reid_count": total_cross_cut_reids,
        "hand_interacted_count": sum(1 for e in entities_out if e.get("hand_touched")),
        "auto_discovered_count": sum(
            1
            for e in entities_out
            if e.get("hand_touched")
            or "motion" in str(e.get("discovery_source", ""))
            or "hand" in str(e.get("discovery_source", ""))
            or "depth" in str(e.get("discovery_source", ""))
        ),
        "overlay_path": saved_overlay,
        "detection_meta": {
            "mode": discovery_mode,
            "detector_backend": detector_backend_top,
            "hoi_backend": hoi_backend_top,
            "depth_backend": depth_backend_top,
            "shots": per_shot_det_meta,
            "vram_telemetry": merged_det_vram,
            "stage_vram_telemetry": stage_vram_summary,
        },
        "reid_vram_telemetry": reid_vram_report,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "vram_telemetry": merged_sam_vram,
    }
    if return_masks:
        out_dict["masks_by_frame"] = global_masks_by_frame
    return out_dict
