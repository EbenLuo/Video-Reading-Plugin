"""Pillar 2 v2.3: Prompt-Free Auto-Entity Discovery (Motion-Salient + Hand-Object Interaction)
& Cross-Cut Visual Re-Identification (Shot-Aware SAM 2.1 + Masked SigLIP2/Lab-HSV Hungarian Stitching).

Red-team hardened invariants:
1. Forward optical flow frame alignment (`s0 <= gfi < s1` matching `flow_tracker.py` `frame_idx = k`).
2. Strict input sanitization for hand boxes, seed boxes, shot ranges, masks, and `NaN`/`Inf` embeddings.
3. Illumination-aware, flip-invariant, luminance-vs-chroma decoupled cross-cut appearance similarity:
   - Separates achromatic luminance (`L`) from chromatic hue/sat (`HS` + `ab`) so Black vs White, Red vs Blue,
     and Red vs White are rejected cleanly while 0.5x darker exposure & 180-deg horizontal flips still match.
4. Warm single-load YOLOE & SAM 2.1 across multi-shot clips via `ModelHost` with aggregated peak VRAM telemetry.
5. Physically valid intra-shot kinematics (`per_shot_motion` + summed intra-shot displacement, never subtracting
   coordinates across hard camera cuts) and exact `local_oid` metadata preservation.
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
from .entity_tracker import (
    _box_iou,
    _direction_label,
    _render_entities_overlay,
    detect_entities_yoloe,
    has_auto_prompt_token,
    has_explicit_prompts,
    parse_entity_prompts,
    propagate_entities_sam2,
)
from .model_host import ModelHost, get_model_host
from .semantic_index import encode_siglip2_images

logger = logging.getLogger("video_reader.l3.auto_reid")

AUTO_DISCOVERY_PROMPTS = [
    "hand",
    "person",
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
    "tool",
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
    "unknown_object",
    "object",
}

_COMPATIBLE_LABEL_GROUPS: tuple[set[str], ...] = (
    {"vehicle", "car", "truck", "bus", "van"},
    {"boat", "ship", "kayak", "sailboat"},
    {"bicycle", "motorcycle", "bike", "scooter"},
    {"animal", "dog", "cat", "bird", "horse", "cow", "sheep", "wildlife"},
    {"tool", "wrench", "screwdriver", "hammer", "pliers", "knife", "scissors"},
    {"cup", "mug", "bottle", "glass", "bowl"},
    {"phone", "laptop", "screen", "tablet", "monitor"},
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
    peak_delta = max(float(r.get("nvml_device_delta_mb") or 0.0) for r in valid)
    bef_proc = min(float(r.get("nvml_proc_before_mb") or 0.0) for r in valid)
    bef_dev = min(float(r.get("nvml_device_before_mb") or 0.0) for r in valid)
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
    min_area_pct: float = 0.40,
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
            area_pct = float(p.get("area_pct") or (_box_area(bn) * 100.0))
            if area_pct < min_area_pct or area_pct > max_area_pct:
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

            max_jump = min(0.28, 0.22 * dt) if len(cl) >= 2 else min(0.24, 0.16 * dt)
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
        if len(uniq_frames) < min_persist and max_rmag < 5.0:
            continue

        def _rep_score(e: dict[str, Any]) -> float:
            bs = _border_sides(e["bbox_norm"], e["border_margin_norm"])
            border_pen = 0.45 if bs >= 2 else (0.80 if bs == 1 else 1.0)
            mag_use = min(e["rmag"], 25.0) if e["rmag"] <= 65.0 else 1.0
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


def annotate_hand_object_interactions(
    shot_frames: list[np.ndarray],
    candidates: list[dict[str, Any]],
    hand_dets: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Tags candidates touched/manipulated by hands and rescues unseen stationary objects next to hands."""
    if not hand_dets or not shot_frames:
        return candidates

    # Sanitize all hand boxes first (guards NaN, malformed, out-of-range boxes!)
    clean_hands: list[dict[str, Any]] = []
    for hdet in hand_dets:
        h_fi = int(hdet.get("seed_frame_idx", 0))
        if h_fi < 0 or h_fi >= len(shot_frames):
            continue
        h_bn = _sanitize_box_norm(hdet.get("bbox_norm"))
        if h_bn is None:
            continue
        ch = dict(hdet)
        ch["seed_frame_idx"] = h_fi
        ch["bbox_norm"] = h_bn
        clean_hands.append(ch)
    if not clean_hands:
        return candidates

    rescued: list[dict[str, Any]] = []
    for h_idx, hdet in enumerate(clean_hands):
        h_fi = hdet["seed_frame_idx"]
        h_bn = hdet["bbox_norm"]
        zone_bn = _expand_box_norm(h_bn, frac=0.50, min_pad=0.05)

        matched_any = False
        for cand in candidates:
            c_bn = _sanitize_box_norm(cand.get("bbox_norm"))
            if c_bn is None:
                continue
            c_lbl = str(cand.get("label", "")).lower()
            if c_lbl == "hand":
                continue

            # True temporal overlap check (eliminates 23-frame stale tagging!)
            c_span = cand.get("motion_frame_span")
            if isinstance(c_span, (list, tuple)) and len(c_span) == 2:
                in_time = (int(c_span[0]) - 2) <= h_fi <= (int(c_span[1]) + 2)
            else:
                in_time = abs(int(cand.get("seed_frame_idx", 0)) - h_fi) <= 2
            if not in_time:
                continue

            # If a motion_salient blob IS the moving hand itself, relabel it as `hand` rather than self-touching!
            if c_lbl == "moving_object" and (_box_iou(c_bn, h_bn) >= 0.45 or _box_containment(h_bn, c_bn) >= 0.72):
                cand["label"] = "hand"
                continue
            if _box_iou(c_bn, h_bn) >= 0.55:
                continue
            # Do not flag a person touching their own hand (close-up OR outstretched arm!)
            if c_lbl == "person" and (_box_containment(h_bn, c_bn) >= 0.30 or _box_iou(c_bn, h_bn) >= 0.12):
                continue

            if _box_iou(c_bn, zone_bn) > 0.0 or _box_edge_distance(c_bn, h_bn) <= 0.06:
                cand["hand_touched"] = True
                cand["hand_contact_frame_idx"] = h_fi
                src = str(cand.get("discovery_source") or "yoloe")
                if "hand" not in src:
                    cand["discovery_source"] = f"{src}+hand_interaction"
                matched_any = True

        if not matched_any:
            # Exclude ALL other hands AND person boxes on nearby frames so hands never rescue each other or sleeves!
            excl_boxes: list[list[float]] = [
                oh["bbox_norm"]
                for oi, oh in enumerate(clean_hands)
                if oi != h_idx and abs(oh["seed_frame_idx"] - h_fi) <= 2
            ]
            for c in candidates:
                if abs(int(c.get("seed_frame_idx", 0)) - h_fi) <= 2:
                    cb = _sanitize_box_norm(c.get("bbox_norm"))
                    if cb is not None and (str(c.get("label", "")).lower() in ("person", "hand")):
                        excl_boxes.append(cb)
            local_obj = _rescue_hand_adjacent_object(
                shot_frames[h_fi], h_bn, h_fi, exclude_boxes_norm=excl_boxes
            )
            if local_obj is not None:
                if not any(_box_iou(local_obj["bbox_norm"], r["bbox_norm"]) >= 0.45 for r in rescued):
                    rescued.append(local_obj)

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
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Discovers entity seed boxes inside a single shot (explicit-prompt, hybrid, OR prompt-free auto mode)."""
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
        return y_seeds[:max_ents], {
            "mode": "explicit_prompt",
            "yoloe_meta": y_meta,
            "motion_candidates": 0,
            "hand_detections": 0,
            "selected": len(y_seeds[:max_ents]),
        }

    # --- Prompt-Free Auto-Discovery (or Hybrid `"person, auto"`) Mode ---
    motion_seeds = discover_motion_salient_seeds(
        shot_frames,
        shot_flow_proposals or [],
        max_seeds=max(max_ents + 2, 6),
    )

    # Generic YOLOE pass (or explicit+hand list in hybrid mode); reserve hands so crowds never starve small hands!
    yoloe_prompt_bank = (
        list(dict.fromkeys(parse_entity_prompts(prompts) + ["hand"]))
        if explicit
        else AUTO_DISCOVERY_PROMPTS
    )
    y_all: list[dict[str, Any]] = []
    y_meta: dict[str, Any] = {"backend": "skipped_cpu"}
    if use_gpu:
        y_all, y_meta = detect_entities_yoloe(
            shot_frames,
            prompts=yoloe_prompt_bank,
            anchor_indices=anchor_list,
            conf_thresh=max(0.24, float(conf_thresh)),
            max_entities=max(8, max_ents * 2),
            use_gpu=use_gpu,
            host=host,
            unload_after=unload_yoloe_after,
            reserve_hands=True,
        )

    hand_dets: list[dict[str, Any]] = [d for d in y_all if str(d.get("label", "")).lower() == "hand"]
    if hand_boxes_by_frame:
        for h_fi, boxes in hand_boxes_by_frame.items():
            if 0 <= int(h_fi) < n_frames:
                for raw_bn in boxes or []:
                    bn_f = _sanitize_box_norm(raw_bn)
                    if bn_f is None:
                        continue
                    hand_dets.append(
                        {
                            "seed_frame_idx": int(h_fi),
                            "label": "hand",
                            "conf": 0.95,
                            "bbox_norm": bn_f,
                            "bbox_px": _norm_to_px(bn_f, h, w),
                            "area_norm": round(_box_area(bn_f), 4),
                        }
                    )

    y_objs = [d for d in y_all if str(d.get("label", "")).lower() != "hand"]

    # 3. Cross-fuse motion-salient proposals with YOLOE detections (guarding against small ball swallowed by big person!)
    fused: list[dict[str, Any]] = []
    used_y: set[int] = set()
    for ms in motion_seeds:
        best_yi = -1
        best_ov = 0.0
        ms_area = max(1e-5, _box_area(ms["bbox_norm"]))
        for yi, yd in enumerate(y_objs):
            if yi in used_y:
                continue
            if abs(int(yd["seed_frame_idx"]) - int(ms["seed_frame_idx"])) > 3:
                continue
            iou = _box_iou(ms["bbox_norm"], yd["bbox_norm"])
            yd_area = max(1e-5, _box_area(yd["bbox_norm"]))
            area_ratio = min(ms_area, yd_area) / max(ms_area, yd_area)
            cont = _box_containment(ms["bbox_norm"], yd["bbox_norm"])
            ov = iou if area_ratio < 0.25 else max(iou, 0.75 * cont)
            if ov >= 0.30 and ov > best_ov:
                best_ov = ov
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

    for yi, yd in enumerate(y_objs):
        if yi in used_y:
            continue
        cand = dict(yd)
        cand["discovery_source"] = "yoloe_generic"
        cand["motion_px"] = 0.0
        cand["motion_frames"] = 0
        cand["hand_touched"] = False
        fused.append(cand)

    # 4. Hand-Object Interaction tagging & stationary touched-object rescue
    fused = annotate_hand_object_interactions(shot_frames, fused, hand_dets)

    # 5. Dynamic salience ranking:
    #    verified hand+object > motion+yoloe > local hand rescue > interior motion_salient / salient yoloe_generic
    def _rank_score(c: dict[str, Any]) -> float:
        src = str(c.get("discovery_source") or "")
        hand_b = 2.6 if (c.get("hand_touched") and src != "hand_contact_local") else (2.1 if src == "hand_contact_local" else 0.0)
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

        if src == "hand_contact_local":
            mot_b = 0.0
            sem_b = 0.45 * conf
        elif "motion+yoloe" in src:
            mot_b = 1.9 * min(1.0, m_px / 6.0) + 0.55 * min(1.0, m_fr / 4.0)
            sem_b = 0.85 * conf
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

        area_b = 0.18 if (0.01 <= area <= 0.45) else (-0.15 if area < 0.006 else 0.0)
        return hand_b + mot_b + sem_b + area_b

    fused.sort(key=lambda c: -_rank_score(c))

    has_semantic_cands = any(str(c.get("discovery_source") or "") not in ("motion_salient", "hand_contact_local") for c in fused)
    max_pure_motion = max(1, max_ents - 3) if has_semantic_cands else max_ents
    pure_motion_used = 0

    selected: list[dict[str, Any]] = []
    for c in fused:
        if len(selected) >= max_ents:
            break
        src = str(c.get("discovery_source") or "")
        if src == "motion_salient" and (not c.get("hand_touched")) and pure_motion_used >= max_pure_motion:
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
        selected.append(c)
        if src == "motion_salient" and (not c.get("hand_touched")):
            pure_motion_used += 1

    return selected, {
        "mode": "hybrid_auto" if explicit else "prompt_free_auto",
        "yoloe_meta": y_meta,
        "motion_candidates": len(motion_seeds),
        "hand_detections": len(hand_dets),
        "hand_interacted_seeds": sum(1 for s in selected if s.get("hand_touched")),
        "selected": len(selected),
    }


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

    good = [item for item in scored_frames if item[0] >= 0.50 * max_area]
    good.sort(key=lambda x: x[1])
    if len(good) > max_samples:
        pick_idxs = np.linspace(0, len(good) - 1, max_samples).round().astype(int).tolist()
        chosen = [good[i] for i in pick_idxs]
    else:
        chosen = good

    crops_rgb: list[np.ndarray] = []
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
        if sh < 32 or sw < 32:
            if max(sh, sw) / float(max(1, min(sh, sw))) > 6.0:
                th, tw = max(32, min(512, sh)), max(32, min(512, sw))
                if sh > 512 or sw > 512:
                    sc = 512.0 / float(max(sh, sw))
                    soft_u8 = cv2.resize(soft_u8, (max(1, int(round(sw * sc))), max(1, int(round(sh * sc)))), interpolation=cv2.INTER_AREA)
                    sh, sw = soft_u8.shape[:2]
                    th, tw = max(32, sh), max(32, sw)
                padded = np.full((th, tw, 3), 128, dtype=np.uint8)
                oy, ox = (th - sh) // 2, (tw - sw) // 2
                padded[oy : oy + sh, ox : ox + sw] = soft_u8
                soft_u8 = padded
            else:
                scale = min(4.0, max(32.0 / max(1, sh), 32.0 / max(1, sw)))
                nw_c = min(512, max(32, int(round(sw * scale))))
                nh_c = min(512, max(32, int(round(sh * scale))))
                soft_u8 = cv2.resize(soft_u8, (nw_c, nh_c), interpolation=cv2.INTER_CUBIC)
        crops_rgb.append(soft_u8)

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
            h2d = h2d.ravel().astype(np.float32)
            s_tot = float(h2d.sum())
            if s_tot > 0:
                hs_acc += h2d / s_tot

        la_h, _ = np.histogram(fg_lab[:, 1], bins=16, range=(0, 256))
        lb_h, _ = np.histogram(fg_lab[:, 2], bins=16, range=(0, 256))
        ll_h, _ = np.histogram(fg_lab[:, 0], bins=12, range=(0, 256))
        ab_acc += np.concatenate(
            [
                la_h.astype(np.float32) / max(1.0, float(la_h.sum())),
                lb_h.astype(np.float32) / max(1.0, float(lb_h.sum())),
            ]
        )
        l_acc += ll_h.astype(np.float32) / max(1.0, float(ll_h.sum()))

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
                    sa.astype(np.float32) / max(1.0, float(sa.sum())),
                    sb.astype(np.float32) / max(1.0, float(sb.sum())),
                ]
            )
            l_parts.append(sl.astype(np.float32) / max(1.0, float(sl.sum())))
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
        mean_area_pct=float(np.mean(area_pcts)) if area_pcts else 0.0,
    )


def _compute_appearance_similarity(
    a: _TrackletAppearance,
    b: _TrackletAppearance,
) -> tuple[float, float | None, float]:
    """Computes illumination-aware, chroma/luminance-decoupled cross-cut similarity."""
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
            # so 0.5x darker red STILL matches bright red, while red vs blue fails sharply!
            color_sim = 0.50 * hs_sim + 0.25 * ab_sim + 0.15 * split_ab_sim + 0.10 * l_sim
        else:
            # One object is chromatic while the other is purely achromatic (e.g. red car vs white/black car)!
            color_sim = 0.35 * ab_sim + 0.35 * l_sim
    else:
        # Both objects are achromatic (e.g. black car vs white car, black swan vs black swan):
        # Luminance `L` MUST dominate instead of trivial `a=128, b=128` 66% free similarity!
        color_sim = 0.60 * l_sim + 0.28 * split_l_sim + 0.12 * ab_sim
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

    if sem_cos is not None:
        sem_cal = float(np.clip((sem_cos - 0.60) / 0.40, 0.0, 1.0))
        fused = 0.56 * sem_cal + 0.44 * color_tex_sim

        # Dual-channel gates (NO `sem_cos >= 0.94` bypass for opposite colors or black vs white!)
        if sem_cos < 0.82:
            fused = min(fused, 0.54)
        # Opposite hues (red car vs blue car) -> unconditionally reject!
        if max_chroma >= 0.25 and hs_norm_ok and hs_sim < 0.36:
            fused = min(fused, 0.52)
        # Vivid chromatic vs pure achromatic (red car vs white/black car) -> unconditionally reject!
        if chroma_gap >= 0.50:
            fused = min(fused, 0.52)
        # Opposite achromatic luminance (black car vs white car) -> unconditionally reject!
        if max_chroma < 0.25 and (l_sim < 0.36 or luma_gap >= 0.42):
            fused = min(fused, 0.50)
        # General color floor (rescued ONLY for genuine luminance/exposure shifts where hue+ab still match!)
        hue_preserved = (max_chroma >= 0.25 and hs_norm_ok and hs_sim >= 0.60 and ab_sim >= 0.62)
        if color_tex_sim < 0.58 and not (hue_preserved and sem_cos >= 0.88):
            fused = min(fused, 0.58)
        # Tiny low-res background specks (<1.2% area) need strong proof across cuts
        if min(a.mean_area_pct, b.mean_area_pct) < 1.2 and (sem_cos < 0.92 or color_tex_sim < 0.72):
            fused = min(fused, 0.56)
    else:
        fused = color_tex_sim

    la, lb = a.label.strip().lower(), b.label.strip().lower()
    if la not in GENERIC_ENTITY_LABELS and lb not in GENERIC_ENTITY_LABELS:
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


# ---------------------------------------------------------------------------
# Part 3: End-to-End Prompt-Free Auto-Discovery + Multi-Shot Cross-Cut Re-ID
# ---------------------------------------------------------------------------
def track_entities_auto_reid(
    frames_rgb: list[np.ndarray],
    timestamps: list[float],
    *,
    prompts: str | list[str] | None = None,
    shots: list[dict[str, Any]] | None = None,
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
    """Unified v2.3 Pillar-2 tracker: Prompt-Free Auto-Discovery + Shot-Aware Cross-Cut Re-ID."""
    if len(frames_rgb) != len(timestamps):
        raise ValueError(f"frames_rgb length ({len(frames_rgb)}) != timestamps length ({len(timestamps)})")
    t0 = time.perf_counter()
    t_len = len(frames_rgb)
    if t_len == 0 or int(max_entities) <= 0:
        return {
            "backend": "none",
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
            "detection_meta": {"mode": "none", "shots": [], "vram_telemetry": {}},
            "reid_vram_telemetry": {},
            "elapsed_sec": 0.0,
            "vram_telemetry": {},
        }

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

    # Step 1: Discover seeds for EVERY shot with warm YOLOE reuse across shots (unload ONCE after final shot!)
    per_shot_seeds: dict[int, list[dict[str, Any]]] = {}
    per_shot_det_meta: list[dict[str, Any]] = []
    det_vram_reports: list[dict[str, Any]] = []

    try:
        for idx_sh, sh in enumerate(shot_ranges):
            sid = int(sh["shot_id"])
            s0, s1 = int(sh["start_idx"]), int(sh["end_idx"])
            s_frames = norm_frames[s0 : s1 + 1]

            # Match seed_overrides_by_shot against renumbered `sid` OR original pre-merge `orig_shot_ids`!
            override_seeds: list[dict[str, Any]] | None = None
            if seed_overrides_by_shot is not None:
                if sid in seed_overrides_by_shot:
                    override_seeds = seed_overrides_by_shot[sid]
                else:
                    for orig_sid in sh.get("orig_shot_ids") or []:
                        if orig_sid in seed_overrides_by_shot:
                            override_seeds = seed_overrides_by_shot[orig_sid]
                            break

            if override_seeds is not None:
                s_seeds = [dict(x) for x in override_seeds]
                for s in s_seeds:
                    if "bbox_px" not in s and "bbox_norm" in s:
                        bn = _sanitize_box_norm(s["bbox_norm"])
                        if bn is not None:
                            s["bbox_norm"] = bn
                            s["bbox_px"] = _norm_to_px(bn, h, w)
                    elif "bbox_norm" not in s and "bbox_px" in s:
                        bx = s["bbox_px"]
                        if isinstance(bx, (list, tuple)) and len(bx) == 4 and all(math.isfinite(float(v)) for v in bx):
                            s["bbox_norm"] = [
                                round(float(bx[0]) / w, 4),
                                round(float(bx[1]) / h, 4),
                                round(float(bx[2]) / w, 4),
                                round(float(bx[3]) / h, 4),
                            ]
                    s.setdefault("discovery_source", "override")
                    s.setdefault("hand_touched", False)
                per_shot_seeds[sid] = s_seeds
                per_shot_det_meta.append({"shot_id": sid, "mode": "override", "selected": len(s_seeds)})
                continue

            # Forward flow F_{k -> k+1} is stamped on frame `k`: include strictly `s0 <= gfi < s1`!
            s_flow: list[dict[str, Any]] = []
            for fp in flow_frame_proposals or []:
                gfi = int(fp.get("frame_idx", -1))
                if s0 <= gfi < s1:
                    remapped = dict(fp)
                    remapped["frame_idx"] = gfi - s0
                    s_flow.append(remapped)

            s_hands: dict[int, list[list[float]]] | None = None
            if hand_boxes_by_frame:
                tmp_h = {int(gfi) - s0: boxes for gfi, boxes in hand_boxes_by_frame.items() if s0 <= int(gfi) <= s1}
                if tmp_h:
                    s_hands = tmp_h

            is_last_shot = idx_sh == (n_shots - 1)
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
            )
            per_shot_seeds[sid] = s_seeds
            s_meta["shot_id"] = sid
            per_shot_det_meta.append(s_meta)
            y_vr = ((s_meta.get("yoloe_meta") or {}).get("vram_telemetry")) or {}
            if y_vr:
                det_vram_reports.append(y_vr)
    finally:
        if use_gpu and n_shots >= 2:
            mh.unload()

    merged_det_vram = _merge_peak_vram(det_vram_reports)

    if not any(per_shot_seeds.values()):
        return {
            "backend": "no_entities_discovered",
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
            "detection_meta": {"mode": discovery_mode, "shots": per_shot_det_meta, "vram_telemetry": merged_det_vram},
            "reid_vram_telemetry": {},
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "vram_telemetry": {},
        }

    # Step 2: Run SAM 2.1 propagation per shot (keep SAM 2.1 warm across shots, unload ONCE after last shot!)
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
            global_meta[gid] = {
                "label": str(ent_d.get("label") or seed_d.get("label") or f"obj_{gid}"),
                "conf": float(ent_d.get("seed_conf", seed_d.get("conf", 1.0))),
                "seed_frame_idx": int(sh["start_idx"]) + int(ent_d.get("seed_frame_idx", 0)),
                "seed_bbox_norm": ent_d.get("seed_bbox_norm"),
                "discovery_source": str(seed_d.get("discovery_source") or discovery_mode),
                "hand_touched": bool(seed_d.get("hand_touched", False)),
                "shot_ids_present": [sid],
                "occlusion_events": list(ent_d.get("occlusion_events") or []),
                "cross_cut_reid_events": [],
            }
    else:
        shot_tracklets: dict[int, list[tuple[dict[str, Any], dict[str, Any], _TrackletAppearance]]] = {}
        all_crops: list[np.ndarray] = []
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
                c_start = len(all_crops)
                all_crops.extend(app.crops_rgb)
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
                    crop_embs, reid_vram_report = encode_siglip2_images(
                        all_crops,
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
                        siglip_used = True
            except Exception as exc:
                logger.warning("SigLIP 2 crop Re-ID unavailable (%s); falling back to CPU Lab/HSV/HOG Re-ID", exc)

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
                        sim_mat[gi, ti] = s_val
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

                if ti in matched_map:
                    gid, s_val, sem_c, col_s = matched_map[ti]
                    prev_sid = gallery_last_shot[gid]
                    prev_t = gallery_last_t[gid]
                    gm = global_meta[gid]
                    gm["shot_ids_present"].append(sid)
                    if app_cur.hand_touched and not gm["hand_touched"]:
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
                        "shot_ids_present": [sid],
                        "occlusion_events": list(ent_d.get("occlusion_events") or []),
                        "cross_cut_reid_events": [],
                    }

                gallery_last_shot[gid] = sid
                gallery_last_t[gid] = last_t_cur
                for fi_local, f_dict in s_masks.items():
                    if local_oid in f_dict:
                        global_masks_by_frame[s0 + int(fi_local)][gid] = f_dict[local_oid]

    # Step 4: Summarize unified global entities with physically valid INTRA-SHOT kinematics!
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

        entities_out.append(
            {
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
        )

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
        ),
        "overlay_path": saved_overlay,
        "detection_meta": {
            "mode": discovery_mode,
            "shots": per_shot_det_meta,
            "vram_telemetry": merged_det_vram,
        },
        "reid_vram_telemetry": reid_vram_report,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "vram_telemetry": merged_sam_vram,
    }
    if return_masks:
        out_dict["masks_by_frame"] = global_masks_by_frame
    return out_dict
