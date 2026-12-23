"""Pillar 2 v2.3: Prompt-Free Auto-Entity Discovery (Motion-Salient + Hand-Object Interaction)
& Cross-Cut Visual Re-Identification (Shot-Aware SAM 2.1 + Masked SigLIP2/Lab-HSV Hungarian Stitching).

Eliminates the two biggest real-world limitations of vanilla prompt-based tracking:
1. Prompt-Free Auto-Discovery (`prompts=None` / `""` / `"auto"`):
   - Combines camera-decoupled residual motion clusters (catches arbitrary unknown/OOV moving objects),
     hand-object interaction proximity & local contrast rescue (locks onto objects touched/manipulated
     by a hand even when stationary or unlabeled), and YOLOE generic open-vocab fusion.
   - Ranks entities by dynamic salience (hand-touched > actively moving > static) instead of static size.
2. Cross-Cut Global Re-ID (for BOTH prompt-free and explicit-prompt multi-shot videos):
   - Segments the clip along `camera_motion` shot boundaries so SAM 2.1 tracks cleanly inside each shot
     without cross-cut memory corruption (keeping SAM 2.1 warm across shots via `ModelHost`).
   - Extracts background-neutralized foreground crops (via SAM 2.1 masks) and computes dual-channel
     appearance descriptors: SigLIP 2 Base-NaFlex semantic embeddings (GPU, 1 batched pass) + strict
     mask-only Lab/HSV/HOG histograms (CPU tie-breaker & zero-GPU fallback).
   - Solves chronological 1-to-1 maximum-weight bipartite matching (Hungarian algorithm) against a
     persistent global entity gallery, maintaining Global IDs across hard cuts AND `A -> B -> A` cutaways
     while strictly rejecting visually distinct objects (`0` false merges).
"""

from __future__ import annotations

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
    has_explicit_prompts,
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
    {"vehicle", "car", "truck", "bus", "van", "boat"},
    {"bicycle", "motorcycle", "bike", "scooter"},
    {"animal", "dog", "cat", "bird", "horse", "bear", "swan", "pig", "goose"},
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
    """Normalized Euclidean gap between two boxes (0.0 if overlapping/touching)."""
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


# ---------------------------------------------------------------------------
# Part 1: Prompt-Free Motion-Salient + Hand-Object Interaction Discovery
# ---------------------------------------------------------------------------
def discover_motion_salient_seeds(
    shot_frames: list[np.ndarray],
    shot_flow_proposals: list[dict[str, Any]],
    *,
    max_seeds: int = 5,
    min_area_pct: float = 0.45,
    max_area_pct: float = 60.0,
) -> list[dict[str, Any]]:
    """Clusters camera-decoupled residual flow blobs temporally within one shot into clean seeds.

    Discovers arbitrary moving foreground objects with ZERO text prompts — even out-of-vocabulary
    or abstract objects completely unknown to object detectors.
    """
    n_frames = len(shot_frames)
    if n_frames < 2 or not shot_flow_proposals:
        return []
    h, w = shot_frames[0].shape[:2]

    # Collect valid per-frame residual blobs ordered chronologically
    entries: list[dict[str, Any]] = []
    for item in sorted(shot_flow_proposals, key=lambda x: int(x.get("frame_idx", 0))):
        fi = int(item.get("frame_idx", 0))
        if fi < 0 or fi >= n_frames:
            continue
        for p in item.get("proposals") or []:
            bn = p.get("bbox_norm")
            if not bn or len(bn) != 4:
                continue
            area_pct = float(p.get("area_pct") or (_box_area(bn) * 100.0))
            if area_pct < min_area_pct or area_pct > max_area_pct:
                continue
            rmag = float(p.get("mean_residual_px") or 0.0)
            if rmag < 1.8:
                continue
            entries.append(
                {
                    "fi": fi,
                    "bbox_norm": [float(v) for v in bn],
                    "area_pct": area_pct,
                    "rmag": rmag,
                }
            )
    if not entries:
        return []

    # Link blobs across nearby frames into temporal motion tracks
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
            cdist = math.hypot(cx - lcx, cy - lcy)
            # Fast moving objects can translate up to ~0.18*dt normalized width between frames
            if iou >= 0.12 or cdist <= 0.18 * dt:
                link_s = iou + max(0.0, 0.30 - cdist)
                if link_s > best_score:
                    best_score = link_s
                    best_ci = ci
        if best_ci >= 0:
            clusters[best_ci].append(ent)
        else:
            clusters.append([ent])

    seeds: list[dict[str, Any]] = []
    min_persist = 2 if n_frames >= 4 else 1
    for cl in clusters:
        uniq_frames = sorted({e["fi"] for e in cl})
        max_rmag = max(e["rmag"] for e in cl)
        mean_rmag = float(np.mean([e["rmag"] for e in cl]))
        if len(uniq_frames) < min_persist and max_rmag < 4.0:
            continue

        # Choose the cleanest representative frame (strong motion, well inside frame borders)
        def _border_sides(b: list[float]) -> int:
            return int(b[0] <= 0.02) + int(b[1] <= 0.02) + int(b[2] >= 0.98) + int(b[3] >= 0.98)

        def _rep_score(e: dict[str, Any]) -> float:
            b = e["bbox_norm"]
            bs = _border_sides(b)
            border_pen = 0.45 if bs >= 2 else (0.80 if bs == 1 else 1.0)
            # Reject projective homography explosion spikes (>65px/frame at 512px width)
            mag_use = min(e["rmag"], 25.0) if e["rmag"] <= 65.0 else 1.0
            return mag_use * math.sqrt(max(0.2, e["area_pct"])) * border_pen

        rep = max(cl, key=_rep_score)
        # Skip extreme RANSAC projective-corner blowups (>65px residual on frame borders)
        rep_borders = _border_sides(rep["bbox_norm"])
        if mean_rmag > 65.0 and rep_borders >= 1:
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
    # Deduplicate overlapping motion regions across the entire shot (prevents waves/trees stealing multiple slots)
    kept: list[dict[str, Any]] = []
    for s in seeds:
        if any(_box_iou(s["bbox_norm"], k["bbox_norm"]) >= 0.42 for k in kept):
            continue
        kept.append(s)
        if len(kept) >= max_seeds:
            break
    return kept


def _rescue_hand_adjacent_object(
    frame_rgb: np.ndarray,
    hand_bn: list[float],
    fi: int,
) -> dict[str, Any] | None:
    """Rescues an unlabeled/stationary object directly adjacent to a detected hand via local Lab contrast."""
    h, w = frame_rgb.shape[:2]
    zone_bn = _expand_box_norm(hand_bn, frac=0.60, min_pad=0.06)
    zx0, zy0, zx1, zy1 = [int(round(v)) for v in _norm_to_px(zone_bn, h, w)]
    hx0, hy0, hx1, hy1 = [int(round(v)) for v in _norm_to_px(hand_bn, h, w)]
    if zx1 - zx0 < 16 or zy1 - zy0 < 16:
        return None

    patch = frame_rgb[zy0:zy1, zx0:zx1]
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(np.float32)
    ph, pw = lab.shape[:2]

    # Estimate local background color from the outer 3px ring of the interaction zone
    border_mask = np.zeros((ph, pw), dtype=bool)
    b_t = min(3, max(1, min(ph, pw) // 8))
    border_mask[:b_t, :] = True
    border_mask[-b_t:, :] = True
    border_mask[:, :b_t] = True
    border_mask[:, -b_t:] = True

    # Mask out the hand itself inside the patch
    rel_hx0 = max(0, hx0 - zx0)
    rel_hy0 = max(0, hy0 - zy0)
    rel_hx1 = min(pw, hx1 - zx0)
    rel_hy1 = min(ph, hy1 - zy0)
    hand_mask = np.zeros((ph, pw), dtype=bool)
    hand_mask[rel_hy0:rel_hy1, rel_hx0:rel_hx1] = True
    bg_pix = lab[border_mask & (~hand_mask)]
    if bg_pix.shape[0] < 12:
        bg_pix = lab[border_mask]
    if bg_pix.shape[0] < 4:
        return None
    bg_med = np.median(bg_pix, axis=0)

    dist = np.linalg.norm(lab - bg_med[None, None, :], axis=-1)
    dist[hand_mask] = 0.0
    non_hand = dist[~hand_mask]
    if non_hand.size < 25:
        return None
    thr = max(24.0, float(np.percentile(non_hand, 78)))
    fg = ((dist >= thr) & (~hand_mask)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
    num_cc, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)

    best_cand: dict[str, Any] | None = None
    best_score = -1.0
    min_pix = max(32, int(0.003 * h * w))
    max_pix = int(0.28 * h * w)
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
        if _box_iou(cand_bn, hand_bn) >= 0.55:
            continue
        gap = _box_edge_distance(cand_bn, hand_bn)
        if gap > 0.08:
            continue
        contrast = float(dist[cy0 - zy0 : cy0 - zy0 + ch, cx0 - zx0 : cx0 - zx0 + cw].mean())
        sc = contrast * math.sqrt(area) / (1.0 + 8.0 * gap)
        if sc > best_score:
            best_score = sc
            padded_bn = _expand_box_norm(cand_bn, frac=0.05, min_pad=0.008)
            best_cand = {
                "seed_frame_idx": int(fi),
                "label": "hand_manipulated_object",
                "conf": round(min(0.88, 0.50 + contrast / 160.0), 4),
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

    rescued: list[dict[str, Any]] = []
    for hdet in hand_dets:
        h_fi = int(hdet.get("seed_frame_idx", 0))
        if h_fi < 0 or h_fi >= len(shot_frames):
            continue
        h_bn = [float(v) for v in hdet["bbox_norm"]]
        h_area = max(1e-5, _box_area(h_bn))
        zone_bn = _expand_box_norm(h_bn, frac=0.50, min_pad=0.05)

        matched_any = False
        for cand in candidates:
            c_bn = cand["bbox_norm"]
            c_lbl = str(cand.get("label", "")).lower()
            if c_lbl == "hand" or _box_iou(c_bn, h_bn) >= 0.65:
                continue
            # Do not flag a full-body person enclosing their own hand as a "touched object"
            if c_lbl == "person" and _box_area(c_bn) >= 3.0 * h_area and _box_containment(h_bn, c_bn) >= 0.60:
                continue
            # Temporal match: within +-3 frames (or persistent object in same shot)
            if abs(int(cand.get("seed_frame_idx", 0)) - h_fi) > 3 and int(cand.get("motion_frames", 0)) < 2:
                continue
            if _box_iou(c_bn, zone_bn) > 0.0 or _box_edge_distance(c_bn, h_bn) <= 0.06:
                cand["hand_touched"] = True
                cand["hand_contact_frame_idx"] = h_fi
                src = str(cand.get("discovery_source") or "yoloe")
                if "hand" not in src:
                    cand["discovery_source"] = f"{src}+hand_interaction"
                matched_any = True

        if not matched_any:
            local_obj = _rescue_hand_adjacent_object(shot_frames[h_fi], h_bn, h_fi)
            if local_obj is not None:
                # Avoid duplicating an already-rescued object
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
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Discovers entity seed boxes inside a single shot (explicit-prompt OR prompt-free auto mode)."""
    n_frames = len(shot_frames)
    if n_frames == 0:
        return [], {"mode": "none", "detections": 0}
    h, w = shot_frames[0].shape[:2]

    # Choose shot anchor frames: start, peak-motion frame (if known), and 2/3 point
    anchors = {0}
    if n_frames >= 5:
        anchors.add(n_frames // 2)
    if n_frames >= 10:
        anchors.add((2 * n_frames) // 3)
    if shot_flow_proposals:
        peak_item = max(shot_flow_proposals, key=lambda x: float(x.get("p95_px") or 0.0))
        p_fi = max(0, min(n_frames - 1, int(peak_item.get("frame_idx", 0))))
        anchors.add(p_fi)
    anchor_list = sorted(anchors)[:3]

    explicit = has_explicit_prompts(prompts)
    if explicit:
        y_seeds, y_meta = detect_entities_yoloe(
            shot_frames,
            prompts=prompts,
            anchor_indices=anchor_list,
            conf_thresh=conf_thresh,
            max_entities=max_entities,
            use_gpu=use_gpu,
            host=host,
        )
        for s in y_seeds:
            s.setdefault("discovery_source", "explicit_prompt")
            s.setdefault("hand_touched", False)
            s.setdefault("motion_px", 0.0)
        return y_seeds, {
            "mode": "explicit_prompt",
            "yoloe_meta": y_meta,
            "motion_candidates": 0,
            "hand_detections": 0,
            "selected": len(y_seeds),
        }

    # --- Prompt-Free Auto-Discovery Mode ---
    # 1. Camera-decoupled motion-salient clusters (0 VRAM, catches arbitrary OOV objects!)
    motion_seeds = discover_motion_salient_seeds(
        shot_frames,
        shot_flow_proposals or [],
        max_seeds=max(max_entities + 2, 6),
    )

    # 2. Generic YOLOE pass (for semantic naming + hand detection), gracefully skipped if unavailable
    y_all: list[dict[str, Any]] = []
    y_meta: dict[str, Any] = {"backend": "skipped_cpu"}
    if use_gpu:
        y_all, y_meta = detect_entities_yoloe(
            shot_frames,
            prompts=AUTO_DISCOVERY_PROMPTS,
            anchor_indices=anchor_list,
            conf_thresh=max(0.24, float(conf_thresh)),
            max_entities=max(8, max_entities * 2),
            use_gpu=use_gpu,
            host=host,
        )

    hand_dets: list[dict[str, Any]] = [d for d in y_all if str(d.get("label", "")).lower() == "hand"]
    if hand_boxes_by_frame:
        for h_fi, boxes in hand_boxes_by_frame.items():
            if 0 <= int(h_fi) < n_frames:
                for bn in boxes:
                    bn_f = [float(v) for v in bn]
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

    # 3. Cross-fuse motion-salient proposals with YOLOE detections
    fused: list[dict[str, Any]] = []
    used_y: set[int] = set()
    for ms in motion_seeds:
        best_yi = -1
        best_ov = 0.0
        for yi, yd in enumerate(y_objs):
            if yi in used_y:
                continue
            if abs(int(yd["seed_frame_idx"]) - int(ms["seed_frame_idx"])) > 3:
                continue
            ov = max(
                _box_iou(ms["bbox_norm"], yd["bbox_norm"]),
                0.75 * _box_containment(ms["bbox_norm"], yd["bbox_norm"]),
            )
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
            merged["hand_touched"] = False
            fused.append(merged)
        else:
            fused.append(ms)

    # Retain remaining non-overlapping YOLOE objects as secondary static/background candidates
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
    #    hand-touched > motion+yoloe (verified moving object) > interior motion_salient / salient yoloe_generic
    #    Crucially, when a cameraman smoothly tracks a car/boat, the subject sits centered while background edges
    #    generate residual flow -> cap pure unlabeled `motion_salient` slots if crisp semantic objects exist!
    def _rank_score(c: dict[str, Any]) -> float:
        src = str(c.get("discovery_source") or "")
        hand_b = 2.8 if c.get("hand_touched") else 0.0
        m_px = float(c.get("motion_px") or 0.0)
        m_fr = int(c.get("motion_frames") or 0)
        conf = float(c.get("conf") or 0.5)
        area = float(c.get("area_norm") or _box_area(c["bbox_norm"]))
        b = c["bbox_norm"]
        b_sides = int(b[0] <= 0.02) + int(b[1] <= 0.02) + int(b[2] >= 0.98) + int(b[3] >= 0.98)

        if "motion+yoloe" in src:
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
            # Crisp semantic foreground object (rescues camera-tracked subjects with low relative image flow!)
            mot_b = 0.0
            cx, cy = _box_center(b)
            center_prior = max(0.0, 0.35 - 0.5 * math.hypot(cx - 0.5, cy - 0.5))
            sem_b = 1.15 * conf + center_prior + (0.25 * math.sqrt(min(0.35, area)))

        area_b = 0.18 if (0.01 <= area <= 0.45) else (-0.15 if area < 0.006 else 0.0)
        return hand_b + mot_b + sem_b + area_b

    fused.sort(key=lambda c: -_rank_score(c))

    has_semantic_cands = any(str(c.get("discovery_source") or "") != "motion_salient" for c in fused)
    max_pure_motion = max(1, max_entities - 3) if has_semantic_cands else max_entities
    pure_motion_used = 0

    # Deduplicate heavily overlapping seeds before passing to SAM 2.1
    selected: list[dict[str, Any]] = []
    for c in fused:
        src = str(c.get("discovery_source") or "")
        if src == "motion_salient" and (not c.get("hand_touched")) and pure_motion_used >= max_pure_motion:
            continue
        if any(_box_iou(c["bbox_norm"], s["bbox_norm"]) >= 0.48 for s in selected):
            continue
        c.pop("_salience", None)
        selected.append(c)
        if src == "motion_salient" and (not c.get("hand_touched")):
            pure_motion_used += 1
        if len(selected) >= max_entities:
            break

    return selected, {
        "mode": "prompt_free_auto",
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
    lab_hist: np.ndarray       # L2-normalized sqrt Lab a+b+L histogram (all foreground pixels)
    split_lab_hist: np.ndarray # L2-normalized sqrt top-half + bottom-half Lab histogram (spatial Re-ID layout)
    hog_hist: np.ndarray       # L2-normalized 8-bin foreground gradient orientation histogram
    chroma_ratio: float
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
    """Extracts background-neutralized RGB crops + strict mask-only HSV/Lab/HOG appearance signatures."""
    if not shot_frames:
        return None
    h, w = shot_frames[0].shape[:2]
    scored_frames: list[tuple[float, int, np.ndarray]] = []
    max_area = 0
    for fi, f_dict in masks_by_frame.items():
        m = f_dict.get(local_oid)
        if m is None:
            continue
        area = int(m.sum())
        if area < 24:
            continue
        if area > max_area:
            max_area = area
        scored_frames.append((float(area), fi, m))

    if not scored_frames:
        return None

    # Keep frames with >= 50% of max visible mask area, evenly distributed across the shot
    good = [item for item in scored_frames if item[0] >= 0.50 * max_area]
    good.sort(key=lambda x: x[1])
    if len(good) > max_samples:
        pick_idxs = np.linspace(0, len(good) - 1, max_samples).round().astype(int).tolist()
        chosen = [good[i] for i in pick_idxs]
    else:
        chosen = good

    crops_rgb: list[np.ndarray] = []
    hs_acc = np.zeros((12 * 6,), dtype=np.float32)
    lab_acc = np.zeros((16 + 16 + 12,), dtype=np.float32)
    split_lab_acc = np.zeros((2 * (12 + 12 + 8),), dtype=np.float32)
    hog_acc = np.zeros((8,), dtype=np.float32)
    chroma_ratios: list[float] = []
    area_pcts: list[float] = []

    for _, fi, m_bool in chosen:
        rgb = shot_frames[fi]
        if m_bool.shape != (h, w):
            m_bool = cv2.resize(m_bool.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        ys, xs = np.where(m_bool)
        if ys.size < 20:
            continue
        area_pcts.append(100.0 * float(ys.size) / float(max(1, h * w)))
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        pad_x = max(2, int(round(0.04 * (x1 - x0))))
        pad_y = max(2, int(round(0.04 * (y1 - y0))))
        cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
        cx1, cy1 = min(w, x1 + pad_x), min(h, y1 + pad_y)

        crop = rgb[cy0:cy1, cx0:cx1].copy()
        crop_m = m_bool[cy0:cy1, cx0:cx1]
        # Background-neutralized crop for SigLIP 2: keep 100% foreground, softly attenuate background
        soft_crop = crop.astype(np.float32)
        soft_crop[~crop_m] = soft_crop[~crop_m] * 0.20 + 128.0 * 0.80
        soft_u8 = np.clip(soft_crop, 0, 255).astype(np.uint8)
        if soft_u8.shape[0] < 32 or soft_u8.shape[1] < 32:
            scale = max(32.0 / max(1, soft_u8.shape[0]), 32.0 / max(1, soft_u8.shape[1]))
            soft_u8 = cv2.resize(
                soft_u8,
                (max(32, int(round(soft_u8.shape[1] * scale))), max(32, int(round(soft_u8.shape[0] * scale)))),
                interpolation=cv2.INTER_CUBIC,
            )
        crops_rgb.append(soft_u8)

        # Strict mask-only HSV & Lab histograms (zero background leakage!)
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
        # If mask is a solid coarse rectangle (e.g. CPU bbox fallback around an optical flow proposal),
        # suppress pixels matching the surrounding crop background ring so Shot 0 vs Shot 2 backgrounds
        # don't dominate the appearance histogram. Real pixel-tight SAM 2.1 silhouettes stay untouched!
        eff_m = crop_m
        box_area_px = max(1, (x1 - x0) * (y1 - y0))
        fill_ratio = float(crop_m.sum()) / float(box_area_px)
        if fill_ratio >= 0.95 and (~crop_m).sum() >= 16:
            bg_ring_lab = lab[~crop_m].astype(np.float32)
            bg_med = np.median(bg_ring_lab, axis=0)
            fg_dist = np.linalg.norm(lab.astype(np.float32) - bg_med[None, None, :], axis=-1)
            refined = crop_m & (fg_dist >= 22.0)
            if int(refined.sum()) >= max(24, int(0.18 * int(crop_m.sum()))):
                eff_m = refined

        fg_hsv = hsv[eff_m]
        fg_lab = lab[eff_m]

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
        lab_cat = np.concatenate(
            [
                la_h.astype(np.float32) / max(1.0, float(la_h.sum())),
                lb_h.astype(np.float32) / max(1.0, float(lb_h.sum())),
                ll_h.astype(np.float32) / max(1.0, float(ll_h.sum())),
            ]
        )
        lab_acc += lab_cat

        # Top-half vs bottom-half foreground spatial color layout (separates distinct people/vehicles!)
        mid_y = crop.shape[0] // 2
        top_lab = lab[: max(1, mid_y), :][eff_m[: max(1, mid_y), :]]
        bot_lab = lab[max(1, mid_y) :, :][eff_m[max(1, mid_y) :, :]]
        if top_lab.shape[0] < 6:
            top_lab = fg_lab
        if bot_lab.shape[0] < 6:
            bot_lab = fg_lab
        parts_h = []
        for sub_l in (top_lab, bot_lab):
            sa, _ = np.histogram(sub_l[:, 1], bins=12, range=(0, 256))
            sb, _ = np.histogram(sub_l[:, 2], bins=12, range=(0, 256))
            sl, _ = np.histogram(sub_l[:, 0], bins=8, range=(0, 256))
            parts_h.extend(
                [
                    sa.astype(np.float32) / max(1.0, float(sa.sum())),
                    sb.astype(np.float32) / max(1.0, float(sb.sum())),
                    sl.astype(np.float32) / max(1.0, float(sl.sum())),
                ]
            )
        split_lab_acc += np.concatenate(parts_h)

        # Mask-only 8-bin gradient orientation histogram (shape/texture cue)
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
        fg_mag = mag[eff_m]
        fg_ang = ang[eff_m]
        hog_h, _ = np.histogram(fg_ang, bins=8, range=(0.0, 180.0), weights=fg_mag)
        h_sum = float(hog_h.sum())
        if h_sum > 1e-4:
            hog_acc += hog_h.astype(np.float32) / h_sum

    if not crops_rgb:
        return None

    # Hellinger sqrt-L2 normalization (true Bhattacharyya cosine in [0, 1])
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
        lab_hist=_sqrt_l2(lab_acc),
        split_lab_hist=_sqrt_l2(split_lab_acc),
        hog_hist=_l2(hog_acc),
        chroma_ratio=float(np.mean(chroma_ratios)) if chroma_ratios else 0.0,
        mean_area_pct=float(np.mean(area_pcts)) if area_pcts else 0.0,
    )


def _compute_appearance_similarity(
    a: _TrackletAppearance,
    b: _TrackletAppearance,
) -> tuple[float, float | None, float]:
    """Computes fused cross-cut appearance similarity `(fused_sim, sem_cos, color_tex_sim)`."""
    lab_sim = float(np.dot(a.lab_hist, b.lab_hist))
    split_sim = float(np.dot(a.split_lab_hist, b.split_lab_hist))
    hs_norm_ok = float(np.linalg.norm(a.hs_hist)) > 0.1 and float(np.linalg.norm(b.hs_hist)) > 0.1
    hs_sim = float(np.dot(a.hs_hist, b.hs_hist)) if hs_norm_ok else lab_sim

    # Weight chromatic HS strongly when either tracklet is chromatic (separates red car vs blue car!)
    # and lean on global + top/bottom spatial Lab when both are achromatic.
    max_chroma = max(a.chroma_ratio, b.chroma_ratio)
    chroma_gap = abs(a.chroma_ratio - b.chroma_ratio)
    if max_chroma >= 0.25 and hs_norm_ok:
        color_sim = 0.45 * hs_sim + 0.30 * lab_sim + 0.25 * split_sim
        if chroma_gap >= 0.45:
            color_sim *= max(0.55, 1.0 - 0.50 * chroma_gap)
    else:
        color_sim = 0.55 * lab_sim + 0.45 * split_sim

    hog_sim = float(np.dot(a.hog_hist, b.hog_hist)) if (np.linalg.norm(a.hog_hist) > 0.1 and np.linalg.norm(b.hog_hist) > 0.1) else color_sim
    color_tex_sim = float(np.clip(0.84 * color_sim + 0.16 * hog_sim, 0.0, 1.0))

    sem_cos: float | None = None
    if a.sem_emb is not None and b.sem_emb is not None:
        sem_cos = float(np.dot(a.sem_emb, b.sem_emb))
        # Calibrate SigLIP 2 Base-NaFlex conical anisotropy (unrelated masked crops sit around ~0.60-0.78,
        # while same-instance cross-cut crops sit at ~0.88-0.99).
        sem_cal = float(np.clip((sem_cos - 0.60) / 0.40, 0.0, 1.0))
        fused = 0.58 * sem_cal + 0.42 * color_tex_sim
        # Strict dual-channel gates reject BOTH unrelated gray-cutout objects AND different-color distractors
        if sem_cos < 0.82:
            fused = min(fused, 0.54)
        if color_tex_sim < 0.60 and sem_cos < 0.94:
            fused = min(fused, 0.58)
        # Tiny low-res background specks (<1.2% area) are visually ambiguous across cuts -> require extra proof
        if min(a.mean_area_pct, b.mean_area_pct) < 1.2 and (sem_cos < 0.92 or color_tex_sim < 0.72):
            fused = min(fused, 0.56)
    else:
        fused = color_tex_sim

    # Label compatibility adjustment (generic auto-discovered labels act as wildcards)
    la, lb = a.label.strip().lower(), b.label.strip().lower()
    if la not in GENERIC_ENTITY_LABELS and lb not in GENERIC_ENTITY_LABELS:
        if la == lb:
            fused = min(1.0, fused + 0.02)
        elif (not _are_labels_compatible(la, lb)) and min(a.conf, b.conf) >= 0.45:
            fused = max(0.0, fused - 0.25)

    return float(np.clip(fused, 0.0, 1.0)), (round(sem_cos, 4) if sem_cos is not None else None), round(color_tex_sim, 4)


def _solve_max_weight_bipartite(sim_mat: np.ndarray) -> list[tuple[int, int]]:
    """Exact 1-to-1 maximum-weight bipartite assignment via SciPy Hungarian (with pure-NumPy greedy fallback)."""
    if sim_mat.size == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment

        r_ind, c_ind = linear_sum_assignment(-sim_mat)
        return [(int(r), int(c)) for r, c in zip(r_ind, c_ind)]
    except Exception:
        used_r: set[int] = set()
        used_c: set[int] = set()
        pairs: list[tuple[int, int]] = []
        flat_order = np.argsort(-sim_mat.ravel())
        ncols = sim_mat.shape[1]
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
) -> list[dict[str, int]]:
    """Normalizes camera_motion shot summaries into clean contiguous `[start_idx, end_idx]` ranges."""
    if n_frames <= 0:
        return []
    if not shots or len(shots) <= 1:
        return [{"shot_id": 0, "start_idx": 0, "end_idx": n_frames - 1}]

    cleaned: list[dict[str, int]] = []
    for idx, sh in enumerate(shots):
        s0 = max(0, min(n_frames - 1, int(sh.get("start_idx", 0))))
        s1 = max(s0, min(n_frames - 1, int(sh.get("end_idx", n_frames - 1))))
        if cleaned and s0 <= cleaned[-1]["end_idx"]:
            s0 = cleaned[-1]["end_idx"] + 1
            if s0 > s1:
                continue
        cleaned.append({"shot_id": int(sh.get("shot_id", idx)), "start_idx": s0, "end_idx": s1})

    if not cleaned:
        return [{"shot_id": 0, "start_idx": 0, "end_idx": n_frames - 1}]
    # Merge tiny 1-frame transition flashes into their neighbor to avoid degenerate 1-frame SAM2 sessions
    merged: list[dict[str, int]] = []
    for sh in cleaned:
        if merged and (sh["end_idx"] - sh["start_idx"] + 1) < 2:
            merged[-1]["end_idx"] = sh["end_idx"]
        else:
            merged.append(sh)
    if len(merged) >= 2 and (merged[0]["end_idx"] - merged[0]["start_idx"] + 1) < 2:
        merged[1]["start_idx"] = merged[0]["start_idx"]
        merged.pop(0)
    for new_sid, sh in enumerate(merged):
        sh["shot_id"] = new_sid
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
    """Unified v2.3 Pillar-2 tracker: Prompt-Free Auto-Discovery + Shot-Aware Cross-Cut Re-ID.

    - Single-shot clip: runs prompt-free discovery (or explicit YOLOE prompts) + 1 SAM 2.1 pass (0 extra overhead).
    - Multi-shot clip (`len(shots) >= 2`): discovers & propagates per-shot with warm SAM 2.1, then encodes
      foreground-masked crops with SigLIP 2 (GPU) + Lab/HSV/HOG (CPU) and stitches Global IDs via exact
      1-to-1 Hungarian matching across hard cuts and `A -> B -> A` cutaways.
    """
    if len(frames_rgb) != len(timestamps):
        raise ValueError(f"frames_rgb length ({len(frames_rgb)}) != timestamps length ({len(timestamps)})")
    t0 = time.perf_counter()
    t_len = len(frames_rgb)
    if t_len == 0:
        return {
            "backend": "none",
            "discovery_mode": "none",
            "entity_count": 0,
            "entities": [],
            "shot_count": 0,
            "total_occlusion_reentries": 0,
            "cross_cut_reid_count": 0,
            "hand_interacted_count": 0,
            "auto_discovered_count": 0,
            "overlay_path": None,
            "elapsed_sec": 0.0,
            "vram_telemetry": {},
        }

    norm_frames = [_normalize_rgb_u8(f) for f in frames_rgb]
    h, w = norm_frames[0].shape[:2]
    mh = host or get_model_host()
    shot_ranges = _build_shot_ranges(t_len, shots)
    n_shots = len(shot_ranges)
    discovery_mode = "explicit_prompt" if has_explicit_prompts(prompts) else "prompt_free_auto"

    shot_ids_by_frame = [0] * t_len
    for sh in shot_ranges:
        for fi in range(sh["start_idx"], sh["end_idx"] + 1):
            shot_ids_by_frame[fi] = sh["shot_id"]

    # Step 1: Discover seeds for EVERY shot BEFORE loading SAM 2.1 (preserves strict serial GPU ModelHost!)
    per_shot_seeds: dict[int, list[dict[str, Any]]] = {}
    per_shot_det_meta: list[dict[str, Any]] = []
    det_vram_reports: list[dict[str, Any]] = []

    for sh in shot_ranges:
        sid = sh["shot_id"]
        s0, s1 = sh["start_idx"], sh["end_idx"]
        s_frames = norm_frames[s0 : s1 + 1]
        if seed_overrides_by_shot is not None and sid in seed_overrides_by_shot:
            s_seeds = [dict(x) for x in seed_overrides_by_shot[sid]]
            for s in s_seeds:
                if "bbox_px" not in s and "bbox_norm" in s:
                    s["bbox_px"] = _norm_to_px(s["bbox_norm"], h, w)
                elif "bbox_norm" not in s and "bbox_px" in s:
                    bx = s["bbox_px"]
                    s["bbox_norm"] = [round(bx[0] / w, 4), round(bx[1] / h, 4), round(bx[2] / w, 4), round(bx[3] / h, 4)]
                s.setdefault("discovery_source", "override")
                s.setdefault("hand_touched", False)
            per_shot_seeds[sid] = s_seeds
            per_shot_det_meta.append({"shot_id": sid, "mode": "override", "selected": len(s_seeds)})
            continue

        # Remap flow proposals & hand boxes into shot-local frame indices
        s_flow: list[dict[str, Any]] = []
        for fp in flow_frame_proposals or []:
            gfi = int(fp.get("frame_idx", -1))
            if s0 < gfi <= s1:
                remapped = dict(fp)
                remapped["frame_idx"] = gfi - s0
                s_flow.append(remapped)

        s_hands: dict[int, list[list[float]]] | None = None
        if hand_boxes_by_frame:
            tmp_h = {gfi - s0: boxes for gfi, boxes in hand_boxes_by_frame.items() if s0 <= gfi <= s1}
            if tmp_h:
                s_hands = tmp_h

        s_seeds, s_meta = discover_shot_entities(
            s_frames,
            prompts=prompts,
            shot_flow_proposals=s_flow,
            hand_boxes_by_frame=s_hands,
            max_entities=max_entities,
            conf_thresh=conf_thresh,
            use_gpu=use_gpu,
            host=mh,
        )
        per_shot_seeds[sid] = s_seeds
        s_meta["shot_id"] = sid
        per_shot_det_meta.append(s_meta)
        y_vr = ((s_meta.get("yoloe_meta") or {}).get("vram_telemetry")) or {}
        if y_vr:
            det_vram_reports.append(y_vr)

    if not any(per_shot_seeds.values()):
        return {
            "backend": "no_entities_discovered",
            "discovery_mode": discovery_mode,
            "entity_count": 0,
            "entities": [],
            "shot_count": n_shots,
            "total_occlusion_reentries": 0,
            "cross_cut_reid_count": 0,
            "hand_interacted_count": 0,
            "auto_discovered_count": 0,
            "overlay_path": None,
            "detection_meta": {"mode": discovery_mode, "shots": per_shot_det_meta},
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "vram_telemetry": {},
        }

    # Step 2: Run SAM 2.1 propagation per shot (keep SAM 2.1 warm across shots, unload ONCE after last shot!)
    shot_prop_results: dict[int, dict[str, Any]] = {}
    sam_vram_report: dict[str, Any] = {}
    sam_backend = "none"
    try:
        active_sids = [sh["shot_id"] for sh in shot_ranges if per_shot_seeds.get(sh["shot_id"])]
        for idx_s, sh in enumerate(shot_ranges):
            sid = sh["shot_id"]
            s_seeds = per_shot_seeds.get(sid) or []
            if not s_seeds:
                continue
            s0, s1 = sh["start_idx"], sh["end_idx"]
            s_frames = norm_frames[s0 : s1 + 1]
            s_ts = timestamps[s0 : s1 + 1]
            is_last_active = sid == active_sids[-1]
            prop = propagate_entities_sam2(
                s_frames,
                s_ts,
                s_seeds,
                use_gpu=use_gpu,
                host=mh,
                overlay_path=None,
                return_masks=True,
                unload_after=is_last_active,
            )
            shot_prop_results[sid] = prop
            if prop.get("backend") and prop["backend"] != "none":
                sam_backend = str(prop["backend"])
            if prop.get("vram_telemetry"):
                sam_vram_report = prop["vram_telemetry"]
    finally:
        if use_gpu and n_shots >= 2:
            mh.unload()

    # Step 3: Extract foreground-masked appearances & run Cross-Cut Re-ID when n_shots >= 2
    reid_backend = "single_shot_direct"
    reid_vram_report: dict[str, Any] = {}
    global_masks_by_frame: dict[int, dict[int, np.ndarray]] = {fi: {} for fi in range(t_len)}
    global_meta: dict[int, dict[str, Any]] = {}  # gid -> aggregated metadata + events
    next_gid = 1

    # Helper to find the cut timestamp separating two shots
    def _cut_t_between(prev_shot_id: int, cur_shot_id: int) -> float:
        cur_s0 = shot_ranges[cur_shot_id]["start_idx"]
        t_bound = float(timestamps[cur_s0])
        if cut_timestamps:
            nearest = min(cut_timestamps, key=lambda ct: abs(float(ct) - t_bound))
            if abs(float(nearest) - t_bound) <= 1.0:
                return round(float(nearest), 3)
        return round(t_bound, 3)

    if n_shots <= 1:
        # Fast single-shot path (zero Re-ID overhead)
        sh = shot_ranges[0]
        sid = sh["shot_id"]
        prop = shot_prop_results.get(sid) or {}
        s_seeds = per_shot_seeds.get(sid) or []
        s_masks = prop.get("masks_by_frame") or {}
        for ent_d, seed_d in zip(prop.get("entities") or [], s_seeds):
            local_oid = int(ent_d["obj_id"])
            gid = next_gid
            next_gid += 1
            for fi_local, f_dict in s_masks.items():
                if local_oid in f_dict:
                    global_masks_by_frame[sh["start_idx"] + fi_local][gid] = f_dict[local_oid]
            global_meta[gid] = {
                "label": str(ent_d.get("label") or seed_d.get("label") or f"obj_{gid}"),
                "conf": float(ent_d.get("seed_conf", seed_d.get("conf", 1.0))),
                "seed_frame_idx": sh["start_idx"] + int(ent_d.get("seed_frame_idx", 0)),
                "seed_bbox_norm": ent_d.get("seed_bbox_norm"),
                "discovery_source": str(seed_d.get("discovery_source") or discovery_mode),
                "hand_touched": bool(seed_d.get("hand_touched", False)),
                "shot_ids_present": [sid],
                "occlusion_events": list(ent_d.get("occlusion_events") or []),
                "cross_cut_reid_events": [],
            }
    else:
        # Multi-shot Cross-Cut Re-ID path
        shot_tracklets: dict[int, list[tuple[dict[str, Any], dict[str, Any], _TrackletAppearance]]] = {}
        all_crops: list[np.ndarray] = []
        crop_slices: list[tuple[_TrackletAppearance, int, int]] = []

        for sh in shot_ranges:
            sid = sh["shot_id"]
            prop = shot_prop_results.get(sid) or {}
            s_seeds = per_shot_seeds.get(sid) or []
            s_masks = prop.get("masks_by_frame") or {}
            s_frames = norm_frames[sh["start_idx"] : sh["end_idx"] + 1]
            t_list: list[tuple[dict[str, Any], dict[str, Any], _TrackletAppearance]] = []
            for ent_d, seed_d in zip(prop.get("entities") or [], s_seeds):
                if int(ent_d.get("visible_frames", 0)) < 1:
                    continue
                local_oid = int(ent_d["obj_id"])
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

        # Single batched GPU SigLIP 2 pass over ALL foreground-masked tracklet crops!
        siglip_used = False
        if use_gpu and all_crops:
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
                            nrm = float(np.linalg.norm(mean_e))
                            app.sem_emb = (mean_e / nrm) if nrm > 1e-8 else mean_e
                        siglip_used = True
            except Exception as exc:
                logger.warning("SigLIP 2 crop Re-ID unavailable (%s); falling back to CPU Lab/HSV/HOG Re-ID", exc)

        reid_backend = "siglip2_masked+hsv_lab_hungarian" if siglip_used else "cpu_hsv_lab_hog_hungarian"
        eff_thresh = float(reid_thresh_gpu) if siglip_used else float(reid_thresh_cpu)

        # Persistent global gallery across shots (supports direct adjacent cuts AND A->B->A cutaways!)
        gallery_proto: dict[int, _TrackletAppearance] = {}
        gallery_last_shot: dict[int, int] = {}
        gallery_last_t: dict[int, float] = {}

        for sh in shot_ranges:
            sid = sh["shot_id"]
            s0 = sh["start_idx"]
            t_list = shot_tracklets.get(sid) or []
            if not t_list:
                continue
            prop = shot_prop_results[sid]
            s_masks = prop.get("masks_by_frame") or {}

            matched_map: dict[int, tuple[int, float, float | None, float]] = {}  # t_idx -> (gid, sim, sem, col)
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
                last_t_cur = float(spans[-1][1]) if spans else float(timestamps[sh["end_idx"]])

                if ti in matched_map:
                    gid, s_val, sem_c, col_s = matched_map[ti]
                    prev_sid = gallery_last_shot[gid]
                    prev_t = gallery_last_t[gid]
                    gm = global_meta[gid]
                    gm["shot_ids_present"].append(sid)
                    gm["hand_touched"] = bool(gm["hand_touched"] or app_cur.hand_touched)
                    # Upgrade generic label to concrete semantic label if newly recognized
                    if gm["label"].lower() in GENERIC_ENTITY_LABELS and app_cur.label.lower() not in GENERIC_ENTITY_LABELS:
                        gm["label"] = app_cur.label
                        gm["conf"] = max(gm["conf"], app_cur.conf)
                    gm["occlusion_events"].extend(list(ent_d.get("occlusion_events") or []))
                    gm["cross_cut_reid_events"].append(
                        {
                            "from_shot": int(prev_sid),
                            "to_shot": int(sid),
                            "cut_t": _cut_t_between(prev_sid, sid),
                            "before_t": round(prev_t, 3),
                            "after_t": round(first_t_cur, 3),
                            "similarity": round(float(s_val), 4),
                            "sem_sim": sem_c,
                            "color_sim": col_s,
                            "backend": reid_backend,
                        }
                    )
                    # Running EMA prototype update so appearance adapts smoothly across gradual lighting/angle drift
                    proto = gallery_proto[gid]
                    proto.hs_hist = proto.hs_hist * 0.65 + app_cur.hs_hist * 0.35
                    n_hs = float(np.linalg.norm(proto.hs_hist))
                    if n_hs > 1e-8:
                        proto.hs_hist /= n_hs
                    proto.lab_hist = proto.lab_hist * 0.65 + app_cur.lab_hist * 0.35
                    n_lab = float(np.linalg.norm(proto.lab_hist))
                    if n_lab > 1e-8:
                        proto.lab_hist /= n_lab
                    proto.split_lab_hist = proto.split_lab_hist * 0.65 + app_cur.split_lab_hist * 0.35
                    n_slab = float(np.linalg.norm(proto.split_lab_hist))
                    if n_slab > 1e-8:
                        proto.split_lab_hist /= n_slab
                    proto.hog_hist = proto.hog_hist * 0.65 + app_cur.hog_hist * 0.35
                    n_hog = float(np.linalg.norm(proto.hog_hist))
                    if n_hog > 1e-8:
                        proto.hog_hist /= n_hog
                    if proto.sem_emb is not None and app_cur.sem_emb is not None:
                        comb = proto.sem_emb * 0.65 + app_cur.sem_emb * 0.35
                        n_sem = float(np.linalg.norm(comb))
                        proto.sem_emb = (comb / n_sem) if n_sem > 1e-8 else comb
                    proto.label = gm["label"]
                else:
                    gid = next_gid
                    next_gid += 1
                    gallery_proto[gid] = app_cur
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
                        global_masks_by_frame[s0 + fi_local][gid] = f_dict[local_oid]

    # Step 4: Summarize unified global entities across the full clip timeline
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

        # Contiguous visible spans broken cleanly at shot boundaries or gaps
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
        if vis_idxs:
            f_first, f_last = vis_idxs[0], vis_idxs[-1]
            c0, c1 = centroids[f_first], centroids[f_last]
            dx = (c1[0] - c0[0]) if (c0 and c1) else 0.0
            dy = (c1[1] - c0[1]) if (c0 and c1) else 0.0
            start_b, end_b = bboxes_norm[f_first], bboxes_norm[f_last]
            mean_area = float(np.mean([areas_pct[i] for i in vis_idxs]))
        else:
            f_first = gm["seed_frame_idx"]
            dx = dy = 0.0
            start_b = end_b = None
            mean_area = 0.0

        traj_samples: list[dict[str, Any]] = []
        if vis_idxs:
            step_s = max(1, len(vis_idxs) // 8)
            for fi in vis_idxs[::step_s][:8]:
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
            if "motion" in str(e.get("discovery_source", "")) or "hand" in str(e.get("discovery_source", ""))
        ),
        "overlay_path": saved_overlay,
        "detection_meta": {
            "mode": discovery_mode,
            "shots": per_shot_det_meta,
            "vram_telemetry": det_vram_reports[-1] if det_vram_reports else {},
        },
        "reid_vram_telemetry": reid_vram_report,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "vram_telemetry": sam_vram_report,
    }
    if return_masks:
        out_dict["masks_by_frame"] = global_masks_by_frame
    return out_dict
