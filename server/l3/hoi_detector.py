"""Pillar 2 v2.4: Real-Video Dual-Regime Hand Detector & Pixel-Mask Hand-Object Interaction (HOI) Engine.

Solves BOTH real-video HOI failures uncovered by the v2.3 empirical audit:
1. Real bare-hand detection across close-up AND wide-angle scenes:
   - Regime A (Close-up / Egocentric / Desktop): MediaPipe `HandLandmarker` (21-point 3D hand skeleton,
     CPU-only `0 MB` VRAM, ~8-15 ms/frame) using `hand_landmarker.task` (~7.8 MB).
   - Regime B (Wide-angle / Sports / Gloved Hands): Ultralytics `yolo26n-pose.pt` (17 body keypoints,
     ~7.9 MB, ~13 ms GPU) providing exact `person` boxes + `elbow -> wrist` hand extrapolation AND
     high-res `256x256` wrist-crop refinement fed back into MediaPipe `HandLandmarker`.
2. Pixel-Mask HOI Contact Tagging + SAM 2.1 Mask-Offset Held-Object Rescue:
   - Replaces coarse bbox overlap (which failed whenever a held object sat inside a `person` bbox)
     with exact pixel-mask boundary proximity against non-person, non-clothing instance masks.
   - Replaces brittle Lab-contrast rescue on GPU with `Sam2Model` positive/negative point prompting
     (`+1` at fingertip/grip contact zone, `0` on wrist/palm/person torso mask), with CPU pre-filtering
     and strict anti-empty-hand quality gates (pred_iou, stability, person-overlap, border, Lab contrast).
   - Gracefully degrades to caller-supplied `hand_boxes_by_frame` + CPU Lab fallback when offline or
     when `mediapipe` / pose weights are not installed.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .camera_motion import _normalize_rgb_u8
from .config import apply_l3_cache_env
from .depth_estimator import evaluate_hoi_depth_consistency
from .entity_tracker import (
    DEFAULT_SAM2_MODEL_ID,
    _box_iou,
    _cleanup_sam2_bundle,
    _cleanup_ultralytics_model,
    _load_sam2_image_bundle,
    _park_sam2_bundle_to_cpu,
)
from .model_host import ModelHost, get_model_host

logger = logging.getLogger("video_reader.l3.hoi_detector")

_MP_LOCK = threading.Lock()
_MP_LANDMARKER_CACHE: dict[str, Any] = {}

# Universal human / collective-people nouns (rely on geometric pose alignment in `is_candidate_person`
# rather than enumerating fine-grained 4,585-class role labels!).
PERSON_ALIAS_LABELS = {
    "person",
    "man",
    "woman",
    "boy",
    "girl",
    "child",
    "kid",
    "baby",
    "human",
    "people",
    "adult",
    "player",
    "athlete",
    "rider",
    "cyclist",
    "skater",
    "surfer",
    "soldier",
    "worker",
    "artist",
    "musician",
    "singer",
    "dancer",
    "actor",
    "actress",
    "professional",
    "chef",
    "doctor",
    "nurse",
    "police",
    "officer",
    "pedestrian",
    "spectator",
    "crowd",
    "community",
    "audience",
    "group",
    "team",
    "family",
    "couple",
    "lady",
    "gentleman",
    "teenager",
    "runner",
    "swimmer",
    "driver",
    "pilot",
    "referee",
    "coach",
    "umpire",
    "wrestler",
    "gymnast",
    "acrobat",
    "bodybuilder",
    "performer",
    "biker",
    "skier",
    "snowboarder",
    "skateboarder",
    "goalkeeper",
    "jockey",
    "firefighter",
    "craftsman",
    "airman",
    "dancers",
    "players",
    "athletes",
    "pedestrians",
    "spectators",
}

# Unambiguous body anatomy & worn garments — used strictly to prevent HOI false positives & suppress
# clothing sub-parts ON a detected person (NEVER globally deletes standalone objects from discovery!).
# Deliberately excludes ambiguous object nouns (`cap`, `pad`, `head`, `watch`, `belt`, `collar`, `sock`,
# `ring`, `mask`, `badge`, `label`, `button`, `zipper`) so standalone objects remain discoverable.
BODY_WEAR_NON_HOI_LABELS = {
    "hand",
    "arm",
    "leg",
    "foot",
    "feet",
    "face",
    "neck",
    "shoulder",
    "chest",
    "waist",
    "finger",
    "thumb",
    "wrist",
    "elbow",
    "knee",
    "ankle",
    "hair",
    "hairstyle",
    "beard",
    "mustache",
    "ear",
    "eye",
    "nose",
    "mouth",
    "lip",
    "skin",
    "muscle",
    "eyebrow",
    "eyelash",
    "eyelashes",
    "fingernail",
    "bangs",
    "braid",
    "ponytail",
    "shirt",
    "t-shirt",
    "blouse",
    "sweater",
    "hoodie",
    "jacket",
    "coat",
    "overcoat",
    "raincoat",
    "parka",
    "poncho",
    "cardigan",
    "blazer",
    "vest",
    "suit",
    "dress",
    "gown",
    "skirt",
    "miniskirt",
    "kilt",
    "leotard",
    "bodysuit",
    "pants",
    "trousers",
    "jeans",
    "khaki",
    "khakis",
    "chino",
    "chinos",
    "slacks",
    "sweatpants",
    "jogger",
    "joggers",
    "tracksuit",
    "overalls",
    "coveralls",
    "jumpsuit",
    "romper",
    "pajamas",
    "shorts",
    "leggings",
    "tights",
    "uniform",
    "clothing",
    "clothes",
    "apparel",
    "outfit",
    "jersey",
    "tank top",
    "tunic",
    "robe",
    "bathrobe",
    "kimono",
    "sari",
    "swimsuit",
    "bikini",
    "wetsuit",
    "apron",
    "sleeve",
    "pocket",
    "shoe",
    "shoes",
    "boot",
    "boots",
    "sneaker",
    "sneakers",
    "sandal",
    "sandals",
    "slipper",
    "slippers",
    "footwear",
    "hat",
    "beanie",
    "helmet",
    "visor",
    "bandanna",
    "scarf",
    "necktie",
    "bowtie",
    "bow tie",
    "glove",
    "gloves",
    "mitten",
    "armband",
    "wristband",
    "sunglasses",
    "glasses",
    "eyeglasses",
    "goggles",
    "earring",
    "earrings",
    "necklace",
    "bracelet",
    "wristwatch",
    "knee pad",
    "elbow pad",
    "shin guard",
    "roller skates",
    "ice skates",
    "tattoo",
    "lipstick",
    "makeup",
    "mascara",
    "eyeliner",
}

# Unambiguous English garment/anatomy head nouns (handles compound RAM++ phrases like "lace dress",
# "denim jacket", "leather boot", "sun-glasses" without touching "bottle cap", "mouse pad", "pocket watch").
_WEAR_ANATOMY_HEAD_NOUNS = {
    "dress",
    "gown",
    "leotard",
    "bodysuit",
    "kilt",
    "miniskirt",
    "shirt",
    "t-shirt",
    "blouse",
    "sweater",
    "hoodie",
    "jacket",
    "coat",
    "overcoat",
    "raincoat",
    "vest",
    "suit",
    "skirt",
    "pants",
    "trousers",
    "jeans",
    "khaki",
    "khakis",
    "chino",
    "chinos",
    "slacks",
    "sweatpants",
    "jogger",
    "joggers",
    "tracksuit",
    "overalls",
    "coveralls",
    "jumpsuit",
    "romper",
    "pajamas",
    "shorts",
    "leggings",
    "uniform",
    "clothing",
    "clothes",
    "apparel",
    "outfit",
    "jersey",
    "robe",
    "sleeve",
    "shoe",
    "shoes",
    "boot",
    "boots",
    "sneaker",
    "sneakers",
    "sandal",
    "sandals",
    "footwear",
    "hat",
    "beanie",
    "helmet",
    "bandanna",
    "scarf",
    "necktie",
    "glove",
    "gloves",
    "mitten",
    "armband",
    "wristband",
    "sunglasses",
    "glasses",
    "eyeglasses",
    "goggles",
    "earring",
    "earrings",
    "necklace",
    "bracelet",
    "wristwatch",
    "hair",
    "hairstyle",
    "beard",
    "mustache",
    "lipstick",
    "makeup",
    "hand",
    "arm",
    "leg",
    "foot",
    "feet",
    "face",
    "neck",
    "shoulder",
    "finger",
    "thumb",
    "wrist",
    "elbow",
    "knee",
    "ankle",
    "skin",
}


def _find_pose_weights() -> Path | None:
    paths = apply_l3_cache_env(create_dirs=False)
    for name in ("yolo26n-pose.pt", "yolo11n-pose.pt", "yolo26s-pose.pt", "yolo11s-pose.pt"):
        p = paths.weights_dir / name
        if p.is_file() and p.stat().st_size >= 2_000_000:
            return p
    return None


def _find_mediapipe_hand_task() -> Path | None:
    paths = apply_l3_cache_env(create_dirs=False)
    p = paths.weights_dir / "hand_landmarker.task"
    if p.is_file() and p.stat().st_size >= 2_000_000:
        return p
    return None


def _get_mediapipe_landmarker(task_path: Path) -> Any | None:
    key = str(task_path.resolve())
    with _MP_LOCK:
        cached = _MP_LANDMARKER_CACHE.get(key)
        if cached is not None:
            return cached
        try:
            from mediapipe.tasks import python as mp_python  # type: ignore[import-not-found]
            from mediapipe.tasks.python import vision as mp_vision  # type: ignore[import-not-found]

            base_opts = mp_python.BaseOptions(model_asset_path=key)
            opts = mp_vision.HandLandmarkerOptions(
                base_options=base_opts,
                num_hands=4,
                min_hand_detection_confidence=0.48,
                min_hand_presence_confidence=0.48,
            )
            det = mp_vision.HandLandmarker.create_from_options(opts)
            _MP_LANDMARKER_CACHE[key] = det
            return det
        except Exception as exc:
            logger.debug("MediaPipe HandLandmarker unavailable (%s)", exc)
            return None


def close_mediapipe_landmarkers() -> None:
    """Explicitly closes and clears cached MediaPipe HandLandmarker C++ instances (called on worker shutdown)."""
    with _MP_LOCK:
        for det in list(_MP_LANDMARKER_CACHE.values()):
            try:
                if hasattr(det, "close"):
                    det.close()
            except Exception:
                pass
        _MP_LANDMARKER_CACHE.clear()


def _load_pose_model(weights_path: Path) -> Any:
    from ultralytics import YOLO  # type: ignore[import-not-found]

    return YOLO(str(weights_path))


def _safe_finite_float(val: Any, default: float | None = None) -> float | None:
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _landmarks_to_hand_dict(
    lms_px: list[tuple[float, float]],
    *,
    fi: int,
    h: int,
    w: int,
    source: str,
    conf: float,
    person_bbox_norm: list[float] | None = None,
) -> dict[str, Any] | None:
    if len(lms_px) < 21 or h < 4 or w < 4:
        return None
    xs: list[float] = []
    ys: list[float] = []
    for pt in lms_px:
        fx = _safe_finite_float(pt[0])
        fy = _safe_finite_float(pt[1])
        if fx is None or fy is None:
            return None
        xs.append(max(0.0, min(float(w - 1), fx)))
        ys.append(max(0.0, min(float(h - 1), fy)))

    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    bw = max(6.0, x1 - x0)
    bh = max(6.0, y1 - y0)
    pad_x, pad_y = max(4.0, 0.16 * bw), max(4.0, 0.16 * bh)
    bx0 = max(0.0, x0 - pad_x)
    by0 = max(0.0, y0 - pad_y)
    bx1 = min(float(w), x1 + pad_x)
    by1 = min(float(h), y1 + pad_y)
    if bx1 - bx0 < 4.0 or by1 - by0 < 4.0:
        return None

    wrist = (xs[0], ys[0])
    palm_idxs = (0, 5, 9, 13, 17)
    palm = (float(np.mean([xs[i] for i in palm_idxs])), float(np.mean([ys[i] for i in palm_idxs])))
    tip_idxs = (4, 8, 12, 16, 20)
    tips = [(xs[i], ys[i]) for i in tip_idxs]
    tip_mean = (float(np.mean([t[0] for t in tips])), float(np.mean([t[1] for t in tips])))
    dx, dy = tip_mean[0] - wrist[0], tip_mean[1] - wrist[1]
    dnorm = math.hypot(dx, dy)
    dir_vec = (dx / dnorm, dy / dnorm) if dnorm > 1e-3 else (0.0, -1.0)

    hand_scale = max(8.0, math.hypot(xs[9] - xs[0], ys[9] - ys[0]))
    tip_dists = [math.hypot(tx - palm[0], ty - palm[1]) / hand_scale for tx, ty in tips]
    grip_compactness = float(np.mean(tip_dists))
    c_val = _safe_finite_float(conf, 0.5) or 0.5

    return {
        "seed_frame_idx": int(fi),
        "label": "hand",
        "source": source,
        "conf": round(float(c_val), 4),
        "bbox_px": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
        "bbox_norm": [round(bx0 / w, 4), round(by0 / h, 4), round(bx1 / w, 4), round(by1 / h, 4)],
        "area_norm": round(((bx1 - bx0) * (by1 - by0)) / max(1.0, float(w * h)), 4),
        "wrist_px": [round(wrist[0], 2), round(wrist[1], 2)],
        "palm_px": [round(palm[0], 2), round(palm[1], 2)],
        "fingertips_px": [[round(tx, 2), round(ty, 2)] for tx, ty in tips],
        "direction_vec": [round(dir_vec[0], 4), round(dir_vec[1], 4)],
        "landmarks_px": [[round(x, 2), round(y, 2)] for x, y in zip(xs, ys)],
        "grip_compactness": round(grip_compactness, 3),
        "person_bbox_norm": person_bbox_norm,
    }


def detect_hands_and_poses(
    shot_frames: list[np.ndarray],
    *,
    anchor_indices: list[int] | None = None,
    use_gpu: bool = True,
    host: ModelHost | None = None,
    unload_pose_after: bool = True,
) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]], dict[str, Any]]:
    """Runs Dual-Regime real-video hand detection (MediaPipe 21-pt CPU + YOLO26n-Pose wrist crops).

    Returns `(hand_detections, poses_by_frame, meta_dict)`.
    """
    t0 = time.perf_counter()
    n_frames = len(shot_frames)
    if n_frames == 0:
        return [], {}, {"backend": "none", "hands": 0, "poses": 0}

    norm_frames = [_normalize_rgb_u8(f) for f in shot_frames]
    if anchor_indices is None:
        cands = [0]
        if n_frames >= 6:
            cands.append(n_frames // 2)
        if n_frames >= 10:
            cands.append((2 * n_frames) // 3)
        anchors = sorted(set(cands))
    else:
        anchors = sorted({max(0, min(n_frames - 1, int(i))) for i in anchor_indices})

    poses_by_frame: dict[int, list[dict[str, Any]]] = {fi: [] for fi in anchors}
    wrist_cands_by_frame: dict[int, list[dict[str, Any]]] = {fi: [] for fi in anchors}
    pose_vram: dict[str, Any] = {}
    backends_used: list[str] = []

    # Step 1: Regime B — Ultralytics Pose (gives person boxes + 17 keypoints + elbow->wrist hand zones)
    pose_weights = _find_pose_weights()
    if pose_weights is not None:
        pose_err: str | None = None
        try:
            import torch

            dev_str = 0 if (use_gpu and torch.cuda.is_available()) else "cpu"
            on_gpu = dev_str == 0
            mh = host or get_model_host()
            with mh.stage(
                "p2_yolo_pose_hoi",
                pose_weights.name,
                lambda: _load_pose_model(pose_weights),
                on_gpu=on_gpu,
                unload_after=unload_pose_after,
                cleanup=_cleanup_ultralytics_model,
            ) as (p_model, rep):
                preds = r0 = boxes = kpts = None
                try:
                    valid_pose_fis = [fi for fi in anchors if norm_frames[fi].shape[0] >= 4 and norm_frames[fi].shape[1] >= 4]
                    pose_shapes = {norm_frames[fi].shape[:2] for fi in valid_pose_fis}
                    if len(valid_pose_fis) >= 2 and len(pose_shapes) == 1:
                        bgr_batch_p = [cv2.cvtColor(norm_frames[fi], cv2.COLOR_RGB2BGR) for fi in valid_pose_fis]
                        batch_preds_p = p_model.predict(bgr_batch_p, conf=0.42, imgsz=640, device=dev_str, verbose=False) or []
                        fi_pose_pairs = list(zip(valid_pose_fis, batch_preds_p))
                    else:
                        fi_pose_pairs = []
                        for fi_p in valid_pose_fis:
                            bgr_p = cv2.cvtColor(norm_frames[fi_p], cv2.COLOR_RGB2BGR)
                            pr_p = p_model.predict(bgr_p, conf=0.42, imgsz=640, device=dev_str, verbose=False)
                            if pr_p:
                                fi_pose_pairs.append((fi_p, pr_p[0]))

                    for fi, r0 in fi_pose_pairs:
                        rgb = norm_frames[fi]
                        h, w = rgb.shape[:2]
                        boxes = getattr(r0, "boxes", None)
                        kpts = getattr(r0, "keypoints", None)
                        if boxes is None or kpts is None or len(boxes) == 0 or kpts.xy is None:
                            boxes = kpts = None
                            continue
                        b_xyxy = boxes.xyxy.detach().float().cpu().numpy()
                        b_conf = boxes.conf.detach().float().cpu().numpy()
                        k_xy = kpts.xy.detach().float().cpu().numpy()
                        k_cf = (
                            kpts.conf.detach().float().cpu().numpy()
                            if kpts.conf is not None
                            else np.ones(k_xy.shape[:2], dtype=np.float32)
                        )
                        del preds, r0, boxes, kpts
                        preds = r0 = boxes = kpts = None

                        for pi in range(min(len(b_xyxy), len(k_xy))):
                            # Require >= 5 confident human body keypoints so animals/rocks/cars NEVER pass as humans!
                            if int((k_cf[pi] >= 0.40).sum()) < 5:
                                continue
                            px0, py0, px1, py1 = [float(v) for v in b_xyxy[pi]]
                            px0 = max(0.0, min(float(max(0, w - 2)), px0))
                            py0 = max(0.0, min(float(max(0, h - 2)), py0))
                            px1 = min(float(w), max(px0 + 2.0, px1))
                            py1 = min(float(h), max(py0 + 2.0, py1))
                            p_bn = [round(px0 / w, 4), round(py0 / h, 4), round(px1 / w, 4), round(py1 / h, 4)]
                            poses_by_frame[fi].append(
                                {
                                    "bbox_px": [round(px0, 2), round(py0, 2), round(px1, 2), round(py1, 2)],
                                    "bbox_norm": p_bn,
                                    "conf": round(float(b_conf[pi]), 4),
                                    "keypoints_xy": k_xy[pi],
                                    "keypoints_conf": k_cf[pi],
                                }
                            )
                            # Left arm (elbow=7, wrist=9) & Right arm (elbow=8, wrist=10)
                            n_kp = int(k_xy.shape[1]) if k_xy.ndim >= 2 else 0
                            for e_i, w_i in ((7, 9), (8, 10)):
                                if w_i >= n_kp or e_i >= n_kp:
                                    continue
                                w_cf = float(k_cf[pi, w_i])
                                if not math.isfinite(w_cf) or w_cf < 0.42:
                                    continue
                                wx, wy = float(k_xy[pi, w_i, 0]), float(k_xy[pi, w_i, 1])
                                if not (math.isfinite(wx) and math.isfinite(wy) and 0.0 <= wx <= w and 0.0 <= wy <= h):
                                    continue
                                e_cf = float(k_cf[pi, e_i])
                                ex, ey = float(k_xy[pi, e_i, 0]), float(k_xy[pi, e_i, 1])
                                if math.isfinite(e_cf) and e_cf >= 0.35 and math.isfinite(ex) and math.isfinite(ey):
                                    arm_dx, arm_dy = wx - ex, wy - ey
                                    raw_arm_len = math.hypot(arm_dx, arm_dy)
                                    arm_len = max(16.0, min(180.0, raw_arm_len))
                                    ux, uy = (arm_dx / raw_arm_len, arm_dy / raw_arm_len) if raw_arm_len > 1e-3 else (0.0, 1.0)
                                    hx = max(0.0, min(float(w - 1), wx + 0.24 * arm_len * ux))
                                    hy = max(0.0, min(float(h - 1), wy + 0.24 * arm_len * uy))
                                else:
                                    arm_len = max(24.0, 0.22 * math.hypot(px1 - px0, py1 - py0))
                                    ux, uy = 0.0, 1.0
                                    hx, hy = wx, wy
                                rad = max(11.0, min(46.0, 0.26 * arm_len))
                                bx0, by0 = max(0.0, hx - rad), max(0.0, hy - rad)
                                bx1, by1 = min(float(w), hx + rad), min(float(h), hy + rad)
                                wrist_cands_by_frame[fi].append(
                                    {
                                        "seed_frame_idx": int(fi),
                                        "label": "hand",
                                        "source": "pose_wrist",
                                        "conf": round(w_cf, 4),
                                        "pose_conf": round(float(b_conf[pi]), 4),
                                        "bbox_px": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
                                        "bbox_norm": [
                                            round(bx0 / w, 4),
                                            round(by0 / h, 4),
                                            round(bx1 / w, 4),
                                            round(by1 / h, 4),
                                        ],
                                        "area_norm": round(((bx1 - bx0) * (by1 - by0)) / max(1.0, float(w * h)), 4),
                                        "wrist_px": [round(wx, 2), round(wy, 2)],
                                        "palm_px": [round(hx, 2), round(hy, 2)],
                                        "fingertips_px": [[round(hx + 0.45 * rad * ux, 2), round(hy + 0.45 * rad * uy, 2)]],
                                        "direction_vec": [round(ux, 4), round(uy, 4)],
                                        "landmarks_px": None,
                                        "arm_len_px": round(arm_len, 2),
                                        "person_bbox_norm": p_bn,
                                    }
                                )
                    rep.extra.update({"anchors": anchors, "pose_count": sum(len(v) for v in poses_by_frame.values())})
                finally:
                    del preds, r0, boxes, kpts, p_model
            pose_vram = rep.to_dict()
            backends_used.append(pose_weights.stem)
        except Exception as exc:
            pose_err = str(exc)
            logger.warning("Pose wrist detector unavailable (%s); continuing without pose stage", pose_err)
        if pose_err is not None:
            import gc

            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    # Step 2: Regime A — MediaPipe HandLandmarker (CPU-only, 0 MB VRAM) full-frame + pose wrist-crop refinement
    hand_dets: list[dict[str, Any]] = []
    mp_task = _find_mediapipe_hand_task()
    mp_det = _get_mediapipe_landmarker(mp_task) if mp_task is not None else None
    if mp_det is not None:
        done_anchors: set[int] = set()
        try:
            import mediapipe as mp  # type: ignore[import-not-found]

            backends_used.append("mediapipe_hand_landmarker")
            with _MP_LOCK:
                for fi in anchors:
                    rgb = norm_frames[fi]
                    h, w = rgb.shape[:2]
                    if h < 4 or w < 4:
                        done_anchors.add(fi)
                        continue
                    fi_mp_hands: list[dict[str, Any]] = []

                    # 2a. Full-frame MediaPipe pass (handles close-up / disembodied egocentric hands!)
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                    res_full = mp_det.detect(mp_img)
                    if res_full and res_full.hand_landmarks:
                        for hi, hlms in enumerate(res_full.hand_landmarks):
                            sc = 0.85
                            if res_full.handedness and hi < len(res_full.handedness) and res_full.handedness[hi]:
                                sc = float(res_full.handedness[hi][0].score)
                            lms_px = [(lm.x * w, lm.y * h) for lm in hlms]
                            # Associate enclosing pose box if any; require large/high-conf close-up hand when NO pose exists
                            p_bn_match = None
                            cx_h = float(np.mean([p[0] for p in lms_px])) / w
                            cy_h = float(np.mean([p[1] for p in lms_px])) / h
                            for p_d in poses_by_frame.get(fi) or []:
                                pb = p_d["bbox_norm"]
                                if pb[0] - 0.08 <= cx_h <= pb[2] + 0.08 and pb[1] - 0.08 <= cy_h <= pb[3] + 0.08:
                                    p_bn_match = pb
                                    break
                            hd = _landmarks_to_hand_dict(
                                lms_px,
                                fi=fi,
                                h=h,
                                w=w,
                                source="mediapipe_full",
                                conf=sc,
                                person_bbox_norm=p_bn_match,
                            )
                            if hd is not None:
                                if p_bn_match is not None or (float(hd["area_norm"]) >= 0.008 and sc >= 0.65):
                                    fi_mp_hands.append(hd)

                    # 2b. Pose-guided 256x256 wrist-crop MediaPipe refinement (rescues small far-away hands!)
                    # Sort wrists by confidence descending so high-conf wrists are never suppressed by weak wrists.
                    sorted_wrists = sorted(
                        wrist_cands_by_frame.get(fi) or [],
                        key=lambda d: -(float(d.get("conf") or 0.0)),
                    )
                    for wc in sorted_wrists[:6]:
                        hx, hy = float(wc["palm_px"][0]), float(wc["palm_px"][1])
                        # Only skip pose_wrist when a MediaPipe 21-landmark hand already covers this wrist;
                        # NEVER suppress the second pose_wrist of a two-handed grip (handlebars, bat, stick)!
                        already_covered = any(
                            ("mediapipe" in str(mh_d.get("source") or ""))
                            and math.hypot(hx - float(mh_d["palm_px"][0]), hy - float(mh_d["palm_px"][1]))
                            <= max(
                                24.0,
                                0.55 * max(mh_d["bbox_px"][2] - mh_d["bbox_px"][0], mh_d["bbox_px"][3] - mh_d["bbox_px"][1]),
                            )
                            for mh_d in fi_mp_hands
                        )
                        if already_covered:
                            continue
                        arm_l = float(wc.get("arm_len_px") or 40.0)
                        rad = int(max(44, min(140, arm_l * 0.90)))
                        cx0, cy0 = max(0, int(round(hx - rad))), max(0, int(round(hy - rad)))
                        cx1, cy1 = min(w, int(round(hx + rad))), min(h, int(round(hy + rad)))
                        if cx1 - cx0 >= 28 and cy1 - cy0 >= 28:
                            crop = cv2.resize(rgb[cy0:cy1, cx0:cx1], (256, 256), interpolation=cv2.INTER_CUBIC)
                            cr = mp_det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)))
                            if cr and cr.hand_landmarks:
                                # Pick hand closest to crop center (0.5, 0.5) so a bystander's hand at crop edge doesn't win
                                best_ci = min(
                                    range(len(cr.hand_landmarks)),
                                    key=lambda ci_m: math.hypot(
                                        float(np.mean([lm.x for lm in cr.hand_landmarks[ci_m]])) - 0.5,
                                        float(np.mean([lm.y for lm in cr.hand_landmarks[ci_m]])) - 0.5,
                                    ),
                                )
                                hlms = cr.hand_landmarks[best_ci]
                                sc = (
                                    float(cr.handedness[best_ci][0].score)
                                    if (cr.handedness and best_ci < len(cr.handedness) and cr.handedness[best_ci])
                                    else 0.78
                                )
                                cw_px, ch_px = float(cx1 - cx0), float(cy1 - cy0)
                                lms_px = [(cx0 + lm.x * cw_px, cy0 + lm.y * ch_px) for lm in hlms]
                                hd = _landmarks_to_hand_dict(
                                    lms_px,
                                    fi=fi,
                                    h=h,
                                    w=w,
                                    source="mediapipe_wrist_crop",
                                    conf=sc,
                                    person_bbox_norm=wc.get("person_bbox_norm"),
                                )
                                if hd is not None:
                                    fi_mp_hands.append(hd)
                                    continue
                        # Keep pose_wrist fallback when MediaPipe missed (e.g. gloved / occluded grip)
                        fi_mp_hands.append(wc)

                    hand_dets.extend(fi_mp_hands)
                    done_anchors.add(fi)
        except Exception as exc:
            logger.warning("MediaPipe hand pass failed (%s); keeping pose wrist detections for unfinished anchors", exc)
            for fi in anchors:
                if fi not in done_anchors:
                    hand_dets.extend(wrist_cands_by_frame.get(fi) or [])
    else:
        for fi in anchors:
            hand_dets.extend(wrist_cands_by_frame.get(fi) or [])

    return hand_dets, poses_by_frame, {
        "backend": "+".join(backends_used) if backends_used else "none",
        "anchors": anchors,
        "hands": len(hand_dets),
        "mediapipe_hands": sum(1 for d in hand_dets if "mediapipe" in str(d.get("source", ""))),
        "pose_wrist_hands": sum(1 for d in hand_dets if str(d.get("source", "")) == "pose_wrist"),
        "poses": sum(len(v) for v in poses_by_frame.values()),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "vram_telemetry": pose_vram,
    }


_NON_HUMAN_MODIFIERS = {
    "toy",
    "snow",
    "gingerbread",
    "statue",
    "mannequin",
    "doll",
    "action",
    "figurine",
    "puppet",
    "stuffed",
    "plush",
    "lego",
    "cartoon",
    "paper",
    "cardboard",
    "wooden",
    "plastic",
    "porcelain",
}

_PERSON_ROLE_HEAD_NOUNS = {
    "person",
    "people",
    "man",
    "woman",
    "boy",
    "girl",
    "child",
    "player",
    "dancer",
    "skater",
    "rider",
    "cyclist",
    "biker",
    "runner",
    "swimmer",
    "driver",
    "worker",
    "athlete",
    "performer",
    "artist",
    "musician",
    "singer",
    "actor",
    "soldier",
    "officer",
    "referee",
    "coach",
    "umpire",
    "wrestler",
    "gymnast",
    "acrobat",
    "bodybuilder",
    "skier",
    "snowboarder",
    "skateboarder",
    "goalkeeper",
    "jockey",
    "firefighter",
    "craftsman",
    "airman",
}


def is_candidate_person(
    cand: dict[str, Any],
    poses_on_frame: list[dict[str, Any]] | None = None,
    *,
    frame_hw: tuple[int, int] | None = None,
) -> bool:
    """Identifies human/person candidates via BOTH label semantics AND geometric pose alignment.

    When pixel `_mask` + pose keypoints are available, checks keypoints-inside-mask BEFORE box IoU so
    large held/ridden objects (bicycle, stroller, surfboard) overlapping a person bbox at IoU >= 0.48
    with 0 keypoints inside their mask are NOT misclassified as `is_person=True`!
    """
    lbl = str(cand.get("label") or "").strip().lower()
    if lbl:
        spaced_lbl = re.sub(r"[\s_-]+", " ", lbl)
        if lbl in PERSON_ALIAS_LABELS or spaced_lbl in PERSON_ALIAS_LABELS:
            return True
        toks = spaced_lbl.split()
        if len(toks) >= 2 and toks[-1] in _PERSON_ROLE_HEAD_NOUNS and not any(t in _NON_HUMAN_MODIFIERS for t in toks[:-1]):
            return True
    if not poses_on_frame:
        return False
    c_bn = cand.get("bbox_norm")
    if not isinstance(c_bn, (list, tuple)) or len(c_bn) != 4:
        return False
    try:
        c_bn_f = [float(v) for v in c_bn]
        if not all(math.isfinite(v) for v in c_bn_f):
            return False
    except (TypeError, ValueError):
        return False

    c_mask = cand.get("_mask")
    has_mask = c_mask is not None and isinstance(c_mask, np.ndarray) and c_mask.ndim == 2 and bool(c_mask.any())
    if has_mask and frame_hw is not None and c_mask.shape[:2] != frame_hw:
        fh_t, fw_t = int(frame_hw[0]), int(frame_hw[1])
        if fh_t > 0 and fw_t > 0:
            c_mask = cv2.resize(c_mask.astype(np.uint8), (fw_t, fh_t), interpolation=cv2.INTER_NEAREST) > 0
            has_mask = bool(c_mask.any())
    c_area = max(1e-5, (c_bn_f[2] - c_bn_f[0]) * (c_bn_f[3] - c_bn_f[1]))

    for p_d in poses_on_frame:
        p_bn = p_d.get("bbox_norm")
        if not isinstance(p_bn, (list, tuple)) or len(p_bn) != 4:
            continue
        p_bn_f = [_safe_finite_float(v) for v in p_bn]
        if any(v is None for v in p_bn_f):
            continue
        p_bn_clean = [float(v) for v in p_bn_f]  # type: ignore[arg-type]
        iou_p = _box_iou(c_bn_f, p_bn_clean)
        p_area = max(1e-5, (p_bn_clean[2] - p_bn_clean[0]) * (p_bn_clean[3] - p_bn_clean[1]))

        k_xy_raw = p_d.get("keypoints_xy")
        k_cf_raw = p_d.get("keypoints_conf")
        if has_mask and k_xy_raw is not None and k_cf_raw is not None:
            try:
                k_xy = np.asarray(k_xy_raw, dtype=np.float32)
                k_cf = np.asarray(k_cf_raw, dtype=np.float32).reshape(-1)
            except Exception:
                k_xy = None
                k_cf = None
            if k_xy is not None and k_cf is not None and k_xy.ndim == 2 and k_xy.shape[1] >= 2:
                h, w = c_mask.shape[:2]
                n_k = min(int(k_xy.shape[0]), int(k_cf.shape[0]))
                hits = 0
                valid_kpts = 0
                for ki in range(n_k):
                    cf_v = _safe_finite_float(k_cf[ki], 0.0) or 0.0
                    if cf_v < 0.40:
                        continue
                    kx_f = _safe_finite_float(k_xy[ki, 0])
                    ky_f = _safe_finite_float(k_xy[ki, 1])
                    if kx_f is None or ky_f is None:
                        continue
                    valid_kpts += 1
                    kx, ky = int(round(kx_f)), int(round(ky_f))
                    if 0 <= kx < w and 0 <= ky < h and bool(c_mask[ky, kx]):
                        hits += 1
                if valid_kpts >= 5:
                    # Bounded footprint + keypoint containment: rejects BOTH giant enclosing vehicles (SUV with driver)
                    # AND held objects (bicycle/stroller/surfboard) overlapping a person's bbox with 0 body keypoints!
                    if (0.45 * p_area <= c_area <= 1.85 * p_area) and (
                        (hits >= 4 and iou_p >= 0.45) or (hits >= 6 and iou_p >= 0.32)
                    ):
                        return True
                    # For unlabeled optical-flow / depth-popout body-part blobs (e.g. a rider's upper torso/arms
                    # contained inside their pose box), >=4 keypoints inside the mask + >=70% box containment -> person!
                    if lbl in ("moving_object", "depth_foreground_object") and hits >= 4 and c_area <= 1.85 * p_area:
                        ix0_c = max(c_bn_f[0], p_bn_clean[0])
                        iy0_c = max(c_bn_f[1], p_bn_clean[1])
                        ix1_c = min(c_bn_f[2], p_bn_clean[2])
                        iy1_c = min(c_bn_f[3], p_bn_clean[3])
                        cont_in_p = (max(0.0, ix1_c - ix0_c) * max(0.0, iy1_c - iy0_c)) / c_area
                        if cont_in_p >= 0.70:
                            return True
                    continue
        # Fallback when pixel mask or keypoints are absent (box-only candidate)
        if iou_p >= 0.55 and (0.45 * p_area <= c_area <= 1.85 * p_area):
            return True
    return False


def is_candidate_wear_or_anatomy(cand: dict[str, Any]) -> bool:
    lbl = str(cand.get("label") or "").strip().lower()
    if not lbl:
        return False
    if lbl in BODY_WEAR_NON_HOI_LABELS:
        return True
    compact = re.sub(r"[\s_-]+", "", lbl)
    spaced = re.sub(r"[\s_-]+", " ", lbl)
    if compact in BODY_WEAR_NON_HOI_LABELS or spaced in BODY_WEAR_NON_HOI_LABELS:
        return True
    toks = spaced.split()
    if not toks:
        return False
    return toks[-1] in _WEAR_ANATOMY_HEAD_NOUNS


def _build_hand_contact_mask(
    hdet: dict[str, Any],
    h: int,
    w: int,
    *,
    dilate_px: int | None = None,
) -> np.ndarray:
    """Creates a binary contact neighborhood mask around 21 hand landmarks or a hand bounding box (NaN-safe)."""
    mask = np.zeros((h, w), dtype=np.uint8)
    if h <= 0 or w <= 0:
        return mask > 0
    diag = math.hypot(h, w)
    rad = int(dilate_px) if dilate_px is not None else max(9, int(round(0.018 * diag)))

    lms = hdet.get("landmarks_px")
    used_lms = False
    if isinstance(lms, list) and len(lms) >= 5:
        pts_clean: list[list[int]] = []
        for p in lms:
            if not isinstance(p, (list, tuple)) or len(p) < 2:
                continue
            fx = _safe_finite_float(p[0])
            fy = _safe_finite_float(p[1])
            if fx is None or fy is None:
                continue
            pts_clean.append([max(0, min(w - 1, int(round(fx)))), max(0, min(h - 1, int(round(fy))))])
        if len(pts_clean) >= 5:
            pts = np.array(pts_clean, dtype=np.int32)
            hull = cv2.convexHull(pts)
            cv2.fillConvexPoly(mask, hull, 255)
            used_lms = True

    if not used_lms:
        bx_vals: list[float] | None = None
        for key, scale_hw in (("bbox_px", False), ("bbox_norm", True)):
            raw = hdet.get(key)
            if isinstance(raw, (list, tuple)) and len(raw) == 4:
                parsed = [_safe_finite_float(v) for v in raw]
                if all(v is not None for v in parsed):
                    vals = [float(v) for v in parsed]  # type: ignore[arg-type]
                    if scale_hw:
                        vals = [vals[0] * w, vals[1] * h, vals[2] * w, vals[3] * h]
                    if vals[2] > vals[0] and vals[3] > vals[1]:
                        bx_vals = vals
                        break
        if bx_vals is not None:
            x0 = max(0, min(w - 1, int(round(bx_vals[0]))))
            y0 = max(0, min(h - 1, int(round(bx_vals[1]))))
            x1 = max(x0 + 1, min(w, int(round(bx_vals[2]))))
            y1 = max(y0 + 1, min(h, int(round(bx_vals[3]))))
            cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
            cap_t = max(6, int(round(0.65 * min(max(4, x1 - x0), max(4, y1 - y0)))))
        else:
            cap_t = max(6, int(round(0.02 * diag)))
        raw_w = hdet.get("wrist_px")
        raw_p = hdet.get("palm_px")
        if (
            isinstance(raw_w, (list, tuple))
            and len(raw_w) >= 2
            and isinstance(raw_p, (list, tuple))
            and len(raw_p) >= 2
        ):
            wx_f, wy_f = _safe_finite_float(raw_w[0]), _safe_finite_float(raw_w[1])
            px_f, py_f = _safe_finite_float(raw_p[0]), _safe_finite_float(raw_p[1])
            if wx_f is not None and wy_f is not None and px_f is not None and py_f is not None:
                w_pt = (max(0, min(w - 1, int(round(wx_f)))), max(0, min(h - 1, int(round(wy_f)))))
                p_pt = (max(0, min(w - 1, int(round(px_f)))), max(0, min(h - 1, int(round(py_f)))))
                cv2.line(mask, w_pt, p_pt, 255, thickness=cap_t)

    if rad > 0 and mask.any():
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
        mask = cv2.dilate(mask, k)
    return mask > 0


def _prepare_sam2_rescue_hand(
    hd: dict[str, Any],
    h: int,
    w: int,
    p_mask: np.ndarray | None,
    e_mask: np.ndarray | None,
) -> tuple[list[float], list[float], list[float], float] | None:
    """CPU pre-filter computing `(pos_pt, wrist_pt, palm_pt, h_rad)` — returns None if invalid or already covered."""
    if h < 6 or w < 6:
        return None
    raw_bx = hd.get("bbox_px")
    if not isinstance(raw_bx, (list, tuple)) or len(raw_bx) != 4:
        return None
    bx = [_safe_finite_float(v) for v in raw_bx]
    if any(v is None for v in bx):
        return None
    bx0, by0, bx1, by1 = [float(v) for v in bx]  # type: ignore[arg-type]
    bw = max(8.0, bx1 - bx0)
    bh = max(8.0, by1 - by0)
    h_rad = max(10.0, 0.5 * math.hypot(bw, bh))

    def _safe_pt(raw: Any, fallback: list[float]) -> list[float]:
        if isinstance(raw, (list, tuple)) and len(raw) >= 2:
            fx = _safe_finite_float(raw[0])
            fy = _safe_finite_float(raw[1])
            if fx is not None and fy is not None:
                return [max(0.0, min(w - 1.0, fx)), max(0.0, min(h - 1.0, fy))]
        return fallback

    palm = _safe_pt(hd.get("palm_px"), [max(0.0, min(w - 1.0, 0.5 * (bx0 + bx1))), max(0.0, min(h - 1.0, 0.5 * (by0 + by1)))])
    wrist = _safe_pt(hd.get("wrist_px"), [palm[0], min(h - 1.0, palm[1] + 0.4 * bh)])
    raw_dv = hd.get("direction_vec")
    ux, uy = 0.0, -1.0
    if isinstance(raw_dv, (list, tuple)) and len(raw_dv) >= 2:
        dx_v = _safe_finite_float(raw_dv[0])
        dy_v = _safe_finite_float(raw_dv[1])
        if dx_v is not None and dy_v is not None:
            dn = math.hypot(dx_v, dy_v)
            if dn > 1e-4:
                ux, uy = dx_v / dn, dy_v / dn

    tips_clean: list[tuple[float, float]] = []
    for t in hd.get("fingertips_px") or []:
        if isinstance(t, (list, tuple)) and len(t) >= 2:
            tx_f = _safe_finite_float(t[0])
            ty_f = _safe_finite_float(t[1])
            if tx_f is not None and ty_f is not None:
                tips_clean.append((tx_f, ty_f))

    if tips_clean:
        tx = float(np.mean([t[0] for t in tips_clean]))
        ty = float(np.mean([t[1] for t in tips_clean]))
        pos_pt = [
            max(2.0, min(w - 3.0, tx + 0.35 * h_rad * ux)),
            max(2.0, min(h - 3.0, ty + 0.35 * h_rad * uy)),
        ]
    else:
        pos_pt = [
            max(2.0, min(w - 3.0, palm[0] + 0.85 * h_rad * ux)),
            max(2.0, min(h - 3.0, palm[1] + 0.85 * h_rad * uy)),
        ]

    px_i = max(0, min(w - 1, int(round(pos_pt[0]))))
    py_i = max(0, min(h - 1, int(round(pos_pt[1]))))
    if e_mask is not None and e_mask.shape == (h, w) and bool(e_mask[py_i, px_i]):
        return None
    if p_mask is not None and p_mask.shape == (h, w) and bool(p_mask[py_i, px_i]):
        return None
    return pos_pt, wrist, palm, h_rad


def rescue_held_objects_sam2_batch(
    shot_frames: list[np.ndarray],
    unmatched_hands: list[dict[str, Any]],
    *,
    person_masks_by_frame: dict[int, np.ndarray],
    existing_masks_by_frame: dict[int, np.ndarray],
    depth_maps_by_frame: dict[int, np.ndarray] | None = None,
    shot_ids_by_frame: list[int] | None = None,
    unload_after: bool = True,
    model_id: str = DEFAULT_SAM2_MODEL_ID,
    host: ModelHost | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rescues truly unknown held objects via SAM 2.1 single-point mask-offset prompting.

    CPU pre-filters every hand BEFORE loading `Sam2Model` (avoiding needless GPU swaps when all hands
    are masked out), updates `e_mask` dynamically after each rescued object, scopes spatial dedup strictly
    within each shot (never dropping Shot 1+ held objects at the same screen coordinates as Shot 0!), and
    enforces strict anti-empty-hand quality gates (pred_iou >= 0.76, stability >= 0.72, wrist exclusion,
    person_overlap < 0.35, border_sides <= 1, Lab ring contrast >= 22.0).
    """
    if not unmatched_hands or not shot_frames:
        return [], {"backend": "none", "rescued": 0, "ready_hands": 0, "gpu_invoked": False}

    try:
        import torch
    except Exception:
        return [], {"backend": "torch_unavailable", "rescued": 0, "ready_hands": 0, "gpu_invoked": False}

    if not torch.cuda.is_available():
        return [], {"backend": "none", "rescued": 0, "ready_hands": 0, "gpu_invoked": False}

    t0 = time.perf_counter()
    mh = host or get_model_host()

    def _shot_of(fi_val: int) -> int:
        if shot_ids_by_frame is not None and 0 <= fi_val < len(shot_ids_by_frame):
            return int(shot_ids_by_frame[fi_val])
        return 0

    # CPU pre-filtering BEFORE entering ModelHost.stage so we never evict YOLOE-PF unless needed!
    norm_by_fi: dict[int, np.ndarray] = {}
    p_masks_norm: dict[int, np.ndarray | None] = {}
    e_masks_norm: dict[int, np.ndarray | None] = {}
    ready_by_fi: dict[int, list[tuple[dict[str, Any], list[float], list[float], list[float], float]]] = {}

    for hd in unmatched_hands:
        fi = int(hd.get("seed_frame_idx", -1))
        if not (0 <= fi < len(shot_frames)):
            continue
        src = str(hd.get("source") or "")
        if src == "pose_wrist":
            continue
        h_conf = _safe_finite_float(hd.get("conf"), 0.0) or 0.0
        if src != "caller_override" and h_conf < 0.65:
            continue
        rgb = norm_by_fi.get(fi)
        if rgb is None:
            rgb = _normalize_rgb_u8(shot_frames[fi])
            norm_by_fi[fi] = rgb
            fh, fw = rgb.shape[:2]
            pm = person_masks_by_frame.get(fi)
            if pm is not None and isinstance(pm, np.ndarray) and pm.any():
                p_masks_norm[fi] = (cv2.resize(pm.astype(np.uint8), (fw, fh), interpolation=cv2.INTER_NEAREST) > 0) if pm.shape != (fh, fw) else pm.copy()
            else:
                p_masks_norm[fi] = None
            em = existing_masks_by_frame.get(fi)
            if em is not None and isinstance(em, np.ndarray) and em.any():
                e_masks_norm[fi] = (cv2.resize(em.astype(np.uint8), (fw, fh), interpolation=cv2.INTER_NEAREST) > 0) if em.shape != (fh, fw) else em.copy()
            else:
                e_masks_norm[fi] = None

        fh, fw = rgb.shape[:2]
        prep = _prepare_sam2_rescue_hand(hd, fh, fw, p_masks_norm[fi], e_masks_norm[fi])
        if prep is None:
            continue
        if len(ready_by_fi.get(fi, [])) < 3:
            ready_by_fi.setdefault(fi, []).append((hd, prep[0], prep[1], prep[2], prep[3]))

    if not ready_by_fi:
        return [], {"backend": "none", "rescued": 0, "ready_hands": 0, "gpu_invoked": False}

    ready_count = sum(len(v) for v in ready_by_fi.values())
    rescued: list[dict[str, Any]] = []
    vram_rep: dict[str, Any] = {}
    stage_rep: Any = None
    sam_err: str | None = None
    try:
        with mh.stage(
            "p2_sam2_hoi_rescue",
            f"{model_id}_img",
            lambda: _load_sam2_image_bundle(model_id, device="cuda"),
            on_gpu=True,
            unload_after=unload_after,
            cleanup=_cleanup_sam2_bundle,
            park_cpu=_park_sam2_bundle_to_cpu,
        ) as (bundle, rep):
            stage_rep = rep
            model = bundle["model"]
            proc = bundle["processor"]
            dtype = bundle["dtype"]
            enc_in = pv = img_embs = p_enc = out = None
            try:
                with torch.inference_mode():
                    for fi, h_items in sorted(ready_by_fi.items()):
                        rgb = norm_by_fi[fi]
                        h, w = rgb.shape[:2]
                        p_mask = p_masks_norm[fi]
                        e_mask = e_masks_norm[fi]
                        d_fi = (depth_maps_by_frame or {}).get(int(fi))
                        lab_cache: np.ndarray | None = None
                        pil_img = Image.fromarray(rgb)
                        enc_in = proc(images=pil_img, return_tensors="pt")
                        orig_sizes = enc_in["original_sizes"]
                        pv = enc_in["pixel_values"].to("cuda", dtype=dtype)
                        img_embs = model.get_image_embeddings(pv)

                        for hd, pos_pt, wrist, palm, h_rad in h_items:
                            # Re-check dynamic e_mask in case Hand 1 on this frame already rescued the object!
                            px_i = max(0, min(w - 1, int(round(pos_pt[0]))))
                            py_i = max(0, min(h - 1, int(round(pos_pt[1]))))
                            if e_mask is not None and bool(e_mask[py_i, px_i]):
                                continue

                            use_depth_guard = (d_fi is not None) and (str(hd.get("source") or "") != "caller_override")
                            hm_core: np.ndarray | None = None
                            cz_mask: np.ndarray | None = None
                            if use_depth_guard:
                                hm_core = _build_hand_contact_mask(hd, h, w, dilate_px=2)
                                cz_mask = _build_hand_contact_mask(hd, h, w)

                            # Single positive offset point with `multimask_output=True`:
                            # Meta's SAM 2 multimask decoder (tokens 1-3) is trained for single-point object-hierarchy
                            # disambiguation (sub-part / part / whole); placing close negative points on the wrist/palm
                            # (~15-25px from the gripped edge) collapses pred_iou & mask quality. Instead, we reject
                            # person/hand leakage deterministically via exact pixel-mask overlap (`p_ov < 0.35`) and
                            # wrist-pixel exclusion (`not m_hw[wy, wx]`) across all 3 predicted masks.
                            p_enc = proc(
                                original_sizes=orig_sizes,
                                input_points=[[[[pos_pt[0], pos_pt[1]]]]],
                                input_labels=[[[1]]],
                                return_tensors="pt",
                            )
                            out = model(
                                image_embeddings=img_embs,
                                input_points=p_enc["input_points"].to("cuda", dtype=dtype),
                                input_labels=p_enc["input_labels"].to("cuda"),
                                multimask_output=True,
                            )
                            iou_np = out.iou_scores[0, 0].detach().float().cpu().numpy()
                            logits_low = out.pred_masks[0, 0].detach().float().cpu()  # (3, 256, 256)
                            hi_cnt = (logits_low > 1.0).sum(dim=(-2, -1)).float()
                            lo_cnt = (logits_low > -1.0).sum(dim=(-2, -1)).float()
                            stab_np = (hi_cnt / torch.clamp(lo_cnt, min=1.0)).numpy()
                            wx_i = max(0, min(w - 1, int(round(wrist[0]))))
                            wy_i = max(0, min(h - 1, int(round(wrist[1]))))

                            best_m = None
                            best_score = -1.0
                            for mi in range(3):
                                pred_iou = float(iou_np[mi])
                                stab = float(stab_np[mi])
                                if pred_iou < 0.76 or stab < 0.72:
                                    continue
                                low_m = (logits_low[mi].numpy() > 0.0).astype(np.uint8)
                                area_approx = 100.0 * float(low_m.mean())
                                if area_approx < 0.25 or area_approx > 24.0:
                                    continue
                                m_hw = cv2.resize(low_m, (w, h), interpolation=cv2.INTER_NEAREST) > 0
                                area_pct = 100.0 * float(m_hw.mean())
                                if area_pct < 0.25 or area_pct > 24.0:
                                    continue
                                # Reject masks that cover the person's wrist (prevents rescuing hand/arm itself)
                                if bool(m_hw[wy_i, wx_i]):
                                    continue
                                if p_mask is not None and p_mask.any():
                                    p_ov = float(np.logical_and(m_hw, p_mask).sum()) / max(1.0, float(m_hw.sum()))
                                    if p_ov >= 0.35:
                                        continue
                                if e_mask is not None and e_mask.any():
                                    e_ov = float(np.logical_and(m_hw, e_mask).sum()) / max(1.0, float(m_hw.sum()))
                                    if e_ov >= 0.45:
                                        continue
                                ys_m, xs_m = np.where(m_hw)
                                if ys_m.size < 20:
                                    continue
                                x0, y0 = int(xs_m.min()), int(ys_m.min())
                                x1, y1 = int(xs_m.max()) + 1, int(ys_m.max()) + 1
                                bn = [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)]
                                b_sides = int(bn[0] <= 0.015) + int(bn[1] <= 0.015) + int(bn[2] >= 0.985) + int(bn[3] >= 0.985)
                                if b_sides >= 2:
                                    continue
                                dil = cv2.dilate(m_hw.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
                                ring = dil & (~m_hw)
                                if int(ring.sum()) < 16:
                                    continue
                                if lab_cache is None:
                                    lab_cache = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
                                contrast = float(np.linalg.norm(lab_cache[m_hw].mean(axis=0) - lab_cache[ring].mean(axis=0)))
                                if contrast < 22.0:
                                    continue
                                sc = pred_iou * stab * min(1.5, contrast / 40.0)
                                if use_depth_guard and hm_core is not None:
                                    ev_d = evaluate_hoi_depth_consistency(
                                        d_fi,
                                        hm_core,
                                        m_hw,
                                        contact_zone_mask=cz_mask,
                                        person_mask=p_mask,
                                        hand_is_coarse_box=not bool(hd.get("landmarks_px")),
                                    )
                                    if ev_d.get("available") and not ev_d.get("plausible"):
                                        continue
                                    if ev_d.get("is_coplanar"):
                                        sc *= 1.08
                                if sc > best_score:
                                    best_score = sc
                                    best_m = (m_hw, bn, [float(x0), float(y0), float(x1), float(y1)], area_pct, pred_iou)
                            del p_enc, out
                            p_enc = out = None

                            if best_m is not None:
                                m_hw, bn, bpx, area_pct, pred_iou = best_m
                                cur_sid = _shot_of(int(fi))
                                same_shot_dup = any(
                                    _shot_of(int(r["seed_frame_idx"])) == cur_sid
                                    and abs(int(fi) - int(r["seed_frame_idx"])) <= 8
                                    and _box_iou(bn, r["bbox_norm"]) >= 0.45
                                    for r in rescued
                                )
                                if not same_shot_dup:
                                    rescued.append(
                                        {
                                            "seed_frame_idx": int(fi),
                                            "label": "hand_manipulated_object",
                                            "conf": round(float(pred_iou), 4),
                                            "bbox_norm": bn,
                                            "bbox_px": bpx,
                                            "area_norm": round(area_pct / 100.0, 4),
                                            "discovery_source": "hand_contact_sam2",
                                            "motion_px": 0.0,
                                            "motion_frames": 0,
                                            "hand_touched": True,
                                            "hand_contact_frame_idx": int(fi),
                                            "hand_contact_source": str(hd.get("source") or "mediapipe"),
                                            "_mask": m_hw,
                                        }
                                    )
                                    e_mask = m_hw.copy() if e_mask is None else np.logical_or(e_mask, m_hw)
                        del enc_in, pv, img_embs
                        enc_in = pv = img_embs = None
                rep.extra.update({"frames": len(ready_by_fi), "rescued": len(rescued)})
            finally:
                del enc_in, pv, img_embs, p_enc, out, model, proc, bundle, rep
        # Capture stage telemetry AFTER `with mh.stage(...)` exits so peak VRAM & elapsed_sec are populated!
        vram_rep = stage_rep.to_dict() if stage_rep is not None else {}
    except Exception as exc:
        sam_err = str(exc)
        logger.warning("SAM 2.1 HOI mask-offset rescue skipped (%s)", sam_err)

    if sam_err is not None:
        err_vram = stage_rep.to_dict() if stage_rep is not None else {}
        del stage_rep
        import gc

        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return [], {
            "backend": "failed",
            "error": sam_err,
            "rescued": 0,
            "vram_telemetry": err_vram,
        }
    del stage_rep

    return rescued, {
        "backend": "sam2_mask_offset_bf16",
        "rescued": len(rescued),
        "ready_hands": ready_count,
        "gpu_invoked": True,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "vram_telemetry": vram_rep,
    }
