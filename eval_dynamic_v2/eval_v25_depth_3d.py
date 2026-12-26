"""Zero-Loophole Real-Video GPU Adversarial Benchmark for v2.5: Pillar 2.5D Monocular Depth & 3D Kinematic Disambiguation.

Evaluates 18 distinct real DAVIS 2017 sequences (ignore label `255` explicitly excluded) with ZERO prompt words
(`prompts=None`) across three non-vacuous, zero-hack suites:

1. Suite D1: 3D Depth-Layer HOI Occlusion Disambiguation (10 Real DAVIS Clips, `prompts=None`):
   - Part D1-A (5 Adversarial 2D-Occlusion Stress Clips):
     * `bike-packing` (GT `obj_id=1` bicycle): requires `best_mask_miou >= 0.35`, `visible_ratio >= 0.40`,
       `target_hoi == True`, AND `nontarget_hoi_count == 0` (back-wall `cabinet` & floor `carpet` 2D projection
       pass-bys eliminated by 3D depth).
     * `loading` (GT `obj_id=2` carried box): requires `best_mask_miou >= 0.35`, `visible_ratio >= 0.40`,
       `target_hoi == True`, AND `nontarget_hoi_count == 0` (deeper `playpen` & closer foreground `dolly`
       occlusion FPs eliminated).
     * `crossing` (GT `obj_id=1` pedestrian / carried shoulder bag vs `obj_id=2` passing background truck):
       requires non-vacuous truck GT, `hands_detected > 0`, AND zero HOI attribution on the passing background truck
       (`truck_miou < 0.25` AND `max_frame_truck_iou < 0.35` against `ann == 2` truck mask for all `hand_touched` entities).
     * `dance-jump` (empty-hand dancer sweeping arms across background fountain/plaza):
       requires `hands_detected > 0`, `sam2_rescues == 0`, AND `false_hoi_count == 0`.
     * `breakdance-flare` (empty-hand dancer spinning in front of street crowd):
       requires `hands_detected > 0`, `sam2_rescues == 0`, AND `false_hoi_count == 0`.
   - Part D1-B (5 Diverse 3D Grip Geometry Regression Clips):
     * `cat-girl` (`obj_id=2`), `stroller` (`obj_id=2`), `hockey` (`obj_id=2`), `tennis` (`obj_id=2`),
       `kite-walk` (`obj_id=3`) — each requires `best_mask_miou >= 0.35`, `visible_ratio >= 0.40`, AND `target_hoi == True`.

2. Suite D2: True 3D Z-Axis Kinematics vs 2D Optical Camera Zoom Decoupling (8 Clips, `prompts=None`):
   - Part D2-A (4 Real DAVIS True 3D Z-Translation Sequences — 2 Approaching + 2 Receding):
     * `train` (`obj_id=1`, `"approaching"`), `dog-agility` (`obj_id=1`, `"approaching"`),
       `soccerball` (`obj_id=1`, `"receding"`), `boxing-fisheye` (`obj_id=2`, `"receding"`).
     * Runs `compute_dense_residual_flow` + `analyze_camera_motion` + `track_entities_auto_reid(..., shots=...)`
       with `prompts=None`; requires GT-matched entity `mIoU >= 0.40` AND `direction_3d == expected_dir3d`.
   - Part D2-B (4 Adversarial Pure Optical Camera Zoom Clips on Real DAVIS Photography):
     * `bear` (frame 15, `obj_id=1`, zoom-in `1.00x -> 1.65x`), `elephant` (frame 30, `obj_id=1`, zoom-in `1.00x -> 1.65x`),
       `cows` (frame 15, `obj_id=1`, zoom-out `1.65x -> 1.00x`), `blackswan` (frame 15, `obj_id=1`, zoom-out `1.65x -> 1.00x`).
     * Smooth sub-pixel optical zoom across 12 frames at `512px` width (`~2.66x-2.73x` 2D pixel area change, zero 3D translation)
       using `cv2.INTER_CUBIC` for RGB and `cv2.INTER_NEAREST` for GT mask; requires `mIoU >= 0.45` AND
       `direction_3d == "camera_zoom_only"` (NEVER `"approaching"` or `"receding"`).

3. Suite D3: Hardware VRAM & Latency Budget Gate:
   - Across all Suite D1 + D2 runs, verifies `depth_backend == "depth_anything_v2_small"`,
     `p2_depth_anything_v2` peak reserved VRAM `<= 420.0 MB` (and `> 0.0 MB`), and overall pipeline
     stage peak reserved VRAM `<= 950.0 MB`.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "server"))

from l3.auto_reid import track_entities_auto_reid  # noqa: E402
from l3.camera_motion import analyze_camera_motion  # noqa: E402
from l3.flow_tracker import compute_dense_residual_flow  # noqa: E402
from l3.json_utils import dumps_strict_json  # noqa: E402
from l3.model_host import get_model_host  # noqa: E402

DATA_ROOT = Path(r"D:\video-l3-data\eval_dynamic_v2")
DAVIS_IMG_ROOT = Path(r"D:\video-l3-data\eval_media\DAVIS\JPEGImages\480p")
DAVIS_ANN_ROOT = Path(r"D:\video-l3-data\eval_media\DAVIS\Annotations\480p")
OUT_JSON = DATA_ROOT / "eval_v2_5_depth_3d.json"

DEPTH_VRAM_BUDGET_MB = 420.0
OVERALL_VRAM_BUDGET_MB = 950.0


def _load_davis_clip(
    seq: str,
    *,
    obj_id: int | None = 1,
    secondary_obj_id: int | None = None,
    stride: int = 3,
    max_width: int = 512,
    max_frames: int = 18,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], list[float]]:
    """Loads a real DAVIS 2017 sequence with pixel-exact GT & valid masks (explicitly excluding ignore label `255`)."""
    img_files = sorted((DAVIS_IMG_ROOT / seq).glob("*.jpg"))[::stride][:max_frames]
    ann_files = sorted((DAVIS_ANN_ROOT / seq).glob("*.png"))[::stride][:max_frames]
    if not img_files or len(img_files) != len(ann_files):
        raise FileNotFoundError(f"Missing DAVIS sequence {seq!r} under {DAVIS_IMG_ROOT}")

    frames: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    sec_masks: list[np.ndarray] = []
    valid_masks: list[np.ndarray] = []
    ts: list[float] = []
    for i, (ip, ap) in enumerate(zip(img_files, ann_files)):
        rgb = np.asarray(Image.open(ip).convert("RGB"))
        ann = np.asarray(Image.open(ap))
        h, w = rgb.shape[:2]
        if w > max_width:
            nw = max_width
            nh = max(2, int(round(h * nw / w)) // 2 * 2)
            rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            ann = cv2.resize(ann, (nw, nh), interpolation=cv2.INTER_NEAREST)
        frames.append(rgb)
        valid_m = ann != 255
        valid_masks.append(valid_m)
        if obj_id is not None:
            masks.append((ann == int(obj_id)) & valid_m)
        else:
            masks.append(np.zeros(rgb.shape[:2], dtype=bool))
        if secondary_obj_id is not None:
            sec_masks.append((ann == int(secondary_obj_id)) & valid_m)
        else:
            sec_masks.append(np.zeros(rgb.shape[:2], dtype=bool))
        ts.append(round(i * (stride / 15.0), 3))
    return frames, masks, sec_masks, valid_masks, ts


def _build_pure_optical_zoom_clip(
    seq: str,
    *,
    obj_id: int = 1,
    frame_idx: int = 0,
    zoom_start: float = 1.00,
    zoom_end: float = 1.65,
    n_frames: int = 12,
    out_width: int = 512,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[float]]:
    """Synthesizes smooth sub-pixel pure 2D optical camera zoom on a single real high-res DAVIS frame.

    Crops smoothly around the GT subject centroid using `cv2.INTER_CUBIC` for RGB and `cv2.INTER_NEAREST`
    for the GT and void-exclusion (`ann != 255`) masks, inducing a ~2.72x (`1.65^2`) 2D pixel-area change
    while true 3D object-to-ground depth displacement is identically zero.
    """
    img_files = sorted((DAVIS_IMG_ROOT / seq).glob("*.jpg"))
    ann_files = sorted((DAVIS_ANN_ROOT / seq).glob("*.png"))
    if not img_files or len(img_files) != len(ann_files) or frame_idx >= len(img_files):
        raise FileNotFoundError(f"Missing DAVIS frame {seq!r}[{frame_idx}]")

    rgb0 = np.asarray(Image.open(img_files[frame_idx]).convert("RGB"))
    ann0 = np.asarray(Image.open(ann_files[frame_idx]))
    valid0 = (ann0 != 255).astype(np.uint8)
    gt0 = ((ann0 == int(obj_id)) & (ann0 != 255)).astype(np.uint8)
    if not gt0.any():
        raise ValueError(f"Empty GT mask for {seq!r}[{frame_idx}] obj_id={obj_id}")

    h0, w0 = rgb0.shape[:2]
    out_height = max(2, int(round(h0 * out_width / float(w0))) // 2 * 2)
    ys, xs = np.where(gt0 > 0)
    cx = float(xs.mean())
    cy = float(ys.mean())

    scales = np.linspace(float(zoom_start), float(zoom_end), int(n_frames))
    frames: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    valid_masks: list[np.ndarray] = []
    ts: list[float] = []

    for i, sc in enumerate(scales):
        crop_w = float(w0) / float(sc)
        crop_h = float(h0) / float(sc)
        x0 = max(0.0, min(float(w0) - crop_w, cx - 0.5 * crop_w))
        y0 = max(0.0, min(float(h0) - crop_h, cy - 0.5 * crop_h))
        sx = crop_w / float(out_width)
        sy = crop_h / float(out_height)
        m_inv = np.array(
            [
                [sx, 0.0, x0 + 0.5 * sx - 0.5],
                [0.0, sy, y0 + 0.5 * sy - 0.5],
            ],
            dtype=np.float32,
        )
        rgb_z = cv2.warpAffine(
            rgb0,
            m_inv,
            (out_width, out_height),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        valid_z = (
            cv2.warpAffine(
                valid0,
                m_inv,
                (out_width, out_height),
                flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=1,
            )
            > 0
        )
        gt_z = (
            cv2.warpAffine(
                gt0,
                m_inv,
                (out_width, out_height),
                flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            > 0
        ) & valid_z
        frames.append(rgb_z)
        masks.append(gt_z)
        valid_masks.append(valid_z)
        ts.append(round(i * 0.2, 3))
    return frames, masks, valid_masks, ts


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.logical_and(a, b).sum())
    union = float(np.logical_or(a, b).sum())
    return inter / union if union > 0.0 else 0.0


def _valid_area_pct(gt_m: np.ndarray, valid_m: np.ndarray | None = None) -> float:
    if valid_m is None:
        return 100.0 * float(gt_m.mean())
    denom = float(valid_m.sum())
    return (100.0 * float(np.logical_and(gt_m, valid_m).sum()) / denom) if denom > 0.0 else 0.0


def _entity_frame_ious_against_gt(
    gt_masks: list[np.ndarray],
    pred_masks_by_frame: dict[int, dict[int, np.ndarray]],
    pred_oid: int,
    valid_masks: list[np.ndarray] | None = None,
) -> list[float]:
    h, w = gt_masks[0].shape[:2]
    ious: list[float] = []
    for fi, raw_gt in enumerate(gt_masks):
        val_m = valid_masks[fi] if (valid_masks is not None and fi < len(valid_masks)) else None
        if val_m is not None and val_m.shape != (h, w):
            val_m = cv2.resize(val_m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        gt_m = (raw_gt & val_m) if val_m is not None else raw_gt
        if not gt_m.any():
            continue
        pm = (pred_masks_by_frame.get(fi) or {}).get(int(pred_oid))
        if pm is None:
            ious.append(0.0)
        else:
            if pm.shape != (h, w):
                pm = cv2.resize(pm.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            else:
                pm = pm > 0
            if val_m is not None:
                pm = pm & val_m
            ious.append(_mask_iou(gt_m, pm))
    return ious


def _entity_miou_against_gt(
    gt_masks: list[np.ndarray],
    pred_masks_by_frame: dict[int, dict[int, np.ndarray]],
    pred_oid: int,
    valid_masks: list[np.ndarray] | None = None,
) -> float:
    ious = _entity_frame_ious_against_gt(gt_masks, pred_masks_by_frame, pred_oid, valid_masks=valid_masks)
    return float(np.mean(ious)) if ious else 0.0


def _best_entity_for_gt(
    gt_masks: list[np.ndarray],
    pred_masks_by_frame: dict[int, dict[int, np.ndarray]],
    entities: list[dict[str, Any]],
    valid_masks: list[np.ndarray] | None = None,
) -> tuple[dict[str, Any] | None, float, float, int]:
    best_ent: dict[str, Any] | None = None
    best_miou = 0.0
    rank1_miou = 0.0
    best_rank = 0

    for rank_idx, ent in enumerate(entities, start=1):
        oid = int(ent["obj_id"])
        miou = _entity_miou_against_gt(gt_masks, pred_masks_by_frame, oid, valid_masks=valid_masks)
        if rank_idx == 1:
            rank1_miou = miou
        if miou > best_miou:
            best_miou = miou
            best_ent = ent
            best_rank = rank_idx
    return best_ent, best_miou, rank1_miou, best_rank


def _extract_run_telemetry(flow_res: dict[str, Any], ent_res: dict[str, Any]) -> dict[str, Any]:
    det_meta = ent_res.get("detection_meta") or {}
    stage_vram = det_meta.get("stage_vram_telemetry") or ent_res.get("stage_vram_telemetry") or {}
    depth_stage = stage_vram.get("p2_depth_anything_v2") or {}

    depth_backend = str(ent_res.get("depth_backend") or det_meta.get("depth_backend") or "none")
    depth_peak_mb = float(depth_stage.get("torch_peak_reserved_mb") or 0.0)
    depth_elapsed_sec = float(depth_stage.get("elapsed_sec") or 0.0)

    overall_peak_mb = 0.0
    for sub in (
        flow_res.get("vram_telemetry") or {},
        ent_res.get("vram_telemetry") or {},
        det_meta.get("vram_telemetry") or {},
        ent_res.get("reid_vram_telemetry") or {},
        *stage_vram.values(),
    ):
        if isinstance(sub, dict):
            overall_peak_mb = max(overall_peak_mb, float(sub.get("torch_peak_reserved_mb") or 0.0))

    return {
        "depth_backend": depth_backend,
        "depth_peak_vram_mb": round(depth_peak_mb, 1),
        "depth_elapsed_sec": round(depth_elapsed_sec, 3),
        "overall_peak_vram_mb": round(overall_peak_mb, 1),
    }


def run_suite_d1_3d_hoi_disambiguation() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Suite D1: 10 real DAVIS clips testing 3D depth-layer HOI occlusion disambiguation + 3D grip preservation."""
    mh = get_model_host()
    results: list[dict[str, Any]] = []
    telemetries: list[dict[str, Any]] = []

    # Part D1-A (1 & 2): Adversarial 2D-occlusion positives requiring zero non-target HOI FPs
    occlusion_pos_specs = [
        ("bike-packing", 1, "bicycle held in front of back-wall cabinet & floor carpet"),
        ("loading", 2, "carried box between foreground dolly & deeper playpen"),
    ]
    for seq, gt_oid, desc in occlusion_pos_specs:
        frames, gt_masks, _, valid_masks, ts = _load_davis_clip(
            seq, obj_id=gt_oid, stride=3, max_width=512, max_frames=18
        )
        flow_res = compute_dense_residual_flow(frames, ts, use_gpu=True, host=mh)
        ent_res = track_entities_auto_reid(
            frames,
            ts,
            prompts=None,
            flow_frame_proposals=flow_res.get("frame_proposals"),
            max_entities=5,
            use_gpu=True,
            host=mh,
            return_masks=True,
        )
        tel = _extract_run_telemetry(flow_res, ent_res)
        telemetries.append({"clip": seq, "suite": "D1", **tel})

        ents = ent_res.get("entities") or []
        m_bf = ent_res.get("masks_by_frame") or {}
        best_ent, best_miou, rank1_miou, best_rank = _best_entity_for_gt(
            gt_masks, m_bf, ents, valid_masks=valid_masks
        )
        sh_meta = ((ent_res.get("detection_meta") or {}).get("shots") or [{}])[0]
        hoi_meta = sh_meta.get("hoi_meta") or {}

        vis_r = float(best_ent.get("visible_ratio") or 0.0) if best_ent else 0.0
        target_hoi = bool(best_ent and best_ent.get("hand_touched"))
        best_oid = int(best_ent["obj_id"]) if best_ent else -1
        nontarget_hoi = [e for e in ents if e.get("hand_touched") and int(e["obj_id"]) != best_oid]
        passed = (best_miou >= 0.35) and (vis_r >= 0.40) and target_hoi and (len(nontarget_hoi) == 0)

        results.append(
            {
                "test_id": f"D1A_OCC_{seq}",
                "suite": "D1_3d_hoi_disambiguation",
                "subsuite": "D1A_adversarial_2d_occlusion",
                "seq_name": seq,
                "gt_obj_id": gt_oid,
                "desc": desc,
                "passed": passed,
                "best_mask_miou": round(best_miou, 3),
                "rank1_mask_miou": round(rank1_miou, 3),
                "visible_ratio": round(vis_r, 3),
                "best_rank": best_rank,
                "entity_count": len(ents),
                "target_hoi": target_hoi,
                "nontarget_hoi_count": len(nontarget_hoi),
                "nontarget_hoi_labels": [e.get("label") for e in nontarget_hoi],
                "pred_label": best_ent.get("label") if best_ent else None,
                "discovery_source": best_ent.get("discovery_source") if best_ent else None,
                "hands_detected": int(sh_meta.get("hand_detections") or 0),
                "mediapipe_hands": int(hoi_meta.get("mediapipe_hands") or 0),
                "pose_wrist_hands": int(hoi_meta.get("pose_wrist_hands") or 0),
                **tel,
            }
        )

    # Part D1-A (3): `crossing` — pedestrian / shoulder bag (`obj_id=1`) vs passing background truck (`obj_id=2`)
    frames_cr, gt_ped_masks, gt_truck_masks, valid_cr, ts_cr = _load_davis_clip(
        "crossing",
        obj_id=1,
        secondary_obj_id=2,
        stride=3,
        max_width=512,
        max_frames=18,
    )
    assert any(m.any() for m in gt_truck_masks), "Expected non-vacuous truck GT (ann == 2) in DAVIS 'crossing'"
    flow_cr = compute_dense_residual_flow(frames_cr, ts_cr, use_gpu=True, host=mh)
    ent_cr = track_entities_auto_reid(
        frames_cr,
        ts_cr,
        prompts=None,
        flow_frame_proposals=flow_cr.get("frame_proposals"),
        max_entities=5,
        use_gpu=True,
        host=mh,
        return_masks=True,
    )
    tel_cr = _extract_run_telemetry(flow_cr, ent_cr)
    telemetries.append({"clip": "crossing", "suite": "D1", **tel_cr})

    ents_cr = ent_cr.get("entities") or []
    m_bf_cr = ent_cr.get("masks_by_frame") or {}
    sh_meta_cr = ((ent_cr.get("detection_meta") or {}).get("shots") or [{}])[0]
    hoi_meta_cr = sh_meta_cr.get("hoi_meta") or {}
    hands_cr = int(sh_meta_cr.get("hand_detections") or 0)
    _, ped_best_miou, _, _ = _best_entity_for_gt(gt_ped_masks, m_bf_cr, ents_cr, valid_masks=valid_cr)
    _, truck_best_miou, _, _ = _best_entity_for_gt(gt_truck_masks, m_bf_cr, ents_cr, valid_masks=valid_cr)

    hoi_ents_cr = [e for e in ents_cr if e.get("hand_touched")]
    hoi_truck_ious: list[dict[str, Any]] = []
    truck_hoi_violations: list[dict[str, Any]] = []
    for e in hoi_ents_cr:
        oid_e = int(e["obj_id"])
        t_ious = _entity_frame_ious_against_gt(gt_truck_masks, m_bf_cr, oid_e, valid_masks=valid_cr)
        t_miou = float(np.mean(t_ious)) if t_ious else 0.0
        t_max_frame_iou = float(max(t_ious)) if t_ious else 0.0
        entry = {
            "obj_id": oid_e,
            "label": e.get("label"),
            "truck_miou": round(t_miou, 3),
            "max_frame_truck_iou": round(t_max_frame_iou, 3),
        }
        hoi_truck_ious.append(entry)
        if not (t_miou < 0.25 and t_max_frame_iou < 0.35):
            truck_hoi_violations.append(entry)
    max_hoi_truck_miou = max((item["truck_miou"] for item in hoi_truck_ious), default=0.0)
    max_hoi_frame_truck_iou = max((item["max_frame_truck_iou"] for item in hoi_truck_ious), default=0.0)
    passed_cr = (hands_cr > 0) and (len(truck_hoi_violations) == 0)

    results.append(
        {
            "test_id": "D1A_OCC_crossing",
            "suite": "D1_3d_hoi_disambiguation",
            "subsuite": "D1A_adversarial_2d_occlusion",
            "seq_name": "crossing",
            "gt_obj_id": 1,
            "bg_occluder_obj_id": 2,
            "desc": "pedestrian / shoulder bag crossing in front of passing background truck (ann==2)",
            "passed": passed_cr,
            "non_vacuous_truck_gt": True,
            "non_vacuous_hands": hands_cr > 0,
            "hands_detected": hands_cr,
            "mediapipe_hands": int(hoi_meta_cr.get("mediapipe_hands") or 0),
            "pose_wrist_hands": int(hoi_meta_cr.get("pose_wrist_hands") or 0),
            "pedestrian_best_miou": round(ped_best_miou, 3),
            "truck_best_miou": round(truck_best_miou, 3),
            "hoi_entity_count": len(hoi_ents_cr),
            "hoi_truck_ious": hoi_truck_ious,
            "max_hoi_truck_miou": round(max_hoi_truck_miou, 3),
            "max_hoi_frame_truck_iou": round(max_hoi_frame_truck_iou, 3),
            "truck_false_hoi_count": len(truck_hoi_violations),
            "entity_count": len(ents_cr),
            **tel_cr,
        }
    )

    # Part D1-A (4 & 5): Empty-hand dancers sweeping across background architecture / street crowd
    empty_hand_specs = [
        ("dance-jump", "empty-hand dancer sweeping arms across background fountain/plaza"),
        ("breakdance-flare", "empty-hand dancer spinning in front of street crowd"),
    ]
    for seq, desc in empty_hand_specs:
        frames, _, _, _, ts = _load_davis_clip(seq, obj_id=None, stride=3, max_width=512, max_frames=18)
        flow_res = compute_dense_residual_flow(frames, ts, use_gpu=True, host=mh)
        ent_res = track_entities_auto_reid(
            frames,
            ts,
            prompts=None,
            flow_frame_proposals=flow_res.get("frame_proposals"),
            max_entities=5,
            use_gpu=True,
            host=mh,
            return_masks=False,
        )
        tel = _extract_run_telemetry(flow_res, ent_res)
        telemetries.append({"clip": seq, "suite": "D1", **tel})

        ents = ent_res.get("entities") or []
        sam2_rescues = [e for e in ents if str(e.get("discovery_source") or "") == "hand_contact_sam2"]
        hoi_flagged = [e for e in ents if e.get("hand_touched")]
        sh_meta = ((ent_res.get("detection_meta") or {}).get("shots") or [{}])[0]
        hoi_meta = sh_meta.get("hoi_meta") or {}
        hands_cnt = int(sh_meta.get("hand_detections") or 0)
        passed = (hands_cnt > 0) and (len(hoi_flagged) == 0) and (len(sam2_rescues) == 0)

        results.append(
            {
                "test_id": f"D1A_NEG_{seq}",
                "suite": "D1_3d_hoi_disambiguation",
                "subsuite": "D1A_adversarial_2d_occlusion",
                "seq_name": seq,
                "desc": desc,
                "passed": passed,
                "non_vacuous_hands": hands_cnt > 0,
                "hands_detected": hands_cnt,
                "mediapipe_hands": int(hoi_meta.get("mediapipe_hands") or 0),
                "pose_wrist_hands": int(hoi_meta.get("pose_wrist_hands") or 0),
                "sam2_rescues": len(sam2_rescues),
                "false_hoi_count": len(hoi_flagged),
                "false_hoi_labels": [e.get("label") for e in hoi_flagged],
                "entity_count": len(ents),
                **tel,
            }
        )

    # Part D1-B: 5 Diverse 3D Grip Geometry Regression Clips
    grip_regression_specs = [
        ("cat-girl", 2, "close-up held kitten"),
        ("stroller", 2, "pushed hood-forward baby stroller"),
        ("hockey", 2, "gloved hands gripping slanted hockey stick"),
        ("tennis", 2, "swung tennis racket"),
        ("kite-walk", 3, "outdoor carried kite bar / kiteboard"),
    ]
    for seq, gt_oid, desc in grip_regression_specs:
        frames, gt_masks, _, valid_masks, ts = _load_davis_clip(
            seq, obj_id=gt_oid, stride=3, max_width=512, max_frames=18
        )
        flow_res = compute_dense_residual_flow(frames, ts, use_gpu=True, host=mh)
        ent_res = track_entities_auto_reid(
            frames,
            ts,
            prompts=None,
            flow_frame_proposals=flow_res.get("frame_proposals"),
            max_entities=5,
            use_gpu=True,
            host=mh,
            return_masks=True,
        )
        tel = _extract_run_telemetry(flow_res, ent_res)
        telemetries.append({"clip": seq, "suite": "D1", **tel})

        ents = ent_res.get("entities") or []
        m_bf = ent_res.get("masks_by_frame") or {}
        best_ent, best_miou, rank1_miou, best_rank = _best_entity_for_gt(
            gt_masks, m_bf, ents, valid_masks=valid_masks
        )
        sh_meta = ((ent_res.get("detection_meta") or {}).get("shots") or [{}])[0]
        hoi_meta = sh_meta.get("hoi_meta") or {}

        vis_r = float(best_ent.get("visible_ratio") or 0.0) if best_ent else 0.0
        target_hoi = bool(best_ent and best_ent.get("hand_touched"))
        best_oid = int(best_ent["obj_id"]) if best_ent else -1
        nontarget_hoi = [e for e in ents if e.get("hand_touched") and int(e["obj_id"]) != best_oid]
        passed = (best_miou >= 0.35) and (vis_r >= 0.40) and target_hoi

        results.append(
            {
                "test_id": f"D1B_GRIP_{seq}",
                "suite": "D1_3d_hoi_disambiguation",
                "subsuite": "D1B_3d_grip_regression",
                "seq_name": seq,
                "gt_obj_id": gt_oid,
                "desc": desc,
                "passed": passed,
                "best_mask_miou": round(best_miou, 3),
                "rank1_mask_miou": round(rank1_miou, 3),
                "visible_ratio": round(vis_r, 3),
                "best_rank": best_rank,
                "entity_count": len(ents),
                "target_hoi": target_hoi,
                "nontarget_hoi_count": len(nontarget_hoi),
                "nontarget_hoi_labels": [e.get("label") for e in nontarget_hoi],
                "pred_label": best_ent.get("label") if best_ent else None,
                "discovery_source": best_ent.get("discovery_source") if best_ent else None,
                "hands_detected": int(sh_meta.get("hand_detections") or 0),
                "mediapipe_hands": int(hoi_meta.get("mediapipe_hands") or 0),
                "pose_wrist_hands": int(hoi_meta.get("pose_wrist_hands") or 0),
                **tel,
            }
        )

    return results, telemetries


def run_suite_d2_3d_kinematics_vs_zoom() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Suite D2: 4 real DAVIS true 3D Z-translations + 4 adversarial pure 2D optical camera zooms (`prompts=None`)."""
    mh = get_model_host()
    results: list[dict[str, Any]] = []
    telemetries: list[dict[str, Any]] = []

    # Part D2-A: 4 Real DAVIS True 3D Z-Translation Sequences (2 approaching + 2 receding)
    d2a_specs = [
        ("train", 1, "approaching", "locomotive translating toward camera along rail track"),
        ("dog-agility", 1, "approaching", "dog sprinting toward camera through weave poles"),
        ("soccerball", 1, "receding", "soccer ball rolling away downfield along 3D Z-axis"),
        ("boxing-fisheye", 2, "receding", "boxer backing away from camera into ring depth"),
    ]
    for seq, gt_oid, expected_dir3d, desc in d2a_specs:
        frames, gt_masks, _, valid_masks, ts = _load_davis_clip(
            seq, obj_id=gt_oid, stride=3, max_width=512, max_frames=18
        )
        flow_res = compute_dense_residual_flow(frames, ts, use_gpu=True, host=mh)
        cam_rep = analyze_camera_motion(frames, ts)
        cam_shots = [s.to_dict() for s in cam_rep.shots]
        ent_res = track_entities_auto_reid(
            frames,
            ts,
            prompts=None,
            shots=cam_shots,
            cut_timestamps=cam_rep.cut_timestamps,
            flow_frame_proposals=flow_res.get("frame_proposals"),
            max_entities=5,
            use_gpu=True,
            host=mh,
            return_masks=True,
        )
        tel = _extract_run_telemetry(flow_res, ent_res)
        telemetries.append({"clip": seq, "suite": "D2A", **tel})

        ents = ent_res.get("entities") or []
        m_bf = ent_res.get("masks_by_frame") or {}
        best_ent, best_miou, rank1_miou, best_rank = _best_entity_for_gt(
            gt_masks, m_bf, ents, valid_masks=valid_masks
        )
        pred_dir3d = str(best_ent.get("direction_3d") or "none") if best_ent else "none"
        z_disp = float(best_ent.get("z_disp_norm") or 0.0) if best_ent else 0.0
        mean_rel_d = float(best_ent.get("mean_rel_depth") or 0.0) if best_ent else 0.0
        vis_r = float(best_ent.get("visible_ratio") or 0.0) if best_ent else 0.0

        gt_area_start = _valid_area_pct(gt_masks[0], valid_masks[0])
        gt_area_end = _valid_area_pct(gt_masks[-1], valid_masks[-1])
        gt_area_ratio = gt_area_end / max(1e-4, gt_area_start)
        z_sign_ok = (z_disp > 0.0) if expected_dir3d == "approaching" else (z_disp < 0.0)
        passed = (
            (best_ent is not None)
            and (best_miou >= 0.40)
            and (pred_dir3d == expected_dir3d)
            and z_sign_ok
        )

        results.append(
            {
                "test_id": f"D2A_ZTRANS_{seq}",
                "suite": "D2_3d_kinematics_vs_zoom",
                "subsuite": "D2A_true_3d_z_translation",
                "seq_name": seq,
                "gt_obj_id": gt_oid,
                "desc": desc,
                "expected_direction_3d": expected_dir3d,
                "pred_direction_3d": pred_dir3d,
                "passed": passed,
                "best_mask_miou": round(best_miou, 3),
                "rank1_mask_miou": round(rank1_miou, 3),
                "visible_ratio": round(vis_r, 3),
                "best_rank": best_rank,
                "entity_count": len(ents),
                "z_disp_norm": round(z_disp, 4),
                "mean_rel_depth": round(mean_rel_d, 4),
                "gt_area_start_pct": round(gt_area_start, 2),
                "gt_area_end_pct": round(gt_area_end, 2),
                "gt_area_ratio": round(gt_area_ratio, 3),
                "camera_dominant_mode": cam_rep.dominant_mode,
                "pred_label": best_ent.get("label") if best_ent else None,
                **tel,
            }
        )

    # Part D2-B: 4 Adversarial Pure Optical Camera Zoom Clips on Real DAVIS Photography (2 zoom-in + 2 zoom-out)
    d2b_specs = [
        ("bear", 1, 15, 1.00, 1.65, "pure 1.00x->1.65x optical zoom-in on stationary bear frame"),
        ("elephant", 1, 30, 1.00, 1.65, "pure 1.00x->1.65x optical zoom-in on stationary elephant frame"),
        ("cows", 1, 15, 1.65, 1.00, "pure 1.65x->1.00x optical zoom-out on stationary cow frame"),
        ("blackswan", 1, 15, 1.65, 1.00, "pure 1.65x->1.00x optical zoom-out on stationary blackswan frame"),
    ]
    for seq, gt_oid, frame_idx, z_start, z_end, desc in d2b_specs:
        zoom_tag = "zoom_in" if z_end > z_start else "zoom_out"
        frames, gt_masks, valid_masks, ts = _build_pure_optical_zoom_clip(
            seq,
            obj_id=gt_oid,
            frame_idx=frame_idx,
            zoom_start=z_start,
            zoom_end=z_end,
            n_frames=12,
            out_width=512,
        )
        flow_res = compute_dense_residual_flow(frames, ts, use_gpu=True, host=mh)
        cam_rep = analyze_camera_motion(frames, ts)
        cam_shots = [s.to_dict() for s in cam_rep.shots]
        ent_res = track_entities_auto_reid(
            frames,
            ts,
            prompts=None,
            shots=cam_shots,
            cut_timestamps=cam_rep.cut_timestamps,
            flow_frame_proposals=flow_res.get("frame_proposals"),
            max_entities=5,
            use_gpu=True,
            host=mh,
            return_masks=True,
        )
        tel = _extract_run_telemetry(flow_res, ent_res)
        telemetries.append({"clip": f"{seq}_{zoom_tag}", "suite": "D2B", **tel})

        ents = ent_res.get("entities") or []
        m_bf = ent_res.get("masks_by_frame") or {}
        best_ent, best_miou, rank1_miou, best_rank = _best_entity_for_gt(
            gt_masks, m_bf, ents, valid_masks=valid_masks
        )
        pred_dir3d = str(best_ent.get("direction_3d") or "none") if best_ent else "none"
        z_disp = float(best_ent.get("z_disp_norm") or 0.0) if best_ent else 0.0
        mean_rel_d = float(best_ent.get("mean_rel_depth") or 0.0) if best_ent else 0.0
        vis_r = float(best_ent.get("visible_ratio") or 0.0) if best_ent else 0.0

        gt_area_start = _valid_area_pct(gt_masks[0], valid_masks[0])
        gt_area_end = _valid_area_pct(gt_masks[-1], valid_masks[-1])
        gt_area_ratio = gt_area_end / max(1e-4, gt_area_start)
        area_change_ok = (gt_area_ratio >= 1.8) if (z_end > z_start) else (gt_area_ratio <= (1.0 / 1.8))
        passed = (
            (best_ent is not None)
            and (best_miou >= 0.45)
            and (pred_dir3d == "camera_zoom_only")
            and (pred_dir3d not in ("approaching", "receding"))
            and area_change_ok
        )

        results.append(
            {
                "test_id": f"D2B_OPTZOOM_{seq}_{zoom_tag}",
                "suite": "D2_3d_kinematics_vs_zoom",
                "subsuite": "D2B_adversarial_pure_optical_zoom",
                "seq_name": seq,
                "source_frame_idx": frame_idx,
                "zoom_range": [z_start, z_end],
                "gt_obj_id": gt_oid,
                "desc": desc,
                "expected_direction_3d": "camera_zoom_only",
                "pred_direction_3d": pred_dir3d,
                "passed": passed,
                "best_mask_miou": round(best_miou, 3),
                "rank1_mask_miou": round(rank1_miou, 3),
                "visible_ratio": round(vis_r, 3),
                "best_rank": best_rank,
                "entity_count": len(ents),
                "z_disp_norm": round(z_disp, 4),
                "mean_rel_depth": round(mean_rel_d, 4),
                "gt_area_start_pct": round(gt_area_start, 2),
                "gt_area_end_pct": round(gt_area_end, 2),
                "gt_area_ratio": round(gt_area_ratio, 3),
                "camera_dominant_mode": cam_rep.dominant_mode,
                "pred_label": best_ent.get("label") if best_ent else None,
                **tel,
            }
        )

    return results, telemetries


def evaluate_suite_d3_hardware_vram_gate(telemetries: list[dict[str, Any]]) -> dict[str, Any]:
    """Suite D3: Hardware VRAM & latency budget gate across all 18 Suite D1 + Suite D2 GPU runs."""
    backends = sorted({str(t.get("depth_backend") or "none") for t in telemetries})
    depth_peaks = [float(t.get("depth_peak_vram_mb") or 0.0) for t in telemetries]
    depth_latencies = [float(t.get("depth_elapsed_sec") or 0.0) for t in telemetries]
    overall_peaks = [float(t.get("overall_peak_vram_mb") or 0.0) for t in telemetries]

    max_depth_vram = round(max(depth_peaks, default=0.0), 1)
    min_depth_vram = round(min(depth_peaks, default=0.0), 1)
    mean_depth_ms = round(1000.0 * float(np.mean(depth_latencies)) if depth_latencies else 0.0, 1)
    max_depth_ms = round(1000.0 * max(depth_latencies, default=0.0), 1)
    max_overall_vram = round(max(overall_peaks, default=0.0), 1)
    min_overall_vram = round(min(overall_peaks, default=0.0), 1)

    clips_count_ok = len(telemetries) == 18
    backend_ok = clips_count_ok and (backends == ["depth_anything_v2_small"])
    depth_vram_ok = (min(depth_peaks, default=0.0) > 0.0) and (max_depth_vram <= DEPTH_VRAM_BUDGET_MB)
    overall_vram_ok = (min(overall_peaks, default=0.0) > 0.0) and (max_overall_vram <= OVERALL_VRAM_BUDGET_MB)
    passed = clips_count_ok and backend_ok and depth_vram_ok and overall_vram_ok

    return {
        "test_id": "D3_VRAM_AND_BACKEND_BUDGET",
        "suite": "D3_hardware_vram_budget",
        "passed": passed,
        "clips_measured": len(telemetries),
        "clips_count_ok": clips_count_ok,
        "depth_backends_observed": backends,
        "expected_depth_backend": "depth_anything_v2_small",
        "backend_ok": backend_ok,
        "depth_peak_vram_mb": max_depth_vram,
        "depth_min_vram_mb": min_depth_vram,
        "depth_vram_budget_mb": DEPTH_VRAM_BUDGET_MB,
        "depth_vram_ok": depth_vram_ok,
        "overall_peak_vram_mb": max_overall_vram,
        "overall_min_vram_mb": min_overall_vram,
        "overall_vram_budget_mb": OVERALL_VRAM_BUDGET_MB,
        "overall_vram_ok": overall_vram_ok,
        "mean_depth_stage_ms": mean_depth_ms,
        "max_depth_stage_ms": max_depth_ms,
    }


def main() -> int:
    t0 = time.perf_counter()
    res_d1, tel_d1 = run_suite_d1_3d_hoi_disambiguation()
    res_d2, tel_d2 = run_suite_d2_3d_kinematics_vs_zoom()
    all_tel = tel_d1 + tel_d2
    d3_gate = evaluate_suite_d3_hardware_vram_gate(all_tel)

    clip_results = res_d1 + res_d2
    all_checks = clip_results + [d3_gate]
    elapsed = round(time.perf_counter() - t0, 2)

    d1_p = sum(1 for r in res_d1 if r["passed"])
    d1a_res = [r for r in res_d1 if r["subsuite"] == "D1A_adversarial_2d_occlusion"]
    d1b_res = [r for r in res_d1 if r["subsuite"] == "D1B_3d_grip_regression"]
    d1a_p = sum(1 for r in d1a_res if r["passed"])
    d1b_p = sum(1 for r in d1b_res if r["passed"])

    d2_p = sum(1 for r in res_d2 if r["passed"])
    d2a_res = [r for r in res_d2 if r["subsuite"] == "D2A_true_3d_z_translation"]
    d2b_res = [r for r in res_d2 if r["subsuite"] == "D2B_adversarial_pure_optical_zoom"]
    d2a_p = sum(1 for r in d2a_res if r["passed"])
    d2b_p = sum(1 for r in d2b_res if r["passed"])

    clips_p = d1_p + d2_p
    tot_p = sum(1 for r in all_checks if r["passed"])

    report = {
        "schema_version": "eval_v2_5_depth_3d_adversarial",
        "elapsed_sec": elapsed,
        "depth_backend": d3_gate["depth_backends_observed"][0] if len(d3_gate["depth_backends_observed"]) == 1 else "+".join(d3_gate["depth_backends_observed"]),
        "depth_peak_torch_reserved_mb": d3_gate["depth_peak_vram_mb"],
        "peak_torch_reserved_mb": d3_gate["overall_peak_vram_mb"],
        "overall": {
            "pass": tot_p,
            "total": len(all_checks),
            "pct": round(100.0 * tot_p / max(1, len(all_checks)), 1),
        },
        "clips_overall": {
            "pass": clips_p,
            "total": len(clip_results),
            "pct": round(100.0 * clips_p / max(1, len(clip_results)), 1),
        },
        "suite_d1_3d_hoi_disambiguation": {
            "pass": d1_p,
            "total": len(res_d1),
            "pct": round(100.0 * d1_p / max(1, len(res_d1)), 1),
            "d1a_adversarial_occlusion_pass": d1a_p,
            "d1a_total": len(d1a_res),
            "d1b_grip_regression_pass": d1b_p,
            "d1b_total": len(d1b_res),
        },
        "suite_d2_3d_kinematics_vs_zoom": {
            "pass": d2_p,
            "total": len(res_d2),
            "pct": round(100.0 * d2_p / max(1, len(res_d2)), 1),
            "d2a_true_z_translation_pass": d2a_p,
            "d2a_total": len(d2a_res),
            "d2b_pure_optical_zoom_pass": d2b_p,
            "d2b_total": len(d2b_res),
        },
        "suite_d3_hardware_vram_budget": d3_gate,
        "results": all_checks,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(dumps_strict_json(report, indent=2), encoding="utf-8")

    print("\n================ EVAL_V2_5 PILLAR 2.5D DEPTH & 3D KINEMATIC ADVERSARIAL BENCHMARK (REAL DAVIS GPU) ================")
    print(
        f"OVERALL GATES (18 Clips + D3)     : {tot_p}/{len(all_checks)} ({report['overall']['pct']}%) | "
        f"Depth VRAM={d3_gate['depth_peak_vram_mb']} MB (<= {DEPTH_VRAM_BUDGET_MB}) | "
        f"Overall Peak VRAM={d3_gate['overall_peak_vram_mb']} MB (<= {OVERALL_VRAM_BUDGET_MB}) | Elapsed={elapsed}s"
    )
    print(
        f"Suite D1 3D HOI Disambig (10)     : {d1_p}/{len(res_d1)} ({report['suite_d1_3d_hoi_disambiguation']['pct']}%) | "
        f"D1-A Occlusion Stress={d1a_p}/{len(d1a_res)} | D1-B Grip Regression={d1b_p}/{len(d1b_res)}"
    )
    print(
        f"Suite D2 3D Z vs Camera Zoom (8)  : {d2_p}/{len(res_d2)} ({report['suite_d2_3d_kinematics_vs_zoom']['pct']}%) | "
        f"D2-A True Z-Trans={d2a_p}/{len(d2a_res)} | D2-B Pure Optical Zoom={d2b_p}/{len(d2b_res)}"
    )
    print(
        f"Suite D3 Hardware VRAM Gate (1)   : {'PASS' if d3_gate['passed'] else 'MISS'} | "
        f"backend={d3_gate['depth_backends_observed']} | mean_depth={d3_gate['mean_depth_stage_ms']} ms"
    )
    print("\n--- Per-Case Brutally Honest Diagnostic ---")
    for r in clip_results:
        tag = "PASS" if r["passed"] else "MISS"
        if r["suite"] == "D1_3d_hoi_disambiguation":
            if r["seq_name"] == "crossing":
                print(
                    f"  {tag:4s} {r['test_id']:28s} | hands={r['hands_detected']} | "
                    f"max_hoi_truck_miou={r['max_hoi_truck_miou']:.3f} (<0.25) | "
                    f"max_frame_truck_iou={r['max_hoi_frame_truck_iou']:.3f} (<0.35) | "
                    f"truck_fp={r['truck_false_hoi_count']} | hoi_ents={r['hoi_truck_ious']}"
                )
            elif "false_hoi_count" in r:
                print(
                    f"  {tag:4s} {r['test_id']:28s} | hands={r['hands_detected']} | "
                    f"sam2_rescues={r['sam2_rescues']} | false_hoi={r['false_hoi_count']} ({r['false_hoi_labels']})"
                )
            else:
                print(
                    f"  {tag:4s} {r['test_id']:28s} | mIoU={r['best_mask_miou']:.3f} (r1={r['rank1_mask_miou']:.3f}, rk={r['best_rank']}/{r['entity_count']}) | "
                    f"vis={r['visible_ratio']:.3f} | target_hoi={r['target_hoi']} | nt_hoi={r['nontarget_hoi_count']}{r['nontarget_hoi_labels']} | "
                    f"lbl={r['pred_label']}"
                )
        else:
            print(
                f"  {tag:4s} {r['test_id']:28s} | exp={r['expected_direction_3d']:16s} got={r['pred_direction_3d']:16s} | "
                f"mIoU={r['best_mask_miou']:.3f} | dz={r['z_disp_norm']:+.4f} | "
                f"area={r['gt_area_start_pct']:.2f}%->{r['gt_area_end_pct']:.2f}% ({r['gt_area_ratio']:.2f}x) | "
                f"cam={r['camera_dominant_mode']} | lbl={r['pred_label']}"
            )
    print(f"\nReport saved -> {OUT_JSON}")
    return 0 if tot_p == len(all_checks) else 1


if __name__ == "__main__":
    sys.exit(main())
