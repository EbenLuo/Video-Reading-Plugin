"""Zero-Leakage Unseen 20-Case Blind Holdout Benchmark for v2.5 Iterative Gap-Closing.

Every single DAVIS 2017 sequence in this suite is strictly DISJOINT from `eval_v25_depth_3d.py` (18),
`eval_v24_open_world_hoi.py` (17), and `eval_v23_auto_reid.py` (19), evaluated with ZERO prompt words
(`prompts=None`) and strict `ann != 255` void masking on both GT and predictions:

- Suite H1 (9 Unseen Real-Video HOI & Occlusion/Grapple Stress Clips):
  * 4 Positives: `bmx-trees` (id1 bike behind foreground trees), `bmx-bumps` (id1 bike),
    `mbike-trick` (id2 stunt motorbike), `scooter-board` (id2 ridden/gripped scooter).
  * 5 Adversarial Negatives: `judo` (person-on-person grapple), `lindy-hop` (8 dancers holding hands),
    `lady-running` (runner pumping arms past cars/walls), `parkour` (vaulting concrete rails/walls),
    `india` (multi-person street gestures). All require `hands_detected > 0`, `sam2_rescues == 0`, `false_hoi == 0`.
- Suite H2 (5 Unseen Open-World Wire-Cage / Water-Ripple / Camouflage Discovery Clips):
  * `varanus-cage` (id1 lizard behind wire mesh), `mallard-water` (id1 duck on ripples),
    `goat` (id1 camouflaged goat on rocks), `libby` (id1 running dog), `dogs-scale` (id2 dog on scale).
- Suite H3 (6 Unseen 3D Z-Kinematics, Extreme 1.80x Optical Zoom & Multi-Shot Cut+3D Dominance Cases):
  * True Z-Motion: `parkour` (id1 approaching), `night-race` (id2 approaching at night),
    `scooter-board` (id1 receding), `pigs` (id2 receding).
  * Extreme 1.80x (3.24x area) Pure Optical Zoom: `goat` frame 6 (`1.00x -> 1.80x` -> `camera_zoom_only`).
  * Multi-Shot Cut + 3D Dominance: Shot 0 optical zoom (`1.00x -> 1.45x`) + hard cut + Shot 1 real 3D Z-approach
    on `parkour` (id1) -> verifies cross-cut Re-ID + dominant `direction_3d == "approaching"` (`z_disp_norm > 0`).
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
OUT_JSON = DATA_ROOT / "eval_v2_5_blind_holdout.json"


def _load_davis_clip(
    seq: str,
    *,
    obj_id: int | None = 1,
    stride: int = 3,
    max_width: int = 512,
    max_frames: int = 18,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[float]]:
    img_files = sorted((DAVIS_IMG_ROOT / seq).glob("*.jpg"))[::stride][:max_frames]
    ann_files = sorted((DAVIS_ANN_ROOT / seq).glob("*.png"))[::stride][:max_frames]
    if not img_files or len(img_files) != len(ann_files):
        raise FileNotFoundError(f"Missing DAVIS sequence {seq!r}")

    frames: list[np.ndarray] = []
    gt_masks: list[np.ndarray] = []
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
        valid = ann != 255
        valid_masks.append(valid)
        if obj_id is not None:
            gt_masks.append((ann == int(obj_id)) & valid)
        else:
            gt_masks.append((ann > 0) & valid)
        ts.append(round(i * (stride / 15.0), 3))
    return frames, gt_masks, valid_masks, ts


def _build_optical_zoom_frames(
    seq: str,
    *,
    frame_idx: int,
    obj_id: int,
    zoom_start: float,
    zoom_end: float,
    n_frames: int,
    max_width: int = 512,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[float]]:
    img_files = sorted((DAVIS_IMG_ROOT / seq).glob("*.jpg"))
    ann_files = sorted((DAVIS_ANN_ROOT / seq).glob("*.png"))
    fi = max(0, min(len(img_files) - 1, int(frame_idx)))
    rgb_full = np.asarray(Image.open(img_files[fi]).convert("RGB"))
    ann_full = np.asarray(Image.open(ann_files[fi]))
    fh, fw = rgb_full.shape[:2]
    tw = max_width
    th = max(2, int(round(fh * tw / fw)) // 2 * 2)

    gt_full = (ann_full == int(obj_id)) & (ann_full != 255)
    valid_full = (ann_full != 255).astype(np.uint8)
    ys, xs = np.where(gt_full)
    cx = float(xs.mean()) if xs.size > 0 else (0.5 * fw)
    cy = float(ys.mean()) if ys.size > 0 else (0.5 * fh)

    frames, gt_masks, valid_masks, ts = [], [], [], []
    for k in range(n_frames):
        alpha = k / float(max(1, n_frames - 1))
        z = zoom_start + (zoom_end - zoom_start) * alpha
        cw = fw / float(z)
        ch = fh / float(z)
        x0 = max(0.0, min(float(fw) - cw, cx - 0.5 * cw))
        y0 = max(0.0, min(float(fh) - ch, cy - 0.5 * ch))
        sx = tw / max(1e-6, cw)
        sy = th / max(1e-6, ch)
        M = np.array([[sx, 0.0, -x0 * sx], [0.0, sy, -y0 * sy]], dtype=np.float32)
        w_rgb = cv2.warpAffine(rgb_full, M, (tw, th), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        w_gt = cv2.warpAffine(gt_full.astype(np.uint8), M, (tw, th), flags=cv2.INTER_NEAREST, borderValue=0) > 0
        w_val = cv2.warpAffine(valid_full, M, (tw, th), flags=cv2.INTER_NEAREST, borderValue=1) > 0
        frames.append(w_rgb)
        gt_masks.append(w_gt & w_val)
        valid_masks.append(w_val)
        ts.append(round(k * 0.2, 3))
    return frames, gt_masks, valid_masks, ts


def _best_gt_match(
    gt_masks: list[np.ndarray],
    valid_masks: list[np.ndarray],
    masks_by_frame: dict[int, dict[int, np.ndarray]],
    entities: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, float, int]:
    best_e: dict[str, Any] | None = None
    best_miou = -1.0
    best_rk = 0
    for rk, e in enumerate(entities, start=1):
        oid = int(e["obj_id"])
        ious: list[float] = []
        for fi, (gm, vm) in enumerate(zip(gt_masks, valid_masks)):
            pm = (masks_by_frame.get(fi) or {}).get(oid)
            pm_b = ((pm > 0) & vm) if (pm is not None and pm.shape == gm.shape) else np.zeros_like(gm)
            gm_b = gm & vm
            if gm_b.any() or pm_b.any():
                inter = float(np.logical_and(gm_b, pm_b).sum())
                union = float(np.logical_or(gm_b, pm_b).sum())
                ious.append(inter / max(1.0, union))
        miou = float(np.mean(ious)) if ious else 0.0
        if miou > best_miou:
            best_miou = miou
            best_e = e
            best_rk = rk
    return best_e, max(0.0, best_miou), best_rk


def _run_pipeline(frames: list[np.ndarray], ts: list[float], mh: Any) -> dict[str, Any]:
    cam_rep = analyze_camera_motion(frames, ts, work_width=512)
    flow = compute_dense_residual_flow(
        frames, ts, max_width=512, cut_timestamps=cam_rep.cut_timestamps, use_gpu=True, host=mh
    )
    res = track_entities_auto_reid(
        frames,
        ts,
        prompts=None,
        shots=[s.to_dict() for s in cam_rep.shots],
        cut_timestamps=cam_rep.cut_timestamps,
        flow_frame_proposals=flow.get("frame_proposals") or [],
        use_gpu=True,
        host=mh,
        return_masks=True,
    )
    res["_cam_rep"] = cam_rep
    return res


def main() -> int:
    t_start = time.perf_counter()
    mh = get_model_host()
    results: list[dict[str, Any]] = []

    # Suite H1-A: 4 Unseen Real-Video HOI Positives
    h1_pos = [
        ("H1_POS_bmx-trees", "bmx-trees", 1, 0.30),
        ("H1_POS_bmx-bumps", "bmx-bumps", 1, 0.30),
        ("H1_POS_mbike-trick", "mbike-trick", 2, 0.35),
        ("H1_POS_scooter-board", "scooter-board", 2, 0.30),
    ]
    for tid, seq, gid, min_miou in h1_pos:
        frames, gt_m, val_m, ts = _load_davis_clip(seq, obj_id=gid)
        res = _run_pipeline(frames, ts, mh)
        ents = res["entities"]
        m_bf = res["masks_by_frame"]
        best_e, miou, rk = _best_gt_match(gt_m, val_m, m_bf, ents)
        vis = float(best_e["visible_ratio"]) if best_e else 0.0
        t_hoi = bool(best_e and best_e.get("hand_touched"))
        nt_hoi = [
            e["label"]
            for e in ents
            if e.get("hand_touched") and (best_e is None or int(e["obj_id"]) != int(best_e["obj_id"]))
        ]
        shots_meta = (res.get("detection_meta") or {}).get("shots") or [{}]
        hands_cnt = sum(int((sm.get("hoi_meta") or {}).get("hands") or 0) for sm in shots_meta)
        passed = (miou >= min_miou) and (vis >= 0.35) and t_hoi and (len(nt_hoi) == 0)
        results.append(
            {
                "test_id": tid,
                "suite": "H1_hoi_occlusion",
                "passed": passed,
                "best_mask_miou": round(miou, 4),
                "best_rank": rk,
                "entity_count": len(ents),
                "visible_ratio": round(vis, 3),
                "target_hoi": t_hoi,
                "nontarget_hoi_count": len(nt_hoi),
                "nontarget_hoi_labels": nt_hoi,
                "hands_detected": hands_cnt,
                "pred_label": best_e["label"] if best_e else "none",
                "discovery_source": best_e["discovery_source"] if best_e else "none",
            }
        )

    # Suite H1-B: 5 Unseen Adversarial Empty-Hand / Grapple / Pass-By Negatives
    h1_neg = [
        ("H1_NEG_judo", "judo"),
        ("H1_NEG_lindy-hop", "lindy-hop"),
        ("H1_NEG_lady-running", "lady-running"),
        ("H1_NEG_parkour", "parkour"),
        ("H1_NEG_india", "india"),
    ]
    for tid, seq in h1_neg:
        frames, _, _, ts = _load_davis_clip(seq, obj_id=1)
        res = _run_pipeline(frames, ts, mh)
        ents = res["entities"]
        shots_meta = (res.get("detection_meta") or {}).get("shots") or [{}]
        hands_cnt = sum(int((sm.get("hoi_meta") or {}).get("hands") or 0) for sm in shots_meta)
        hoi_flagged = [e["label"] for e in ents if e.get("hand_touched")]
        sam2_rescues = [e["label"] for e in ents if "hand_contact_sam2" in str(e.get("discovery_source", ""))]
        passed = (hands_cnt > 0) and (len(hoi_flagged) == 0) and (len(sam2_rescues) == 0)
        results.append(
            {
                "test_id": tid,
                "suite": "H1_hoi_occlusion",
                "passed": passed,
                "hands_detected": hands_cnt,
                "false_hoi_count": len(hoi_flagged),
                "false_hoi_labels": hoi_flagged,
                "sam2_rescues": len(sam2_rescues),
                "entity_count": len(ents),
            }
        )

    # Suite H2: 5 Unseen Open-World Wire-Cage / Water-Ripple / Camouflage Discovery Clips
    h2_oov = [
        ("H2_OOV_varanus-cage", "varanus-cage", 1),
        ("H2_OOV_mallard-water", "mallard-water", 1),
        ("H2_OOV_goat", "goat", 1),
        ("H2_OOV_libby", "libby", 1),
        ("H2_OOV_dogs-scale", "dogs-scale", 2),
    ]
    for tid, seq, gid in h2_oov:
        frames, gt_m, val_m, ts = _load_davis_clip(seq, obj_id=gid)
        res = _run_pipeline(frames, ts, mh)
        ents = res["entities"]
        best_e, miou, rk = _best_gt_match(gt_m, val_m, res["masks_by_frame"], ents)
        vis = float(best_e["visible_ratio"]) if best_e else 0.0
        passed = (miou >= 0.45) and (vis >= 0.50)
        results.append(
            {
                "test_id": tid,
                "suite": "H2_unseen_open_world",
                "passed": passed,
                "best_mask_miou": round(miou, 4),
                "best_rank": rk,
                "entity_count": len(ents),
                "visible_ratio": round(vis, 3),
                "pred_label": best_e["label"] if best_e else "none",
                "discovery_source": best_e["discovery_source"] if best_e else "none",
            }
        )

    # Suite H3-A: 4 Unseen True 3D Z-Translation Clips
    h3_z = [
        ("H3_Z_parkour", "parkour", 1, "approaching"),
        ("H3_Z_night-race", "night-race", 2, "approaching"),
        ("H3_Z_scooter-board", "scooter-board", 1, "receding"),
        ("H3_Z_pigs", "pigs", 2, "receding"),
    ]
    for tid, seq, gid, exp_dir in h3_z:
        frames, gt_m, val_m, ts = _load_davis_clip(seq, obj_id=gid)
        res = _run_pipeline(frames, ts, mh)
        best_e, miou, _ = _best_gt_match(gt_m, val_m, res["masks_by_frame"], res["entities"])
        got_dir = str(best_e.get("direction_3d") or "none") if best_e else "none"
        dz = float(best_e.get("z_disp_norm") or 0.0) if best_e else 0.0
        sign_ok = (dz > 0.0) if exp_dir == "approaching" else (dz < 0.0)
        passed = (miou >= 0.40) and (got_dir == exp_dir) and sign_ok
        results.append(
            {
                "test_id": tid,
                "suite": "H3_3d_kinematics",
                "passed": passed,
                "expected_dir3d": exp_dir,
                "got_dir3d": got_dir,
                "z_disp_norm": round(dz, 4),
                "best_mask_miou": round(miou, 4),
                "pred_label": best_e["label"] if best_e else "none",
            }
        )

    # Suite H3-B: Extreme 1.80x (3.24x Area!) Pure Optical Zoom on Unseen `goat`
    z_frames, z_gt, z_val, z_ts = _build_optical_zoom_frames(
        "goat", frame_idx=6, obj_id=1, zoom_start=1.00, zoom_end=1.80, n_frames=12
    )
    res_z = _run_pipeline(z_frames, z_ts, mh)
    best_z, miou_z, _ = _best_gt_match(z_gt, z_val, res_z["masks_by_frame"], res_z["entities"])
    got_z_dir = str(best_z.get("direction_3d") or "none") if best_z else "none"
    dz_z = float(best_z.get("z_disp_norm") or 0.0) if best_z else 0.0
    area_r = float(z_gt[-1].mean()) / max(1e-6, float(z_gt[0].mean()))
    results.append(
        {
            "test_id": "H3_OPTZOOM_goat_180x_in",
            "suite": "H3_3d_kinematics",
            "passed": (miou_z >= 0.45) and (area_r >= 2.5) and (got_z_dir == "camera_zoom_only"),
            "expected_dir3d": "camera_zoom_only",
            "got_dir3d": got_z_dir,
            "z_disp_norm": round(dz_z, 4),
            "area_ratio": round(area_r, 3),
            "best_mask_miou": round(miou_z, 4),
            "pred_label": best_z["label"] if best_z else "none",
        }
    )

    # Suite H3-C: Multi-Shot Hard Cut (Shot 0: 1.45x Optical Zoom -> Cut -> Shot 1: Real 3D Z-Approach on `parkour`)
    s0_f, s0_gt, s0_val, _ = _build_optical_zoom_frames(
        "parkour", frame_idx=0, obj_id=1, zoom_start=1.00, zoom_end=1.45, n_frames=6
    )
    s1_f_all, s1_gt_all, s1_val_all, _ = _load_davis_clip("parkour", obj_id=1, max_frames=18)
    s1_f, s1_gt, s1_val = s1_f_all[4:16], s1_gt_all[4:16], s1_val_all[4:16]
    ms_frames = s0_f + s1_f
    ms_gt = s0_gt + s1_gt
    ms_val = s0_val + s1_val
    ms_ts = [round(i * 0.2, 3) for i in range(len(ms_frames))]
    # Explicit 2-shot cut between frame 5 and frame 6 (t=1.1s)
    explicit_shots = [
        {"shot_id": 0, "start_idx": 0, "end_idx": 5, "camera_mode": "planar_pan_zoom", "mean_scale_delta": 0.08},
        {"shot_id": 1, "start_idx": 6, "end_idx": len(ms_frames) - 1, "camera_mode": "handheld_shaky", "mean_scale_delta": 0.01},
    ]
    flow_ms = compute_dense_residual_flow(ms_frames, ms_ts, max_width=512, cut_timestamps=[1.1], use_gpu=True, host=mh)
    res_ms = track_entities_auto_reid(
        ms_frames,
        ms_ts,
        prompts=None,
        shots=explicit_shots,
        cut_timestamps=[1.1],
        flow_frame_proposals=flow_ms.get("frame_proposals") or [],
        use_gpu=True,
        host=mh,
        return_masks=True,
    )
    best_ms, miou_ms, _ = _best_gt_match(ms_gt, ms_val, res_ms["masks_by_frame"], res_ms["entities"])
    got_ms_dir = str(best_ms.get("direction_3d") or "none") if best_ms else "none"
    dz_ms = float(best_ms.get("z_disp_norm") or 0.0) if best_ms else 0.0
    shots_present = best_ms.get("shot_ids_present") if best_ms else []
    results.append(
        {
            "test_id": "H3_MULTISHOT_zoom_cut_approach",
            "suite": "H3_3d_kinematics",
            "passed": (miou_ms >= 0.40) and (got_ms_dir == "approaching") and (dz_ms > 0.0) and (len(shots_present) == 2),
            "expected_dir3d": "approaching",
            "got_dir3d": got_ms_dir,
            "z_disp_norm": round(dz_ms, 4),
            "shots_present": shots_present,
            "best_mask_miou": round(miou_ms, 4),
            "pred_label": best_ms["label"] if best_ms else "none",
        }
    )

    mh.unload(drop_cpu_cache=True)
    elapsed = round(time.perf_counter() - t_start, 2)
    h1_r = [r for r in results if r["suite"] == "H1_hoi_occlusion"]
    h2_r = [r for r in results if r["suite"] == "H2_unseen_open_world"]
    h3_r = [r for r in results if r["suite"] == "H3_3d_kinematics"]
    tot_p = sum(1 for r in results if r["passed"])

    rep = {
        "benchmark": "eval_v2_5_blind_holdout",
        "overall": {"passed": tot_p, "total": len(results), "pct": round(100.0 * tot_p / len(results), 1)},
        "suite_h1": {"passed": sum(1 for r in h1_r if r["passed"]), "total": len(h1_r)},
        "suite_h2": {"passed": sum(1 for r in h2_r if r["passed"]), "total": len(h2_r)},
        "suite_h3": {"passed": sum(1 for r in h3_r if r["passed"]), "total": len(h3_r)},
        "elapsed_sec": elapsed,
        "cases": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(dumps_strict_json(rep, indent=2), encoding="utf-8")

    print("\n================ EVAL_V2_5 UNSEEN 20-CASE BLIND HOLDOUT (REAL DAVIS GPU) ================")
    print(f"OVERALL (20 Unseen Cases)        : {tot_p}/{len(results)} ({rep['overall']['pct']}%) | Elapsed={elapsed}s")
    print(f"Suite H1 HOI & Grapple/PassBy(9) : {rep['suite_h1']['passed']}/{len(h1_r)}")
    print(f"Suite H2 Unseen Camo/Mesh OOV(5) : {rep['suite_h2']['passed']}/{len(h2_r)}")
    print(f"Suite H3 3D Z & 1.8x Zoom/Cut(6) : {rep['suite_h3']['passed']}/{len(h3_r)}")
    print("\n--- Per-Case Brutally Honest Diagnostic ---")
    for r in results:
        tag = "PASS" if r["passed"] else "MISS"
        if "target_hoi" in r:
            print(
                f"  {tag:4s} {r['test_id']:28s} | mIoU={r['best_mask_miou']:.3f} (rk={r['best_rank']}/{r['entity_count']}) | "
                f"vis={r['visible_ratio']:.3f} | target_hoi={r['target_hoi']} | nt_hoi={r['nontarget_hoi_count']}{r['nontarget_hoi_labels']} | "
                f"hands={r['hands_detected']} | lbl={r['pred_label']} ({r['discovery_source']})"
            )
        elif "false_hoi_count" in r:
            print(
                f"  {tag:4s} {r['test_id']:28s} | hands={r['hands_detected']:2d} | sam2_rescues={r['sam2_rescues']} | "
                f"false_hoi={r['false_hoi_count']} ({r['false_hoi_labels']}) | ents={r['entity_count']}"
            )
        elif r["suite"] == "H2_unseen_open_world":
            print(
                f"  {tag:4s} {r['test_id']:28s} | mIoU={r['best_mask_miou']:.3f} (rk={r['best_rank']}/{r['entity_count']}) | "
                f"vis={r['visible_ratio']:.3f} | lbl={r['pred_label']} ({r['discovery_source']})"
            )
        else:
            extra = f" | shots={r['shots_present']}" if "shots_present" in r else (f" | area_r={r['area_ratio']}x" if "area_ratio" in r else "")
            print(
                f"  {tag:4s} {r['test_id']:28s} | exp={r['expected_dir3d']:16s} got={r['got_dir3d']:16s} | "
                f"dz={r['z_disp_norm']:+.4f} | mIoU={r['best_mask_miou']:.3f}{extra} | lbl={r['pred_label']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
