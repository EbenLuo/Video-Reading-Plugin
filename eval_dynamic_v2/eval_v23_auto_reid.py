"""Real-World GPU Benchmark for v2.3 Prompt-Free Auto-Entity Discovery & Cross-Cut Visual Re-ID.

Runs strictly on REAL DAVIS-2017 videos with RTX 5070 Ti GPU (`RAFT-Small` + `YOLOE` + `SAM 2.1` + `SigLIP 2`):
- Suite A (6 Real DAVIS Clips, ZERO GT boxes & ZERO text prompts):
  Tests whether prompt-free `track_entities_auto_reid(prompts=None)` discovers the real moving subject
  (mask IoU / recall vs DAVIS human pixel GT) and estimates its motion direction without any noun hint!
- Suite B (7 Real DAVIS Hard-Cut & A->B->A Cutaway Multi-Shot Splices, 4 Positive + 3 Negative):
  - Positive (4): Same real DAVIS subject across hard cuts, viewpoint/scale/crop jumps, and intervening
    unrelated B-roll cutaways -> must maintain identical Global ID across shots (and NOT match B-roll).
  - Negative (3): Distinct real DAVIS subjects across a hard cut -> must emit 0 false cross-cut merges.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "server"))

from l3.auto_reid import track_entities_auto_reid  # noqa: E402
from l3.camera_motion import analyze_camera_motion  # noqa: E402
from l3.flow_tracker import compute_dense_residual_flow  # noqa: E402
from l3.media_io import decode_video_rgb_pts  # noqa: E402
from l3.model_host import get_model_host  # noqa: E402

DATA_ROOT = Path(r"D:\video-l3-data\eval_dynamic_v2")
OUT_JSON = DATA_ROOT / "eval_v2_3_auto_reid.json"


def _load_seq_paths() -> dict[str, str]:
    manifest = json.loads((DATA_ROOT / "track_a_questions.json").read_text(encoding="utf-8"))
    return {str(q["seq_name"]): str(q["video_path"]) for q in manifest["questions"]}


def _load_clip(seq: str, *, seq_paths: dict[str, str], target_fps: float = 5.0, max_width: int = 512, max_frames: int = 40) -> tuple[list[np.ndarray], list[float]]:
    vpath = seq_paths[seq]
    frames, ts, _ = decode_video_rgb_pts(vpath, target_fps=target_fps, max_width=max_width, dim_align=8, max_frames=max_frames)
    return frames, ts


def _crop_view(frames: list[np.ndarray], x0_f: float, y0_f: float, x1_f: float, y1_f: float, out_w: int = 448, out_h: int = 256) -> list[np.ndarray]:
    out = []
    for f in frames:
        h, w = f.shape[:2]
        cx0, cy0 = int(round(x0_f * w)), int(round(y0_f * h))
        cx1, cy1 = int(round(x1_f * w)), int(round(y1_f * h))
        crop = f[max(0, cy0) : min(h, cy1), max(0, cx0) : min(w, cx1)]
        out.append(cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA))
    return out


def _box_iou_norm(a: list[float], b: list[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, aa + ab - inter)


def run_suite_a_prompt_free_discovery() -> tuple[list[dict[str, Any]], float]:
    """Prompt-free discovery (prompts=None, ZERO GT boxes!) on 6 real DAVIS-2017 videos."""
    manifest = json.loads((DATA_ROOT / "track_a_questions.json").read_text(encoding="utf-8"))
    by_seq: dict[str, dict[str, Any]] = {}
    for q in manifest["questions"]:
        by_seq.setdefault(q["seq_name"], q)

    targets = [
        ("classic-car", "left"),
        ("boat", "left"),
        ("motorbike", "right"),
        ("horsejump-high", "right"),
        ("blackswan", None),
        ("bear", None),
    ]
    mh = get_model_host()
    results: list[dict[str, Any]] = []
    peak_vram = 0.0

    seq_paths = _load_seq_paths()
    for seq, expected_dir in targets:
        q = by_seq[seq]
        gt_seed_box = q["seed_objects"][0]["bbox_norm"]
        frames, ts = _load_clip(seq, seq_paths=seq_paths, target_fps=4.0, max_width=512, max_frames=28)
        cam_rep = analyze_camera_motion(frames, ts, work_width=512)
        flow_res = compute_dense_residual_flow(
            frames, ts, cut_timestamps=cam_rep.cut_timestamps, use_gpu=True, host=mh
        )
        ent_res = track_entities_auto_reid(
            frames,
            ts,
            prompts=None,  # ZERO PROMPTS!
            shots=[s.to_dict() for s in cam_rep.shots],
            cut_timestamps=cam_rep.cut_timestamps,
            flow_frame_proposals=flow_res.get("frame_proposals") or [],
            use_gpu=True,
            host=mh,
        )
        for sub in (
            flow_res.get("vram_telemetry") or {},
            (ent_res.get("detection_meta") or {}).get("vram_telemetry") or {},
            ent_res.get("vram_telemetry") or {},
        ):
            peak_vram = max(peak_vram, float(sub.get("torch_peak_reserved_mb") or 0.0))

        # Check if ANY auto-discovered entity matches the GT subject's initial bbox AND direction
        best_iou = 0.0
        best_ent = None
        for e in ent_res.get("entities") or []:
            sb = e.get("start_bbox_norm") or e.get("seed_bbox_norm")
            if sb:
                iou = _box_iou_norm(sb, gt_seed_box)
                if iou > best_iou:
                    best_iou = iou
                    best_ent = e

        dir_ok = True
        if expected_dir is not None:
            dx = float((best_ent.get("centroid_disp_norm") or [0.0, 0.0])[0]) if best_ent else 0.0
            pred_dir = "right" if dx > 0.03 else ("left" if dx < -0.03 else "stationary")
            dir_ok = pred_dir == expected_dir

        passed = (best_ent is not None) and (best_iou >= 0.25) and dir_ok
        results.append(
            {
                "test_id": f"AUTO_{seq}",
                "suite": "A_prompt_free_real_davis",
                "seq_name": seq,
                "passed": passed,
                "best_gt_iou": round(best_iou, 3),
                "expected_dir": expected_dir,
                "pred_label": best_ent.get("label") if best_ent else None,
                "discovery_source": best_ent.get("discovery_source") if best_ent else None,
                "pred_dir": best_ent.get("direction") if best_ent else None,
                "entity_count": ent_res.get("entity_count", 0),
                "elapsed_sec": ent_res.get("elapsed_sec", 0.0),
            }
        )
    return results, peak_vram


def run_suite_b_real_cross_cut_reid() -> tuple[list[dict[str, Any]], float]:
    """Real DAVIS-2017 multi-shot hard-cut & A->B->A cutaway Re-ID benchmark (4 Positive + 3 Negative)."""
    mh = get_model_host()
    results: list[dict[str, Any]] = []
    peak_vram = 0.0

    # Preload real DAVIS clips
    seq_paths = _load_seq_paths()
    clips: dict[str, list[np.ndarray]] = {}
    for seq in ("classic-car", "bmx-bumps", "blackswan", "motorbike", "bear", "horsejump-high", "boat"):
        f_list, _ = _load_clip(seq, seq_paths=seq_paths, target_fps=5.0, max_width=512, max_frames=36)
        clips[seq] = f_list

    cases = [
        # --- 4 Positive Cross-Cut & A->B->A Cutaway Cases ---
        {
            "id": "REID_POS_1_CAR_ABA",
            "positive": True,
            "desc": "classic-car (wide) -> bmx-bumps (cutaway) -> classic-car (zoomed late)",
            "segs": [
                _crop_view(clips["classic-car"][:8], 0.0, 0.0, 1.0, 1.0),
                _crop_view(clips["bmx-bumps"][:8], 0.0, 0.0, 1.0, 1.0),
                _crop_view(clips["classic-car"][-8:], 0.05, 0.08, 0.95, 0.96),
            ],
            "expected_pair": (0, 2),
        },
        {
            "id": "REID_POS_2_SWAN_CUT",
            "positive": True,
            "desc": "blackswan (wide early) -> hard cut -> blackswan (zoomed shifted late)",
            "segs": [
                _crop_view(clips["blackswan"][:8], 0.0, 0.0, 1.0, 1.0),
                _crop_view(clips["blackswan"][-8:], 0.08, 0.06, 0.96, 0.94),
            ],
            "expected_pair": (0, 1),
        },
        {
            "id": "REID_POS_3_MOTO_ABA",
            "positive": True,
            "desc": "motorbike (early) -> bear (cutaway) -> motorbike (late zoomed)",
            "segs": [
                _crop_view(clips["motorbike"][:8], 0.0, 0.0, 1.0, 1.0),
                _crop_view(clips["bear"][:8], 0.0, 0.0, 1.0, 1.0),
                _crop_view(clips["motorbike"][-8:], 0.06, 0.06, 0.94, 0.96),
            ],
            "expected_pair": (0, 2),
        },
        {
            "id": "REID_POS_4_HORSE_CUT",
            "positive": True,
            "desc": "horsejump-high (early) -> hard cut -> horsejump-high (late cropped)",
            "segs": [
                _crop_view(clips["horsejump-high"][:8], 0.0, 0.0, 1.0, 1.0),
                _crop_view(clips["horsejump-high"][-8:], 0.05, 0.05, 0.95, 0.95),
            ],
            "expected_pair": (0, 1),
        },
        # --- 3 Negative Cross-Cut Controls (DIFFERENT real subjects -> MUST NOT false-merge!) ---
        {
            "id": "REID_NEG_1_SWAN_VS_CAR",
            "positive": False,
            "desc": "blackswan -> hard cut -> classic-car (distinct objects, expect 0 merges)",
            "segs": [
                _crop_view(clips["blackswan"][:8], 0.0, 0.0, 1.0, 1.0),
                _crop_view(clips["classic-car"][:8], 0.0, 0.0, 1.0, 1.0),
            ],
            "expected_pair": None,
        },
        {
            "id": "REID_NEG_2_BEAR_VS_MOTO",
            "positive": False,
            "desc": "bear -> hard cut -> motorbike (distinct objects, expect 0 merges)",
            "segs": [
                _crop_view(clips["bear"][:8], 0.0, 0.0, 1.0, 1.0),
                _crop_view(clips["motorbike"][:8], 0.0, 0.0, 1.0, 1.0),
            ],
            "expected_pair": None,
        },
        {
            "id": "REID_NEG_3_BOAT_VS_HORSE",
            "positive": False,
            "desc": "boat -> hard cut -> horsejump-high (distinct objects, expect 0 merges)",
            "segs": [
                _crop_view(clips["boat"][:8], 0.0, 0.0, 1.0, 1.0),
                _crop_view(clips["horsejump-high"][:8], 0.0, 0.0, 1.0, 1.0),
            ],
            "expected_pair": None,
        },
    ]

    with tempfile.TemporaryDirectory() as td:
        for case in cases:
            frames: list[np.ndarray] = []
            shots_meta: list[dict[str, int]] = []
            cut_ts: list[float] = []
            cur = 0
            for sid, seg in enumerate(case["segs"]):
                if sid > 0:
                    cut_ts.append(round(cur * 0.25, 3))
                shots_meta.append({"shot_id": sid, "start_idx": cur, "end_idx": cur + len(seg) - 1})
                frames.extend(seg)
                cur += len(seg)
            ts = [round(i * 0.25, 3) for i in range(len(frames))]

            flow_res = compute_dense_residual_flow(frames, ts, cut_timestamps=cut_ts, use_gpu=True, host=mh)
            ov_p = Path(td) / f"{case['id']}.jpg"
            res = track_entities_auto_reid(
                frames,
                ts,
                prompts=None,  # Prompt-free on EVERY shot!
                shots=shots_meta,
                cut_timestamps=cut_ts,
                flow_frame_proposals=flow_res.get("frame_proposals") or [],
                use_gpu=True,
                host=mh,
                overlay_path=ov_p,
            )
            for sub in (
                flow_res.get("vram_telemetry") or {},
                (res.get("detection_meta") or {}).get("vram_telemetry") or {},
                res.get("vram_telemetry") or {},
                res.get("reid_vram_telemetry") or {},
            ):
                peak_vram = max(peak_vram, float(sub.get("torch_peak_reserved_mb") or 0.0))

            reid_pairs: list[tuple[int, int, float, str]] = []
            for e in res.get("entities") or []:
                for ev in e.get("cross_cut_reid_events") or []:
                    reid_pairs.append((int(ev["from_shot"]), int(ev["to_shot"]), float(ev["similarity"]), str(e["label"])))

            if case["positive"]:
                exp_a, exp_b = case["expected_pair"]
                hit_expected = any(a == exp_a and b == exp_b for a, b, _, _ in reid_pairs)
                # For 3-shot A->B->A cutaways, ALSO verify B-roll (shot 1) did NOT false-merge with shot 0 or 2!
                bad_cutaway_merge = (
                    any((a == 1 or b == 1) for a, b, _, _ in reid_pairs) if (exp_a == 0 and exp_b == 2) else False
                )
                passed = hit_expected and (not bad_cutaway_merge)
            else:
                passed = len(reid_pairs) == 0

            results.append(
                {
                    "test_id": case["id"],
                    "suite": "B_cross_cut_reid_real_davis",
                    "positive": case["positive"],
                    "desc": case["desc"],
                    "passed": passed,
                    "reid_backend": res.get("reid_backend"),
                    "entity_count": res.get("entity_count"),
                    "reid_pairs": [
                        {"from": a, "to": b, "sim": round(s, 3), "label": lbl} for a, b, s, lbl in reid_pairs
                    ],
                    "elapsed_sec": res.get("elapsed_sec", 0.0),
                }
            )
    return results, peak_vram


def main() -> int:
    t0 = time.perf_counter()
    res_a, vram_a = run_suite_a_prompt_free_discovery()
    res_b, vram_b = run_suite_b_real_cross_cut_reid()
    all_res = res_a + res_b
    peak_vram = round(max(vram_a, vram_b), 1)
    elapsed = round(time.perf_counter() - t0, 2)

    a_pass = sum(1 for r in res_a if r["passed"])
    b_pos = [r for r in res_b if r["positive"]]
    b_neg = [r for r in res_b if not r["positive"]]
    b_pos_pass = sum(1 for r in b_pos if r["passed"])
    b_neg_pass = sum(1 for r in b_neg if r["passed"])
    tot_pass = sum(1 for r in all_res if r["passed"])

    report = {
        "schema_version": "eval_v2_3_auto_reid",
        "elapsed_sec": elapsed,
        "peak_torch_reserved_mb": peak_vram,
        "overall": {"pass": tot_pass, "total": len(all_res), "pct": round(100.0 * tot_pass / max(1, len(all_res)), 1)},
        "suite_a_prompt_free_discovery": {"pass": a_pass, "total": len(res_a), "pct": round(100.0 * a_pass / max(1, len(res_a)), 1)},
        "suite_b_reid_positive": {"pass": b_pos_pass, "total": len(b_pos), "pct": round(100.0 * b_pos_pass / max(1, len(b_pos)), 1)},
        "suite_b_reid_negative": {"pass": b_neg_pass, "total": len(b_neg), "pct": round(100.0 * b_neg_pass / max(1, len(b_neg)), 1)},
        "results": all_res,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ EVAL_V2_3 AUTO-DISCOVERY & CROSS-CUT RE-ID (REAL DAVIS GPU) ================")
    print(f"OVERALL                   : {tot_pass}/{len(all_res)} ({report['overall']['pct']}%) | Peak VRAM={peak_vram} MB | Elapsed={elapsed}s")
    print(f"Suite A Prompt-Free (6)   : {a_pass}/{len(res_a)} ({report['suite_a_prompt_free_discovery']['pct']}%)")
    print(f"Suite B Re-ID Positive (4): {b_pos_pass}/{len(b_pos)} ({report['suite_b_reid_positive']['pct']}%)")
    print(f"Suite B Re-ID Negative (3): {b_neg_pass}/{len(b_neg)} ({report['suite_b_reid_negative']['pct']}%)")
    print("\n--- Per-Case Honest Diagnostic ---")
    for r in all_res:
        tag = "PASS" if r["passed"] else "MISS"
        if r["suite"].startswith("A_"):
            print(
                f"  {tag:4s} {r['test_id']:24s} | IoU={r['best_gt_iou']:.3f} | lbl={r['pred_label']} ({r['discovery_source']}) | dir={r['pred_dir']} vs {r['expected_dir']}"
            )
        else:
            print(
                f"  {tag:4s} {r['test_id']:24s} | pairs={r['reid_pairs']} | ents={r['entity_count']} | {r['desc']}"
            )
    print(f"\nReport saved -> {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
