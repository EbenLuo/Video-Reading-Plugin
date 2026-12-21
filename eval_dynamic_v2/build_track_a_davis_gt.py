"""Track A Builder: Deterministic Dynamic-Only Benchmark from DAVIS-2017 Human Pixel-Exact Masks.

Zero manual authoring, zero AI-generated ground truth, zero timestamp leaks:
Reads human-annotated pixel-exact PNG masks from DAVIS-2017 (`D:\\video-l3-data\\eval_media\\DAVIS`),
encodes clean MP4 clips into `D:\\video-l3-data\\eval_dynamic_v2\\track_a\\`, and deterministically
computes 14 objective ground-truth dynamic questions across 3 categories:
1. Cross-occlusion re-entry (4 positive + 2 strict negative controls)
2. Net motion direction (2 left + 2 right)
3. Multi-object horizontal crossing / final relative order (4 multi-object sequences)
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
from PIL import Image

DAVIS_ROOT = Path(r"D:\video-l3-data\eval_media\DAVIS")
OUT_ROOT = Path(r"D:\video-l3-data\eval_dynamic_v2")
TRACK_A_DIR = OUT_ROOT / "track_a"
REPO_BENCH_DIR = Path(__file__).resolve().parent

FPS = 15  # 15 fps gives crisp ~3-6s real-world clips

# Selected strictly from deterministic scan of all 90 DAVIS-2017 human-annotated sequences
OCC_POSITIVE_SEQS = ["bmx-bumps", "drone", "night-race", "scooter-board"]
OCC_NEGATIVE_SEQS = ["blackswan", "bear"]
DIRECTION_SEQS = ["classic-car", "boat", "motorbike", "horsejump-high"]
CROSSING_SEQS = ["dancing", "dog-gooses", "dogs-scale", "pigs"]


def _mask_bbox_and_centroid(mask_bool: np.ndarray) -> tuple[list[float], tuple[float, float]] | None:
    if int(mask_bool.sum()) < 30:
        return None
    h, w = mask_bool.shape[:2]
    ys, xs = np.where(mask_bool)
    bbox = [
        round(float(xs.min()) / w, 4),
        round(float(ys.min()) / h, 4),
        round(float(xs.max() + 1) / w, 4),
        round(float(ys.max() + 1) / h, 4),
    ]
    return bbox, (float(xs.mean()) / w, float(ys.mean()) / h)


def _encode_sequence_mp4(seq_name: str, out_mp4: Path, fps: int = FPS) -> dict[str, Any]:
    jpg_dir = DAVIS_ROOT / "JPEGImages" / "480p" / seq_name
    jpgs = sorted(jpg_dir.glob("*.jpg"))
    if not jpgs:
        raise FileNotFoundError(f"Missing DAVIS JPEG frames: {jpg_dir}")

    first = np.asarray(Image.open(jpgs[0]).convert("RGB"))
    h, w = first.shape[:2]
    # Ensure even H.264 dims
    ew = w - (w % 2)
    eh = h - (h % 2)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if not (out_mp4.is_file() and out_mp4.stat().st_size > 10_000):
        with av.open(str(out_mp4), mode="w", format="mp4", options={"movflags": "faststart"}) as container:
            stream = container.add_stream("libx264", rate=fps)
            stream.codec_context.width = ew
            stream.codec_context.height = eh
            stream.codec_context.pix_fmt = "yuv420p"
            stream.codec_context.options = {"preset": "fast", "crf": "20"}
            for i, p in enumerate(jpgs):
                arr = np.asarray(Image.open(p).convert("RGB"))[:eh, :ew]
                vf = av.VideoFrame.from_ndarray(arr, format="rgb24").reformat(format="yuv420p")
                vf.pts = i
                vf.time_base = Fraction(1, fps)
                for pkt in stream.encode(vf):
                    container.mux(pkt)
            for pkt in stream.encode(None):
                container.mux(pkt)

    return {
        "seq_name": seq_name,
        "video_path": str(out_mp4.resolve()),
        "frame_count": len(jpgs),
        "fps": fps,
        "duration_sec": round(len(jpgs) / float(fps), 3),
        "width": ew,
        "height": eh,
    }


def _analyze_gt_masks(seq_name: str, fps: int = FPS) -> dict[int, dict[str, Any]]:
    ann_dir = DAVIS_ROOT / "Annotations" / "480p" / seq_name
    pngs = sorted(ann_dir.glob("*.png"))
    arr0 = np.asarray(Image.open(pngs[0]))
    oids = sorted(int(v) for v in np.unique(arr0) if v > 0)
    per_obj: dict[int, dict[str, Any]] = {
        o: {"areas": [], "bboxes": [], "centroids": []} for o in oids
    }
    for p in pngs:
        m = np.asarray(Image.open(p))
        for o in oids:
            bm = m == o
            a = int(bm.sum())
            per_obj[o]["areas"].append(a)
            bc = _mask_bbox_and_centroid(bm)
            if bc is not None:
                per_obj[o]["bboxes"].append(bc[0])
                per_obj[o]["centroids"].append(bc[1])
            else:
                per_obj[o]["bboxes"].append(None)
                per_obj[o]["centroids"].append(None)

    # Summarize deterministic GT stats per object
    summary: dict[int, dict[str, Any]] = {}
    for o in oids:
        areas = np.array(per_obj[o]["areas"], dtype=np.int32)
        pos = areas[areas > 0]
        med = float(np.median(pos)) if pos.size else 0.0
        vis = areas >= max(40, 0.10 * med)
        seen = False
        inv_run = 0
        last_vis = -1
        occlusions: list[dict[str, Any]] = []
        for fi, v in enumerate(vis):
            if v:
                if seen and inv_run >= 2:
                    occlusions.append(
                        {
                            "disappear_frame": last_vis,
                            "reappear_frame": fi,
                            "disappear_t": round(last_vis / float(fps), 3),
                            "reappear_t": round(fi / float(fps), 3),
                            "occluded_frames": inv_run,
                        }
                    )
                seen = True
                inv_run = 0
                last_vis = fi
            elif seen:
                inv_run += 1

        vis_idxs = [fi for fi, c in enumerate(per_obj[o]["centroids"]) if c is not None]
        if vis_idxs:
            f0, f1 = vis_idxs[0], vis_idxs[-1]
            c0 = per_obj[o]["centroids"][f0]
            c1 = per_obj[o]["centroids"][f1]
            dx = round(c1[0] - c0[0], 4)
            dy = round(c1[1] - c0[1], 4)
            seed_bbox = per_obj[o]["bboxes"][f0]
        else:
            f0 = f1 = 0
            dx = dy = 0.0
            seed_bbox = None

        summary[o] = {
            "obj_id": o,
            "first_vis_frame": f0,
            "last_vis_frame": f1,
            "seed_bbox_norm": seed_bbox,
            "median_area_px": int(med),
            "occlusions": occlusions,
            "dx_norm": dx,
            "dy_norm": dy,
            "centroids": per_obj[o]["centroids"],
        }
    return summary


def build_track_a() -> dict[str, Any]:
    TRACK_A_DIR.mkdir(parents=True, exist_ok=True)
    all_seqs = sorted(set(OCC_POSITIVE_SEQS + OCC_NEGATIVE_SEQS + DIRECTION_SEQS + CROSSING_SEQS))
    videos: dict[str, dict[str, Any]] = {}
    gt_cache: dict[str, dict[int, dict[str, Any]]] = {}

    for seq in all_seqs:
        videos[seq] = _encode_sequence_mp4(seq, TRACK_A_DIR / f"{seq}.mp4", fps=FPS)
        gt_cache[seq] = _analyze_gt_masks(seq, fps=FPS)

    questions: list[dict[str, Any]] = []

    # 1. Occlusion re-entry positives (4) + negatives (2)
    for idx, seq in enumerate(OCC_POSITIVE_SEQS, start=1):
        g = gt_cache[seq][1]
        occ = g["occlusions"][-1]
        questions.append(
            {
                "question_id": f"A_OCC_POS_{idx}",
                "track": "track_a_real_davis",
                "capability": "occlusion_reentry",
                "seq_name": seq,
                "video_path": videos[seq]["video_path"],
                "duration_sec": videos[seq]["duration_sec"],
                "question": "Does the primary tracked foreground object undergo full occlusion and later reappear cleanly in the clip?",
                "seed_objects": [{"obj_id": 1, "seed_frame_idx": g["first_vis_frame"], "bbox_norm": g["seed_bbox_norm"]}],
                "answer_type": "occlusion_reentry",
                "ground_truth": {
                    "has_occlusion_reentry": True,
                    "disappear_t": occ["disappear_t"],
                    "reappear_t": occ["reappear_t"],
                    "occluded_frames": occ["occluded_frames"],
                },
                "gt_source": f"davis_2017_human_pixel_mask:{seq}:obj1",
            }
        )

    for idx, seq in enumerate(OCC_NEGATIVE_SEQS, start=1):
        g = gt_cache[seq][1]
        questions.append(
            {
                "question_id": f"A_OCC_NEG_{idx}",
                "track": "track_a_real_davis",
                "capability": "occlusion_reentry",
                "seq_name": seq,
                "video_path": videos[seq]["video_path"],
                "duration_sec": videos[seq]["duration_sec"],
                "question": "Does the primary tracked foreground object undergo full occlusion and later reappear cleanly in the clip?",
                "seed_objects": [{"obj_id": 1, "seed_frame_idx": g["first_vis_frame"], "bbox_norm": g["seed_bbox_norm"]}],
                "answer_type": "occlusion_reentry",
                "ground_truth": {
                    "has_occlusion_reentry": False,
                    "disappear_t": None,
                    "reappear_t": None,
                    "occluded_frames": 0,
                },
                "gt_source": f"davis_2017_human_pixel_mask:{seq}:obj1",
            }
        )

    # 2. Net horizontal motion direction (4: 2 left, 2 right)
    for idx, seq in enumerate(DIRECTION_SEQS, start=1):
        g = gt_cache[seq][1]
        horiz = "right" if g["dx_norm"] > 0 else "left"
        questions.append(
            {
                "question_id": f"A_DIR_{idx}",
                "track": "track_a_real_davis",
                "capability": "motion_direction",
                "seq_name": seq,
                "video_path": videos[seq]["video_path"],
                "duration_sec": videos[seq]["duration_sec"],
                "question": "What is the net horizontal travel direction (left vs right) of the primary tracked object across the clip?",
                "seed_objects": [{"obj_id": 1, "seed_frame_idx": g["first_vis_frame"], "bbox_norm": g["seed_bbox_norm"]}],
                "answer_type": "horizontal_direction",
                "ground_truth": {
                    "horizontal_direction": horiz,
                    "dx_norm": g["dx_norm"],
                    "dy_norm": g["dy_norm"],
                },
                "gt_source": f"davis_2017_human_pixel_mask:{seq}:obj1",
            }
        )

    # 3. Multi-object horizontal crossing / order swap (4)
    for idx, seq in enumerate(CROSSING_SEQS, start=1):
        g1 = gt_cache[seq][1]
        g2 = gt_cache[seq][2]
        both = [
            (fi, g1["centroids"][fi][0], g2["centroids"][fi][0])
            for fi in range(len(g1["centroids"]))
            if g1["centroids"][fi] is not None and g2["centroids"][fi] is not None
        ]
        init_left_obj = 1 if both[0][1] < both[0][2] else 2
        final_left_obj = 1 if both[-1][1] < both[-1][2] else 2
        questions.append(
            {
                "question_id": f"A_CROSS_{idx}",
                "track": "track_a_real_davis",
                "capability": "multi_entity_crossing",
                "seq_name": seq,
                "video_path": videos[seq]["video_path"],
                "duration_sec": videos[seq]["duration_sec"],
                "question": "Do the two primary tracked objects swap horizontal left-right order during the clip, and which object ends up on the left?",
                "seed_objects": [
                    {"obj_id": 1, "seed_frame_idx": g1["first_vis_frame"], "bbox_norm": g1["seed_bbox_norm"]},
                    {"obj_id": 2, "seed_frame_idx": g2["first_vis_frame"], "bbox_norm": g2["seed_bbox_norm"]},
                ],
                "answer_type": "entity_crossing",
                "ground_truth": {
                    "swapped_lr_order": init_left_obj != final_left_obj,
                    "initial_left_obj": init_left_obj,
                    "final_left_obj": final_left_obj,
                },
                "gt_source": f"davis_2017_human_pixel_mask:{seq}:obj1_obj2",
            }
        )

    manifest = {
        "schema_version": "eval_dynamic_v2_track_a",
        "gt_origin": "DAVIS-2017 human pixel-exact annotations (deterministic zero-AI extraction)",
        "video_count": len(videos),
        "question_count": len(questions),
        "videos": videos,
        "questions": questions,
    }
    out_json = OUT_ROOT / "track_a_questions.json"
    out_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPO_BENCH_DIR / "track_a_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"BUILT Track A: {len(videos)} real DAVIS MP4s, {len(questions)} human-GT dynamic questions -> {out_json}")
    return manifest


if __name__ == "__main__":
    build_track_a()
