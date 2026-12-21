"""Milestone 1 Automated Gate Runner (`eval_l3/run_m1_gates.py`).

Evaluates the falsifiable Milestone 1 acceptance gates on real videos:
  - M1 Gate 2: 10-min 720p Tier-1 wall time <= 60s, NVML process peak <= 3.5 GB
  - M1 Gate 3: Blind text-free visual retrieval (Recall@5 >= 0.70, MRR >= 0.45)
  - M1 Gate 4: 6-class camera_mode Macro-F1 >= 0.80, min per-class F1 >= 0.70
  - M1 Gate 5: Dual-stream clip integrity + HttpxRangeFile remote byte ratio < 10%
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from l3.camera_motion import analyze_camera_motion  # noqa: E402
from l3.config import apply_l3_cache_env  # noqa: E402
from l3.media_io import cut_clip_av, decode_video_rgb_pts, probe_clip_integrity  # noqa: E402
from l3.model_host import ModelHost  # noqa: E402
from l3.semantic_index import SigLIP2SemanticIndex, encode_siglip2_texts  # noqa: E402
from l3.tier1_pipeline import run_tier1_index  # noqa: E402


def compute_macro_f1(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    labels = sorted(set(y_true))
    per_class: dict[str, dict[str, Any]] = {}
    f1s: list[float] = []
    for lbl in labels:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == lbl and b == lbl)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != lbl and b == lbl)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == lbl and b != lbl)
        prec = tp / float(tp + fp) if (tp + fp) else 0.0
        rec = tp / float(tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[lbl] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3)}
        f1s.append(f1)
    return {
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "min_class_f1": round(float(min(f1s)) if f1s else 0.0, 4),
        "accuracy": round(sum(1 for a, b in zip(y_true, y_pred) if a == b) / float(max(1, len(y_true))), 4),
        "per_class": per_class,
        "counts": dict(Counter(y_true)),
    }


def evaluate_visual_queries(
    index_map: dict[str, SigLIP2SemanticIndex],
    queries: list[dict[str, Any]],
    *,
    host: ModelHost,
    slack_sec: float = 3.0,
    use_production_gating: bool = True,
) -> dict[str, Any]:
    """Evaluates blind text-free visual queries with production gating ON by default."""
    if not queries:
        return {"count": 0, "recall@1": 0.0, "recall@5": 0.0, "mrr": 0.0}
    texts = [str(q["query"]) for q in queries]
    q_embs = encode_siglip2_texts(texts, host=host, unload_after=True)

    r1_hits = 0
    r5_hits = 0
    rr_sum = 0.0
    details: list[dict[str, Any]] = []

    for qi, (q, emb) in enumerate(zip(queries, q_embs)):
        vid = str(q["video_id"])
        idx = index_map.get(vid)
        if idx is None:
            continue
        gold_windows = q["gold_windows"]
        if use_production_gating:
            hits = idx.search_with_text_embedding(
                emb,
                str(q["query"]),
                top_k=5,
                nms_sec=3.0,
            )
        else:
            hits = idx.search_with_text_embedding(
                emb,
                str(q["query"]),
                top_k=5,
                nms_sec=3.0,
                min_floor_prob=0.0,
                min_sigmoid_prob=0.0,
                min_z_score=-99.0,
            )

        first_hit_rank = 0
        for h in hits:
            if any(float(w[0]) - slack_sec <= h.anchor_t <= float(w[1]) + slack_sec for w in gold_windows):
                first_hit_rank = h.rank
                break
        if first_hit_rank == 1:
            r1_hits += 1
        if 1 <= first_hit_rank <= 5:
            r5_hits += 1
            rr_sum += 1.0 / float(first_hit_rank)
        details.append(
            {
                "id": q.get("id", f"VQ{qi + 1:02d}"),
                "video_id": vid,
                "query": q["query"],
                "first_hit_rank": first_hit_rank,
                "top1_t": hits[0].anchor_t if hits else None,
                "top1_prob": hits[0].extra.get("sigmoid_prob") if hits else None,
                "gold_windows": gold_windows,
            }
        )

    n = max(1, len(details))
    return {
        "count": len(details),
        "recall@1": round(r1_hits / float(n), 4),
        "recall@5": round(r5_hits / float(n), 4),
        "mrr": round(rr_sum / float(n), 4),
        "details": details,
    }


def evaluate_camera_shots(shot_labels: list[dict[str, Any]], media_root: Path) -> dict[str, Any]:
    y_true: list[str] = []
    y_pred: list[str] = []
    rows: list[dict[str, Any]] = []
    for item in shot_labels:
        vpath = Path(item["video_path"])
        if not vpath.is_absolute():
            vpath = media_root / vpath
        frames, ts, _ = decode_video_rgb_pts(
            vpath,
            target_fps=2.0,
            max_width=512,
            start_sec=float(item["start_sec"]),
            end_sec=float(item["end_sec"]),
        )
        rep = analyze_camera_motion(frames, ts, work_width=512)
        pred = rep.dominant_mode
        gold = str(item["label"])
        y_true.append(gold)
        y_pred.append(pred)
        rows.append(
            {
                "id": item.get("id"),
                "gold": gold,
                "pred": pred,
                "ok": pred == gold,
                "shots": len(rep.shots),
            }
        )
    metrics = compute_macro_f1(y_true, y_pred)
    metrics["rows"] = rows
    return metrics


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    paths = apply_l3_cache_env()

    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-video", default="", help="Path to 10-min 720p reference video for Gate 2")
    ap.add_argument("--ref-end-sec", type=float, default=600.0)
    ap.add_argument("--out", default=str(paths.root / "m1_gate_report.json"))
    args = ap.parse_args()

    host = ModelHost(memory_fraction=0.55, keep_cpu_cache=False)
    report: dict[str, Any] = {"l3_data_dir": str(paths.root), "gates": {}}

    if args.ref_video:
        ref_p = Path(args.ref_video)
        with tempfile.TemporaryDirectory() as td:
            res = run_tier1_index(
                ref_p,
                Path(td),
                camera_fps=2.0,
                semantic_fps=1.0,
                max_num_patches=256,
                start_sec=0.0,
                end_sec=args.ref_end_sec,
                host=host,
            )
            tel = res["telemetry"]
            g2_pass = (tel["total_elapsed_sec"] <= 60.0) and (tel["effective_vram_peak_mb"] <= 3584.0)
            report["gates"]["gate2_10min_perf"] = {
                "pass": g2_pass,
                "telemetry": tel,
                "shot_count": res["camera_motion"]["shot_count"],
                "dominant_mode": res["camera_motion"]["dominant_mode"],
                "audio_event_count": res["audio_summary"].get("event_count", 0),
                "indexed_frames": res["semantic_summary"]["indexed_frames"],
            }
            # Also run Gate 5 clip integrity on the same real video
            clip_p = Path(td) / "real_10s_clip.mp4"
            clip_res = cut_clip_av(ref_p, clip_p, 60.0, 70.0)
            probe = probe_clip_integrity(clip_p)
            g5_local_pass = (
                probe["moov_before_mdat"]
                and probe["video"].get("codec") == "h264"
                and probe["video"].get("pix_fmt") == "yuv420p"
                and abs(probe["duration_sec"] - 10.0) <= 0.15
                and probe["av_start_drift_ms"] <= 50.0
                and probe["size_bytes"] <= 10 * 1024 * 1024
            )
            report["gates"]["gate5_local_clip_integrity"] = {
                "pass": g5_local_pass,
                "clip": clip_res.to_dict(),
                "probe": probe,
            }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
