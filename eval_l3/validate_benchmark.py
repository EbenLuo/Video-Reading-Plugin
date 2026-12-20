"""Zero-leak CI validator for Real-Dynamic-15 (`eval_l3/`) benchmark manifests & annotations.

Hard-fails on:
1. Any timestamp leak in `blind_question` (MM:SS, `第X分`, `X秒`, `at Xs`, `timestamp`).
2. Missing or invalid `review_status` (`ai-draft` | `human-verified`).
3. Missing required manifest fields (`video_id`, `domain`, `license`, `duration_sec`).
4. Silently skipped videos when `--check-media` is passed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

TIME_LEAK_PATTERNS = [
    re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b"),
    re.compile(r"第\s*\d+\s*[分秒]"),
    re.compile(r"\d+\s*分\s*\d+\s*秒"),
    re.compile(r"\b\d+m\d+s\b", re.IGNORECASE),
    re.compile(r"\bt\s*=\s*\d+(?:\.\d+)?\b", re.IGNORECASE),
    re.compile(r"\b\d+\s*(?:sec|secs|second|seconds|min|mins|minute|minutes)\b", re.IGNORECASE),
    re.compile(r"(?:在|大约|约|around|at)\s*\d+(?:\.\d+)?\s*(?:s|秒)\b", re.IGNORECASE),
    re.compile(r"\btimestamp\b", re.IGNORECASE),
]

VALID_REVIEW_STATUS = {"ai-draft", "human-verified"}
VALID_DOMAINS = {
    "camera_motion",
    "high_speed_human",
    "hand_object_physics",
    "interview_av_contrast",
    "3d_orbit_animation",
    "static_regression",
}


def find_time_leaks(text: str) -> list[str]:
    hits: list[str] = []
    for pat in TIME_LEAK_PATTERNS:
        for m in pat.finditer(text or ""):
            hits.append(m.group(0))
    return hits


def validate_benchmark(
    eval_dir: Path,
    *,
    check_media: bool = False,
    media_root: Path | None = None,
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    manifest_path = eval_dir / "manifest.json"
    if not manifest_path.exists():
        return [f"Missing manifest: {manifest_path}"], {}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, list) or not manifest:
        return ["Manifest must be a non-empty JSON list"], {}

    stats: dict[str, Any] = {
        "videos": len(manifest),
        "domains": {},
        "annotated_videos": 0,
        "missing_annotations": [],
        "total_blind_questions": 0,
        "human_verified_questions": 0,
        "total_visual_queries": 0,
        "time_leak_count": 0,
    }

    mroot = media_root or Path(os.environ.get("L3_EVAL_MEDIA_DIR", r"D:\video-l3-data\eval_media"))

    for entry in manifest:
        vid = str(entry.get("video_id") or "").strip()
        if not vid:
            errors.append(f"Manifest entry missing video_id: {entry}")
            continue
        dom = str(entry.get("domain") or "").strip()
        if dom not in VALID_DOMAINS:
            errors.append(f"[{vid}] Invalid domain '{dom}'")
        stats["domains"][dom] = stats["domains"].get(dom, 0) + 1
        for req in ("license", "source_url", "duration_sec"):
            if not entry.get(req):
                errors.append(f"[{vid}] Missing manifest field '{req}'")

        if check_media:
            local_rel = entry.get("local_relpath") or f"{vid}.mp4"
            mp = Path(local_rel) if Path(local_rel).is_absolute() else (mroot / local_rel)
            if not mp.exists() or mp.stat().st_size == 0:
                errors.append(f"[{vid}] Missing media file (zero silent skips allowed): {mp}")

        ann_path = eval_dir / "annotations" / f"{vid}.json"
        if not ann_path.exists():
            stats["missing_annotations"].append(vid)
            continue
        stats["annotated_videos"] += 1
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        status = ann.get("review_status")
        if status not in VALID_REVIEW_STATUS:
            errors.append(f"[{vid}] Invalid annotation review_status: {status!r}")

        for q in ann.get("blind_questions") or []:
            qid = q.get("id", "?")
            qtext = str(q.get("blind_question") or "")
            if not qtext:
                errors.append(f"[{vid}:{qid}] Empty blind_question")
            leaks = find_time_leaks(qtext)
            if leaks:
                stats["time_leak_count"] += len(leaks)
                errors.append(f"[{vid}:{qid}] TIMESTAMP LEAK in blind_question: {leaks} -> {qtext!r}")
            qstat = q.get("review_status", status)
            if qstat not in VALID_REVIEW_STATUS:
                errors.append(f"[{vid}:{qid}] Invalid question review_status: {qstat!r}")
            stats["total_blind_questions"] += 1
            if qstat == "human-verified":
                stats["human_verified_questions"] += 1
            gw = q.get("gold_window")
            if not (isinstance(gw, list) and len(gw) == 2 and float(gw[1]) >= float(gw[0])):
                errors.append(f"[{vid}:{qid}] Invalid gold_window: {gw!r}")

        for vq in ann.get("visual_queries") or []:
            qid = vq.get("id", "?")
            if not vq.get("query") or not vq.get("gold_windows"):
                errors.append(f"[{vid}:{qid}] visual_query missing query or gold_windows")
            stats["total_visual_queries"] += 1

    return errors, stats


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--check-media", action="store_true")
    ap.add_argument("--media-root", default="")
    args = ap.parse_args()

    errs, stats = validate_benchmark(
        Path(args.eval_dir),
        check_media=args.check_media,
        media_root=Path(args.media_root) if args.media_root else None,
    )
    print(f"Benchmark stats: {json.dumps(stats, ensure_ascii=False)}")
    if errs:
        print(f"FAILED ({len(errs)} errors):")
        for e in errs:
            print(f"  - {e}")
        return 1
    print("PASS: zero timestamp leaks and valid schema.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
