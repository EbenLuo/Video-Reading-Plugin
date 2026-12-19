"""Real-video evaluation runner for the visual keyframe pipeline.

Per video (eval/manifest.json) it runs the plugin's keyframe extraction exactly as
`prepare_full_video` does (720p stream, chapters, max_keyframes=30) into
eval-media/runs/<version>/<key>/ and measures:

Objective (no human labels; uses eval/dense_scan.py signatures):
- coverage@T        fraction of 1 fps samples whose content is represented by >= 1 keyframe
                    (min over keyframes of the 8x8 per-tile max mean-abs-diff <= T),
                    bottom 20% masked (burned-in subtitles); coverage_full@15 = unmasked
- max_uncovered_s   longest consecutive stretch of uncovered samples
- near_dup_pairs    keyframe pairs >= 5 s apart whose content is near-identical (wasted budget)

Annotation-based (eval/annotations/<key>.json, if present):
- km_recall         fraction of key moments with a keyframe inside the window (+-1 s slack)
- km_recall_w       importance-weighted recall; plus per-type recall

Run:  python eval/run_eval.py [--only KEY] [--tag v1.4.0]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT.parent / "eval-media"
sys.path.insert(0, str(ROOT / "server"))

from transcript_engine import detect_audio_anchors  # noqa: E402
from utils import resolve_video_target  # noqa: E402
from visual_engine import extract_smart_keyframes  # noqa: E402

VERSION = json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))["version"]
THRESHOLDS = (8.0, 15.0, 25.0)
GRID = 8
MAX_KEYFRAMES = 30
KM_SLACK = 1.0
# Burned-in subtitles change every few seconds at the bottom of the frame and would dominate a
# per-tile max metric; primary coverage masks the bottom band (full-frame @15 is reported too).
MASK_BOTTOM = 0.2


def tile_max_mad(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    """a: (H,W); B: (N,H,W) -> (N,) largest per-tile mean abs diff on a GRID x GRID layout."""
    d = np.abs(B.astype(np.float32) - a.astype(np.float32)[None])
    n, h, w = d.shape
    th, tw = h // GRID, w // GRID
    t = d[:, : th * GRID, : tw * GRID].reshape(n, GRID, th, GRID, tw).mean(axis=(2, 4))
    return t.reshape(n, -1).max(axis=1)


def objective_metrics(kf_times: list[float], ts: np.ndarray, sig_full: np.ndarray) -> dict[str, Any]:
    keep = int(round(sig_full.shape[1] * (1 - MASK_BOTTOM)))
    sig = sig_full[:, :keep, :]
    if not kf_times:
        return {f"coverage@{int(T)}": 0.0 for T in THRESHOLDS} | {"coverage_full@15": 0.0, "max_uncovered_s": float(ts[-1]), "near_dup_pairs": 0}
    idx = [int(np.argmin(np.abs(ts - t))) for t in kf_times]
    dist = np.full(len(ts), np.inf, dtype=np.float32)
    dist_full = np.full(len(ts), np.inf, dtype=np.float32)
    for i in idx:
        dist = np.minimum(dist, tile_max_mad(sig[i], sig))
        dist_full = np.minimum(dist_full, tile_max_mad(sig_full[i], sig_full))
    out: dict[str, Any] = {}
    for T in THRESHOLDS:
        out[f"coverage@{int(T)}"] = round(float(np.mean(dist <= T)), 4)
    out["coverage_full@15"] = round(float(np.mean(dist_full <= 15.0)), 4)
    unc = dist > THRESHOLDS[1]
    longest = cur = 0
    for u in unc:
        cur = cur + 1 if u else 0
        longest = max(longest, cur)
    out["max_uncovered_s"] = float(longest)

    dups = 0
    for a in range(len(idx)):
        da = tile_max_mad(sig[idx[a]], sig[idx])
        for b in range(a + 1, len(idx)):
            if abs(kf_times[b] - kf_times[a]) >= 5.0 and da[b] < 4.0:
                dups += 1
    out["near_dup_pairs"] = dups
    return out


def annotation_metrics(kf_times: list[float], ann: dict[str, Any]) -> dict[str, Any]:
    kms = ann.get("key_moments") or []
    if not kms:
        return {}
    hit = lambda w: any(w[0] - KM_SLACK <= t <= w[1] + KM_SLACK for t in kf_times)  # noqa: E731
    hits = [hit(k["window"]) for k in kms]
    w = [float(k.get("importance", 1)) for k in kms]
    by_type: dict[str, list[bool]] = defaultdict(list)
    for k, h in zip(kms, hits):
        by_type[k.get("type", "other")].append(h)
    return {
        "km_count": len(kms),
        "km_recall": round(sum(hits) / len(kms), 4),
        "km_recall_w": round(sum(x for x, h in zip(w, hits) if h) / sum(w), 4),
        "km_recall_by_type": {t: [sum(v), len(v)] for t, v in sorted(by_type.items())},
        "km_missed": [k["id"] for k, h in zip(kms, hits) if not h],
        "annotation_status": ann.get("review_status", "unknown"),
    }


def run_one(
    entry: dict[str, Any],
    tag: str,
    use_events: bool = True,
    use_anchors: bool = True,
    dedup_revisits: bool = True,
) -> dict[str, Any]:
    key = entry["video_key"]
    vdir = MEDIA / "videos" / key
    video = sorted(vdir.glob("video_720p.*"))[0]
    sess = json.loads((vdir / "source_session.json").read_text(encoding="utf-8"))
    meta = sess["metadata"]
    dur = float(meta.get("duration_sec") or 0)
    target = resolve_video_target(sess["target"]["canonical_url"], part=int(sess["target"].get("part") or 1))
    anchors = detect_audio_anchors(sess.get("cues") or [], total_duration=dur) if use_anchors else []

    t0 = time.perf_counter()
    vis = extract_smart_keyframes(
        target,
        video_path=video,
        visual_dir=MEDIA / "runs" / tag / key / "visuals",
        total_duration=dur,
        chapters=meta.get("chapters") or [],
        max_keyframes=MAX_KEYFRAMES,
        audio_anchors=anchors,
        use_events=use_events,
        use_anchors=use_anchors,
        dedup_revisits=dedup_revisits,
    )
    elapsed = time.perf_counter() - t0
    kfs = vis.get("keyframes") or []
    kf_times = [float(k["timestamp"]) for k in kfs]

    npz = np.load(MEDIA / "scan" / key / "signatures.npz")
    res: dict[str, Any] = {
        "video_key": key,
        "category": entry["category"],
        "duration_sec": entry["duration_sec"],
        "elapsed_sec": round(elapsed, 2),
        "keyframes": len(kfs),
        "reasons": dict(Counter(k.get("reason") for k in kfs)),
        "keyframe_times": kf_times,
        **objective_metrics(kf_times, npz["t"], npz["sig"]),
    }
    ann_path = ROOT / "eval" / "annotations" / f"{key}.json"
    if ann_path.exists():
        res.update(annotation_metrics(kf_times, json.loads(ann_path.read_text(encoding="utf-8"))))
    (MEDIA / "runs" / tag / key / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [f"coverage@{int(T)}" for T in THRESHOLDS] + ["coverage_full@15", "max_uncovered_s", "near_dup_pairs", "elapsed_sec", "km_recall", "km_recall_w"]
    agg: dict[str, Any] = {}
    for k in keys:
        vals = [r[k] for r in rows if k in r]
        if vals:
            agg[k] = round(float(np.mean(vals)), 4)
    types: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        for t, (h, n) in (r.get("km_recall_by_type") or {}).items():
            types[t][0] += h
            types[t][1] += n
    if types:
        agg["km_recall_by_type"] = {t: [h, n, round(h / n, 3)] for t, (h, n) in sorted(types.items())}
    return agg


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--tag", default=f"v{VERSION}")
    ap.add_argument("--no-events", action="store_true")
    ap.add_argument("--no-anchors", action="store_true")
    ap.add_argument("--no-revisit-dedup", action="store_true")
    args = ap.parse_args()
    manifest = json.loads((ROOT / "eval" / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for e in manifest:
        if args.only and e["video_key"] != args.only:
            continue
        r = run_one(
            e,
            args.tag,
            use_events=not args.no_events,
            use_anchors=not args.no_anchors,
            dedup_revisits=not args.no_revisit_dedup,
        )
        rows.append(r)
        print(
            f"{r['category']:19s} {r['video_key']:26s} kf={r['keyframes']:2d} "
            f"cov8={r['coverage@8']:.3f} cov15={r['coverage@15']:.3f} cov25={r['coverage@25']:.3f} "
            f"maxgap={r['max_uncovered_s']:5.0f}s dup={r['near_dup_pairs']:2d} "
            f"km={r.get('km_recall', float('nan')):.3f} t={r['elapsed_sec']:.1f}s",
            flush=True,
        )
    report = {"version": VERSION, "tag": args.tag, "thresholds": THRESHOLDS, "summary": summarize(rows), "videos": rows}
    if not args.only:
        out = ROOT / "eval" / "baseline" / f"real_{args.tag}.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSUMMARY {json.dumps(report['summary'], ensure_ascii=False)}\nwritten: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
