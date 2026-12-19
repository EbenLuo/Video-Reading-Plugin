"""Fast ablation benchmark on the 10-video suite: scans each video once and compares v1.5 variants + attention hints."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT.parent / "eval-media"
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "eval"))

from attention import build_attention_hints  # noqa: E402
from run_eval import MAX_KEYFRAMES, annotation_metrics, objective_metrics, summarize  # noqa: E402
from transcript_engine import detect_audio_anchors  # noqa: E402
from visual_engine import classify_visual_events, scan_visual_timeline, select_keyframes_by_surprise  # noqa: E402


VARIANTS = {
    "v1.5_full": {"use_events": True, "use_anchors": True, "dedup_revisits": True},
    "ablation_no_events": {"use_events": False, "use_anchors": True, "dedup_revisits": True},
    "ablation_no_anchors": {"use_events": True, "use_anchors": False, "dedup_revisits": True},
    "ablation_no_revisit_dedup": {"use_events": True, "use_anchors": True, "dedup_revisits": False},
}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    manifest = json.loads((ROOT / "eval" / "manifest.json").read_text(encoding="utf-8"))
    rows_by_var: dict[str, list[dict[str, Any]]] = {k: [] for k in VARIANTS}
    hint_recovery_total = [0, 0, 0]  # [kf_hits, kf_or_hint_hits, total_kms]

    for entry in manifest:
        key = entry["video_key"]
        vdir = MEDIA / "videos" / key
        video = sorted(vdir.glob("video_720p.*"))[0]
        sess = json.loads((vdir / "source_session.json").read_text(encoding="utf-8"))
        meta = sess["metadata"]
        dur = float(meta.get("duration_sec") or 0)
        chapters = meta.get("chapters") or []
        anchors = detect_audio_anchors(sess.get("cues") or [], total_duration=dur)
        scan = scan_visual_timeline(video, total_duration=dur)
        events = classify_visual_events(scan, audio_anchors=anchors)
        npz = np.load(MEDIA / "scan" / key / "signatures.npz")
        ann = json.loads((ROOT / "eval" / "annotations" / f"{key}.json").read_text(encoding="utf-8"))

        for vname, flags in VARIANTS.items():
            picks = select_keyframes_by_surprise(
                scan,
                visual_events=events if flags["use_events"] else [],
                audio_anchors=anchors if flags["use_anchors"] else [],
                chapters=chapters,
                total_duration=dur,
                max_keyframes=MAX_KEYFRAMES,
                **flags,
            )
            kf_times = [float(p["timestamp"]) for p in picks]
            row = {
                "video_key": key,
                "category": entry["category"],
                "keyframes": len(kf_times),
                **objective_metrics(kf_times, npz["t"], npz["sig"]),
                **annotation_metrics(kf_times, ann),
            }
            rows_by_var[vname].append(row)

            if vname == "v1.5_full":
                kfs_mock = [{"timestamp": t} for t in kf_times]
                hints = build_attention_hints(anchors, visual_events=events, keyframes=kfs_mock, total_duration=dur, max_hints=8)
                kms = ann.get("key_moments") or []
                for km in kms:
                    w = km["window"]
                    in_kf = any(w[0] - 1.0 <= t <= w[1] + 1.0 for t in kf_times)
                    in_hint = any(h["start"] - 2.0 <= w[1] and h["end"] + 2.0 >= w[0] for h in hints)
                    hint_recovery_total[2] += 1
                    if in_kf:
                        hint_recovery_total[0] += 1
                    if in_kf or in_hint:
                        hint_recovery_total[1] += 1

    out: dict[str, Any] = {}
    print("\n=== Ablation Summary (10 real videos, max_keyframes=30) ===")
    for vname, rows in rows_by_var.items():
        s = summarize(rows)
        out[vname] = s
        print(
            f"{vname:26s} km={s['km_recall']:.4f} km_w={s['km_recall_w']:.4f} "
            f"cov8={s['coverage@8']:.4f} cov15={s['coverage@15']:.4f} "
            f"maxgap={s['max_uncovered_s']:5.1f}s dup={s['near_dup_pairs']:.2f}"
        )

    kf_h, comb_h, tot = hint_recovery_total
    out["v1.5_full_plus_top8_hints"] = {
        "kf_only_hits": kf_h,
        "kf_or_hint_hits": comb_h,
        "total_kms": tot,
        "kf_only_recall": round(kf_h / max(1, tot), 4),
        "combined_recall": round(comb_h / max(1, tot), 4),
    }
    print(f"\nv1.5_full keyframes + top-8 attention_hints combined KM recall: {comb_h}/{tot} ({comb_h/tot:.1%}) vs keyframes-only {kf_h}/{tot} ({kf_h/tot:.1%})")

    out_path = ROOT / "eval" / "baseline" / "ablations_v1.5.0.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
