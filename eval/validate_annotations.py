"""Validates all annotation JSON files against eval/ANNOTATION_GUIDE.md."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VALID_KM_TYPES = {"final_state", "deictic", "correction", "silent_operation", "motion", "transient", "other"}
VALID_Q_CATS = {"order", "change", "location", "correction", "silent", "motion"}


def validate() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    manifest = json.loads((ROOT / "eval" / "manifest.json").read_text(encoding="utf-8"))
    errors: list[str] = []
    for entry in manifest:
        key = entry["video_key"]
        dur = float(entry["duration_sec"])
        p = ROOT / "eval" / "annotations" / f"{key}.json"
        if not p.exists():
            errors.append(f"{key}: missing file")
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{key}: invalid JSON ({exc})")
            continue
        if d.get("video_key") != key:
            errors.append(f"{key}: video_key mismatch ({d.get('video_key')})")
        kms = d.get("key_moments") or []
        qs = d.get("dynamic_questions") or []
        if not (8 <= len(kms) <= 20):
            errors.append(f"{key}: key_moments count {len(kms)} outside [8, 20]")
        if len(qs) != 5:
            errors.append(f"{key}: dynamic_questions count {len(qs)} != 5")
        seen_km = set()
        for km in kms:
            kid = km.get("id")
            if kid in seen_km:
                errors.append(f"{key}: duplicate km id {kid}")
            seen_km.add(kid)
            w = km.get("window")
            if not (isinstance(w, list) and len(w) == 2 and all(isinstance(x, (int, float)) for x in w)):
                errors.append(f"{key}/{kid}: bad window {w}")
            else:
                if w[0] < 0 or w[1] > dur + 5.0 or (w[1] - w[0]) < 1.0:
                    errors.append(f"{key}/{kid}: window {w} out of bounds or <1s (dur={dur})")
            if km.get("type") not in VALID_KM_TYPES:
                errors.append(f"{key}/{kid}: invalid type {km.get('type')}")
            if km.get("importance") not in (1, 2, 3):
                errors.append(f"{key}/{kid}: invalid importance {km.get('importance')}")
            if not km.get("desc") or not km.get("evidence"):
                errors.append(f"{key}/{kid}: missing desc or evidence")
        seen_q = set()
        for q in qs:
            qid = q.get("id")
            if qid in seen_q:
                errors.append(f"{key}: duplicate q id {qid}")
            seen_q.add(qid)
            if q.get("category") not in VALID_Q_CATS:
                errors.append(f"{key}/{qid}: invalid category {q.get('category')}")
            aw = q.get("answer_window")
            if not (isinstance(aw, list) and len(aw) == 2 and aw[0] < aw[1] and aw[0] >= 0 and aw[1] <= dur + 5.0):
                errors.append(f"{key}/{qid}: bad answer_window {aw}")
            for field in ("question", "answer", "why_dynamic"):
                if not q.get(field):
                    errors.append(f"{key}/{qid}: missing {field}")
        print(f"OK-shape  {key:28s}  km={len(kms):2d}  q={len(qs)}")
    if errors:
        print("\nVALIDATION ERRORS:")
        for e in errors:
            print("  -", e)
        return 1
    print("\nALL_10_ANNOTATIONS_VALID")
    return 0


if __name__ == "__main__":
    sys.exit(validate())
