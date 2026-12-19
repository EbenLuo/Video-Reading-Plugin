"""Exports transcript.txt + info.json per eval video (annotator inputs) and builds eval/manifest.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT.parent / "eval-media"

CATEGORY = {
    "bilibili_BV1HhaA6hEsn_p1": "ppt_lecture",
    "bilibili_BV1pk4y1G7Hx_p1": "ppt_lecture",
    "bilibili_BV1KT41117Q7_p1": "ide_coding",
    "bilibili_BV1wc3izUEUb_p1": "ide_coding",
    "bilibili_BV1os411M7D9_p5": "whiteboard_drawing",
    "bilibili_BV1AP411n7fb_p1": "whiteboard_drawing",
    "bilibili_BV1DB4y1D77d_p1": "software_operation",
    "bilibili_BV1Jh4y1s7Va_p1": "software_operation",
    "bilibili_BV16b411c7bH_p1": "animation_review",
    "bilibili_BV13B4y1a7ae_p1": "animation_review",
}


def fmt(t: float) -> str:
    t = int(t)
    return f"{t // 60:02d}:{t % 60:02d}"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    manifest = []
    for key, cat in CATEGORY.items():
        sess = json.loads((MEDIA / "videos" / key / "source_session.json").read_text(encoding="utf-8"))
        meta = sess["metadata"]
        out = MEDIA / "scan" / key
        out.mkdir(parents=True, exist_ok=True)
        lines = [f"[{fmt(c['start'])}-{fmt(c['end'])}] {c['text']}" for c in sess.get("cues") or []]
        (out / "transcript.txt").write_text("\n".join(lines), encoding="utf-8")
        info = {
            "video_key": key,
            "category": cat,
            "title": meta.get("title"),
            "duration_sec": meta.get("duration_sec"),
            "chapters": [{"start": ch.get("start_time"), "title": ch.get("title")} for ch in meta.get("chapters") or []],
            "transcript_source": sess.get("transcript_source"),
        }
        (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest.append({
            "video_key": key,
            "category": cat,
            "title": meta.get("title"),
            "url": sess["target"]["canonical_url"],
            "duration_sec": meta.get("duration_sec"),
            "chapters": len(meta.get("chapters") or []),
            "transcript_source": sess.get("transcript_source"),
        })
        print(f"{cat:20s} {key:28s} cues={len(lines):4d} chapters={len(info['chapters'])}")
    (ROOT / "eval" / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
