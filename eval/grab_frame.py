"""Grab a single 720p frame from an eval video for precise annotation checks.

Usage:  python eval/grab_frame.py <video_key> <seconds> [<seconds> ...]
Writes eval-media/scan/<key>/grabs/grab_<sec>.jpg and prints the paths.
"""

from __future__ import annotations

import sys
from pathlib import Path

import av
from PIL import Image

MEDIA = Path(__file__).resolve().parent.parent.parent / "eval-media"


def grab(key: str, secs: list[float]) -> list[Path]:
    video = sorted((MEDIA / "videos" / key).glob("video_720p.*"))[0]
    out = MEDIA / "scan" / key / "grabs"
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    with av.open(str(video)) as c:
        s = c.streams.video[0]
        tb = float(s.time_base)
        for sec in sorted(secs):
            c.seek(int(sec / tb), stream=s, backward=True, any_frame=False)
            img = None
            for fr in c.decode(s):
                img = fr.to_image()
                if (fr.time or 0.0) >= sec - 0.05:
                    break
            if img is not None:
                p = out / f"grab_{sec:08.2f}.jpg"
                img.save(p, quality=90)
                paths.append(p)
    return paths


if __name__ == "__main__":
    for p in grab(sys.argv[1], [float(x) for x in sys.argv[2:]]):
        print(p)
