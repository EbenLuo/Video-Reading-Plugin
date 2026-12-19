"""Deterministic synthetic videos with known ground-truth dynamic events.

Used by `tests/test_dynamic_vision.py` to measure what the visual pipeline can and
cannot perceive (scene cuts, local typing, scrolling, revisits, continuous motion,
short transient popups in long videos) plus a matching synthetic transcript with
deictic / correction / emphasis cues and a silent-operation window.

Everything is generated offline with OpenCV, so results are fully reproducible.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np

W, H = 640, 360
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Normalized (x0, y0, x1, y1) regions used as ground truth for "where did it change"
TERMINAL_BBOX = (0.5, 250 / H, 1.0, 1.0)
EDITOR_BBOX = (130 / W, 36 / H, (W - 10) / W, 244 / H)

TERMINAL_LINES = [
    "$ python train.py",
    "epoch 1  loss 0.93",
    "epoch 2  loss 0.61",
    "epoch 3  loss 0.42",
    "done. saved model.pt",
]


# ---------------------------------------------------------------------------
# Scene painters
# ---------------------------------------------------------------------------


def _slide_a() -> np.ndarray:
    img = np.full((H, W, 3), 245, np.uint8)
    cv2.putText(img, "Slide A: Dynamic Vision", (40, 70), FONT, 1.1, (30, 30, 30), 2)
    bullets = [
        "- change is a first-class signal",
        "- look actively",
        "- predict and be surprised",
        "- keep a persistent world",
    ]
    for i, line in enumerate(bullets):
        cv2.putText(img, line, (60, 140 + i * 45), FONT, 0.8, (60, 60, 60), 2)
    return img


def _ide_base() -> np.ndarray:
    img = np.full((H, W, 3), 32, np.uint8)
    cv2.rectangle(img, (0, 0), (W, 28), (52, 52, 52), -1)
    cv2.putText(img, "editor.py", (10, 20), FONT, 0.55, (210, 210, 210), 1)
    cv2.rectangle(img, (0, 28), (120, H), (42, 42, 42), -1)
    for i, name in enumerate(["main.py", "model.py", "data.py", "utils.py"]):
        cv2.putText(img, name, (10, 56 + i * 24), FONT, 0.45, (170, 170, 170), 1)
    cv2.rectangle(img, (W // 2, 250), (W, H), (18, 18, 18), -1)
    cv2.putText(img, "TERMINAL", (W // 2 + 10, 268), FONT, 0.45, (150, 150, 150), 1)
    return img


def _code_canvas(n_lines: int = 60) -> np.ndarray:
    """Tall code canvas for the editor pane (scrolled through a fixed viewport)."""
    line_h = 20
    canvas = np.full((n_lines * line_h + 40, W - 140, 3), 32, np.uint8)
    for i in range(n_lines):
        indent = 20 * (i % 4)
        color = (120, 200, 255) if i % 7 == 0 else (200, 200, 200)
        txt = f"{i + 1:>3}  " + (" " * (indent // 10)) + f"value_{i} = compute(step={i}, rate={(i * 37) % 97})"
        cv2.putText(canvas, txt, (6, 18 + i * line_h), FONT, 0.42, color, 1)
    return canvas


CODE_CANVAS = _code_canvas()
EDITOR_VIEW_H = 244 - 36


def _ide_frame(scroll_px: float = 0.0, typed_chars: int = 0) -> np.ndarray:
    img = _ide_base()
    off = int(round(scroll_px))
    view = CODE_CANVAS[off : off + EDITOR_VIEW_H]
    img[36 : 36 + view.shape[0], 130 : 130 + view.shape[1]] = view
    # Terminal output typed progressively
    remaining = typed_chars
    for li, line in enumerate(TERMINAL_LINES):
        if remaining <= 0:
            break
        shown = line[:remaining]
        remaining -= len(line)
        cv2.putText(img, shown, (W // 2 + 10, 290 + li * 16), FONT, 0.45, (120, 230, 120), 1)
    return img


TOTAL_TERMINAL_CHARS = sum(len(s) for s in TERMINAL_LINES)


# ---------------------------------------------------------------------------
# 60-second multi-event fixture
# ---------------------------------------------------------------------------


def _frame_at(t: float) -> np.ndarray:
    if t < 10.0:
        return _slide_a()
    if t < 15.0:
        return _ide_frame()
    if t < 20.0:  # progressive typing in the bottom-right terminal
        n = int(TOTAL_TERMINAL_CHARS * (t - 15.0) / 5.0)
        return _ide_frame(typed_chars=n)
    if t < 25.0:
        return _ide_frame(typed_chars=TOTAL_TERMINAL_CHARS)
    if t < 32.0:  # silent downward scroll of the editor (content moves up)
        return _ide_frame(scroll_px=60.0 * (t - 25.0), typed_chars=TOTAL_TERMINAL_CHARS)
    if t < 38.0:
        return _ide_frame(scroll_px=420.0, typed_chars=TOTAL_TERMINAL_CHARS)
    if t < 45.0:  # revisit: pixel-identical to the opening slide
        return _slide_a()
    img = _slide_a()
    x = 100 + int(400 * min(1.0, (t - 45.0) / 5.0))  # continuous motion 45-50s, then rests
    cv2.rectangle(img, (x, 300), (x + 36, 336), (40, 40, 220), -1)
    return img


SYNTH_CUES: list[dict[str, Any]] = [
    {"start": 0.5, "end": 8.0, "text": "大家好，今天我们做一个动态视觉的测试"},
    {"start": 10.2, "end": 14.0, "text": "现在切换到编辑器"},
    {"start": 15.5, "end": 17.5, "text": "大家看这里，终端开始输出了"},
    {"start": 21.0, "end": 24.0, "text": "好，训练输出完成"},
    # 25-32s: no speech while the editor scrolls (silent operation)
    {"start": 33.0, "end": 36.0, "text": "这一页就是全部的代码"},
    {"start": 36.5, "end": 37.8, "text": "不对，等一下，我们回到第一页"},
    {"start": 40.0, "end": 44.0, "text": "我们继续往下讲"},
    {"start": 45.2, "end": 49.5, "text": "注意看这个方块是怎么移动的，这是重点"},
    {"start": 51.0, "end": 58.0, "text": "今天就到这里"},
]


def generate_dynamic_fixture(out_path: Path, fps: float = 10.0) -> dict[str, Any]:
    """Writes the 60s multi-event video and returns its ground truth."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration = 60.0
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    try:
        for i in range(int(duration * fps)):
            writer.write(_frame_at(i / fps))
    finally:
        writer.release()

    return {
        "video_path": str(out_path),
        "duration": duration,
        "fps": fps,
        "events": [
            {"type": "scene_cut", "t": 10.0},
            {"type": "local_change", "start": 15.0, "end": 20.0, "loc": "右下", "bbox": TERMINAL_BBOX},
            {"type": "scroll", "start": 25.0, "end": 32.0, "dir": "down", "bbox": EDITOR_BBOX},
            {"type": "revisit", "t": 38.0, "of_t": 0.0},
            {"type": "continuous_motion", "start": 45.0, "end": 50.0},
        ],
        # Moments a good keyframe set must contain (frame inside window)
        "key_moments": [
            {"id": "KM1_cut_to_editor", "window": [10.0, 13.0]},
            {"id": "KM2_terminal_mid_output_deictic", "window": [16.0, 19.5]},
            {"id": "KM3_terminal_output_complete", "window": [20.0, 25.0]},
            {"id": "KM4_scroll_end_state", "window": [32.0, 38.0]},
            {"id": "KM5_motion", "window": [45.0, 50.0]},
        ],
        "cues": SYNTH_CUES,
        "anchors": [
            {"type": "deictic", "t": 15.5},
            {"type": "correction", "t": 36.5},
            {"type": "emphasis", "t": 45.2},
        ],
        "silent_active": [[25.0, 32.0]],
    }


# ---------------------------------------------------------------------------
# Long video with short transient popups (sampling-density stress test)
# ---------------------------------------------------------------------------


def generate_transient_long_fixture(
    out_path: Path,
    duration: float = 1800.0,
    fps: float = 2.0,
    n_events: int = 12,
    event_dur: float = 4.0,
    seed: int = 7,
) -> dict[str, Any]:
    """Writes a long, mostly static IDE video with `n_events` short popups at seeded random times."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    slot = duration / n_events
    events = []
    for k in range(n_events):
        st = round(k * slot + rng.uniform(20.0, slot - event_dur - 20.0), 2)
        events.append({"type": "transient_popup", "start": st, "end": round(st + event_dur, 2), "id": k + 1})

    base = _ide_frame(typed_chars=TOTAL_TERMINAL_CHARS)
    popups: dict[int, np.ndarray] = {}
    for ev in events:
        img = base.copy()
        cv2.rectangle(img, (170, 90), (470, 200), (235, 235, 235), -1)
        cv2.rectangle(img, (170, 90), (470, 200), (40, 40, 200), 3)
        cv2.putText(img, f"ERROR #{ev['id']}: CUDA OOM", (190, 150), FONT, 0.7, (30, 30, 160), 2)
        popups[ev["id"]] = img

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    try:
        for i in range(int(duration * fps)):
            t = i / fps
            frame = base
            for ev in events:
                if ev["start"] <= t < ev["end"]:
                    frame = popups[ev["id"]]
                    break
            writer.write(frame)
    finally:
        writer.release()

    return {"video_path": str(out_path), "duration": duration, "fps": fps, "events": events}
