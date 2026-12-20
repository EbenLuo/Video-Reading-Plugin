"""Deterministic verification suite for Route A — Phase A3 (Structured Region Diff & Cursor Locator):
1. Single-parameter code edit (`k = 60` -> `k = 10`) on 720p IDE screen -> caught + exact unified OCR diff!
2. Isoluminant color status flip (red <-> green LED with identical grayscale luminance!) -> caught as `color_highlight`!
3. Pointer/cursor burst tracking + causal click hotspot grounding (cursor moves to button -> panel opens!)
4. End-to-end MCP `read_video_segment(..., zoom_timestamps="00:01, 00:05", zoom_mode="diff")`

Run:  python tests/test_route_a3.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "server"))

import region_diff as rd  # noqa: E402
import video_reader_mcp as mcp  # noqa: E402

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _ide_code_frame(param_val: str, status_rgb: tuple[int, int, int] = (200, 60, 60)) -> np.ndarray:
    """Renders a realistic 720p dark IDE screen with a tiny parameter & optional status LED."""
    img = np.full((720, 1280, 3), (28, 32, 42), dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (240, 720), (22, 25, 34), -1)
    cv2.putText(img, "EXPLORER", (25, 45), FONT, 0.7, (170, 180, 195), 1)
    lines = [
        "def rrf_score(rank):",
        f"    k = {param_val}",
        "    return 1.0 / (k + rank)",
        "print(rrf_score(1))",
    ]
    for i, ln in enumerate(lines):
        cv2.putText(img, ln, (290, 140 + i * 54), FONT, 0.95, (235, 240, 245), 2)
    # Small 24x24 status indicator LED at bottom-right
    cv2.circle(img, (1180, 640), 12, status_rgb, -1)
    return img


def test_a3_single_param_code_diff_and_isoluminant_highlight() -> None:
    # 1. Tiny 2-char edit: `k = 60` -> `k = 10` (< 0.1% of frame pixels!)
    rgb_a = _ide_code_frame("60")
    rgb_b = _ide_code_frame("10")
    with tempfile.TemporaryDirectory() as tmp:
        res = rd.compute_structured_region_diff(
            rgb_a, rgb_b, ts_a=12.0, ts_b=25.0, ts_a_lbl="00:12", ts_b_lbl="00:25", out_dir=Path(tmp), run_ocr=True
        )
        assert res["has_changes"] is True, res
        assert len(res["regions"]) >= 1, res
        assert Path(res["path"]).is_file(), "Expected rendered before/after diff image"
        # Unified OCR diff must explicitly show `-    k = 60` and `+    k = 10`
        ud = res["unified_diff"]
        assert "60" in ud and "10" in ud and "-" in ud and "+" in ud, f"Expected exact unified diff for 60->10, got:\n{ud}"

    # 2. Isoluminant color flip: RGB (210, 45, 45) red vs RGB (45, 130, 45) green -> IDENTICAL grayscale (~95)!
    # Grayscale luminance: 0.299*210 + 0.587*45 + 0.114*45 = 94.3 vs 0.299*45 + 0.587*130 + 0.114*45 = 94.9 (diff=0.6!!)
    iso_a = _ide_code_frame("60", status_rgb=(210, 45, 45))
    iso_b = _ide_code_frame("60", status_rgb=(45, 130, 45))
    det = rd.detect_highres_changes(iso_a, iso_b)
    assert det["regions"], f"Isoluminant red->green LED flip was missed: {det}"
    assert det["regions"][0]["kind"] == "color_highlight", f"Expected color_highlight classification: {det['regions'][0]}"
    assert det["regions"][0]["loc"] == "右下", det["regions"][0]


def test_a3_cursor_tracking_and_causal_click_hotspot() -> None:
    """Pointer moves across static screen to top-right button, then a dialog opens -> causal click hotspot grounded!"""
    h, w = 360, 640
    base = np.full((h, w, 3), (36, 40, 50), dtype=np.uint8)
    cv2.rectangle(base, (500, 30), (610, 75), (70, 120, 200), -1)  # "Run" button at top-right

    def _draw_cursor(im: np.ndarray, x: int, y: int) -> np.ndarray:
        out = im.copy()
        pts = np.array([[x, y], [x, y + 20], [x + 14, y + 14]], dtype=np.int32)
        cv2.fillPoly(out, [pts], (255, 255, 255))
        cv2.polylines(out, [pts], True, (10, 10, 10), 1)
        return out

    cursor_coords = [(120, 220), (260, 160), (410, 100), (545, 52), (545, 52), (545, 52)]
    frames = []
    for k, (cx, cy) in enumerate(cursor_coords):
        im = base.copy()
        if k >= 4:
            # Clicking the button opens a bottom-center output panel!
            cv2.rectangle(im, (140, 210), (500, 340), (245, 245, 250), -1)
        im = _draw_cursor(im, cx, cy)
        frames.append({"timestamp": k * 0.25, "rgb": im})

    info = rd.track_cursor_in_burst(frames)
    assert info is not None, "Expected cursor trajectory detected"
    assert info["tracked_frames"] >= 3, info
    assert info["end_loc"] == "右上", f"Expected cursor ending at top-right button, got {info}"
    assert info["click_hotspot"] is not None, f"Expected causal click hotspot detected: {info}"
    assert info["click_hotspot"]["loc"] == "右上", info["click_hotspot"]
    assert "zoom_region" in info["click_hotspot"]


def test_a3_mcp_read_video_segment_zoom_mode_diff() -> None:
    """End-to-end MCP check: `read_video_segment(..., zoom_timestamps='00:01, 00:05', zoom_mode='diff')`."""
    orig_data = mcp.DATA_DIR
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        mcp.DATA_DIR = tmp_p
        vkey = "youtube_a3difftest1"
        sdir = tmp_p / "cache" / vkey
        (sdir / "media").mkdir(parents=True, exist_ok=True)

        vid_path = sdir / "media" / "video_720p.mp4"
        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (1280, 720))
        try:
            fa = cv2.cvtColor(_ide_code_frame("60"), cv2.COLOR_RGB2BGR)
            fb = cv2.cvtColor(_ide_code_frame("10"), cv2.COLOR_RGB2BGR)
            for i in range(28):  # 7s @ 4fps
                writer.write(fa if i < 12 else fb)
        finally:
            writer.release()

        sess = {
            "schema_version": "1.8",
            "video_key": vkey,
            "target": {
                "platform": "youtube",
                "canonical_url": "https://www.youtube.com/watch?v=a3difftest1",
                "video_id": "a3difftest1",
                "part": 1,
            },
            "metadata": {"title": "IDE Micro Edit Test", "duration_sec": 7.0},
            "cues": [{"start": 0.5, "end": 6.5, "text": "把 k 从 60 改成 10"}],
            "segments": [
                {
                    "segment_index": 1,
                    "title": "Seg 1",
                    "start_time": 0.0,
                    "end_time": 7.0,
                    "start_label": "00:00",
                    "end_label": "00:07",
                    "deep_link": "https://www.youtube.com/watch?v=a3difftest1&t=0s",
                    "transcript": "[00:00] 把 k 从 60 改成 10",
                    "keyframes": [],
                }
            ],
        }
        (sdir / "session.json").write_text(json.dumps(sess, ensure_ascii=False), encoding="utf-8")

        try:
            out = mcp.read_video_segment(vkey, start_segment=1, zoom_timestamps="00:01, 00:05", zoom_mode="diff")
            assert "结构化区域差异比对" in out, out
            assert "```diff" in out and "60" in out and "10" in out, out
        finally:
            mcp.DATA_DIR = orig_data


if __name__ == "__main__":
    test_a3_single_param_code_diff_and_isoluminant_highlight()
    test_a3_cursor_tracking_and_causal_click_hotspot()
    test_a3_mcp_read_video_segment_zoom_mode_diff()
    print("ALL_ROUTE_A3_TESTS_PASSED")
