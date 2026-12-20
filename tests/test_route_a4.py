"""Deterministic verification suite for Route A — Phase A4:
1. Long-video adaptive keyframe & Attention Hints budgets (no 30-frame / Top-8 starvation on 40-120 min videos)
2. Hierarchical spatiotemporal chapter index (Chapter -> Screen States -> Events -> Local Hints) with zero late-video amnesia
3. Native MP4 short video clip passthrough (`extract_video_clip` + MCP `read_video_segment(..., zoom_mode="clip")`)
   using pure PyAV (zero external ffmpeg binary!) and verified readable back via PyAV.

Run:  python tests/test_route_a4.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import av
import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "server"))

import attention as att  # noqa: E402
import video_reader_mcp as mcp  # noqa: E402
import visual_engine as ve  # noqa: E402
import world_model as wm  # noqa: E402
from utils import resolve_video_target  # noqa: E402


def test_a4_long_video_adaptive_budgets_and_hierarchy() -> None:
    # 1. Adaptive keyframe budget scales smoothly with duration while honoring explicit overrides
    assert mcp._recommended_keyframe_budget(600.0, 0) == 30
    assert mcp._recommended_keyframe_budget(1800.0, 0) == 42
    assert mcp._recommended_keyframe_budget(3600.0, 0) == 54
    assert mcp._recommended_keyframe_budget(5400.0, 0) == 66
    assert mcp._recommended_keyframe_budget(5400.0, 24) == 24

    # 2. Adaptive Attention Hints budget + lifted uncovered_screen cap on 60-min video
    assert att.recommended_attention_budget(900.0) == 8
    assert att.recommended_attention_budget(2400.0) == 12
    assert att.recommended_attention_budget(4200.0) == 16

    # 60-min video with 4 uncovered_screen spots spread across late chapters -> must allow >= 3 in Top-16!
    events = [
        {
            "type": "uncovered_screen",
            "t": 600.0 + i * 700.0,
            "start": 598.0 + i * 700.0,
            "end": 602.0 + i * 700.0,
            "duration": 4.0,
            "novelty": 62.0,
            "new_edges": 350,
            "loc": "全屏",
        }
        for i in range(4)
    ]
    hints = att.build_attention_hints([], visual_events=events, keyframes=[], total_duration=3600.0, max_hints=16)
    uncov_cnt = sum(1 for h in hints if h["kind"] == "uncovered_screen")
    assert uncov_cnt >= 3, f"Expected >=3 uncovered_screen hints on 60-min video, got {uncov_cnt}: {hints}"

    # 3. Hierarchical spatiotemporal index preserves late-segment states and local hints
    segments = [
        {
            "segment_index": idx + 1,
            "title": f"Chapter {idx + 1}",
            "start_time": idx * 480.0,
            "end_time": (idx + 1) * 480.0,
            "start_label": f"{idx*8:02d}:00",
            "end_label": f"{(idx+1)*8:02d}:00",
            "char_count": 1200,
            "keyframes": [{"index": idx + 1, "timestamp": idx * 480.0 + 30.0, "state_id": f"S{idx + 1}"}],
        }
        for idx in range(8)  # 64-minute video
    ]
    hier = wm.build_hierarchical_chapter_index(segments, world_model={}, visual_events=events, attention_hints=hints)
    assert len(hier) == 8
    assert hier[-1]["state_ids"] == ["S8"], hier[-1]
    assert any(h["local_hints"] for h in hier[4:]), f"Late chapters missing local hints: {hier[4:]}"
    md = wm.format_hierarchical_index_markdown(hier)
    assert "分层时空导航" in md and "Segment 8/8" in md and "S8" in md, md


def test_a4_native_mp4_clip_passthrough() -> None:
    """Exports a 4s native MP4 clip via PyAV (zero ffmpeg CLI) & verifies readability via MCP `zoom_mode='clip'`."""
    orig_data = mcp.DATA_DIR
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        mcp.DATA_DIR = tmp_p
        vkey = "youtube_a4cliptest1"
        sdir = tmp_p / "cache" / vkey
        (sdir / "media").mkdir(parents=True, exist_ok=True)

        # Generate a 10s 20fps 640x360 animated video (ball bouncing across screen)
        vid_path = sdir / "media" / "video_720p.mp4"
        fps = 20.0
        w, h = 640, 360
        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        try:
            for i in range(int(10 * fps)):
                t = i / fps
                img = np.full((h, w, 3), (24, 28, 38), dtype=np.uint8)
                cx = int(60 + (w - 120) * (t / 10.0))
                cy = int(180 + 90 * np.sin(t * 2.5))
                cv2.circle(img, (cx, cy), 22, (50, 180, 250), -1)
                cv2.putText(img, f"t={t:04.2f}s", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (240, 240, 240), 2)
                writer.write(img)
        finally:
            writer.release()

        sess = {
            "schema_version": "2.0",
            "video_key": vkey,
            "target": {
                "platform": "youtube",
                "canonical_url": "https://www.youtube.com/watch?v=a4cliptest1",
                "video_id": "a4cliptest1",
                "part": 1,
            },
            "metadata": {"title": "Animation Clip Test", "duration_sec": 10.0},
            "cues": [{"start": 1.0, "end": 9.0, "text": "注意这个抛物线运动弧线"}],
            "keyframes": [{"index": 1, "timestamp": 2.0, "state_id": "S1"}],
            "attention_hints": [
                {"start": 3.0, "end": 7.0, "kind": "continuous_motion", "score": 0.9, "why": "连续弧线运动", "zoom": "00:03-00:07@0.25"}
            ],
            "segments": [
                {
                    "segment_index": 1,
                    "title": "Seg 1",
                    "start_time": 0.0,
                    "end_time": 10.0,
                    "start_label": "00:00",
                    "end_label": "00:10",
                    "deep_link": "https://www.youtube.com/watch?v=a4cliptest1&t=0s",
                    "transcript": "[00:01] 注意这个抛物线运动弧线",
                    "keyframes": [{"index": 1, "timestamp": 2.0, "state_id": "S1"}],
                }
            ],
        }
        (sdir / "session.json").write_text(json.dumps(sess, ensure_ascii=False), encoding="utf-8")

        try:
            out = mcp.read_video_segment(vkey, start_segment=1, zoom_timestamps="00:02-00:06", zoom_mode="clip")
            assert "原生动态短视频切片" in out, out
            assert "本段屏幕状态" in out and "本段重点审看" in out, out

            clips = list((sdir / "visuals" / "clips").glob("clip_*.mp4"))
            assert len(clips) == 1 and clips[0].stat().st_size > 1024, f"Expected non-empty MP4 clip: {clips}"

            # Verify exported MP4 clip opens and decodes cleanly with PyAV
            with av.open(str(clips[0])) as container:
                assert container.streams.video, "No video stream in exported MP4 clip!"
                decoded_cnt = sum(1 for _ in container.decode(video=0))
            assert decoded_cnt >= 60, f"Expected ~80 frames for 4s@20fps clip, got {decoded_cnt}"
        finally:
            mcp.DATA_DIR = orig_data


if __name__ == "__main__":
    test_a4_long_video_adaptive_budgets_and_hierarchy()
    test_a4_native_mp4_clip_passthrough()
    print("ALL_ROUTE_A4_TESTS_PASSED")
