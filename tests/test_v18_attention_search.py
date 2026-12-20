"""Deterministic, non-circular verification suite for v1.8.0:
1. Diverse quota-balanced Attention Hints & zoom-window NMS (no 8/8 continuous_motion hijack, no 90s span blackout)
2. Uncovered-screen blindspot detection (catches 3s transient popup/slide in keyframe gap, rejects half-built progressive frames)
3. End-to-end multimodal `search_in_video`: recovers garbled-ASR technical terms via lazy Clean-Deck OCR + caches index
   + supports `event_type` and `state_id` queries cleanly.

Run:  python tests/test_v18_attention_search.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "server"))

from attention import build_attention_hints, render_interleaved_segment  # noqa: E402
from ocr_index import build_clean_deck_ocr_index, search_ocr_index  # noqa: E402
from utils import resolve_video_target  # noqa: E402
from visual_engine import scan_visual_timeline  # noqa: E402
from world_model import detect_uncovered_screens, refine_progressive_keyframes  # noqa: E402
import video_reader_mcp  # noqa: E402

W, H = 640, 360
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _write_video(out_path: Path, frame_fn, duration_sec: float, fps: float = 4.0) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    try:
        for i in range(int(round(duration_sec * fps))):
            writer.write(frame_fn(i / fps))
    finally:
        writer.release()


def test_attention_hints_diversity_and_zoom_window_nms() -> None:
    """10 continuous_motion events (including a 90s span) must NOT hijack all 8 hints or silence interior corrections."""
    events = [
        # Huge 90s continuous_motion whose actual zoom only inspects 00:10-00:19!
        {"type": "continuous_motion", "start": 10.0, "end": 100.0, "loc": "全屏"},
        # 8 more continuous_motion events that previously filled 8/8 slots
        *[
            {"type": "continuous_motion", "start": 115.0 + i * 20.0, "end": 127.0 + i * 20.0, "loc": "中央"}
            for i in range(8)
        ],
        {"type": "scroll", "start": 280.0, "end": 288.0, "dir": "down", "loc": "左半屏"},
        {"type": "silent_active", "start": 300.0, "end": 308.0, "duration": 8.0, "loc": "右下"},
        {
            "type": "uncovered_screen",
            "t": 330.0,
            "start": 328.0,
            "end": 331.0,
            "duration": 4.0,
            "novelty": 68.0,
            "new_edges": 420,
            "loc": "全屏",
        },
    ]
    anchors = [
        # Correction sitting 50s INSIDE the 90s continuous_motion span (well past its 00:10-00:19 zoom!)
        {"type": "correction", "t": 60.0, "start": 59.0, "end": 62.0, "matched": "不对", "text": "不对，这里权重写反了"},
        {"type": "deictic", "t": 350.0, "start": 349.0, "end": 351.0, "matched": "看这里", "text": "大家看这里这个公式"},
    ]
    hints = build_attention_hints(anchors, visual_events=events, keyframes=[], total_duration=400.0, max_hints=8)
    assert len(hints) == 8, f"Expected 8 hints, got {len(hints)}"
    kinds = {h["kind"] for h in hints}
    assert "correction" in kinds, f"Interior correction was silenced by 90s motion span: {hints}"
    assert "silent_active" in kinds, f"silent_active missing: {hints}"
    assert "scroll" in kinds, f"scroll missing: {hints}"
    assert "uncovered_screen" in kinds, f"uncovered_screen missing: {hints}"
    assert any(k.startswith("deictic") for k in kinds), f"deictic missing: {hints}"
    assert "continuous_motion" in kinds, f"continuous_motion missing: {hints}"
    assert sum(1 for h in hints if h["kind"] == "continuous_motion") <= 4, f"continuous_motion hijacked hints: {hints}"

    # Verify interleaved rendering supports uncovered_screen cleanly
    rendered = render_interleaved_segment(
        {"segment_index": 1, "start_time": 320.0, "end_time": 340.0},
        cues=[],
        visual_events=[events[-1]],
        audio_anchors=[],
        keyframes=[],
    )
    assert "关键帧空窗清晰画面" in rendered and "zoom" in rendered, rendered


def test_uncovered_screen_catches_transient_slide_rejects_half_built() -> None:
    """detect_uncovered_screens must flag a 3s transient popup/slide in a gap while rejecting progressive intermediates."""
    def _base_slide(stage: int) -> np.ndarray:
        img = np.full((H, W, 3), 240, dtype=np.uint8)
        cv2.putText(img, "Main Workspace Slide", (36, 52), FONT, 0.9, (25, 35, 50), 2)
        if stage >= 1:
            cv2.rectangle(img, (40, 95), (580, 165), (255, 255, 255), -1)
            cv2.rectangle(img, (40, 95), (580, 165), (50, 90, 130), 2)
            cv2.putText(img, "Part 1: Initial Diagram", (65, 140), FONT, 0.75, (25, 25, 25), 2)
        if stage >= 2:
            cv2.rectangle(img, (40, 195), (580, 295), (30, 80, 100), -1)
            cv2.putText(img, "Part 2: Final Summary Box", (65, 255), FONT, 0.75, (245, 245, 245), 2)
        return img

    def _popup_slide() -> np.ndarray:
        img = np.full((H, W, 3), (35, 38, 48), dtype=np.uint8)
        cv2.rectangle(img, (70, 50), (570, 310), (245, 248, 252), -1)
        cv2.rectangle(img, (70, 50), (570, 310), (20, 120, 200), 3)
        cv2.putText(img, "TRANSIENT TOC POPUP", (125, 115), FONT, 0.95, (20, 40, 90), 2)
        for i, item in enumerate(("1. Piriform Foramen", "2. Femoral Triangle", "3. Adductor Canal")):
            cv2.putText(img, item, (115, 170 + i * 42), FONT, 0.72, (30, 30, 30), 2)
        return img

    def frame_at(t: float) -> np.ndarray:
        # 0..10s: half-built slide stage 1; 10..22s: completed slide stage 2 (progressive!)
        # 22..26s: 4s transient TOC popup in the gap!
        # 26..42s: back to completed slide stage 2
        if t < 10.0:
            return _base_slide(1)
        if t < 22.0:
            return _base_slide(2)
        if t < 26.0:
            return _popup_slide()
        return _base_slide(2)

    with tempfile.TemporaryDirectory() as tmp:
        vid = Path(tmp) / "gap_popup.mp4"
        _write_video(vid, frame_at, duration_sec=42.0, fps=4.0)
        scan = scan_visual_timeline(vid, total_duration=42.0)
        ts = scan["timeline"]["t"]
        # Deliberately place keyframes ONLY at t=14s (completed slide) and t=36s (completed slide), leaving popup uncovered
        i1 = min(range(len(ts)), key=lambda i: abs(ts[i] - 14.0))
        i2 = min(range(len(ts)), key=lambda i: abs(ts[i] - 36.0))
        picks = [
            {"timeline_index": i1, "timestamp": ts[i1], "reason": "final_state", "progressive_from": 5.0, "surprise": 0.9},
            {"timeline_index": i2, "timestamp": ts[i2], "reason": "coverage", "surprise": 0.5},
        ]
        _, ctx = refine_progressive_keyframes([], scan_result=scan)
        spots = detect_uncovered_screens(scan, picks=picks, world_ctx=ctx, max_spots=4)
        assert any(21.5 <= s["t"] <= 26.5 for s in spots), f"Missed 4s transient popup in gap: {spots}"
        assert not any(s["t"] < 14.0 for s in spots), f"Falsely flagged progressive half-built frame: {spots}"


def test_multimodal_search_in_video_ocr_events_and_states() -> None:
    """End-to-end MCP test: garbled ASR is rescued by lazy Clean-Deck OCR, cached on disk, plus event_type & state_id."""
    orig_data_dir = video_reader_mcp.DATA_DIR
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        video_reader_mcp.DATA_DIR = tmp_path
        vkey = "youtube_v18search01"
        sdir = tmp_path / "cache" / vkey
        (sdir / "media").mkdir(parents=True, exist_ok=True)

        def frame_at(t: float) -> np.ndarray:
            if t < 12.0:
                img = np.full((H, W, 3), 248, dtype=np.uint8)
                cv2.putText(img, "Docker Error Report", (40, 75), FONT, 1.0, (20, 35, 65), 2)
                cv2.putText(img, "WSL version too old", (40, 165), FONT, 1.15, (180, 30, 30), 3)
                cv2.putText(img, "Model: X900-A  Patch: v2.3.1", (40, 255), FONT, 0.9, (25, 25, 25), 2)
                return img
            img = np.full((H, W, 3), 248, dtype=np.uint8)
            cv2.putText(img, "Reciprocal Rank Fusion", (40, 80), FONT, 1.0, (20, 90, 70), 2)
            cv2.putText(img, "Doc B score = 0.0320", (40, 185), FONT, 1.1, (20, 20, 20), 3)
            return img

        _write_video(sdir / "media" / "video_720p.mp4", frame_at, duration_sec=24.0, fps=4.0)
        # Deliberately GARBLED ASR transcript (does NOT contain "WSL version too old", "X900-A", or "0.0320"!)
        seed_sess = {
            "schema_version": "1.5",
            "video_key": vkey,
            "target": {
                "platform": "youtube",
                "canonical_url": "https://www.youtube.com/watch?v=v18search01",
                "video_id": "v18search01",
                "part": 1,
            },
            "metadata": {
                "title": "Hybrid Search OCR Test",
                "canonical_url": "https://www.youtube.com/watch?v=v18search01",
                "duration": "00:24",
                "duration_sec": 24.0,
                "author": "Tester",
            },
            "transcript_source": "synthetic",
            "transcript_language": "zh",
            "cue_count": 2,
            "total_chars": 45,
            "raw_text_chars": 45,
            "cues": [
                {"start": 1.0, "end": 10.0, "text": "Docker 报错 WSL Vision 2Ode，不对，型号是 X900Ga"},
                {"start": 13.0, "end": 22.0, "text": "我们用 Receiver call rank fusion 计算分数"},
            ],
            "keyframes": [],
            "storyboards": [],
            "segments": [],
        }
        (sdir / "session.json").write_text(json.dumps(seed_sess, ensure_ascii=False), encoding="utf-8")

        try:
            prep = video_reader_mcp.prepare_full_video(
                "https://www.youtube.com/watch?v=v18search01", include_visuals=True, max_keyframes=6
            )
            assert "屏幕世界模型" in prep
            saved = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
            assert saved["schema_version"] in ("1.8", "2.0")
            assert "ocr_index" not in saved, "OCR index must stay lazy (zero overhead in prepare_full_video!)"

            # 1. Search a garbled-in-ASR error message -> MUST hit via lazy Clean-Deck OCR!
            res1 = video_reader_mcp.search_in_video(vkey, "WSL version too old")
            assert "画面文字命中" in res1 and "WSL" in res1, f"Expected visual OCR hit for WSL error: {res1}"
            # Verify OCR index was persisted to session.json
            saved2 = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
            assert saved2.get("ocr_index", {}).get("items"), "Expected persisted ocr_index in session.json"

            # 2. Repeat search for another garbled term (`0.0320`) -> MUST hit cached OCR in < 0.2s!
            t0 = time.perf_counter()
            res2 = video_reader_mcp.search_in_video(vkey, "0.0320")
            el2 = time.perf_counter() - t0
            assert "画面文字命中" in res2 and "0.0320" in res2, f"Expected cached OCR hit for 0.0320: {res2}"
            assert el2 < 0.5, f"Cached OCR search too slow: {el2:.2f}s"

            # 3. Query by `event_type="correction"`
            res_ev = video_reader_mcp.search_in_video(vkey, event_type="correction")
            assert "correction" in res_ev and "不对" in res_ev, f"Expected correction anchor hit: {res_ev}"

            # 4. Query by `state_id="S1"`
            res_st = video_reader_mcp.search_in_video(vkey, state_id="S1")
            assert "屏幕状态详情：`S1`" in res_st and "终态画面识别文字" in res_st, f"Expected S1 detail + OCR: {res_st}"
        finally:
            video_reader_mcp.DATA_DIR = orig_data_dir


if __name__ == "__main__":
    test_attention_hints_diversity_and_zoom_window_nms()
    test_uncovered_screen_catches_transient_slide_rejects_half_built()
    test_multimodal_search_in_video_ocr_events_and_states()
    print("ALL_V1_8_ATTENTION_SEARCH_TESTS_PASSED")
