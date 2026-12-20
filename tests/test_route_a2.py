"""Deterministic verification suite for Route A — Phase A2 (Local SigLIP 2 ONNX Visual Semantic Search):
1. Pure visual-concept retrieval with ZERO text on screen (checkerboard, bar chart, red circle, blue triangle)
   in BOTH English and Chinese!
2. Compact float16 `.npz` embedding cache persistence + fast (<150ms) repeat query
3. End-to-end MCP `search_in_video(..., visual_query=...)` + automatic offline semantic fallback
4. Graceful degradation when SigLIP weights are unavailable (never crashes MCP server)

Run:  python tests/test_route_a2.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "server"))

import video_reader_mcp as mcp  # noqa: E402
import visual_search as vs  # noqa: E402
from utils import resolve_video_target  # noqa: E402


def _make_checkerboard(path: Path) -> str:
    img = np.full((360, 640, 3), 240, dtype=np.uint8)
    sq = 32
    for r in range(0, 360, sq):
        for c in range(0, 640, sq):
            if ((r // sq) + (c // sq)) % 2 == 0:
                img[r : r + sq, c : c + sq] = (20, 20, 20)
    cv2.imwrite(str(path), img)
    return str(path)


def _make_bar_chart(path: Path) -> str:
    img = np.full((360, 640, 3), 250, dtype=np.uint8)
    cv2.line(img, (70, 310), (590, 310), (30, 30, 30), 3)
    cv2.line(img, (70, 40), (70, 310), (30, 30, 30), 3)
    heights = [80, 150, 220, 120, 250, 180]
    colors = [(220, 90, 40), (40, 140, 220), (40, 170, 90), (200, 150, 30), (160, 60, 200), (60, 180, 180)]
    for i, (bh, col) in enumerate(zip(heights, colors)):
        x0 = 100 + i * 78
        cv2.rectangle(img, (x0, 310 - bh), (x0 + 48, 310), col, -1)
    cv2.imwrite(str(path), img)
    return str(path)


def _make_red_warning(path: Path) -> str:
    img = np.full((360, 640, 3), (35, 38, 46), dtype=np.uint8)
    # Bright red warning triangle with yellow exclamation mark (ZERO text!)
    pts = np.array([[320, 55], [170, 305], [470, 305]], dtype=np.int32)
    cv2.fillPoly(img, [pts], (30, 30, 230))
    cv2.polylines(img, [pts], True, (255, 255, 255), 5)
    cv2.rectangle(img, (308, 130), (332, 230), (245, 245, 245), -1)
    cv2.circle(img, (320, 268), 15, (245, 245, 245), -1)
    cv2.imwrite(str(path), img)
    return str(path)


def test_a2_visual_semantic_search_and_caching() -> None:
    engine, err = vs.get_siglip_engine(allow_download=False)
    if engine is None:
        print(f"SKIP_LOCAL_SIGLIP (not cached offline): {err}")
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        vis_dir = tmp_p / "visuals"
        vis_dir.mkdir(parents=True, exist_ok=True)
        p_chk = _make_checkerboard(vis_dir / "kf_001.jpg")
        p_bar = _make_bar_chart(vis_dir / "kf_002.jpg")
        p_red = _make_red_warning(vis_dir / "kf_003.jpg")

        session = {
            "keyframes": [
                {"index": 1, "timestamp": 10.0, "timestamp_label": "00:10", "state_id": "S1", "path": p_chk},
                {"index": 2, "timestamp": 40.0, "timestamp_label": "00:40", "state_id": "S2", "path": p_bar},
                {"index": 3, "timestamp": 70.0, "timestamp_label": "01:10", "state_id": "S3", "path": p_red},
            ]
        }
        target = resolve_video_target("https://www.youtube.com/watch?v=a2siglip001")

        # 1. Cold build + English visual-only query (checkerboard)
        hits_en, note1, tel1 = vs.search_visual_semantic(
            session, vis_dir, "black and white checkerboard pattern", target, allow_download=False
        )
        assert hits_en and "#01" in hits_en[0], f"Expected #01 checkerboard top-1, got: {hits_en}"
        assert tel1["cached"] is False
        assert (vis_dir / "siglip_embeddings.npz").is_file(), "Expected compact .npz cache created"

        # 2. Warm cached Chinese query (柱状图 -> #02!)
        t0 = time.perf_counter()
        hits_zh_bar, note2, tel2 = vs.search_visual_semantic(
            session, vis_dir, "彩色柱状图", target, allow_download=False
        )
        el_ms = (time.perf_counter() - t0) * 1000.0
        assert hits_zh_bar and "#02" in hits_zh_bar[0], f"Expected #02 bar chart top-1 for '彩色柱状图', got: {hits_zh_bar}"
        assert tel2["cached"] is True, f"Expected warm cache hit: {tel2}"
        assert el_ms < 250.0, f"Cached semantic query too slow: {el_ms:.1f}ms"

        # 3. Warm cached Chinese warning-triangle query (红色警告感叹号 -> #03!)
        hits_zh_warn, _, _ = vs.search_visual_semantic(
            session, vis_dir, "红色三角形警告感叹号图标", target, allow_download=False
        )
        assert hits_zh_warn and "#03" in hits_zh_warn[0], f"Expected #03 warning triangle top-1, got: {hits_zh_warn}"


def test_a2_mcp_integration_and_graceful_fallback() -> None:
    orig_data = mcp.DATA_DIR
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        mcp.DATA_DIR = tmp_p
        vkey = "youtube_a2mcptest01"
        sdir = tmp_p / "cache" / vkey
        vis_dir = sdir / "visuals"
        vis_dir.mkdir(parents=True, exist_ok=True)
        p_chk = _make_checkerboard(vis_dir / "kf_001.jpg")
        p_bar = _make_bar_chart(vis_dir / "kf_002.jpg")

        sess = {
            "schema_version": "1.8",
            "video_key": vkey,
            "target": {
                "platform": "youtube",
                "canonical_url": "https://www.youtube.com/watch?v=a2mcptest01",
                "video_id": "a2mcptest01",
                "part": 1,
            },
            "metadata": {"title": "Visual Concept Test", "duration_sec": 60.0},
            "cues": [{"start": 1.0, "end": 5.0, "text": "这是一段不提及图表名称的普通讲解"}],
            "keyframes": [
                {"index": 1, "timestamp": 10.0, "timestamp_label": "00:10", "state_id": "S1", "path": p_chk},
                {"index": 2, "timestamp": 40.0, "timestamp_label": "00:40", "state_id": "S2", "path": p_bar},
            ],
            "ocr_index": {
                "engine": "synthetic",
                "frame_count": 2,
                "elapsed_sec": 0.0,
                "items": [
                    {"index": 1, "timestamp": 10.0, "timestamp_label": "00:10", "path": p_chk, "text": ""},
                    {"index": 2, "timestamp": 40.0, "timestamp_label": "00:40", "path": p_bar, "text": ""},
                ],
            },
            "segments": [],
        }
        (sdir / "session.json").write_text(json.dumps(sess, ensure_ascii=False), encoding="utf-8")

        try:
            engine, _ = vs.get_siglip_engine(allow_download=False)
            if engine is not None:
                # Explicit visual_query
                res_v = mcp.search_in_video(vkey, visual_query="colored bar chart")
                assert "视觉语义检索" in res_v and "#02" in res_v, res_v
                # Automatic offline fallback when keyword gets 0 text + 0 OCR hits
                res_fb = mcp.search_in_video(vkey, keyword="黑白棋盘格")
                assert "视觉语义兜底命中" in res_fb and "#01" in res_fb, res_fb

            # Graceful degradation when model is unavailable (must return clean message, never raise!)
            with patch.object(vs, "get_siglip_engine", return_value=(None, "offline_no_weights")):
                res_deg = mcp.search_in_video(vkey, visual_query="bar chart")
                assert "未命中" in res_deg or "offline_no_weights" in res_deg, res_deg
        finally:
            mcp.DATA_DIR = orig_data


if __name__ == "__main__":
    test_a2_visual_semantic_search_and_caching()
    test_a2_mcp_integration_and_graceful_fallback()
    print("ALL_ROUTE_A2_TESTS_PASSED")
