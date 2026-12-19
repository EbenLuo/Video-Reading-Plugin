"""Deterministic verification suite for v1.6 temporal visual synthesis:
- Color-coded Motion Composite (onion-skin, trajectory, optical flow, telemetry)
- Parabolic jump arc (curved trajectory + apex hang-time pacing)
- Resting-pose ghost suppression
- Scroll Panorama stitching verified directly against ground-truth CODE_CANVAS pixels
- End-to-end MCP `read_video_segment(zoom_mode=...)` integration

Run:  python tests/test_motion_synthesis.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "server"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))

from motion_synthesis import build_motion_composite, stitch_scroll_panorama  # noqa: E402
from synth_dynamic import (  # noqa: E402
    CODE_CANVAS,
    EDITOR_VIEW_H,
    H,
    W,
    _frame_at,
    _ide_frame,
    TOTAL_TERMINAL_CHARS,
    generate_dynamic_fixture,
)
import video_reader_mcp  # noqa: E402


def _rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def test_linear_motion_composite_pixels_and_telemetry() -> None:
    """Verifies start=blue, end=red rendered pixel colors and rightward uniform telemetry on synth_dynamic 45-50s."""
    frames = [(round(45.0 + 0.5 * i, 2), _rgb(_frame_at(45.0 + 0.5 * i))) for i in range(11)]
    with tempfile.TemporaryDirectory() as tmp:
        res = build_motion_composite(frames, Path(tmp))
        assert res is not None, "Expected motion composite result"
        out_path = Path(res["path"])
        assert out_path.exists()
        assert res["dominant_direction"] == "向右", f"Unexpected direction: {res}"
        assert res["straightness"] >= 0.92, f"Expected straight line, got {res['straightness']}"
        assert res["net_dx"] >= 0.50, f"Expected large +dx, got {res['net_dx']}"
        assert res["pacing"] in ("匀速", "近似匀速"), f"Expected uniform pacing, got {res['pacing']}"

        # Inspect ACTUAL rendered JPEG pixels (offset by returned header bar height)
        img = np.asarray(Image.open(out_path).convert("RGB"), dtype=np.float32)
        header_h = int(res["header_h"])
        start_patch = img[header_h + 304 : header_h + 332, 104:132]  # square at t=45.0 (x=100..136)
        end_patch = img[header_h + 304 : header_h + 332, 504:532]    # square at t=50.0 (x=500..536)
        # Start patch must be distinctly bluer than red; end patch must be distinctly redder than blue
        assert float(start_patch[:, :, 2].mean()) > float(start_patch[:, :, 0].mean()) + 20.0, (
            f"Start patch should be blue-tinted, RGB={start_patch.mean(axis=(0,1))}"
        )
        assert float(end_patch[:, :, 0].mean()) > float(end_patch[:, :, 2].mean()) + 30.0, (
            f"End patch should be red-tinted, RGB={end_patch.mean(axis=(0,1))}"
        )


def test_parabolic_jump_arc_and_apex_pacing() -> None:
    """Verifies curved arc detection and slow-at-apex pacing on a ballistic jump animation."""
    frames = []
    # 13 frames: u in [-1, 1]; x moves smoothly with ease at apex; y = 80 + 220 * u^2 (gravity parabola!)
    # Slow horizontal & vertical motion near u=0 (apex hang-time), fast at takeoff/landing (|u| near 1)
    n = 13
    for i in range(n):
        t = i / (n - 1)  # 0..1
        u = 2.0 * t - 1.0  # -1..1
        # Cubic ease slows horizontally at apex too so net 2D speed drops sharply at midpoint (like jump hang-time)
        x = int(round(320 + 220 * (0.4 * u + 0.6 * (u ** 3))))
        y = int(round(75 + 225 * (u ** 2)))
        canvas = np.full((H, W, 3), 245, dtype=np.uint8)
        cv2.line(canvas, (30, 322), (610, 322), (180, 180, 180), 2)
        cv2.circle(canvas, (x, y), 18, (40, 40, 40), -1)
        frames.append((round(i * 0.1, 2), canvas))

    with tempfile.TemporaryDirectory() as tmp:
        res = build_motion_composite(frames, Path(tmp))
        assert res is not None
        assert Path(res["path"]).exists()
        assert res["straightness"] < 0.80, f"Expected curved arc straightness < 0.80, got {res['straightness']}"
        assert "弧线" in res["dominant_direction"], f"Expected arc in direction, got {res['dominant_direction']}"
        assert "两端快中间慢" in res["pacing"], f"Expected apex slowdown pacing, got {res['pacing']}"


def test_resting_pose_no_ghost() -> None:
    """When an object moves for 4 frames and rests at end for 7 frames (>50%), early frames must not ghost at rest spot."""
    frames = []
    for i in range(11):
        canvas = np.full((H, W, 3), 245, dtype=np.uint8)
        x = 80 + 100 * min(i, 4)  # 80, 180, 280, 380, then rests at 480 for 7 frames
        cv2.rectangle(canvas, (x, 160), (x + 36, 196), (30, 30, 30), -1)
        frames.append((round(i * 0.25, 2), canvas))

    with tempfile.TemporaryDirectory() as tmp:
        res = build_motion_composite(frames, Path(tmp))
        assert res is not None
        assert res["start_pos"][0] < 0.30, f"Start centroid corrupted by resting ghost: {res['start_pos']}"
        assert res["end_pos"][0] > 0.55, f"End centroid did not track rightward motion: {res['end_pos']}"
        assert res["net_dx"] > 0.30, f"Expected clear +dx, got {res['net_dx']}"


def test_scroll_panorama_matches_ground_truth_canvas() -> None:
    """Verifies automatic viewport isolation and pixel-level accuracy of stitched panorama against CODE_CANVAS."""
    # Downward scroll: 25s -> 32s (scroll_px: 0 -> 420 at 60 px/s)
    frames = [(round(25.0 + i, 2), _rgb(_frame_at(25.0 + i))) for i in range(8)]
    with tempfile.TemporaryDirectory() as tmp:
        pano = stitch_scroll_panorama(frames, Path(tmp))
        assert pano is not None, "Expected scroll panorama to succeed on 25-32s scroll"
        out_path = Path(pano["path"])
        assert out_path.exists()
        assert pano["direction"] == "down"
        assert abs(pano["total_scroll_px"] - 420) <= 12, f"Expected ~420px scroll, got {pano['total_scroll_px']}"
        assert pano["height_ratio"] >= 2.8, f"Expected >=2.8x viewport height, got {pano['height_ratio']}"
        # Must isolate the editor viewport (width clearly smaller than full 640px frame because left sidebar is static)
        assert pano["viewport_w"] < 540 and pano["viewport_h"] < 240, f"Viewport not isolated: {pano}"

        # Pixel-level ground truth verification against CODE_CANVAS (no circular assertions!)
        stitched_img = np.asarray(Image.open(out_path).convert("RGB"))
        doc_crop = stitched_img[pano["header_h"] :, pano["gutter_w"] :]
        doc_gray = cv2.cvtColor(doc_crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gt_canvas_gray = cv2.cvtColor(_rgb(CODE_CANVAS[: 420 + EDITOR_VIEW_H]), cv2.COLOR_RGB2GRAY).astype(np.float32)
        # Match stitched doc inside ground-truth canvas (handles the small 2px border trim)
        sh = min(doc_gray.shape[0], gt_canvas_gray.shape[0])
        sw = min(doc_gray.shape[1], gt_canvas_gray.shape[1])
        res = cv2.matchTemplate(gt_canvas_gray, doc_gray[:sh, :sw], cv2.TM_CCOEFF_NORMED)
        _, max_corr, _, _ = cv2.minMaxLoc(res)
        assert max_corr >= 0.90, f"Stitched panorama diverged from ground-truth CODE_CANVAS (NCC={max_corr:.3f})"

    # Upward scroll test: scroll_px 420 -> 0
    up_frames = [
        (round(float(i), 2), _rgb(_ide_frame(scroll_px=420.0 - 60.0 * i, typed_chars=TOTAL_TERMINAL_CHARS)))
        for i in range(8)
    ]
    with tempfile.TemporaryDirectory() as tmp:
        up_pano = stitch_scroll_panorama(up_frames, Path(tmp))
        assert up_pano is not None and up_pano["direction"] == "up"
        assert abs(up_pano["total_scroll_px"] - 420) <= 12

    # Non-scroll rejection: moving square frames must NOT produce a bogus scroll panorama
    motion_frames = [(round(45.0 + 0.5 * i, 2), _rgb(_frame_at(45.0 + 0.5 * i))) for i in range(11)]
    with tempfile.TemporaryDirectory() as tmp:
        assert stitch_scroll_panorama(motion_frames, Path(tmp)) is None


def test_mcp_read_video_segment_zoom_modes() -> None:
    """End-to-end test of read_video_segment(zoom_mode='auto'|'motion'|'panorama'|'frames') on synthetic video."""
    orig_data_dir = video_reader_mcp.DATA_DIR
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        video_reader_mcp.DATA_DIR = tmp_path
        vkey = "youtube_synthv1600"
        sdir = tmp_path / "cache" / vkey
        (sdir / "media").mkdir(parents=True, exist_ok=True)
        gt = generate_dynamic_fixture(sdir / "media" / "video_1080p.mp4")

        session = {
            "schema_version": "1.5",
            "video_key": vkey,
            "target": {
                "platform": "youtube",
                "canonical_url": "https://www.youtube.com/watch?v=synthv1600",
                "video_id": "synthv1600",
                "part": 1,
            },
            "metadata": {"title": "Synthetic v1.6 Test", "duration_sec": 60.0},
            "cues": gt["cues"],
            "visual_events": [],
            "audio_anchors": [],
            "segments": [
                {
                    "segment_index": 1,
                    "title": "Full",
                    "start_time": 0.0,
                    "end_time": 60.0,
                    "start_label": "00:00",
                    "end_label": "01:00",
                    "deep_link": "https://www.youtube.com/watch?v=synthv1600&t=0s",
                    "char_count": 100,
                    "transcript": "[00:00] test",
                    "keyframes": [],
                }
            ],
        }
        (sdir / "session.json").write_text(json.dumps(session, ensure_ascii=False), encoding="utf-8")

        try:
            # 1. Auto mode on moving square -> Motion Composite + Motion Burst
            out_motion = video_reader_mcp.read_video_segment(
                vkey, start_segment=1, zoom_timestamps="00:45-00:50@0.5", zoom_mode="auto"
            )
            assert "运动残影轨迹图（Motion Composite" in out_motion, out_motion[:500]
            assert "向右" in out_motion
            assert "Motion Burst" in out_motion

            # 2. Auto mode on scrolling IDE -> Scroll Panorama (and skips noisy onion-skin)
            out_pano = video_reader_mcp.read_video_segment(
                vkey, start_segment=1, zoom_timestamps="00:25-00:32@1", zoom_mode="auto"
            )
            assert "滚动全景拼接图（Scroll Panorama" in out_pano, out_pano[:500]
            assert "向下滚动" in out_pano
            assert "运动残影轨迹图" not in out_pano

            # 3. frames mode -> raw zoom + burst only
            out_frames = video_reader_mcp.read_video_segment(
                vkey, start_segment=1, zoom_timestamps="00:45-00:50@1", zoom_mode="frames"
            )
            assert "运动残影轨迹图" not in out_frames and "滚动全景拼接图" not in out_frames
            assert "视觉放大镜高清帧" in out_frames
        finally:
            video_reader_mcp.DATA_DIR = orig_data_dir


if __name__ == "__main__":
    test_linear_motion_composite_pixels_and_telemetry()
    test_parabolic_jump_arc_and_apex_pacing()
    test_resting_pose_no_ghost()
    test_scroll_panorama_matches_ground_truth_canvas()
    test_mcp_read_video_segment_zoom_modes()
    print("ALL_V1_6_MOTION_SYNTHESIS_TESTS_PASSED")
