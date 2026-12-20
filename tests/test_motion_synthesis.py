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

from attention import build_attention_hints, format_attention_hints_markdown  # noqa: E402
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


def test_drawing_order_mode_and_thick_blob_rejection() -> None:
    """Progressive thin strokes must trigger drawing_order (blue=early -> red=late), while thick blobs must not."""
    # 1. Progressive circle drawn clockwise from top (angle -90 -> +270) over 13 frames
    draw_frames = []
    cx, cy, rad = 320, 180, 95
    for i in range(13):
        canvas = np.full((H, W, 3), 248, dtype=np.uint8)
        end_deg = -90 + int(340 * (i / 12.0))
        if i > 0:
            cv2.ellipse(canvas, (cx, cy), (rad, rad), 0, -90, end_deg, (25, 25, 25), thickness=4, lineType=cv2.LINE_AA)
        draw_frames.append((round(i * 0.25, 2), canvas))

    with tempfile.TemporaryDirectory() as tmp:
        res = build_motion_composite(draw_frames, Path(tmp))
        assert res is not None
        assert res["mode"] == "drawing_order", f"Expected drawing_order mode, got {res}"
        assert res["reliable"] is True
        img = np.asarray(Image.open(res["path"]).convert("RGB"), dtype=np.float32)
        hh = int(res["header_h"])
        # Early stroke near top-right (~-45 deg): blue > red
        ex = int(round(cx + rad * np.cos(np.deg2rad(-45))))
        ey = int(round(cy + rad * np.sin(np.deg2rad(-45))))
        early_patch = img[hh + ey - 4 : hh + ey + 5, ex - 4 : ex + 5]
        # Late stroke near top-left (~+230 deg): red > blue
        lx = int(round(cx + rad * np.cos(np.deg2rad(230))))
        ly = int(round(cy + rad * np.sin(np.deg2rad(230))))
        late_patch = img[hh + ly - 4 : hh + ly + 5, lx - 4 : lx + 5]
        assert float(early_patch[:, :, 2].mean()) > float(early_patch[:, :, 0].mean()) + 20.0, (
            f"Early drawn stroke should be blue, RGB={early_patch.mean(axis=(0,1))}"
        )
        assert float(late_patch[:, :, 0].mean()) > float(late_patch[:, :, 2].mean()) + 20.0, (
            f"Late drawn stroke should be red, RGB={late_patch.mean(axis=(0,1))}"
        )

    # 2. Thick solid arm/bar sliding into frame and staying (mimics a real hand entering whiteboard) -> NOT drawing_order
    blob_frames = []
    for i in range(13):
        canvas = np.full((H, W, 3), 245, dtype=np.uint8)
        x_end = 10 + i * 26  # thick 70px tall rectangle growing monotonically
        cv2.rectangle(canvas, (0, 145), (x_end, 215), (90, 65, 55), -1)
        blob_frames.append((round(i * 0.25, 2), canvas))

    with tempfile.TemporaryDirectory() as tmp:
        res_blob = build_motion_composite(blob_frames, Path(tmp))
        assert res_blob is not None
        assert res_blob["mode"] == "onion_skin", f"Thick blob should NOT trigger drawing_order: {res_blob}"


def test_reliability_gate_rejects_pan_and_fragmented_ui() -> None:
    """Global camera pan and fragmented multi-region UI changes must be flagged reliable=False."""
    # 1. Global camera pan across a rich textured grid
    rng = np.random.default_rng(42)
    big_bg = np.full((H, W + 240, 3), 230, dtype=np.uint8)
    for _ in range(160):
        px = int(rng.integers(0, W + 200))
        py = int(rng.integers(0, H - 20))
        col = tuple(int(c) for c in rng.integers(30, 190, size=3))
        cv2.rectangle(big_bg, (px, py), (px + 28, py + 18), col, -1)
    pan_frames = [(round(i * 0.25, 2), big_bg[:, i * 18 : i * 18 + W].copy()) for i in range(9)]
    with tempfile.TemporaryDirectory() as tmp:
        res_pan = build_motion_composite(pan_frames, Path(tmp))
        assert res_pan is not None
        assert res_pan["reliable"] is False, f"Camera pan should be flagged unreliable: {res_pan}"
        assert any("全局" in r for r in res_pan["unreliable_reasons"]), res_pan["unreliable_reasons"]

    # 2. Fragmented multi-region UI pops (8 disjoint boxes flickering across the screen)
    ui_frames = []
    coords = [(40, 40), (180, 40), (340, 40), (500, 40), (40, 190), (180, 190), (340, 190), (500, 190)]
    for i in range(9):
        canvas = np.full((H, W, 3), 240, dtype=np.uint8)
        for j, (bx, by) in enumerate(coords):
            if (i + j) % 2 == 0:
                cv2.rectangle(canvas, (bx, by), (bx + 44, by + 30), (35, 95, 190), -1)
        ui_frames.append((round(i * 0.25, 2), canvas))
    with tempfile.TemporaryDirectory() as tmp:
        res_ui = build_motion_composite(ui_frames, Path(tmp))
        assert res_ui is not None
        assert res_ui["reliable"] is False, f"Fragmented UI should be flagged unreliable: {res_ui}"
        assert res_ui["unreliable_reasons"], res_ui


def test_scroll_panorama_fast_step_and_fixed_band_trim() -> None:
    """Verifies large-step (>60% viewport/frame) scroll stitching and automatic trimming of fixed bottom status/subtitle bars."""
    # 1. Fast scroll: 126px per step on ~206px editor viewport (~61% viewport per frame!)
    fast_frames = [
        (round(float(i), 2), _rgb(_ide_frame(scroll_px=126.0 * i, typed_chars=TOTAL_TERMINAL_CHARS)))
        for i in range(5)  # total scroll = 504px
    ]
    with tempfile.TemporaryDirectory() as tmp:
        pano = stitch_scroll_panorama(fast_frames, Path(tmp))
        assert pano is not None, "Fast scroll (>60% viewport/step) should still stitch cleanly"
        assert pano["direction"] == "down"
        assert abs(pano["total_scroll_px"] - 504) <= 12, f"Expected ~504px fast scroll, got {pano['total_scroll_px']}"
        assert pano["mean_corr"] >= 0.88, f"Expected high NCC on fast scroll, got {pano['mean_corr']}"

    # 2. Scrolling editor with a bright FIXED bottom status bar + burned-in subtitle overlay inside the viewport
    #    The stitched panorama must trim the fixed band rather than stamping it repeatedly every step!
    bar_frames = []
    bar_h = 34
    for i in range(7):
        frame = _rgb(_ide_frame(scroll_px=70.0 * i, typed_chars=TOTAL_TERMINAL_CHARS)).copy()
        # Paint a fixed bright magenta/yellow banner across the bottom 34px of the editor viewport (y=214..248)
        y_end = 42 + EDITOR_VIEW_H
        cv2.rectangle(frame, (112, y_end - bar_h), (630, y_end), (250, 215, 20), -1)
        cv2.putText(frame, "FIXED STATUS BAR SUBTITLE", (130, y_end - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 2)
        bar_frames.append((round(float(i), 2), frame))

    with tempfile.TemporaryDirectory() as tmp:
        pano_bar = stitch_scroll_panorama(bar_frames, Path(tmp))
        assert pano_bar is not None, "Scroll with fixed bottom status bar should still stitch"
        assert abs(pano_bar["total_scroll_px"] - 420) <= 12, f"Expected ~420px scroll, got {pano_bar['total_scroll_px']}"
        # Viewport height must have shrunk to exclude the 34px fixed yellow band
        assert pano_bar["viewport_h"] <= EDITOR_VIEW_H - bar_h + 6, (
            f"Fixed bottom status bar was NOT trimmed: viewport_h={pano_bar['viewport_h']} vs editor={EDITOR_VIEW_H}"
        )
        # Verify the stitched document body contains near-zero bright yellow status-bar pixels (no repeated stamps!)
        stitched = np.asarray(Image.open(pano_bar["path"]).convert("RGB"))
        doc = stitched[pano_bar["header_h"] :, pano_bar["gutter_w"] :]
        yellow_mask = (doc[:, :, 0] > 210) & (doc[:, :, 1] > 180) & (doc[:, :, 2] < 70)
        yellow_frac = float(np.mean(yellow_mask))
        assert yellow_frac < 0.005, f"Fixed status bar leaked into stitched panorama ({yellow_frac:.4%})"


def test_out_and_back_and_pendulum_reversals() -> None:
    """Out-and-back and pendulum paths must report exact reversals and keep S/E badges non-overlapping."""
    # 1. Out-and-back returning to exact start pixel (x=120 -> 500 -> 120)
    m5_frames = []
    for i in range(11):
        u = i / 5.0 if i <= 5 else (10 - i) / 5.0
        x = int(round(120 + 380 * u))
        canvas = np.full((H, W, 3), 245, dtype=np.uint8)
        cv2.circle(canvas, (x, 180), 20, (40, 70, 210), -1)
        m5_frames.append((round(i * 0.25, 2), canvas))
    with tempfile.TemporaryDirectory() as tmp:
        res = build_motion_composite(m5_frames, Path(tmp))
        assert res is not None and res["reliable"] is True
        assert res["reversals"] == 1, f"Expected 1 reversal on out-and-back, got {res}"
        assert "1次折返" in res["dominant_direction"], res["dominant_direction"]
        # Verify S badge (shifted up-left) is distinctly blue and E badge (shifted down-right) is distinctly red
        img = np.asarray(Image.open(res["path"]).convert("RGB"), dtype=np.float32)
        hh = int(res["header_h"])
        s_patch = img[hh + 180 - 15 : hh + 180 - 7, 120 - 15 : 120 - 7]
        e_patch = img[hh + 180 + 7 : hh + 180 + 15, 120 + 7 : 120 + 15]
        assert float(s_patch[:, :, 2].mean()) > float(s_patch[:, :, 0].mean()) + 25.0, f"S badge occluded: {s_patch.mean(axis=(0,1))}"
        assert float(e_patch[:, :, 0].mean()) > float(e_patch[:, :, 2].mean()) + 25.0, f"E badge occluded: {e_patch.mean(axis=(0,1))}"

    # 2. 1.5-period pendulum (2 reversals: left extreme T1 and right extreme T2)
    h2_frames = []
    for i in range(24):
        ang = np.pi * 3.0 * i / 23.0
        x = int(round(320 + 210 * np.cos(ang)))
        y = int(round(140 + 90 * abs(np.sin(ang))))
        canvas = np.full((H, W, 3), 245, dtype=np.uint8)
        cv2.circle(canvas, (x, y), 18, (45, 45, 45), -1)
        h2_frames.append((round(i * 0.12, 2), canvas))
    with tempfile.TemporaryDirectory() as tmp:
        res2 = build_motion_composite(h2_frames, Path(tmp))
        assert res2 is not None and res2["reliable"] is True
        assert res2["reversals"] == 2, f"Expected 2 reversals on 1.5-period pendulum, got {res2}"
        assert "2次折返" in res2["dominant_direction"], res2["dominant_direction"]


def test_multi_subject_crossing_no_identity_swap() -> None:
    """Two crossing colored balls (2-frame overlap in center) must track as 2 independent subjects without swapping."""
    frames = []
    for i in range(24):
        t = i / 23.0
        canvas = np.full((H, W, 3), 245, dtype=np.uint8)
        cv2.circle(canvas, (int(round(80 + 480 * t)), int(round(70 + 220 * t))), 18, (210, 45, 45), -1)
        cv2.circle(canvas, (int(round(560 - 480 * t)), int(round(70 + 220 * t))), 18, (45, 90, 220), -1)
        frames.append((round(i * 0.12, 2), canvas))
    with tempfile.TemporaryDirectory() as tmp:
        res = build_motion_composite(frames, Path(tmp))
        assert res is not None and res["reliable"] is True
        assert res["subject_count"] == 2, f"Expected 2 subjects, got {res}"
        assert len(res["subjects"]) == 2
        # Verify one track goes TL->BR and the other TR->BL (no identity swap at center!)
        paths = sorted((s["start_pos"][0], s["end_pos"][0]) for s in res["subjects"])
        assert paths[0][0] < 0.20 and paths[0][1] > 0.80, f"Track 1 swapped or drifted: {paths}"
        assert paths[1][0] > 0.80 and paths[1][1] < 0.20, f"Track 2 swapped or drifted: {paths}"


def test_subtitle_popup_rejected_and_no_unreliable_disk_leak() -> None:
    """A 1-frame burned-in banner/subtitle popup must NOT trigger drawing_order and must not leak a JPEG when save_unreliable=False."""
    frames = []
    for i in range(13):
        canvas = np.full((H, W, 3), 50, dtype=np.uint8)
        if i >= 2:
            # Mid-screen banner pops in all at once on frame 2 and persists
            cv2.rectangle(canvas, (120, 170), (520, 206), (240, 210, 80), -1)
            cv2.putText(canvas, "POPUP SUBTITLE BANNER TEXT", (135, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 140, 160), 2)
        frames.append((round(i * 0.25, 2), canvas))
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        res = build_motion_composite(frames, tmp_p, save_unreliable=False)
        assert res is not None
        assert res["mode"] != "drawing_order", f"1-frame banner popup wrongly triggered drawing_order: {res}"
        assert res["reliable"] is False, f"Static banner popup should be unreliable: {res}"
        assert res["path"] == ""
        assert list(tmp_p.glob("*.jpg")) == [], f"Orphan JPEG leaked when save_unreliable=False: {list(tmp_p.glob('*.jpg'))}"


def test_attention_hints_scroll_sampling_and_micro_filter() -> None:
    """Attention Hints must ignore 1s micro-scrolls and sample short real scrolls at @0.5 with padding + zoom_mode=panorama."""
    events = [
        {"type": "scroll", "start": 20.0, "end": 21.0, "dir": "down", "loc": "全屏"},  # 1s twitch -> ignored
        {"type": "scroll", "start": 100.0, "end": 103.0, "dir": "down", "loc": "全屏"},  # 3s real scroll -> @0.5
    ]
    hints = build_attention_hints(audio_anchors=[], visual_events=events, keyframes=[], total_duration=200.0)
    scroll_hints = [h for h in hints if h["kind"] == "scroll"]
    assert len(scroll_hints) == 1, f"Expected 1s micro-scroll filtered out, got {scroll_hints}"
    assert "@0.5" in scroll_hints[0]["zoom"], f"Expected @0.5 sampling for 3s scroll, got {scroll_hints[0]}"
    md = format_attention_hints_markdown(hints)
    assert 'zoom_mode="panorama"' in md, md


def test_sparse_timelapse_and_fade_in_rejected() -> None:
    """Sparse time-lapse bursts (>1.25s step or >15s span) and fade-in card transitions must be rejected."""
    # 1. Sparse @4s over 32s -> rejected immediately with zero disk output when save_unreliable=False
    sparse_frames = []
    for i in range(9):
        canvas = np.full((H, W, 3), 245, dtype=np.uint8)
        cv2.circle(canvas, (80 + i * 55, 180), 18, (40, 80, 210), -1)
        sparse_frames.append((round(i * 4.0, 2), canvas))
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        res = build_motion_composite(sparse_frames, tmp_p, save_unreliable=False)
        assert res is not None and res["reliable"] is False
        assert any("稀疏" in r for r in res["unreliable_reasons"]), res["unreliable_reasons"]
        assert res["path"] == "" and list(tmp_p.glob("*.jpg")) == []

    # 2. Card fade-in on frames 0..2 while a slider thumb moves rightward -> rejected (no bogus reversal!)
    bg_cream = np.full((H, W, 3), (242, 238, 228), dtype=np.uint8)
    fade_frames = []
    for i in range(13):
        card = bg_cream.copy()
        cv2.rectangle(card, (100, 80), (540, 280), (255, 255, 255), -1)
        cv2.rectangle(card, (100, 80), (540, 280), (200, 195, 185), 2)
        cv2.putText(card, "LOW SENSITIVITY PARAM", (130, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (40, 45, 55), 2)
        cv2.line(card, (140, 195), (500, 195), (210, 210, 210), 6)
        sx = int(round(320 + 130 * (i / 12.0)))
        cv2.line(card, (140, 195), (sx, 195), (30, 140, 120), 6)
        cv2.circle(card, (sx, 195), 11, (30, 140, 120), -1)
        alpha = min(1.0, (i + 0.5) / 3.0)  # frames 0..2 fade in smoothly
        blended = np.clip(alpha * card.astype(np.float32) + (1.0 - alpha) * bg_cream.astype(np.float32), 0, 255).astype(np.uint8)
        fade_frames.append((round(i * 0.25, 2), blended))
    with tempfile.TemporaryDirectory() as tmp:
        res_fade = build_motion_composite(fade_frames, Path(tmp), save_unreliable=False)
        assert res_fade is not None and res_fade["reliable"] is False, f"Fade-in slider should be rejected: {res_fade}"
        assert any("淡入" in r for r in res_fade["unreliable_reasons"]), res_fade["unreliable_reasons"]


def test_highres_proxy_preserves_fullres_output() -> None:
    """1280x720 clean motion and scrolling must pass the <=480px proxy pre-screen and render at full 1280px."""
    w_hd, h_hd = 1280, 720
    hd_motion = []
    for i in range(11):
        canvas = np.full((h_hd, w_hd, 3), 245, dtype=np.uint8)
        cv2.circle(canvas, (180 + i * 90, 360), 34, (40, 70, 200), -1)
        hd_motion.append((round(i * 0.25, 2), canvas))
    with tempfile.TemporaryDirectory() as tmp:
        res = build_motion_composite(hd_motion, Path(tmp), save_unreliable=False)
        assert res is not None and res["reliable"] is True, res
        assert res["dominant_direction"] == "向右", res
        with Image.open(res["path"]) as im:
            assert im.width == 1280, f"Expected full 1280px output after proxy pass, got {im.width}"

    hd_scroll = [
        (round(float(i), 2), cv2.resize(_rgb(_ide_frame(scroll_px=60.0 * i, typed_chars=TOTAL_TERMINAL_CHARS)), (w_hd, h_hd), interpolation=cv2.INTER_CUBIC))
        for i in range(8)
    ]
    with tempfile.TemporaryDirectory() as tmp:
        pano = stitch_scroll_panorama(hd_scroll, Path(tmp))
        assert pano is not None, "Expected 1280x720 scroll to pass proxy pre-screen and stitch cleanly"
        assert pano["viewport_w"] > 650, f"Expected full-res viewport after proxy pass, got {pano}"
        assert abs(pano["total_scroll_px"] - 840) <= 28, f"Expected ~840px HD scroll, got {pano['total_scroll_px']}"
        assert pano["mean_corr"] >= 0.90, pano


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

            # 3. Auto mode on terminal typing (fragmented/unreliable motion) -> auto-omits misleading composite;
            #    explicit zoom_mode="motion" still renders with low-confidence warning.
            out_typing_auto = video_reader_mcp.read_video_segment(
                vkey, start_segment=1, zoom_timestamps="00:10-00:20@1", zoom_mode="auto"
            )
            assert "运动残影图已自动省略" in out_typing_auto, out_typing_auto[:600]
            assert "运动残影轨迹图" not in out_typing_auto

            out_typing_force = video_reader_mcp.read_video_segment(
                vkey, start_segment=1, zoom_timestamps="00:10-00:20@1", zoom_mode="motion"
            )
            assert "低可信" in out_typing_force, out_typing_force[:600]

            # 4. frames mode -> raw zoom + burst only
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
    test_drawing_order_mode_and_thick_blob_rejection()
    test_reliability_gate_rejects_pan_and_fragmented_ui()
    test_scroll_panorama_fast_step_and_fixed_band_trim()
    test_out_and_back_and_pendulum_reversals()
    test_multi_subject_crossing_no_identity_swap()
    test_subtitle_popup_rejected_and_no_unreliable_disk_leak()
    test_attention_hints_scroll_sampling_and_micro_filter()
    test_sparse_timelapse_and_fade_in_rejected()
    test_highres_proxy_preserves_fullres_output()
    test_mcp_read_video_segment_zoom_modes()
    print("ALL_V1_6_MOTION_SYNTHESIS_TESTS_PASSED")
