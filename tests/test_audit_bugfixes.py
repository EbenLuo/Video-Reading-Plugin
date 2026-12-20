"""Deterministic regression suite covering all 8 production bugs uncovered by the
four-subagent dynamic-vision audit:

1. Whisper word-level timestamps preserved through split + compaction and used by audio anchors
2. Tight cyan-bordered badge auto-detection in OCR (no blind 25% top-left wipeout; consistent badge stripping)
3. Subtitle band detection rejects IDE bottom terminals & full-width editor timelines while keeping real subtitles
4. Active canvas mask rescues localized `<5%`-duration popups without leaking full-screen intro/outro chrome
5. Scroll Panorama anchor-relative chaining handles skipped blurry frames & back-scroll jitter with zero drift
6. Subject tracker uses real timestamp deltas (`dt`) instead of frame index deltas (`dk`) on VFR / uneven bursts
7. Orthogonal optical flow diagnosis runs in auto mode and detects zoom/rotation/pan/oscillation without zero-cancel
8. `cookies_from_browser` is persisted/resolved and forwarded cleanly into `extract_precision_frames`

Run:  python tests/test_audit_bugfixes.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "server"))

import motion_synthesis as ms  # noqa: E402
import ocr_index  # noqa: E402
import transcript_engine as te  # noqa: E402
import video_reader_mcp  # noqa: E402
import visual_engine as ve  # noqa: E402
import world_model as wm  # noqa: E402


def test_bug1_whisper_word_timestamps_preserved_for_anchors() -> None:
    """Uneven speech cadence (long pause before '看这里') must anchor to the real word timestamp, not char ratio."""
    words = [
        {"start": 10.0, "end": 10.6, "word": "我们先"},
        {"start": 10.6, "end": 11.2, "word": "停一下"},
        # 4-second pause before saying "看这里"!
        {"start": 15.2, "end": 15.8, "word": "看这里"},
        {"start": 15.8, "end": 16.0, "word": "公式"},
    ]
    sub = te.split_long_asr_segment(10.0, 16.0, "我们先停一下看这里公式", words=words)
    assert len(sub) == 1 and sub[0].get("words"), f"Expected words preserved on short segment: {sub}"
    compacted = te.deduplicate_and_compact_cues(sub)
    assert compacted[0].get("words"), f"Expected words preserved after compaction: {compacted}"

    anchors = te.detect_audio_anchors(compacted, total_duration=20.0)
    deictic = [a for a in anchors if a["type"] == "deictic"]
    assert deictic, f"Expected deictic anchor: {anchors}"
    # Linear char interpolation would yield ~10.0 + (6/11)*6 = 13.27s (off by ~2s!); word timestamp gives 15.2s!
    assert abs(deictic[0]["t"] - 15.2) <= 0.15, f"Expected exact word timing ~15.2s, got {deictic[0]['t']}"

    # Also verify long-segment splitting AND consecutive cue merging keep word timings intact
    long_words = [
        {"start": 0.0, "end": 1.0, "word": "First"},
        {"start": 1.0, "end": 2.0, "word": " we"},
        {"start": 2.0, "end": 3.0, "word": " wait."},
        {"start": 3.2, "end": 4.0, "word": " Now"},
        {"start": 7.5, "end": 8.0, "word": " oops"},
        {"start": 8.0, "end": 8.5, "word": " wrong"},
    ]
    split_cues = te.split_long_asr_segment(0.0, 8.5, "First we wait. Now oops wrong", words=long_words, max_sec=4.0)
    assert len(split_cues) >= 2 and all(c.get("words") for c in split_cues), split_cues
    anchors2 = te.detect_audio_anchors(te.deduplicate_and_compact_cues(split_cues), total_duration=10.0)
    corr = [a for a in anchors2 if a["type"] == "correction"]
    assert corr and abs(corr[0]["t"] - 7.5) <= 0.15, f"Expected exact 'oops' timing ~7.5s, got {corr}"


def test_bug2_ocr_tight_badge_mask_preserves_top_left_ui() -> None:
    """Tight badge detection must mask ONLY the `#01 [00:02]` pill, leaving adjacent IDE tabs & unbadged frames intact."""
    h, w = 720, 1280
    # 1. Clean frame with bright text in top-left (x=200..310, y=15..45) — previously wiped out by 25% (=320px) mask!
    rgb = np.full((h, w, 3), 245, dtype=np.uint8)
    cv2.putText(rgb, "main.py", (195, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)
    badged_pil = ve._annotate_frame_pil(rgb, "#01  [00:02]")

    with tempfile.TemporaryDirectory() as tmp:
        badged_path = Path(tmp) / "kf_001.jpg"
        unbadged_path = Path(tmp) / "clean.jpg"
        badged_pil.save(badged_path, format="JPEG", quality=88)
        cv2.imwrite(str(unbadged_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        loaded_badged = ocr_index._load_image_without_badge(str(badged_path))
        assert loaded_badged is not None
        # Badge pill interior around (40, 25) MUST be erased (bright background, not dark navy)
        assert float(loaded_badged[25, 40].mean()) > 180.0, "Synthetic badge was not masked!"
        # Adjacent IDE tab text at x=195..310, y=15..45 MUST survive intact (contains dark ink pixels!)
        tab_patch = loaded_badged[14:44, 192:312]
        assert int(np.count_nonzero(tab_patch.mean(axis=2) < 100)) >= 40, "Top-left IDE tab text was wrongly erased!"

        # Unbadged frame must NOT be modified at all
        loaded_clean = ocr_index._load_image_without_badge(str(unbadged_path))
        assert loaded_clean is not None
        assert int(np.count_nonzero(loaded_clean[14:44, 192:312].mean(axis=2) < 100)) >= 40

        # Belt-and-suspenders text filter strips synthetic badge prefix while keeping real text
        assert ocr_index._strip_synthetic_badge_text("#01 [00:02] main.py") == "main.py"
        assert ocr_index._strip_synthetic_badge_text("Error: line 42") == "Error: line 42"


def test_bug3_subtitle_band_rejects_ide_terminal_keeps_real_subtitles() -> None:
    """IDE bottom terminal (left-aligned / tall) and full-width timeline must NOT trigger subtitle amputation."""
    n = 40
    # Case A: Real burned-in bottom-center subtitles (tiles 13, 14 flicker; corners 12, 15 quiet; narrow bottom strip)
    tiles_sub = []
    frames_sub = []
    for i in range(n):
        row = [0.5] * 16
        row[13] = 18.0 if i % 2 == 0 else 14.0
        row[14] = 17.5 if i % 2 == 0 else 13.5
        row[12] = 1.0
        row[15] = 0.8
        tiles_sub.append(row)
        img = np.full((72, 128), 40, dtype=np.uint8)
        img[60:69, 36:92] = 220 if i % 2 == 0 else 50  # narrow centered subtitle strip (y=83%..96%)
        frames_sub.append(img)
    assert ve._detect_subtitle_band(tiles_sub, small_frames=frames_sub) is True

    # Case B: Top-code / Bottom-terminal IDE (left-aligned terminal spans tiles 12, 13, 14 and y=62%..98%)
    tiles_term = []
    frames_term = []
    for i in range(n):
        row = [1.0] * 16
        row[12] = 22.0  # left-aligned terminal prompts & logs
        row[13] = 20.0
        row[14] = 18.0
        row[15] = 4.0
        tiles_term.append(row)
        img = np.full((72, 128), 25, dtype=np.uint8)
        img[45:71, 2:105] = 190 if i % 2 == 0 else 45  # tall bottom terminal (y=62%..99%)
        frames_term.append(img)
    assert ve._detect_subtitle_band(tiles_term, small_frames=frames_term) is False, "IDE terminal misclassified as subtitles!"

    # Case C: Full-width bottom video editor timeline (all 4 bottom tiles 12..15 active)
    tiles_tl = []
    for i in range(n):
        row = [1.5] * 16
        row[12] = 16.0
        row[13] = 18.0
        row[14] = 18.0
        row[15] = 16.0
        tiles_tl.append(row)
    assert ve._detect_subtitle_band(tiles_tl) is False, "Editor timeline misclassified as subtitles!"


def test_bug4_active_canvas_rescues_short_popup_ignores_intro() -> None:
    """A 15s (<1%) localized popup in a 1000s video must be active, while static chrome & a 10s global intro stay masked."""
    n = 1000
    stack = np.full((n, 72, 128), 30, dtype=np.uint8)
    # Main dynamic pane on left half
    for i in range(n):
        stack[i, 10:60, 8:64] = (i * 17) % 210
    # 8s full-screen white intro card (global!)
    stack[:8] = 240
    # 10s (1.0% duration < 5%) localized error/diagram popup in static right panel!
    stack[500:510, 20:52, 82:120] = 220

    mask = wm.compute_active_canvas_mask(stack)
    assert bool(mask[35, 100]) is True, "Localized 1% duration popup was blinded by active_canvas_mask!"
    assert bool(mask[2, 100]) is False, "Static top toolbar chrome leaked due to global intro!"
    assert bool(mask[68, 100]) is False, "Static bottom toolbar chrome leaked due to global intro!"


def test_bug5_scroll_panorama_resists_blurry_frame_and_backscroll() -> None:
    """Skipped blurry frames and minor back-scroll jitter must produce exact document height with zero drift."""
    rng = np.random.default_rng(7)
    doc_h, doc_w = 1200, 480
    vh = 300
    # Textured code-like tall document with distinct horizontal lines + unique patterns per row
    doc = np.full((doc_h, doc_w, 3), 245, dtype=np.uint8)
    for line_idx in range(36):
        y = 20 + line_idx * 32
        cv2.putText(doc, f"def func_{line_idx:02d}(x): return x + {line_idx * 7}", (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 35, 60), 1)
        x_bar = 350 + (line_idx * 23) % 90
        cv2.rectangle(doc, (x_bar, y - 14), (x_bar + 28, y), (60, 120, 180), -1)

    # Case A: Middle frame k=2 is completely corrupted/blurred; true scroll 0->1 (+90), 1->3 (+150), 3->4 (+90) => total +330px!
    ys_a = [0, 90, 165, 240, 330]
    frames_a = []
    for k, y0 in enumerate(ys_a):
        crop = doc[y0 : y0 + vh].copy()
        if k == 2:
            # Heavily smeared/corrupted transition frame that fails template correlation
            crop = rng.integers(0, 255, size=crop.shape, dtype=np.uint8)
        frames_a.append({"timestamp": float(k) * 0.5, "rgb": crop})

    with tempfile.TemporaryDirectory() as tmp:
        res_a = ms.stitch_scroll_panorama(frames_a, Path(tmp), min_valid_steps=2)
        assert res_a is not None, "Panorama failed when one intermediate frame was blurred!"
        # True total scroll is 330px; old bug gave 90 + 90 = 180px (missing 150px!)
        assert abs(res_a["total_scroll_px"] - 330) <= 6, f"Expected ~330px scroll, got {res_a['total_scroll_px']}px"

        # Case B: Back-scroll jitter: 0->1 (+100), 1->2 (-50 back up), 2->3 (+130 down => net 180), 3->4 (+100 => net 280)!
        ys_b = [0, 100, 50, 180, 280]
        frames_b = [{"timestamp": float(k) * 0.5, "rgb": doc[y0 : y0 + vh].copy()} for k, y0 in enumerate(ys_b)]
        res_b = ms.stitch_scroll_panorama(frames_b, Path(tmp), min_valid_steps=2)
        assert res_b is not None, "Panorama failed on minor back-scroll jitter!"
        # True total scroll is 280px; old bug summed 100 + 130 + 100 = 330px (50px duplicate!)
        assert abs(res_b["total_scroll_px"] - 280) <= 6, f"Expected ~280px scroll (zero dup), got {res_b['total_scroll_px']}px"


def test_bug6_subject_tracks_use_real_timestamps_for_vfr() -> None:
    """Constant physical velocity sampled with irregular VFR timestamps must yield constant speed ('匀速'), not '加速'."""
    # Object moves right at strictly constant physical velocity v = 0.20 screen-widths/sec
    ts = [0.0, 0.10, 0.20, 0.30, 0.60, 0.90, 1.20]
    w, h = 640, 360
    frame_comps = []
    for t in ts:
        cx_px = (0.10 + 0.20 * t) * w
        cy_px = 0.50 * h
        frame_comps.append([(400, cx_px, cy_px, np.array([220.0, 40.0, 40.0], dtype=np.float32))])

    # Without timestamps (old index-based bug): steps are [0.02, 0.02, 0.02, 0.06, 0.06, 0.06] -> falsely "先慢后快（加速）"
    old_valid, _ = ms._build_subject_tracks(frame_comps, w=w, h=h, m=len(ts), timestamps=None)
    assert "加速" in ms._pacing_label_zh(old_valid[0]["speeds"]), ms._pacing_label_zh(old_valid[0]["speeds"])

    # With real timestamps: physical speed is 0.20/s at every step -> accurately "匀速"!
    new_valid, _ = ms._build_subject_tracks(frame_comps, w=w, h=h, m=len(ts), timestamps=ts)
    assert new_valid and ms._pacing_label_zh(new_valid[0]["speeds"]) == "匀速", new_valid


def test_bug7_optical_flow_diagnoses_zoom_and_oscillation_in_auto_mode() -> None:
    """Auto mode must diagnose global zoom/pan/oscillation via optical flow instead of dead code or zero-cancel."""
    h, w = 360, 640
    # Rich textured base scene so optical flow has clean gradients everywhere
    rng = np.random.default_rng(42)
    base = np.zeros((h, w, 3), dtype=np.uint8)
    for _ in range(120):
        cx, cy = int(rng.integers(20, w - 20)), int(rng.integers(20, h - 20))
        rad = int(rng.integers(8, 28))
        col = tuple(int(c) for c in rng.integers(50, 240, size=3))
        cv2.circle(base, (cx, cy), rad, col, -1)

    # Case A: Smooth camera Zoom In (radial divergence — median translation is ~0, previously invisible!)
    zoom_frames = []
    for k in range(6):
        scale = 1.0 + 0.06 * k
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale)
        warped = cv2.warpAffine(base, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        zoom_frames.append({"timestamp": k * 0.25, "rgb": warped})

    with tempfile.TemporaryDirectory() as tmp:
        res_zoom = ms.build_motion_composite(zoom_frames, Path(tmp), save_unreliable=False)
        assert res_zoom is not None and res_zoom["reliable"] is False
        assert "Zoom In" in res_zoom.get("camera_motion", "") or "拉近" in res_zoom.get("camera_motion", ""), res_zoom
        assert any("光流诊断" in r for r in res_zoom["unreliable_reasons"]), res_zoom

        # Case B: Oscillating left-right camera shake (net sum cancels to 0, must detect oscillation, NOT blank!)
        shifts = [0, 24, 48, 24, 0, -24]
        osc_frames = []
        for k, sx in enumerate(shifts):
            M = np.float32([[1, 0, sx], [0, 1, 0]])
            warped = cv2.warpAffine(base, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            osc_frames.append({"timestamp": k * 0.25, "rgb": warped})
        res_osc = ms.build_motion_composite(osc_frames, Path(tmp), save_unreliable=True)
        assert res_osc is not None and res_osc["reliable"] is False
        assert res_osc.get("camera_motion"), f"Expected non-empty camera_motion on oscillating pan: {res_osc}"
        assert Path(res_osc["path"]).is_file(), "Explicit zoom_mode='motion' should render flow arrows image"


def test_bug8_read_video_segment_forwards_cookies_from_browser() -> None:
    """read_video_segment must forward explicit, session-saved, or config.json `cookies_from_browser` into zoom."""
    orig_data_dir = video_reader_mcp.DATA_DIR
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        video_reader_mcp.DATA_DIR = tmp_path
        vkey = "bilibili_BV1cookie88_p1"
        sdir = tmp_path / "cache" / vkey
        sdir.mkdir(parents=True, exist_ok=True)
        sess = {
            "schema_version": "1.8",
            "video_key": vkey,
            "cookies_from_browser": "firefox",
            "target": {
                "platform": "bilibili",
                "canonical_url": "https://www.bilibili.com/video/BV1cookie88/?p=1",
                "video_id": "BV1cookie88",
                "part": 1,
            },
            "metadata": {"title": "Cookie Auth Test", "duration_sec": 60.0},
            "cues": [{"start": 1.0, "end": 5.0, "text": "hello"}],
            "segments": [
                {
                    "segment_index": 1,
                    "title": "Seg 1",
                    "start_time": 0.0,
                    "end_time": 60.0,
                    "start_label": "00:00",
                    "end_label": "01:00",
                    "deep_link": "https://www.bilibili.com/video/BV1cookie88/?p=1&t=0",
                    "transcript": "[00:01] hello",
                    "keyframes": [],
                }
            ],
        }
        (sdir / "session.json").write_text(json.dumps(sess, ensure_ascii=False), encoding="utf-8")

        captured: list[str] = []

        def fake_extract(*args, **kwargs):
            captured.append(str(kwargs.get("cookies_from_browser", "")))
            return [], "mock_stop"

        try:
            with patch.object(video_reader_mcp, "extract_precision_frames", side_effect=fake_extract):
                # 1. Inherits session's saved cookies_from_browser="firefox"
                video_reader_mcp.read_video_segment(vkey, start_segment=1, zoom_timestamps="00:10")
                assert captured[-1] == "firefox", f"Expected session browser 'firefox', got {captured[-1]!r}"

                # 2. Explicit parameter overrides session value
                video_reader_mcp.read_video_segment(
                    vkey, start_segment=1, zoom_timestamps="00:10", cookies_from_browser="edge"
                )
                assert captured[-1] == "edge", f"Expected override 'edge', got {captured[-1]!r}"
        finally:
            video_reader_mcp.DATA_DIR = orig_data_dir


if __name__ == "__main__":
    test_bug1_whisper_word_timestamps_preserved_for_anchors()
    test_bug2_ocr_tight_badge_mask_preserves_top_left_ui()
    test_bug3_subtitle_band_rejects_ide_terminal_keeps_real_subtitles()
    test_bug4_active_canvas_rescues_short_popup_ignores_intro()
    test_bug5_scroll_panorama_resists_blurry_frame_and_backscroll()
    test_bug6_subject_tracks_use_real_timestamps_for_vfr()
    test_bug7_optical_flow_diagnoses_zoom_and_oscillation_in_auto_mode()
    test_bug8_read_video_segment_forwards_cookies_from_browser()
    print("ALL_8_AUDIT_BUGFIX_TESTS_PASSED")
