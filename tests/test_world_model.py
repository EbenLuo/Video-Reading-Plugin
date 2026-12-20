"""Deterministic, non-circular verification suite for v1.7 Screen World Model:
- Path-monotonic progressive PPT/whiteboard final-state promotion & redundant subset collapse + backfill
- Soft slide cut (same background) & erasure/correction protection (zero false collapse)
- Active-canvas chrome masking separating thin-line boards inside static software UI
- End-to-end MCP `prepare_full_video` & interleaved `read_video_segment` Screen World Model output

Run:  python tests/test_world_model.py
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

from utils import resolve_video_target  # noqa: E402
from visual_engine import _annotate_frame_pil, extract_smart_keyframes, scan_visual_timeline  # noqa: E402
from world_model import (  # noqa: E402
    build_screen_world_model,
    compute_active_canvas_mask,
    format_world_model_markdown,
    refine_progressive_keyframes,
)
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


def _ppt_slide1(stage: int) -> np.ndarray:
    """Cream-bg progressive slide 1: stage 0=title, 1=+bullet1, 2=+bullet2, 3=+bullet3+box."""
    img = np.full((H, W, 3), (235, 242, 246), dtype=np.uint8)
    cv2.putText(img, "Slide 1: Hybrid Retrieval", (36, 54), FONT, 0.95, (25, 35, 50), 2)
    cv2.line(img, (36, 70), (600, 70), (60, 120, 160), 2)
    if stage >= 1:
        cv2.rectangle(img, (40, 92), (590, 142), (255, 255, 255), -1)
        cv2.rectangle(img, (40, 92), (590, 142), (70, 110, 150), 2)
        cv2.putText(img, "1. Dense Embedding captures semantics", (54, 124), FONT, 0.65, (30, 30, 30), 2)
    if stage >= 2:
        cv2.rectangle(img, (40, 160), (590, 210), (255, 255, 255), -1)
        cv2.rectangle(img, (40, 160), (590, 210), (70, 110, 150), 2)
        cv2.putText(img, "2. BM25 matches exact error codes", (54, 192), FONT, 0.65, (30, 30, 30), 2)
    if stage >= 3:
        cv2.rectangle(img, (40, 230), (590, 315), (30, 75, 95), -1)
        cv2.putText(img, "3. RRF fuses ranks without score scaling", (54, 280), FONT, 0.65, (245, 245, 245), 2)
    return img


def _ppt_slide2(stage: int) -> np.ndarray:
    """Cream-bg progressive slide 2 (same cream bg -> soft cut from slide 1!)."""
    img = np.full((H, W, 3), (235, 242, 246), dtype=np.uint8)
    cv2.putText(img, "Slide 2: Architecture Pipeline", (36, 54), FONT, 0.9, (45, 30, 80), 2)
    if stage >= 1:
        cv2.rectangle(img, (40, 110), (190, 220), (180, 215, 250), -1)
        cv2.rectangle(img, (40, 110), (190, 220), (40, 70, 140), 2)
        cv2.putText(img, "Query", (75, 172), FONT, 0.7, (20, 20, 20), 2)
    if stage >= 2:
        cv2.arrowedLine(img, (195, 165), (245, 165), (40, 40, 40), 3)
        cv2.rectangle(img, (250, 110), (400, 220), (180, 240, 200), -1)
        cv2.rectangle(img, (250, 110), (400, 220), (30, 110, 60), 2)
        cv2.putText(img, "RRF", (295, 172), FONT, 0.7, (20, 20, 20), 2)
    if stage >= 3:
        cv2.arrowedLine(img, (405, 165), (455, 165), (40, 40, 40), 3)
        cv2.rectangle(img, (460, 110), (605, 220), (245, 205, 175), -1)
        cv2.rectangle(img, (460, 110), (605, 220), (150, 70, 20), 2)
        cv2.putText(img, "Rerank", (485, 172), FONT, 0.7, (20, 20, 20), 2)
        cv2.rectangle(img, (60, 255), (580, 320), (45, 45, 65), -1)
        cv2.putText(img, "Final Context -> Top 5 Chunks", (130, 296), FONT, 0.7, (240, 240, 240), 2)
    return img


def _dark_code_slide() -> np.ndarray:
    img = np.full((H, W, 3), (30, 28, 26), dtype=np.uint8)
    lines = [
        "def rrf_fuse(rankings, k=60):",
        "    scores = defaultdict(float)",
        "    for ranked in rankings:",
        "        for rank, doc_id in enumerate(ranked, 1):",
        "            scores[doc_id] += 1.0 / (k + rank)",
        "    return sorted(scores.items(), key=lambda x: -x[1])",
    ]
    for i, ln in enumerate(lines):
        cv2.putText(img, ln, (28, 65 + i * 44), FONT, 0.56, (180, 235, 190), 2)
    return img


def test_progressive_ppt_snaps_and_builds_world_model() -> None:
    """Progressive slides must snap/collapse to their completed final states, cluster revisits, and output a clean deck."""
    def frame_at(t: float) -> np.ndarray:
        if t < 16.0:
            # Slide 1 progressive build: 0..4 (0), 4..8 (1), 8..12 (2), 12..16 (3 final!)
            return _ppt_slide1(min(3, int(t // 4.0)))
        if t < 32.0:
            # Slide 2 progressive build: 16..20 (0), 20..24 (1), 24..28 (2), 28..32 (3 final!)
            return _ppt_slide2(min(3, int((t - 16.0) // 4.0)))
        if t < 46.0:
            return _dark_code_slide()
        # 46..56s: exact revisit back to completed Slide 1!
        return _ppt_slide1(3)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        vid = tmp_p / "ppt_prog.mp4"
        _write_video(vid, frame_at, duration_sec=56.0, fps=4.0)
        target = resolve_video_target("https://www.youtube.com/watch?v=worldv1700")
        vis = extract_smart_keyframes(
            target,
            video_path=vid,
            visual_dir=tmp_p / "visuals",
            total_duration=56.0,
            max_keyframes=8,
        )
        kfs = vis["keyframes"]
        wm = vis["screen_world_model"]
        assert kfs and wm, "Expected keyframes and screen_world_model"
        # Slide 1 final state (12..15.5s) and Slide 2 final state (28..31.5s) must BOTH be captured!
        kf_ts = [float(k["timestamp"]) for k in kfs]
        assert any(11.5 <= t <= 16.0 for t in kf_ts), f"Missed Slide 1 final state: {kf_ts}"
        assert any(27.5 <= t <= 32.0 for t in kf_ts), f"Missed Slide 2 final state: {kf_ts}"
        assert any(32.0 <= t <= 45.5 for t in kf_ts), f"Missed Code slide: {kf_ts}"

        # At least one slide must have progressive_from detected (snapped or collapsed from partial build!)
        prog_kfs = [k for k in kfs if k.get("progressive_from") is not None]
        assert len(prog_kfs) >= 1, f"Expected progressive_from metadata on built slide(s), got {kfs}"

        # World model must cluster into compact states (<= 5 states for 3 unique slides) & detect Slide 1 revisit!
        states = wm["states"]
        assert 2 <= len(states) <= 5, f"Expected 2..5 clustered states for 3 slides, got {len(states)}: {states}"
        revisit_transitions = [tr for tr in wm["transitions"] if tr.get("is_revisit")]
        assert len(revisit_transitions) >= 1, f"Expected revisit transition back to Slide 1: {wm['transitions']}"
        assert wm["clean_deck_indices"], "Expected non-empty clean_deck_indices"

        # Invariants: progressive_span strictly increasing (start < end), zero consecutive self-transitions
        for st in states:
            if st.get("progressive_span"):
                assert st["progressive_span"][0] < st["progressive_span"][1], f"Backwards progressive_span: {st}"
        for a, b in zip(wm["transitions"], wm["transitions"][1:]):
            assert a["state_id"] != b["state_id"], f"Redundant self-transition: {a} -> {b}"

        md = format_world_model_markdown(wm, kfs)
        assert "屏幕世界模型" in md and "状态切换脉络" in md and "洁净终态页集" in md, md


def test_soft_cut_and_correction_never_falsely_collapsed() -> None:
    """A same-background soft slide cut and a spoken-correction erasure must NEVER be merged as progressive builds."""
    def frame_at(t: float) -> np.ndarray:
        img = np.full((H, W, 3), 240, dtype=np.uint8)
        if t < 8.0:
            # Slide A: top-left block only
            cv2.rectangle(img, (40, 40), (260, 140), (40, 60, 180), -1)
            cv2.putText(img, "WRONG FORMULA", (55, 98), FONT, 0.65, (255, 255, 255), 2)
        else:
            # Soft cut on the EXACT same white background: top-left vanished, larger bottom-right block appeared!
            cv2.rectangle(img, (220, 150), (600, 320), (30, 120, 60), -1)
            cv2.putText(img, "NEW SLIDE CONTENT", (245, 240), FONT, 0.8, (255, 255, 255), 2)
        return img

    with tempfile.TemporaryDirectory() as tmp:
        vid = Path(tmp) / "soft_cut.mp4"
        _write_video(vid, frame_at, duration_sec=16.0, fps=4.0)
        scan = scan_visual_timeline(vid, total_duration=16.0)
        # Force two picks: t=3s (Slide A) and t=12s (Slide B)
        ts = scan["timeline"]["t"]
        i_a = min(range(len(ts)), key=lambda i: abs(ts[i] - 3.0))
        i_b = min(range(len(ts)), key=lambda i: abs(ts[i] - 12.0))
        picks = [
            {"timeline_index": i_a, "timestamp": ts[i_a], "reason": "coverage", "surprise": 0.8},
            {"timeline_index": i_b, "timestamp": ts[i_b], "reason": "coverage", "surprise": 0.8},
        ]
        refined, ctx = refine_progressive_keyframes(picks, scan_result=scan, audio_anchors=[])
        assert ctx["snapped_count"] == 0 and ctx["collapsed_count"] == 0, f"Soft cut wrongly collapsed: {ctx}, {refined}"
        assert len(refined) == 2 and refined[0]["timestamp"] < 8.0 and refined[1]["timestamp"] >= 8.0


def test_active_canvas_separates_thin_line_boards_inside_static_ui() -> None:
    """Static software toolbars covering >60% of the frame must NOT merge distinct thin-line whiteboard drawings."""
    def _software_frame(board_kind: int) -> np.ndarray:
        # Heavy static dark-gray UI chrome on top, left, right, bottom (~65% of frame!)
        img = np.full((H, W, 3), 55, dtype=np.uint8)
        for y in range(24, H, 26):
            cv2.rectangle(img, (8, y), (130, y + 16), (95, 95, 95), 1)
            cv2.rectangle(img, (510, y), (632, y + 16), (95, 95, 95), 1)
        # Central white drawing canvas (only ~35% of screen area)
        cv2.rectangle(img, (145, 45), (495, 315), (250, 250, 250), -1)
        if board_kind == 1:
            # Thin red horizontal pose-to-pose timeline
            cv2.line(img, (170, 120), (470, 120), (40, 40, 210), 2)
            for x in (185, 260, 340, 440):
                cv2.line(img, (x, 90), (x, 150), (40, 40, 210), 2)
        else:
            # Thin blue vertical character jump curve in lower half of canvas
            cv2.circle(img, (320, 235), 48, (210, 60, 30), 2)
            cv2.line(img, (210, 290), (430, 210), (210, 60, 30), 2)
        return img

    with tempfile.TemporaryDirectory() as tmp:
        vid = Path(tmp) / "krita_boards.mp4"
        _write_video(vid, lambda t: _software_frame(1 if t < 10.0 else 2), duration_sec=20.0, fps=4.0)
        scan = scan_visual_timeline(vid, total_duration=20.0)
        ts = scan["timeline"]["t"]
        i1 = min(range(len(ts)), key=lambda i: abs(ts[i] - 4.0))
        i2 = min(range(len(ts)), key=lambda i: abs(ts[i] - 15.0))
        picks = [
            {"timeline_index": i1, "timestamp": ts[i1], "reason": "opening", "surprise": 1.0},
            {"timeline_index": i2, "timestamp": ts[i2], "reason": "local_change", "surprise": 0.9},
        ]
        refined, ctx = refine_progressive_keyframes(picks, scan_result=scan)
        active = ctx["active"]
        # Active canvas must exclude static toolbars (should be well under 50% of screen!)
        assert float(np.mean(active)) < 0.50, f"Active canvas failed to exclude static UI chrome: {np.mean(active):.2%}"
        kfs = [
            {"index": 1, "timestamp": ts[i1], "timestamp_label": "00:04", "reason": "opening"},
            {"index": 2, "timestamp": ts[i2], "timestamp_label": "00:15", "reason": "local_change"},
        ]
        wm = build_screen_world_model(scan, keyframes=kfs, picks=refined, world_ctx=ctx)
        assert len(wm["states"]) == 2, f"Two distinct thin-line boards wrongly merged into 1 state: {wm['states']}"
        assert kfs[0]["state_id"] != kfs[1]["state_id"]


def test_mcp_prepare_and_interleaved_world_model() -> None:
    """End-to-end MCP test: prepare_full_video renders Screen World Model and interleaved segments show state/progressive tags."""
    orig_data_dir = video_reader_mcp.DATA_DIR
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        video_reader_mcp.DATA_DIR = tmp_path
        vkey = "youtube_worldv17mcp"
        sdir = tmp_path / "cache" / vkey
        (sdir / "media").mkdir(parents=True, exist_ok=True)

        def frame_at(t: float) -> np.ndarray:
            if t < 16.0:
                return _ppt_slide1(min(3, int(t // 4.0)))
            return _dark_code_slide()

        _write_video(sdir / "media" / "video_720p.mp4", frame_at, duration_sec=28.0, fps=4.0)
        # Seed a v1.5 cached session so prepare_full_video seamlessly upgrades ONLY visuals to v1.7 offline!
        seed_sess = {
            "schema_version": "1.5",
            "video_key": vkey,
            "target": {
                "platform": "youtube",
                "canonical_url": "https://www.youtube.com/watch?v=worldv17mcp",
                "video_id": "worldv17mcp",
                "part": 1,
            },
            "metadata": {
                "title": "World Model v1.7 Test",
                "canonical_url": "https://www.youtube.com/watch?v=worldv17mcp",
                "duration": "00:28",
                "duration_sec": 28.0,
                "author": "Tester",
            },
            "transcript_source": "synthetic",
            "transcript_language": "zh",
            "cue_count": 2,
            "total_chars": 40,
            "raw_text_chars": 40,
            "cues": [
                {"start": 1.0, "end": 14.0, "text": "我们先逐步展开混合检索的三条原则"},
                {"start": 17.0, "end": 26.0, "text": "接下来看 RRF 融合代码实现"},
            ],
            "keyframes": [],
            "storyboards": [],
            "segments": [],
        }
        (sdir / "session.json").write_text(json.dumps(seed_sess, ensure_ascii=False), encoding="utf-8")

        try:
            prep = video_reader_mcp.prepare_full_video(
                "https://www.youtube.com/watch?v=worldv17mcp",
                include_visuals=True,
                max_keyframes=6,
            )
            assert "屏幕世界模型（Screen States & Clean Final-State Deck）" in prep, prep[:800]
            assert "洁净终态页集" in prep
            assert "渐进终态" in prep and "S1" in prep, prep
            saved = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
            assert saved["schema_version"] in ("1.8", "2.0")
            assert saved.get("screen_world_model", {}).get("states")

            seg_out = video_reader_mcp.read_video_segment(vkey, start_segment=1, layout="interleaved")
            assert "S1" in seg_out, seg_out
            assert "渐进终态" in seg_out, seg_out
        finally:
            video_reader_mcp.DATA_DIR = orig_data_dir


def test_dense_canvas_lossless_overlay_snaps_forward() -> None:
    """Adding a final text/label block (~5%-10% edges, 0 removed) onto an already-dense diagram MUST snap forward."""
    def _dense_diagram(with_final_label: bool) -> np.ndarray:
        img = np.full((H, W, 3), 245, dtype=np.uint8)
        # Dense anatomical-like grid of lines & shapes on the left/center
        for r in range(6):
            y = 35 + r * 48
            cv2.rectangle(img, (24, y), (390, y + 32), (190, 210, 230), -1)
            cv2.rectangle(img, (24, y), (390, y + 32), (45, 65, 95), 2)
            cv2.putText(img, f"Anatomy Layer {r + 1}: Muscle & Tendon", (36, y + 23), FONT, 0.52, (25, 25, 35), 2)
        if with_final_label:
            # Final compact label box added on the right (~5%-9% of existing edge mass, 0 erased!)
            cv2.rectangle(img, (420, 120), (618, 235), (255, 252, 230), -1)
            cv2.rectangle(img, (420, 120), (618, 235), (20, 90, 140), 2)
            cv2.putText(img, "KEY RULE 03", (436, 162), FONT, 0.65, (20, 50, 90), 2)
            cv2.putText(img, "Missing -> 0", (436, 206), FONT, 0.62, (30, 30, 30), 2)
        return img

    with tempfile.TemporaryDirectory() as tmp:
        vid = Path(tmp) / "dense_overlay.mp4"
        _write_video(vid, lambda t: _dense_diagram(t >= 7.0), duration_sec=14.0, fps=4.0)
        scan = scan_visual_timeline(vid, total_duration=14.0)
        ts = scan["timeline"]["t"]
        i_early = min(range(len(ts)), key=lambda i: abs(ts[i] - 3.0))
        picks = [
            {"timeline_index": i_early, "timestamp": ts[i_early], "reason": "coverage", "surprise": 0.7},
            {"timeline_index": len(ts) - 1, "timestamp": ts[-1], "reason": "opening", "surprise": 0.2},
        ]
        # Remove the trailing dummy pick after checking snap by putting a distant second pick or testing single-span
        # Better: make video 20s and put second pick at 18s after a cut at 15s
        _write_video(
            vid,
            lambda t: _dark_code_slide() if t >= 15.0 else _dense_diagram(t >= 7.0),
            duration_sec=20.0,
            fps=4.0,
        )
        scan = scan_visual_timeline(vid, total_duration=20.0)
        ts = scan["timeline"]["t"]
        i_early = min(range(len(ts)), key=lambda i: abs(ts[i] - 3.0))
        i_late = min(range(len(ts)), key=lambda i: abs(ts[i] - 18.0))
        picks = [
            {"timeline_index": i_early, "timestamp": ts[i_early], "reason": "coverage", "surprise": 0.7},
            {"timeline_index": i_late, "timestamp": ts[i_late], "reason": "coverage", "surprise": 0.7},
        ]
        refined, ctx = refine_progressive_keyframes(picks, scan_result=scan)
        assert ctx["snapped_count"] == 1, f"Expected dense lossless overlay snap, got ctx={ctx}, refined={refined}"
        assert 7.0 <= refined[0]["timestamp"] <= 14.5, f"Snapped to wrong timestamp: {refined[0]}"


def test_panel_occlusion_never_collapses_earlier_keyframe() -> None:
    """Opening a new IDE/console panel that occludes ~10% of existing nodes must NOT collapse/delete the earlier frame."""
    def _ide_frame(console_open: bool) -> np.ndarray:
        img = np.full((H, W, 3), 42, dtype=np.uint8)
        # Existing node graph across left, center, and right
        for idx, x in enumerate((40, 210, 400)):
            cv2.rectangle(img, (x, 55), (x + 150, 280), (70, 82, 96), -1)
            cv2.rectangle(img, (x, 55), (x + 150, 280), (195, 205, 215), 2)
            cv2.putText(img, f"NODE {idx + 1}", (x + 22, 110), FONT, 0.7, (240, 240, 240), 2)
            cv2.putText(img, "Output", (x + 26, 210), FONT, 0.65, (210, 235, 190), 2)
        if console_open:
            # Right console panel opens ON TOP of NODE 3 (occluding NODE 3 while adding lots of console text!)
            cv2.rectangle(img, (380, 35), (628, 335), (22, 26, 34), -1)
            cv2.rectangle(img, (380, 35), (628, 335), (120, 180, 240), 2)
            for ln in range(8):
                cv2.putText(img, f">>> bpy.data.obj[{ln}]", (392, 70 + ln * 32), FONT, 0.5, (150, 225, 255), 1)
        return img

    with tempfile.TemporaryDirectory() as tmp:
        vid = Path(tmp) / "ide_panel.mp4"
        _write_video(vid, lambda t: _ide_frame(t >= 8.0), duration_sec=16.0, fps=4.0)
        scan = scan_visual_timeline(vid, total_duration=16.0)
        ts = scan["timeline"]["t"]
        i1 = min(range(len(ts)), key=lambda i: abs(ts[i] - 4.0))
        i2 = min(range(len(ts)), key=lambda i: abs(ts[i] - 12.0))
        picks = [
            {"timeline_index": i1, "timestamp": ts[i1], "reason": "coverage", "surprise": 0.8},
            {"timeline_index": i2, "timestamp": ts[i2], "reason": "coverage", "surprise": 0.8},
        ]
        refined, ctx = refine_progressive_keyframes(picks, scan_result=scan)
        assert ctx["collapsed_count"] == 0, f"Occluding console panel falsely collapsed unoccluded frame: {ctx}, {refined}"
        assert any(t < 8.0 for t in [p["timestamp"] for p in refined]), f"Earlier unoccluded frame lost: {refined}"


def test_distinct_same_template_slides_never_chain_merge() -> None:
    """Distinct cream-template slides separated by hard cuts (even <=30s apart) must NEVER cluster into one state."""
    def _template_slide(idx: int) -> np.ndarray:
        img = np.full((H, W, 3), (235, 242, 246), dtype=np.uint8)
        # Same shared top border & cream margins, completely different slide content inside
        cv2.line(img, (32, 62), (608, 62), (60, 120, 160), 2)
        if idx == 0:
            cv2.putText(img, "Slide A: Query Split", (40, 46), FONT, 0.85, (25, 35, 50), 2)
            cv2.rectangle(img, (60, 95), (580, 175), (255, 255, 255), -1)
            cv2.rectangle(img, (60, 95), (580, 175), (50, 90, 130), 2)
            cv2.putText(img, "WSL version too old", (90, 145), FONT, 0.85, (20, 20, 20), 2)
        elif idx == 1:
            cv2.putText(img, "Slide B: Doc A vs B", (40, 46), FONT, 0.85, (25, 35, 50), 2)
            cv2.rectangle(img, (50, 95), (300, 280), (220, 235, 245), -1)
            cv2.rectangle(img, (340, 95), (590, 280), (210, 245, 225), -1)
            cv2.putText(img, "0.0164", (110, 200), FONT, 1.0, (160, 40, 40), 2)
            cv2.putText(img, "0.0320", (400, 200), FONT, 1.0, (20, 120, 60), 2)
        else:
            cv2.putText(img, "Slide C: Tokenizer", (40, 46), FONT, 0.85, (25, 35, 50), 2)
            cv2.rectangle(img, (60, 210), (580, 310), (35, 65, 85), -1)
            cv2.putText(img, "X900-A  v2.3.1  Docker", (95, 270), FONT, 0.85, (245, 245, 245), 2)
        return img

    with tempfile.TemporaryDirectory() as tmp:
        vid = Path(tmp) / "same_template.mp4"
        _write_video(vid, lambda t: _template_slide(min(2, int(t // 8.0))), duration_sec=24.0, fps=4.0)
        scan = scan_visual_timeline(vid, total_duration=24.0)
        ts = scan["timeline"]["t"]
        t_picks = [4.0, 12.0, 20.0]
        picks = [
            {"timeline_index": min(range(len(ts)), key=lambda i: abs(ts[i] - tp)), "timestamp": tp, "reason": "coverage", "surprise": 0.9}
            for tp in t_picks
        ]
        refined, ctx = refine_progressive_keyframes(picks, scan_result=scan)
        kfs = [{"index": i + 1, "timestamp": p["timestamp"], "timestamp_label": f"00:{int(p['timestamp']):02d}"} for i, p in enumerate(refined)]
        wm = build_screen_world_model(scan, keyframes=kfs, picks=refined, world_ctx=ctx)
        assert len(wm["states"]) == 3, f"Distinct cream-template slides wrongly merged: {wm['states']}"
        assert len(wm["clean_deck_indices"]) == 3


def test_cropped_zoom_header_never_occludes_pixels() -> None:
    """Cropped zoom frames with pad_top=True must prepend a header bar ABOVE the crop with zero pixel occlusion."""
    crop = np.full((120, 260, 3), (240, 248, 255), dtype=np.uint8)
    # Put critical content right at row y=0..25 of the crop!
    crop[0:20, 0:260] = (200, 30, 30)
    out = _annotate_frame_pil(crop, "ZOOM [05:45] (0.5,0.45,0.75,0.78)", pad_top=True)
    out_arr = np.asarray(out)
    assert out_arr.shape[0] > crop.shape[0] and out_arr.shape[1] == crop.shape[1]
    bar_h = out_arr.shape[0] - crop.shape[0]
    assert np.array_equal(out_arr[bar_h:, :, :], crop), "Cropped content pixels were modified/occluded by badge!"


if __name__ == "__main__":
    test_progressive_ppt_snaps_and_builds_world_model()
    test_soft_cut_and_correction_never_falsely_collapsed()
    test_active_canvas_separates_thin_line_boards_inside_static_ui()
    test_mcp_prepare_and_interleaved_world_model()
    test_dense_canvas_lossless_overlay_snaps_forward()
    test_panel_occlusion_never_collapses_earlier_keyframe()
    test_distinct_same_template_slides_never_chain_merge()
    test_cropped_zoom_header_never_occludes_pixels()
    print("ALL_V1_7_WORLD_MODEL_TESTS_PASSED")
