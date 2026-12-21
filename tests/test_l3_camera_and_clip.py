"""Offline unit tests for P1-Lite 6-mode camera classifier, P3 RRF gating, P4 physical transients, and P5 ClipBundle."""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from l3.audio_events import extract_physical_transients_and_prosody  # noqa: E402
from l3.camera_motion import analyze_camera_motion, deduplicate_stepped_cels  # noqa: E402
from l3.clip_bundle import export_clip_bundle  # noqa: E402
from l3.semantic_index import SigLIP2SemanticIndex, TimeWindowCandidate, rrf_fuse_candidates  # noqa: E402


def _make_textured_canvas(h: int = 480, w: int = 800, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    canvas = np.full((h, w, 3), 40, dtype=np.uint8)
    for _ in range(280):
        x = int(rng.integers(10, w - 40))
        y = int(rng.integers(10, h - 40))
        rw = int(rng.integers(10, 36))
        rh = int(rng.integers(10, 36))
        col = tuple(int(c) for c in rng.integers(60, 250, size=3))
        cv2.rectangle(canvas, (x, y), (x + rw, y + rh), col, -1)
        cv2.circle(canvas, (x + rw // 2, y + rh // 2), max(3, min(rw, rh) // 4), (255, 255, 255), 1)
    return canvas


def _add_static_ui_chrome(viewport: np.ndarray, out_h: int = 288, out_w: int = 512) -> np.ndarray:
    """Embeds a viewport inside a realistic ~45% static Blender/IDE UI chrome frame."""
    frame = np.full((out_h, out_w, 3), 32, dtype=np.uint8)
    # Dense high-contrast static menus/outliner/properties chrome (would hijack naive RANSAC!)
    for y in range(10, out_h - 10, 14):
        cv2.putText(frame, f"Prop_{y:03d}", (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (210, 210, 220), 1)
        cv2.putText(frame, f"Node_{y:03d}", (out_w - 115, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 220, 200), 1)
    cv2.rectangle(frame, (0, 0), (out_w - 1, 28), (50, 52, 58), -1)
    cv2.putText(frame, "File Edit Render Window Help | Scene Collection", (12, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 240), 1)
    cv2.rectangle(frame, (0, out_h - 32), (out_w - 1, out_h - 1), (45, 47, 52), -1)
    cv2.putText(frame, "Timeline: 001  020  040  060  080  100", (12, out_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)
    # Place active viewport in center-left [110..390, 32..252]
    vh, vw = 220, 280
    vp = cv2.resize(viewport, (vw, vh), interpolation=cv2.INTER_AREA)
    frame[32 : 32 + vh, 110 : 110 + vw] = vp
    return frame


def test_camera_mode_static_and_planar_pan() -> None:
    canvas = _make_textured_canvas(400, 720, seed=1)
    # 1. Static 2D
    static_frames = [canvas[40:328, 40:552].copy() for _ in range(10)]
    ts = [i * 0.5 for i in range(10)]
    rep_s = analyze_camera_motion(static_frames, ts)
    assert rep_s.dominant_mode == "static_2d", f"Expected static_2d, got {rep_s.to_dict()}"

    # 2. Planar Pan
    pan_frames = [canvas[40:328, 20 + i * 12 : 532 + i * 12].copy() for i in range(10)]
    rep_p = analyze_camera_motion(pan_frames, ts)
    assert rep_p.dominant_mode == "planar_pan_zoom", f"Expected planar_pan_zoom, got {rep_p.to_dict()}"
    assert rep_p.shots[0].mean_h_inlier_ratio >= 0.80


def test_camera_mode_scroll_inside_static_ide_chrome() -> None:
    # Tall textured document scrolled downward inside static IDE chrome
    doc = np.full((700, 320, 3), 24, dtype=np.uint8)
    for idx, y in enumerate(range(16, 690, 18)):
        indent = "  " * (idx % 4)
        cv2.putText(doc, f"{indent}def step_{idx:02d}(x): return x * {idx + 3}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 230, 170), 1)
    frames = [_add_static_ui_chrome(doc[i * 13 : i * 13 + 220, :280]) for i in range(12)]
    ts = [i * 0.5 for i in range(12)]
    rep = analyze_camera_motion(frames, ts)
    assert rep.shots[0].has_static_ui_chrome is True, f"Static UI chrome missed: {rep.to_dict()}"
    assert rep.dominant_mode == "scroll_1d", f"Expected scroll_1d, got {rep.to_dict()}"


def test_camera_mode_3d_orbit_inside_blender_chrome() -> None:
    # True 3D pinhole camera orbiting a multi-depth 3D point cloud inside static Blender UI chrome!
    rng = np.random.default_rng(42)
    # Two well-separated depth layers (Z in [2.2, 3.0] and [6.5, 9.0]) -> strong non-planar 3D parallax
    pts_near = np.column_stack([rng.uniform(-1.2, 1.2, 140), rng.uniform(-0.8, 0.8, 140), rng.uniform(2.2, 3.0, 140)])
    pts_far = np.column_stack([rng.uniform(-3.0, 3.0, 160), rng.uniform(-2.0, 2.0, 160), rng.uniform(6.5, 9.5, 160)])
    pts_3d = np.vstack([pts_near, pts_far])
    colors = [tuple(int(c) for c in rng.integers(90, 255, size=3)) for _ in range(len(pts_3d))]

    vw, vh = 280, 220
    fx = fy = 260.0
    cx, cy = vw / 2.0, vh / 2.0
    frames = []
    for i in range(12):
        # Orbit camera in X/Z around origin (both rotation + translation -> true parallax)
        angle = (i - 5.5) * 0.045
        cam_pos = np.array([math.sin(angle) * 3.2, 0.0, 4.5 - math.cos(angle) * 3.2])
        # Rotate points into camera frame
        ca, sa = math.cos(-angle * 0.5), math.sin(-angle * 0.5)
        R = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]])
        rel = (pts_3d - cam_pos) @ R.T
        vp = np.full((vh, vw, 3), 22, dtype=np.uint8)
        order = np.argsort(-rel[:, 2])
        for idx in order:
            X, Y, Z = rel[idx]
            if Z <= 0.5:
                continue
            u = int(round(fx * X / Z + cx))
            v = int(round(fy * Y / Z + cy))
            if 6 <= u < vw - 6 and 6 <= v < vh - 6:
                r = max(2, int(round(10.0 / Z)))
                cv2.circle(vp, (u, v), r, colors[idx], -1)
                cv2.circle(vp, (u, v), r, (255, 255, 255), 1)
        frames.append(_add_static_ui_chrome(vp))

    ts = [i * 0.25 for i in range(12)]
    rep = analyze_camera_motion(frames, ts)
    assert rep.shots[0].has_static_ui_chrome is True, f"UI chrome missed: {rep.to_dict()}"
    assert rep.dominant_mode == "3d_parallax_or_orbit", f"Expected 3d_parallax_or_orbit, got {rep.to_dict()}"


def test_camera_mode_2d_stepped_animation_and_dedup() -> None:
    # Flat-cel 2D character bouncing on twos (every cel held for 2 frames)
    frames = []
    ts = []
    for i in range(16):
        cel = i // 2
        img = np.full((288, 512, 3), (235, 240, 248), dtype=np.uint8)
        cx = 90 + cel * 45
        cy = 180 - int(abs(math.sin(cel * 0.7)) * 80)
        cv2.circle(img, (cx, cy), 34, (45, 90, 210), -1)
        cv2.circle(img, (cx, cy), 34, (15, 15, 20), 2)
        frames.append(img)
        ts.append(i / 12.0)

    rep = analyze_camera_motion(frames, ts)
    assert rep.dominant_mode == "2d_animation_stepped", f"Expected 2d_animation_stepped, got {rep.to_dict()}"
    kept_f, kept_ts, _ = deduplicate_stepped_cels(frames, ts)
    assert len(kept_f) == 8, f"Expected 8 unique cels, got {len(kept_f)}"
    assert abs(kept_ts[1] - (2.0 / 12.0)) < 1e-4


def test_camera_mode_handheld_shaky_and_shot_cut() -> None:
    c1 = _make_textured_canvas(400, 720, seed=11)
    c2 = np.full((288, 512, 3), (190, 175, 45), dtype=np.uint8)
    cv2.rectangle(c2, (60, 60), (450, 220), (30, 140, 220), -1)

    offsets = [0, 18, -14, 22, -18, 16, -20, 14]
    shaky = [c1[40:328, 60 + dx : 572 + dx].copy() for dx in offsets]
    cut_seq = shaky + [c2.copy() for _ in range(6)]
    ts = [i * 0.25 for i in range(len(cut_seq))]
    rep = analyze_camera_motion(cut_seq, ts)
    assert len(rep.shots) == 2, f"Expected 2 shots across hard cut, got {rep.to_dict()}"
    assert rep.shots[0].camera_mode == "handheld_shaky", f"Expected handheld_shaky on shot 0: {rep.to_dict()}"
    assert rep.shots[1].camera_mode == "static_2d", f"Expected static_2d on shot 1: {rep.to_dict()}"


def test_p4_physical_onset_localization() -> None:
    sr = 16000
    dur = 6.0
    rng = np.random.default_rng(3)
    wav = (0.002 * rng.standard_normal(int(sr * dur))).astype(np.float32)
    true_impulses = [1.20, 2.80, 4.50]
    for t0 in true_impulses:
        i0 = int(t0 * sr)
        burst = np.exp(-np.linspace(0, 8, 320)) * rng.standard_normal(320) * 0.6
        wav[i0 : i0 + 320] += burst.astype(np.float32)

    phys = extract_physical_transients_and_prosody(wav, sr=sr)
    peaks = [p["t"] for p in phys["onset_peaks"]]
    for t0 in true_impulses:
        assert any(abs(pk - t0) <= 0.05 for pk in peaks), f"Missed impulse {t0}s in peaks={peaks}"


def test_p3_gating_and_rrf_fusion() -> None:
    rng = np.random.default_rng(9)
    embs = rng.standard_normal((20, 64)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    # Plant clear target match at index 10 (t=10.0s)
    q = embs[10].copy()
    idx = SigLIP2SemanticIndex(
        timestamps=np.arange(20, dtype=np.float32),
        frame_embs=embs.astype(np.float16),
        logit_scale=math.log(100.0),
        logit_bias=-12.0,
        shot_ids=np.arange(20, dtype=np.int32) // 5,
    )
    hits = idx.search_with_text_embedding(q, "planted_target", top_k=5)
    assert hits and abs(hits[0].anchor_t - 10.0) < 0.1

    # Absent concept (orthogonal vector with very low cosine): must be gated out (not pollute RRF!)
    absent = np.zeros((64,), dtype=np.float32)
    absent[0] = 1.0
    # Make all frame cosines ~0.0 so sigmoid_prob ~ sigmoid(-12) << 0.015 and z ~ 0
    flat_embs = np.zeros((20, 64), dtype=np.float32)
    flat_embs[:, 1] = 1.0
    idx_flat = SigLIP2SemanticIndex(
        timestamps=np.arange(20, dtype=np.float32),
        frame_embs=flat_embs.astype(np.float16),
        logit_scale=math.log(100.0),
        logit_bias=-12.0,
    )
    gated = idx_flat.search_with_text_embedding(absent, "absent_concept", top_k=5)
    assert gated == [], f"Absent query leaked into results: {gated}"

    # Multi-modal temporal RRF fusion
    ocr_hit = TimeWindowCandidate(8.5, 11.5, 10.2, "ocr", 1, 1.0, 0.95, "OCR exact match")
    fused = rrf_fuse_candidates({"visual_semantic": hits, "ocr": [ocr_hit]})
    assert fused and set(fused[0]["modalities"].keys()) == {"visual_semantic", "ocr"}


def test_p5_clip_bundle_auto_and_image_only() -> None:
    from test_l3_foundation import _make_synthetic_video_and_audio

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        vpath, apath = _make_synthetic_video_and_audio(tmp, duration_sec=5.0, fps=24)

        b_auto = export_clip_bundle(
            vpath,
            tmp / "bundle_auto",
            1.0,
            3.5,
            audio_source=apath,
            host_profile="auto",
            include_slowmo=True,
        )
        assert b_auto.clip_path and b_auto.clip_path.exists()
        assert b_auto.slowmo_path and b_auto.slowmo_path.exists()
        assert b_auto.contact_sheet_path.exists()
        assert b_auto.sidecar_path.exists()
        assert b_auto.sidecar["clip_integrity"]["moov_before_mdat"] is True

        b_img = export_clip_bundle(
            vpath,
            tmp / "bundle_img",
            1.0,
            3.5,
            audio_source=apath,
            host_profile="image_only",
        )
        assert b_img.clip_path is None
        assert b_img.contact_sheet_path.exists()
        assert b_img.sidecar_path.exists()


if __name__ == "__main__":
    test_camera_mode_static_and_planar_pan()
    print("PASS test_camera_mode_static_and_planar_pan")
    test_camera_mode_scroll_inside_static_ide_chrome()
    print("PASS test_camera_mode_scroll_inside_static_ide_chrome")
    test_camera_mode_3d_orbit_inside_blender_chrome()
    print("PASS test_camera_mode_3d_orbit_inside_blender_chrome")
    test_camera_mode_2d_stepped_animation_and_dedup()
    print("PASS test_camera_mode_2d_stepped_animation_and_dedup")
    test_camera_mode_handheld_shaky_and_shot_cut()
    print("PASS test_camera_mode_handheld_shaky_and_shot_cut")
    test_p4_physical_onset_localization()
    print("PASS test_p4_physical_onset_localization")
    test_p3_gating_and_rrf_fusion()
    print("PASS test_p3_gating_and_rrf_fusion")
    test_p5_clip_bundle_auto_and_image_only()
    print("PASS test_p5_clip_bundle_auto_and_image_only")
