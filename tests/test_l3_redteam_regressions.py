"""Comprehensive offline regression suite locking in fixes for ALL P0/P1/P2 findings
discovered by the 4-agent adversarial red-team swarm across Route B (`server/l3/`).
"""

from __future__ import annotations

import http.server
import io
import math
import os
import socketserver
import struct
import sys
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "eval_l3"))

from l3.audio_events import (  # noqa: E402
    AcousticEvent,
    AudioAnalysisResult,
    analyze_audio_events,
    extract_physical_transients_and_prosody,
    match_onset_visual_clicks,
    search_audio_events,
    validate_ced_ontology,
)
from l3.camera_motion import (  # noqa: E402
    CameraMotionReport,
    ShotMotionSummary,
    analyze_camera_motion,
    compute_static_ui_mask,
    detect_shot_boundaries,
)
from l3.clip_bundle import build_contact_sheet, export_clip_bundle  # noqa: E402
from l3.config import apply_l3_cache_env, get_l3_paths  # noqa: E402
from l3.host_probe import generate_host_fps_probe_mp4  # noqa: E402
from l3.media_io import (  # noqa: E402
    HttpxRangeFile,
    RangeUnsupportedError,
    _parse_retry_after,
    cut_clip_av,
    decode_audio_to_16k_mono,
    decode_video_rgb_pts,
    probe_clip_integrity,
)
from l3.model_host import ModelHost, reset_model_host  # noqa: E402
from l3.semantic_index import (  # noqa: E402
    SigLIP2SemanticIndex,
    TimeWindowCandidate,
    compute_semantic_novelty,
    rrf_fuse_candidates,
)
from l3.tier1_pipeline import _assign_shot_ids  # noqa: E402
from transcript_engine import deduplicate_and_compact_cues  # noqa: E402
from validate_benchmark import find_time_leaks  # noqa: E402


def _make_mp4(
    path: Path,
    *,
    duration_sec: float = 4.0,
    fps: int = 24,
    w: int = 320,
    h: int = 180,
    noisy: bool = False,
) -> Path:
    rng = np.random.default_rng(123)
    n_frames = max(1, int(round(duration_sec * fps)))
    with av.open(str(path), mode="w", format="mp4", options={"movflags": "faststart"}) as out:
        s = out.add_stream("libx264", rate=fps)
        s.codec_context.width = w
        s.codec_context.height = h
        s.codec_context.pix_fmt = "yuv420p"
        s.codec_context.options = {"preset": "ultrafast", "crf": "23"}
        for i in range(n_frames):
            if noisy:
                img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
            else:
                img = np.full((h, w, 3), 25, dtype=np.uint8)
                x = int((i / max(1, n_frames - 1)) * max(1, w - 50))
                img[40:130, x : x + 45] = (230, 80, 50)
            vf = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuv420p")
            vf.pts = i
            vf.time_base = Fraction(1, fps)
            for p in s.encode(vf):
                out.mux(p)
        for p in s.encode(None):
            out.mux(p)
    return path


def _make_m4a(path: Path, *, duration_sec: float = 4.0, start_offset_sec: float = 0.0) -> Path:
    sr = 48000
    n_samples = int(round(duration_sec * sr))
    t = np.arange(n_samples, dtype=np.float32) / sr
    tone = (0.2 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    stereo = np.stack([tone, tone], axis=0)
    pts_base = int(round(start_offset_sec * sr))
    with av.open(str(path), mode="w", format="ipod", options={"movflags": "faststart"}) as out:
        a = out.add_stream("aac", rate=sr)
        a.codec_context.layout = "stereo"
        pos = 0
        while pos < n_samples:
            chunk = stereo[:, pos : pos + 1024]
            if chunk.shape[1] < 1024:
                chunk = np.pad(chunk, ((0, 0), (0, 1024 - chunk.shape[1])))
            af = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
            af.sample_rate = sr
            af.pts = pts_base + pos
            af.time_base = Fraction(1, sr)
            pos += 1024
            for p in a.encode(af):
                out.mux(p)
        for p in a.encode(None):
            out.mux(p)
    return path


def test_config_override_isolation() -> None:
    saved = {k: os.environ.get(k) for k in ("L3_DATA_DIR", "HF_HOME", "HUGGINGFACE_HUB_CACHE", "TORCH_HOME", "YOLO_CONFIG_DIR", "ULTRALYTICS_SETTINGS_DIR", "L3_EVAL_MEDIA_DIR")}
    try:
        with tempfile.TemporaryDirectory() as td:
            custom = Path(td) / "custom_l3"
            p = get_l3_paths(root_override=custom)
            assert p.root == custom
            assert p.eval_media_dir == custom / "eval_media", f"eval_media_dir escaped: {p.eval_media_dir}"
            assert get_l3_paths(root_override="   ").root != Path("   ")

            apply_l3_cache_env(p, create_dirs=False)
            assert os.environ["L3_DATA_DIR"] == str(custom)
            assert os.environ["HF_HOME"] == str(custom / "hf_cache")
            assert os.environ["L3_EVAL_MEDIA_DIR"] == str(custom / "eval_media")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_model_host_thread_safety_nesting_and_reuse() -> None:
    # 1. Invalid memory fractions fail fast
    for bad in (-0.5, 0.0, 0.05, 0.99, 1.5, float("nan"), float("inf")):
        try:
            ModelHost(memory_fraction=bad)
            raise AssertionError(f"Expected ValueError for memory_fraction={bad}")
        except ValueError:
            pass

    # 2. Warm reuse across consecutive unload_after=False stages
    host = ModelHost(keep_cpu_cache=True, max_history=5)
    loads = {"n": 0}

    class FakeTensor:
        def __init__(self, dev: str = "cuda:0") -> None:
            self.device = dev

        def to(self, dev: str) -> FakeTensor:
            # Out-of-place like real torch.Tensor!
            return FakeTensor(dev)

    def _loader() -> dict[str, FakeTensor]:
        loads["n"] += 1
        return {"t": FakeTensor("cuda:0")}

    with host.stage("s1", "same_model", _loader, on_gpu=True, unload_after=False) as (m1, _):
        assert loads["n"] == 1
        # Nested SAME model allowed
        with host.stage("s1_inner", "same_model", _loader, on_gpu=True, unload_after=True) as (m_in, _):
            assert m_in is m1
        assert host.active_name == "same_model"
        # Nested DIFFERENT model MUST raise RuntimeError without destroying outer!
        try:
            with host.stage("s_bad", "other_model", lambda: FakeTensor(), on_gpu=True):
                raise AssertionError("Should not enter nested different-model GPU stage")
        except RuntimeError:
            pass
        assert host.active_name == "same_model"

    with host.stage("s2", "same_model", _loader, on_gpu=True, unload_after=True) as (m2, _):
        assert loads["n"] == 1, f"Warm reuse broken: loaded {loads['n']} times"
        assert m2 is m1

    # Out-of-place tensor must be stored on CPU inside _cpu_cache (not leaked on cuda:0!)
    assert host._cpu_cache["same_model"]["t"].device == "cpu"

    # 3. Thread concurrency enforces single GPU stage at a time
    concurrent = {"cur": 0, "max": 0}
    lock_check = threading.Lock()
    host2 = ModelHost(keep_cpu_cache=False)

    def _worker(idx: int) -> None:
        with host2.stage(f"w{idx}", f"m{idx}", lambda: {"v": idx}, on_gpu=True, unload_after=True):
            with lock_check:
                concurrent["cur"] += 1
                concurrent["max"] = max(concurrent["max"], concurrent["cur"])
            time.sleep(0.03)
            with lock_check:
                concurrent["cur"] -= 1

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert concurrent["max"] == 1, f"Concurrent GPU stages violated: {concurrent['max']}"

    # 4. Failed stage records error & unloads even when unload_after=False; CPU cleanup runs
    cleaned = []
    with host2.stage("cpu_s", "cpu_m", lambda: "obj", on_gpu=False, unload_after=True, cleanup=cleaned.append):
        pass
    assert cleaned == ["obj"]

    try:
        with host2.stage("fail_s", "fail_m", lambda: {"x": 1}, on_gpu=True, unload_after=False):
            raise ValueError("boom")
    except ValueError:
        pass
    assert host2.active_name is None
    assert host2.history[-1].extra.get("status") == "error"
    reset_model_host()


def test_httpx_range_streaming_failover_and_200_split() -> None:
    small_200 = bytes(range(256)) * 400  # 102,400 B (> 32KB chunk, <= 4*chunk)
    big_200 = b"X" * (2 * 1024 * 1024)  # 2 MB (> 4 * 32KB = 128KB limit)
    stats = {"big_sent": 0, "small_gets": 0, "probe_429_hits": 0, "backup_hits": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

        def do_GET(self):
            if self.path == "/big200":
                self.send_response(200)
                self.send_header("Content-Length", str(len(big_200)))
                self.end_headers()
                # Stream in chunks so we can count how much client actually downloaded before aborting
                for off in range(0, len(big_200), 65536):
                    try:
                        self.wfile.write(big_200[off : off + 65536])
                        self.wfile.flush()
                        stats["big_sent"] += min(65536, len(big_200) - off)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        break
                return
            if self.path == "/small200":
                stats["small_gets"] += 1
                self.send_response(200)
                self.send_header("Content-Length", str(len(small_200)))
                self.end_headers()
                self.wfile.write(small_200)
                return
            if self.path == "/retry429":
                stats["probe_429_hits"] += 1
                if stats["probe_429_hits"] == 1:
                    self.send_response(429)
                    self.send_header("Retry-After", "Wed, 21 Oct 2015 07:28:00 GMT")  # RFC date in past
                    self.end_headers()
                    return
                rng = self.headers.get("Range", "bytes=0-1")[6:]
                a_s, b_s = rng.split("-", 1)
                a, b = int(a_s), min(len(small_200) - 1, int(b_s))
                part = small_200[a : b + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(small_200)}")
                self.send_header("Content-Length", str(len(part)))
                self.end_headers()
                self.wfile.write(part)
                return
            if self.path == "/backup206":
                stats["backup_hits"] += 1
                rng = self.headers.get("Range", "bytes=0-1")[6:]
                a_s, b_s = rng.split("-", 1)
                a, b = int(a_s), min(len(small_200) - 1, int(b_s))
                part = small_200[a : b + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(small_200)}")
                self.send_header("Content-Length", str(len(part)))
                self.end_headers()
                self.wfile.write(part)
                return

    with socketserver.TCPServer(("127.0.0.1", 0), Handler) as srv:
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            # 1. Big HTTP 200 rejected WITHOUT downloading 2 MB
            try:
                HttpxRangeFile(f"http://127.0.0.1:{port}/big200", chunk_size=32_768)
                raise AssertionError("Expected RangeUnsupportedError on big HTTP 200")
            except RangeUnsupportedError:
                pass
            assert stats["big_sent"] < len(big_200) // 2, f"Downloaded too much on rejected 200: {stats['big_sent']}"

            # 2. Primary HTTP 200 fails over to backup HTTP 206!
            with HttpxRangeFile(
                f"http://127.0.0.1:{port}/big200",
                backup_urls=[f"http://127.0.0.1:{port}/backup206"],
                chunk_size=32_768,
            ) as rf:
                assert stats["backup_hits"] >= 1
                assert rf.size == len(small_200)

            # 3. Small HTTP 200 read sequentially -> downloaded EXACTLY ONCE (no 3x amplification!)
            with HttpxRangeFile(f"http://127.0.0.1:{port}/small200", chunk_size=32_768) as rf:
                got = rf.read()
                assert got == small_200
                assert stats["small_gets"] == 1, f"Bandwidth amplification: {stats['small_gets']} GETs"
                assert rf.bytes_fetched == len(small_200)
            # Closed file raises ValueError
            try:
                rf.tell()
                raise AssertionError("Closed tell() must raise ValueError")
            except ValueError:
                pass

            # 4. Probe 429 + RFC HTTP-date Retry-After recovers cleanly
            assert _parse_retry_after("-5", 1.0) == 0.0
            assert _parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT", 1.0) == 0.0
            with HttpxRangeFile(f"http://127.0.0.1:{port}/retry429", chunk_size=32_768) as rf:
                assert rf.size == len(small_200)
                assert stats["probe_429_hits"] == 2
        finally:
            srv.shutdown()


def test_media_io_clip_av_sync_spoof_and_bundle() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        v3 = _make_mp4(tmp / "v3.mp4", duration_sec=3.0)
        a8 = _make_m4a(tmp / "a8.m4a", duration_sec=8.0)
        a_late = _make_m4a(tmp / "a_late.m4a", duration_sec=2.5, start_offset_sec=1.5)
        v15 = _make_mp4(tmp / "v15.mp4", duration_sec=15.0, fps=12, w=320, h=180)
        v_noisy = _make_mp4(tmp / "v_noisy.mp4", duration_sec=2.0, fps=24, w=640, h=360, noisy=True)

        # 1. Invalid clip windows & slowmo_factor raise clean ValueError (never FileNotFoundError)
        for bad_s, bad_e in ((4.0, 2.0), (-3.0, -1.0), (2.0, 2.0), (10.0, 12.0)):
            try:
                cut_clip_av(v3, tmp / "bad.mp4", bad_s, bad_e)
                raise AssertionError(f"Expected ValueError for [{bad_s}, {bad_e}]")
            except ValueError:
                pass
        for bad_sm in (0.0, -0.5, 0.05, 1.5):
            try:
                cut_clip_av(v3, tmp / "bad_sm.mp4", 0.0, 2.0, slowmo_factor=bad_sm)
                raise AssertionError(f"Expected ValueError for slowmo={bad_sm}")
            except ValueError:
                pass

        # 2. Audio overhang prevented (3s video + 8s audio cut [0, 5] -> audio <= 3.15s)
        c_over = cut_clip_av(v3, tmp / "over.mp4", 0.0, 5.0, audio_source=a8)
        p_over = probe_clip_integrity(c_over.path)
        assert p_over["audio_span"][1] <= 3.20, f"Audio overhung video end: {p_over}"
        assert p_over["duration_sec"] <= 3.20, f"Container duration overhung: {p_over}"

        # 3. Late audio offset preserved (1.5s delayed audio is NOT slammed to 0.0s!)
        c_late = cut_clip_av(v3, tmp / "late.mp4", 0.0, 3.0, audio_source=a_late)
        p_late = probe_clip_integrity(c_late.path)
        assert p_late["audio_span"][0] >= 1.35, f"Late audio desynced to 0.0s: {p_late}"
        assert c_late.extra.get("source_av_offset_ms", 0.0) >= 1400.0

        # 4. Audio-only probe reports video_span=None
        p_aonly = probe_clip_integrity(a8)
        assert p_aonly["video_span"] is None

        # 5. ISO-BMFF box walk defeats free-box faststart spoofing (both FP & FN!)
        # Construct fake minimal MP4 layout: ftyp -> free("mdat") -> moov -> mdat (TRUE faststart)
        ftyp = struct.pack(">I4s", 16, b"ftyp") + b"isom\x00\x00\x02\x00"
        free_mdat = struct.pack(">I4s", 16, b"free") + b"mdat____"
        free_moov = struct.pack(">I4s", 16, b"free") + b"moov____"
        from l3.media_io import _walk_mp4_top_level_boxes

        fake_fast = tmp / "fake_fast.mp4"
        fake_fast.write_bytes(ftyp + free_mdat + struct.pack(">I4s", 12, b"moov") + b"xxxx" + struct.pack(">I4s", 12, b"mdat") + b"yyyy")
        b_fast = _walk_mp4_top_level_boxes(fake_fast)
        assert b_fast["moov"] < b_fast["mdat"]

        fake_slow = tmp / "fake_slow.mp4"
        fake_slow.write_bytes(ftyp + free_moov + struct.pack(">I4s", 12, b"mdat") + b"yyyy" + struct.pack(">I4s", 12, b"moov") + b"xxxx")
        b_slow = _walk_mp4_top_level_boxes(fake_slow)
        assert b_slow["mdat"] < b_slow["moov"]

        # 6. BytesIO reuse + size-cap retry works with zero crash & flags exceeded cap
        bio = io.BytesIO(v_noisy.read_bytes())
        f1, _, _ = decode_video_rgb_pts(bio, target_fps=2.0)
        f2, _, _ = decode_video_rgb_pts(bio, target_fps=2.0)
        assert len(f1) == len(f2) and len(f1) >= 3
        c_cap = cut_clip_av(bio, tmp / "cap.mp4", 0.0, 2.0, max_bytes=10_000)
        assert c_cap.extra.get("size_cap_retry") is True
        assert c_cap.extra.get("size_cap_exceeded") is True

        # 7. decode_audio_to_16k_mono trims start_sec=0.0, end_sec=2.0 accurately
        wav2, dur2 = decode_audio_to_16k_mono(a8, start_sec=0.0, end_sec=2.0)
        assert abs(dur2 - 2.0) <= 0.02, f"Audio trim missed for start=0: {dur2}"

        # 8. ClipBundle 15s full-span contact sheet + Chinese header + slowmo warning + profile validation
        b15 = export_clip_bundle(v15, tmp / "b15", 0.0, 15.0, include_slowmo=True)
        assert b15.slowmo_path is None
        assert b15.sidecar["warnings"], "Expected slowmo-skipped warning on 15s clip"
        assert b15.contact_sheet_path.exists()
        # Verify Chinese header renders cleanly without crash
        zh_sheet = build_contact_sheet(f1[:2], [0.0, 1.0], tmp / "zh.jpg", header_text="中文标题测试 00:00 -> 00:15")
        assert zh_sheet.exists() and zh_sheet.stat().st_size > 1000
        try:
            export_clip_bundle(v3, tmp / "bad_prof", 0.0, 2.0, host_profile="image-only")
            raise AssertionError("Expected ValueError for invalid host_profile")
        except ValueError:
            pass
        try:
            generate_host_fps_probe_mp4(tmp / "bad_probe.mp4", duration_sec=0.0)
            raise AssertionError("Expected ValueError for duration_sec=0")
        except ValueError:
            pass


def test_camera_motion_regressions() -> None:
    # 1. Edge-adjacent 30px active regions must NEVER crash cv2.phaseCorrelate
    frames_bot = [np.full((180, 512, 3), 40, dtype=np.uint8) for _ in range(10)]
    for i, f in enumerate(frames_bot):
        cv2.putText(f, f"TICKER {i:02d}", (40 + i * 25, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    rep_bot = analyze_camera_motion(frames_bot, [i * 0.5 for i in range(10)])
    assert rep_bot.dominant_mode in ("static_2d", "scroll_1d", "planar_pan_zoom", "2d_animation_stepped", "3d_parallax_or_orbit", "handheld_shaky")

    frames_right = [np.full((320, 180, 3), 40, dtype=np.uint8) for _ in range(10)]
    for i, f in enumerate(frames_right):
        f[30 + i * 15 : 80 + i * 15, 152:180] = (230, 190, 50)
    analyze_camera_motion(frames_right, [i * 0.5 for i in range(10)])

    # 2. Input validation, grayscale/float coercion, and 1-frame -> static_2d
    try:
        analyze_camera_motion(frames_bot, [0.0, 0.5])
        raise AssertionError("Mismatched timestamps must raise ValueError")
    except ValueError:
        pass
    gray_frames = [np.full((120, 160), 80, dtype=np.uint8) for _ in range(6)]
    float_frames = [np.full((120, 160, 3), 0.3, dtype=np.float32) for _ in range(6)]
    assert analyze_camera_motion(gray_frames, [i * 0.5 for i in range(6)]).dominant_mode == "static_2d"
    assert analyze_camera_motion(float_frames, [i * 0.5 for i in range(6)]).dominant_mode == "static_2d"
    assert analyze_camera_motion(frames_bot[:1], [0.0]).dominant_mode == "static_2d"

    # 3. Letterbox black bars must NOT be labeled has_static_ui_chrome=True
    rng = np.random.default_rng(7)
    canvas = rng.integers(30, 220, (240, 640, 3), dtype=np.uint8)
    lb_frames = []
    for i in range(10):
        f = np.zeros((288, 512, 3), dtype=np.uint8)
        f[54:234, :] = canvas[20:200, i * 10 : 512 + i * 10]
        lb_frames.append(f)
    _, _, _, is_ui = compute_static_ui_mask(lb_frames)
    assert is_ui is False, "Solid black letterbox bars falsely labeled as UI chrome!"

    # 4. Static tripod with large moving foreground -> static_2d (NOT handheld_shaky or 2d_animation_stepped)
    bg = np.full((288, 512, 3), 60, dtype=np.uint8)
    for _ in range(200):
        x, y = int(rng.integers(5, 500)), int(rng.integers(5, 280))
        cv2.circle(bg, (x, y), int(rng.integers(3, 12)), tuple(int(c) for c in rng.integers(50, 230, 3)), -1)
    tripod = []
    for i in range(12):
        f = bg.copy()
        cx = 100 + i * 24
        cv2.rectangle(f, (cx, 80), (cx + 75, 230), (220, 60, 40), -1)
        tripod.append(f)
    rep_tri = analyze_camera_motion(tripod, [i * 0.5 for i in range(12)])
    assert rep_tri.dominant_mode == "static_2d", f"Static tripod misclassified as {rep_tri.to_dict()}"

    # 5. Borderless dark terminal scroll & horizontal spreadsheet scroll -> scroll_1d
    term = np.full((640, 512, 3), 18, dtype=np.uint8)
    for idx, y in enumerate(range(16, 620, 18)):
        cv2.putText(term, f"$ [INFO] worker_{idx:03d}: processed batch {idx*17}", (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 235, 160), 1)
    term_frames = [term[i * 14 : i * 14 + 288, :] for i in range(12)]
    rep_term = analyze_camera_motion(term_frames, [i * 0.5 for i in range(12)])
    assert rep_term.dominant_mode == "scroll_1d", f"Borderless terminal missed: {rep_term.to_dict()}"

    sheet = np.full((288, 900, 3), 245, dtype=np.uint8)
    for col in range(0, 880, 70):
        cv2.line(sheet, (col, 0), (col, 287), (180, 180, 180), 1)
        for row in range(20, 280, 22):
            cv2.putText(sheet, f"C{col//70}_{row}", (col + 6, row), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (30, 30, 30), 1)
    hscroll_frames = [sheet[:, i * 16 : i * 16 + 512] for i in range(12)]
    rep_hs = analyze_camera_motion(hscroll_frames, [i * 0.5 for i in range(12)])
    assert rep_hs.dominant_mode == "scroll_1d", f"Horizontal spreadsheet scroll missed: {rep_hs.to_dict()}"

    # 6. Gradual cuts (fade-to-black & cross-dissolve) detected cleanly
    scene_a = np.full((180, 320, 3), (30, 90, 200), dtype=np.uint8)
    scene_b = np.full((180, 320, 3), (220, 170, 40), dtype=np.uint8)
    fade_seq = [scene_a] * 6 + [(scene_a * 0.4).astype(np.uint8), np.zeros_like(scene_a), (scene_b * 0.4).astype(np.uint8)] + [scene_b] * 6
    shots_fade, _ = detect_shot_boundaries(fade_seq, [i * 0.5 for i in range(len(fade_seq))])
    assert len(shots_fade) >= 2, f"Fade-to-black missed: {shots_fade}"

    dissolve_seq = [scene_a] * 6 + [cv2.addWeighted(scene_a, 1.0 - a, scene_b, a, 0) for a in (0.2, 0.4, 0.6, 0.8)] + [scene_b] * 6
    shots_dis, _ = detect_shot_boundaries(dissolve_seq, [i * 0.5 for i in range(len(dissolve_seq))])
    assert len(shots_dis) >= 2, f"Cross-dissolve missed: {shots_dis}"

    # 7. Pure random noise is NOT handheld_shaky
    noise_frames = [rng.integers(0, 255, (180, 320, 3), dtype=np.uint8) for _ in range(10)]
    rep_noise = analyze_camera_motion(noise_frames, [i * 0.5 for i in range(10)])
    assert rep_noise.dominant_mode != "handheld_shaky", f"Random noise called handheld_shaky: {rep_noise.to_dict()}"


def test_audio_events_and_transcript_regressions() -> None:
    sr = 16000
    # 1. NaN / Inf poisoning + 2D stereo + malformed speech_cues
    rng = np.random.default_rng(5)
    wav = (0.002 * rng.standard_normal(sr * 10)).astype(np.float32)
    wav[int(3.0 * sr) : int(3.0 * sr) + 320] += 0.6
    wav[int(8.5 * sr) : int(8.5 * sr) + 320] += 0.6
    wav[5000] = float("nan")
    wav[9000] = float("inf")
    wav[12000] = float("-inf")
    stereo = np.stack([wav, wav], axis=1)
    bad_cues = [{"start": None, "end": 5.0}, {"start": "00:01", "end": "00:02"}]
    phys = extract_physical_transients_and_prosody(stereo, sr=sr, speech_cues=bad_cues)
    assert phys["sanitized_nonfinite_samples"] == 3
    assert np.isfinite(phys["flux_z"]).all()
    assert len(phys["onset_peaks"]) >= 2

    # 2. Salience-first summary capping preserves late-video onsets (zero chronological tail truncation!)
    fake_onsets = [{"t": float(i), "flux_z": 5.0 + (10.0 if i >= 150 else 0.0), "during_speech": 0.0} for i in range(200)]
    res = AudioAnalysisResult(
        duration_sec=200.0,
        events=[],
        onset_peaks=fake_onsets,
        non_speech_active_spans=[],
        prosody_emphasis=[],
        rms_times=np.zeros((0,), dtype=np.float32),
        rms_db=np.zeros((0,), dtype=np.float32),
        flux_times=np.zeros((0,), dtype=np.float32),
        flux_z=np.zeros((0,), dtype=np.float32),
        elapsed_sec=0.1,
    )
    summ = res.to_summary_dict()
    assert max(p["t"] for p in summ["onset_peaks"]) >= 190.0, "Tail onsets truncated!"

    # 3. Word-boundary bilingual search rejects all false substring matches
    evs = [
        AcousticEvent("alert_beep", "提示音/报错音/警报", "Beep", 1.0, 3.0, 2.0, 0.8),
        AcousticEvent("keyboard", "键盘敲击", "Typing", 4.0, 6.0, 5.0, 0.7),
        AcousticEvent("impact", "碰撞/爆炸/敲击/切菜", "Explosion", 7.0, 9.0, 8.0, 0.9),
        AcousticEvent("click_tap", "点击/轻敲", "Clicking", 10.0, 12.0, 11.0, 0.6),
        AcousticEvent("laughter", "笑声", "Laughter", 13.0, 15.0, 14.0, 0.85),
        AcousticEvent("sigh_breath", "叹气/倒吸气/呼吸", "Breathing", 16.0, 18.0, 17.0, 0.5),
        AcousticEvent("crowd_chatter", "人群嘈杂", "Crowd", 19.0, 21.0, 20.0, 0.55),
    ]
    res_ev = AudioAnalysisResult(
        duration_sec=25.0,
        events=evs,
        onset_peaks=[],
        non_speech_active_spans=[],
        prosody_emphasis=[],
        rms_times=np.zeros((0,), dtype=np.float32),
        rms_db=np.zeros((0,), dtype=np.float32),
        flux_times=np.zeros((0,), dtype=np.float32),
        flux_z=np.zeros((0,), dtype=np.float32),
        elapsed_sec=0.1,
    )
    for bad_q in ("coding", "loading", "shading", "prototype", "whiteboard", "stick", "a", "e", "开玩笑", "鼠标指针", "呼吸灯", "叮嘱"):
        hits = search_audio_events(res_ev, bad_q)
        assert hits == [], f"False substring match for {bad_q!r}: {hits}"
    for good_q in ("beep", "explosion", "laughter", "typing", "笑声", "提示音", "爆炸"):
        hits = search_audio_events(res_ev, good_q)
        assert len(hits) == 1, f"Expected match for {good_q!r}, got {hits}"

    # 4. Onset ∩ visual delta click localization
    clicks = match_onset_visual_clicks(
        [{"t": 2.05, "flux_z": 8.0}, {"t": 5.0, "flux_z": 7.5}],
        [0.0, 1.0, 2.0, 3.0, 5.0],
        [0.0, 0.01, 0.25, 0.0, 0.01],
    )
    assert len(clicks) == 1 and abs(clicks[0]["t"] - 2.05) < 1e-3

    # 5. Transcript non-speech markers preserved when requested
    markers: list[dict] = []
    cues = deduplicate_and_compact_cues(
        [{"start": 0.0, "end": 2.0, "text": "[Music]"}, {"start": 2.0, "end": 4.0, "text": "Hello world"}],
        non_speech_out=markers,
    )
    assert len(cues) == 1 and len(markers) == 1 and markers[0]["marker"] == "[Music]"


def test_semantic_index_rrf_and_validators() -> None:
    rng = np.random.default_rng(11)
    # 1. Single-shot & shot_ids=None return full top_k (NEVER truncated to 2!)
    q = rng.standard_normal((64,)).astype(np.float32)
    q /= np.linalg.norm(q)
    embs = np.tile(q, (15, 1)) + 0.02 * rng.standard_normal((15, 64)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    ts = np.arange(15, dtype=np.float32) * 5.0
    idx_none = SigLIP2SemanticIndex(timestamps=ts, frame_embs=embs.astype(np.float16), logit_scale=math.log(100.0), logit_bias=-12.0)
    hits_none = idx_none.search_with_text_embedding(q, "test concept", top_k=10, nms_sec=4.0)
    assert len(hits_none) == 10, f"shot_ids=None truncated to {len(hits_none)} hits!"

    idx_single = SigLIP2SemanticIndex(
        timestamps=ts,
        frame_embs=embs.astype(np.float16),
        logit_scale=math.log(100.0),
        logit_bias=-12.0,
        shot_ids=np.zeros((15,), dtype=np.int32),
    )
    hits_single = idx_single.search_with_text_embedding(q, "test concept", top_k=10, nms_sec=4.0)
    assert len(hits_single) == 10, f"Single-shot video truncated to {len(hits_single)} hits!"

    # 2. Region boost updates z_scores[fi] so boosted frame passes gating!
    base_embs = np.zeros((20, 64), dtype=np.float32)
    base_embs[:, 1] = 1.0
    for i in range(20):
        base_embs[i, 2] = 0.01 * (i - 10)
    base_embs /= np.linalg.norm(base_embs, axis=1, keepdims=True)
    q_reg = np.zeros((64,), dtype=np.float32)
    q_reg[0] = 1.0
    # Construct a region embedding with cosine ~ 0.12 -> sigmoid(100*0.12 - 16.5) ~ 0.011 (< 0.015, needs z >= 1.6!)
    r_emb = np.zeros((1, 64), dtype=np.float32)
    r_emb[0, 0] = 0.12
    r_emb[0, 1] = math.sqrt(1.0 - 0.12**2)
    idx_reg = SigLIP2SemanticIndex(
        timestamps=np.arange(20, dtype=np.float32) * 5.0,
        frame_embs=base_embs.astype(np.float16),
        logit_scale=math.log(100.0),
        logit_bias=-16.5,
        region_timestamps=np.array([25.0], dtype=np.float32),
        region_embs=r_emb.astype(np.float16),
        region_boxes=np.array([[0.1, 0.2, 0.3, 0.4]], dtype=np.float32),
    )
    reg_hits = idx_reg.search_with_text_embedding(q_reg, "small object", top_k=5)
    assert len(reg_hits) == 1 and reg_hits[0].extra["z_score"] > 2.0 and reg_hits[0].bbox is not None, f"Region boost z-score bug: {reg_hits}"

    # 3. Novelty identical-frame & tiny-noise safety (no 1.0 spike, no 1e6x explosion!)
    ident2 = np.tile(q, (2, 1))
    nov2 = compute_semantic_novelty(ident2)
    assert float(nov2["centered_adj_dist"].max()) == 0.0
    noisy10 = np.tile(q, (10, 1))
    noisy10[5, 0] += 0.002
    nov_tiny = compute_semantic_novelty(noisy10)
    assert float(nov_tiny["novelty_z"].max()) < 0.5, f"Tiny noise exploded novelty: {nov_tiny}"

    # 4. Mismatched length validation & load_npz Windows handle release
    try:
        SigLIP2SemanticIndex(timestamps=np.zeros((2,)), frame_embs=np.zeros((4, 64)), logit_scale=4.0, logit_bias=-10.0)
        raise AssertionError("Mismatched timestamps/frame_embs must raise ValueError")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as td:
        npzp = Path(td) / "idx.npz"
        idx_reg.save_npz(npzp)
        loaded = SigLIP2SemanticIndex.load_npz(npzp)
        npzp.unlink()  # Must succeed immediately on Windows!
        assert len(loaded.timestamps) == 20

    # 5. RRF regressions: rank-priority duplicate modality, anti-chaining, wide window, OCR#1 dominance, bad ranks
    # 5a. Duplicate modality: OCR#10@9.5s vs OCR#1@10.5s MUST keep rank=1 & bbox!
    dup_fused = rrf_fuse_candidates(
        {
            "ocr": [
                TimeWindowCandidate(8.5, 10.5, 9.5, "ocr", 10, 0.5, 0.5, "OCR#10", bbox=None),
                TimeWindowCandidate(9.5, 11.5, 10.5, "ocr", 1, 1.0, 0.98, "OCR#1", bbox=[0.1, 0.1, 0.2, 0.2]),
                TimeWindowCandidate(49.0, 51.0, 50.0, "ocr", 2, 0.9, 0.9, "OCR#2"),
            ]
        }
    )
    assert dup_fused[0]["modalities"]["ocr"] == 1 and dup_fused[0]["bbox"] == [0.1, 0.1, 0.2, 0.2], f"RRF dup-mod bug: {dup_fused}"

    # 5b. Anti-chaining: 2,5,8,11,14,19s MUST NOT collapse into 1 mega-cluster [0, 21]
    chain_cands = [TimeWindowCandidate(t - 2.0, t + 2.0, t, "visual_semantic", i + 1, 0.8, 0.8, f"v{i}") for i, t in enumerate([2.0, 5.0, 8.0, 11.0, 14.0, 19.0])]
    chain_fused = rrf_fuse_candidates({"visual_semantic": chain_cands})
    assert len(chain_fused) >= 3, f"RRF single-linkage chaining recurred: {chain_fused}"
    assert all((c["end_sec"] - c["start_sec"]) <= 10.5 for c in chain_fused)

    # 5c. Wide transcript [0, 20] (anchor=16.5) attaches to [14, 16], NOT stretching [4, 6]
    wide_fused = rrf_fuse_candidates(
        {
            "ocr": [
                TimeWindowCandidate(4.0, 6.0, 5.0, "ocr", 1, 1.0, 0.95, "early"),
                TimeWindowCandidate(14.0, 16.0, 15.0, "ocr", 2, 0.9, 0.90, "late"),
            ],
            "transcript": [TimeWindowCandidate(0.0, 20.0, 16.5, "transcript", 1, 0.8, 0.8, "wide")],
        }
    )
    late_cl = [c for c in wide_fused if abs(c["anchor_t"] - 15.0) < 2.5][0]
    early_cl = [c for c in wide_fused if abs(c["anchor_t"] - 5.0) < 2.0][0]
    assert "transcript" in late_cl["modalities"] and "transcript" not in early_cl["modalities"], f"Wide split bug: {wide_fused}"

    # 5d. Exact OCR#1 beats two weak rank-#10 hits
    pol_fused = rrf_fuse_candidates(
        {
            "ocr": [TimeWindowCandidate(98.0, 102.0, 100.0, "ocr", 1, 1.0, 0.98, "exact OCR")],
            "visual_semantic": [TimeWindowCandidate(18.0, 22.0, 20.0, "visual_semantic", 10, 0.1, 0.15, "weak vis")],
            "audio_event": [TimeWindowCandidate(18.0, 22.0, 20.0, "audio_event", 10, 0.1, 0.15, "weak aud")],
        }
    )
    assert abs(pol_fused[0]["anchor_t"] - 100.0) < 1.0, f"Weak RRF pollution beat exact OCR#1: {pol_fused}"

    # 5e. Negative ranks don't crash or go negative
    neg_fused = rrf_fuse_candidates(
        {"ocr": [TimeWindowCandidate(0.0, 2.0, 1.0, "ocr", -60, 1.0, 1.0, "bad"), TimeWindowCandidate(10.0, 12.0, 11.0, "ocr", -61, 1.0, 1.0, "bad2")]}
    )
    assert all(c["rrf_score"] > 0 for c in neg_fused)

    # 6. _assign_shot_ids gap maps to nearest shot (NEVER shot 99!)
    dummy_shots = [
        ShotMotionSummary(0, 0, 10, 0.0, 10.0, "static_2d", 0.9, False, 0.0, [0, 0, 1, 1], 1, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        ShotMotionSummary(1, 11, 20, 10.5, 20.0, "static_2d", 0.9, False, 0.0, [0, 0, 1, 1], 1, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        ShotMotionSummary(99, 590, 600, 590.0, 600.0, "static_2d", 0.9, False, 0.0, [0, 0, 1, 1], 1, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    ]
    cam = CameraMotionReport(dummy_shots, [10.5, 590.0], [], [], "static_2d")
    assert _assign_shot_ids([10.25], cam)[0] in (0, 1)

    # 7. Benchmark leak detector catches new formats
    for leaked in ("在0分30秒处发生什么", "What happened at 2m30s?", "Check t=45 frame"):
        assert find_time_leaks(leaked), f"Missed time leak: {leaked!r}"


if __name__ == "__main__":
    test_config_override_isolation()
    print("PASS test_config_override_isolation")
    test_model_host_thread_safety_nesting_and_reuse()
    print("PASS test_model_host_thread_safety_nesting_and_reuse")
    test_httpx_range_streaming_failover_and_200_split()
    print("PASS test_httpx_range_streaming_failover_and_200_split")
    test_media_io_clip_av_sync_spoof_and_bundle()
    print("PASS test_media_io_clip_av_sync_spoof_and_bundle")
    test_camera_motion_regressions()
    print("PASS test_camera_motion_regressions")
    test_audio_events_and_transcript_regressions()
    print("PASS test_audio_events_and_transcript_regressions")
    test_semantic_index_rrf_and_validators()
    print("PASS test_semantic_index_rrf_and_validators")
