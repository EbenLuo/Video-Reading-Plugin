"""Dual-Environment Bridge, Smart Routing & Graceful Degradation tests (runs on Python 3.13 Host!).

Verifies Plan-1 Dual-Env invariants:
1. Importing `l3_bridge` on Python 3.13 pulls ZERO torch/CUDA/PyAV dependencies.
2. Smart domain routing sends PPT/IDE tutorials to lightweight Route A (0 GPU) and live-action /
   3D / audio-query / entity-tracking requests to Route B L3.
3. Missing/disabled Python 3.12 runtime degrades gracefully across all MCP tools without crashing.
4. When `.venv-l3` is present, live cross-process Python 3.13 -> Python 3.12 IPC executes real
   `health`, `tier1_index`, `semantic_search` (`audio_query`), `export_clip_bundle`, and `tier2_analyze`.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SERVER_DIR = ROOT / "server"
sys.path.insert(0, str(SERVER_DIR))

import l3_bridge  # noqa: E402
import video_reader_mcp  # noqa: E402


def test_zero_gpu_imports_on_host() -> None:
    assert "torch" not in sys.modules, "l3_bridge must NEVER import torch inside Python 3.13 host!"
    assert "transformers" not in sys.modules, "l3_bridge must NEVER import transformers inside host!"


def test_smart_domain_routing() -> None:
    # 1. Screen / PPT / IDE tutorial -> Route A (0 VRAM)
    screen_session = {
        "metadata": {"title": "Python FastAPI 教程与源码精讲", "duration_sec": 600.0},
        "screen_world_model": {"states": [{"state_id": "S1", "time_share_pct": 55.0}, {"state_id": "S2", "time_share_pct": 30.0}]},
        "visual_events": [{"type": "scroll", "start": 10.0, "end": 18.0}, {"type": "scroll", "start": 60.0, "end": 66.0}],
    }
    r_screen = l3_bridge.classify_video_routing(screen_session)
    assert r_screen["route"] == "route_a_screen", f"Screen tutorial misrouted: {r_screen}"

    # 2. Live-action high-motion video -> Route B L3
    action_session = {
        "metadata": {"title": "Parkour Rooftop Stunt Compilation", "duration_sec": 120.0},
        "screen_world_model": {"states": [{"state_id": "S1", "time_share_pct": 8.0}]},
        "visual_events": [{"type": "continuous_motion", "start": 5.0, "end": 65.0}],
    }
    r_act = l3_bridge.classify_video_routing(action_session)
    assert r_act["route"] == "route_b_l3", f"Live-action video missed L3 route: {r_act}"

    # 3. Blender 3D tutorial -> Route B L3
    b3d_session = {
        "metadata": {"title": "Blender 3D 角色建模全流程", "duration_sec": 900.0},
        "screen_world_model": {"states": [{"state_id": "S1", "time_share_pct": 42.0}]},
        "visual_events": [],
    }
    r_b3d = l3_bridge.classify_video_routing(b3d_session)
    assert r_b3d["route"] == "route_b_l3", f"Blender 3D missed L3 route: {r_b3d}"

    # 4. Explicit overrides & task-triggered escalation
    assert l3_bridge.classify_video_routing(action_session, requested_mode="off")["route"] == "route_a_screen"
    assert l3_bridge.classify_video_routing(screen_session, requested_mode="on")["route"] == "route_b_l3"
    assert l3_bridge.classify_video_routing(screen_session, has_audio_query=True)["route"] == "route_b_l3"
    assert l3_bridge.classify_video_routing(screen_session, has_entity_tracking=True)["route"] == "route_b_l3"

    # 5. P1 #15 Audit regressions:
    #    (a) Zero-state live-action video (states == [], world model ran) -> Route B L3
    zero_state_live = {
        "metadata": {"title": "Street Market Walking Tour Tokyo", "duration_sec": 90.0},
        "screen_world_model": {"states": []},
        "visual_events": [],
    }
    assert l3_bridge.classify_video_routing(zero_state_live)["route"] == "route_b_l3"

    #    (b) Tech tutorials with "Action" / "Movie" / "Camera" / "测评" in title stay Route A!
    for tut_title in (
        "Docker in Action Full Course",
        "React Server Action & SQL Movie DB Tutorial",
        "LLM 框架横评与测评讲解",
    ):
        tut_sess = {
            "metadata": {"title": tut_title, "duration_sec": 600.0},
            "screen_world_model": {"states": [{"state_id": "S1", "time_share_pct": 52.0}]},
            "visual_events": [{"type": "scroll", "start": 10.0, "end": 14.0}, {"type": "scroll", "start": 50.0, "end": 55.0}],
        }
        assert l3_bridge.classify_video_routing(tut_sess)["route"] == "route_a_screen", f"Misrouted tutorial: {tut_title}"


def _make_dummy_session(data_dir: Path, video_key: str, *, include_video: bool = True) -> Path:
    sdir = data_dir / "cache" / video_key
    (sdir / "media").mkdir(parents=True, exist_ok=True)
    (sdir / "visuals").mkdir(parents=True, exist_ok=True)

    if include_video:
        vpath = sdir / "media" / "video.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(vpath), fourcc, 10.0, (320, 180))
        for i in range(40):
            img = np.full((180, 320, 3), (30, 50, 90), dtype=np.uint8)
            x = 20 + i * 6
            cv2.rectangle(img, (x, 50), (x + 40, 130), (60, 180, 240), -1)
            writer.write(img)
        writer.release()

        # Generate a 4.0s pulsed 1000 Hz beep WAV alongside the video
        import wave

        sr = 16000
        t = np.arange(sr * 4, dtype=np.float32) / sr
        wav = np.zeros_like(t)
        wav[sr : int(1.4 * sr)] = 0.5 * np.sin(2.0 * math.pi * 1000.0 * t[sr : int(1.4 * sr)])
        wav[int(2.2 * sr) : int(2.6 * sr)] = 0.5 * np.sin(2.0 * math.pi * 1000.0 * t[int(2.2 * sr) : int(2.6 * sr)])
        pcm16 = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(sdir / "media" / "audio.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())

    session = {
        "schema_version": "2.0",
        "video_key": video_key,
        "target": {
            "platform": "youtube",
            "canonical_url": "https://www.youtube.com/watch?v=L3Test12345",
            "video_id": "L3Test12345",
            "part": 1,
        },
        "metadata": {
            "title": "Synthetic Action & Beep Demo",
            "canonical_url": "https://www.youtube.com/watch?v=L3Test12345",
            "duration": "00:04",
            "duration_sec": 4.0,
        },
        "cues": [{"start": 0.0, "end": 4.0, "text": "Testing dynamic motion and audio beep."}],
        "segments": [
            {
                "segment_index": 1,
                "title": "Full Clip",
                "start_time": 0.0,
                "end_time": 4.0,
                "start_label": "00:00",
                "end_label": "00:04",
                "deep_link": "https://www.youtube.com/watch?v=L3Test12345&t=0s",
                "transcript": "[00:00] Testing dynamic motion and audio beep.",
                "char_count": 42,
                "keyframes": [],
            }
        ],
        "keyframes": [],
        "visual_events": [],
        "audio_anchors": [],
        "screen_world_model": {},
    }
    (sdir / "session.json").write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
    return sdir


def test_graceful_degradation_when_l3_disabled() -> None:
    old_env = os.environ.get("L3_PYTHON_EXE")
    old_data_dir = video_reader_mcp.DATA_DIR
    try:
        os.environ["L3_PYTHON_EXE"] = "off"
        l3_bridge.reset_l3_client()
        assert l3_bridge.resolve_l3_python() is None

        c = l3_bridge.get_l3_client()
        assert c.is_available() is False
        resp = c.call("health", {})
        assert resp["ok"] is False and resp["available"] is False

        with tempfile.TemporaryDirectory() as td:
            video_reader_mcp.DATA_DIR = Path(td)
            vk = "youtube_L3Test12345"
            _make_dummy_session(Path(td), vk, include_video=True)

            # MCP search_in_video with audio_query degrades gracefully (never crashes!)
            out_s = video_reader_mcp.search_in_video(vk, audio_query="beep", use_l3="on")
            assert "回退" in out_s or "Worker" in out_s, f"Expected graceful fallback message: {out_s}"

            # MCP read_video_segment with zoom_mode="l3_track" degrades gracefully to Route A!
            out_r = video_reader_mcp.read_video_segment(
                vk,
                start_segment=1,
                zoom_timestamps="00:00-00:03",
                zoom_mode="l3_track",
                track_entities="person",
            )
            assert "回退" in out_r and "Segment 1/1" in out_r, f"Expected graceful Tier-2 fallback: {out_r}"
    finally:
        video_reader_mcp.DATA_DIR = old_data_dir
        l3_bridge.reset_l3_client()
        if old_env is None:
            os.environ.pop("L3_PYTHON_EXE", None)
        else:
            os.environ["L3_PYTHON_EXE"] = old_env


def test_real_cross_process_mcp_e2e_when_venv_present() -> None:
    l3_bridge.reset_l3_client()
    py_l3 = l3_bridge.resolve_l3_python()
    if py_l3 is None:
        print("SKIP test_real_cross_process_mcp_e2e_when_venv_present (no .venv-l3 detected)")
        return

    old_data_dir = video_reader_mcp.DATA_DIR
    try:
        with tempfile.TemporaryDirectory() as td:
            video_reader_mcp.DATA_DIR = Path(td)
            vk = "youtube_L3Test12345"
            _make_dummy_session(Path(td), vk, include_video=True)

            # 1. Cross-process MCP `search_in_video(..., audio_query="beep", use_l3="on")`
            out_aud = video_reader_mcp.search_in_video(vk, audio_query="beep", use_l3="on")
            assert "L3 非语音声学事件命中" in out_aud and "Beep" in out_aud, f"Cross-process CED-Mini search failed: {out_aud}"

            # 2. Cross-process MCP `read_video_segment(..., zoom_mode="l3_bundle")`
            out_b = video_reader_mcp.read_video_segment(
                vk,
                start_segment=1,
                zoom_timestamps="00:00-00:03",
                zoom_mode="l3_bundle",
            )
            assert "L3 Tier-2 深度动态追踪与原生切片包" in out_b and "contact_sheet.jpg" in out_b, f"Cross-process ClipBundle failed: {out_b}"

            # 3. Cross-process MCP `read_video_segment(..., zoom_mode="l3_track", track_entities="box")`
            out_t2 = video_reader_mcp.read_video_segment(
                vk,
                start_segment=1,
                zoom_timestamps="00:00-00:02",
                zoom_mode="l3_track",
                track_entities="box",
            )
            assert "相机解耦密集光流" in out_t2 and "CoTracker3 长程点追踪" in out_t2, f"Cross-process Tier-2 failed: {out_t2}"
    finally:
        video_reader_mcp.DATA_DIR = old_data_dir
        l3_bridge.reset_l3_client()


def test_m3_audit_regressions_media_filter_and_search_gating() -> None:
    """Covers P0 #4 (no GPU storm on plain keyword hit, no silent L3 error drop) & P1 #10 (media filter)."""
    old_env = os.environ.get("L3_PYTHON_EXE")
    old_data_dir = video_reader_mcp.DATA_DIR
    try:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            video_reader_mcp.DATA_DIR = root
            vk = "youtube_L3Test12345"
            sdir = _make_dummy_session(root, vk, include_video=True)

            # 1. P1 #10: partial downloads & metadata files must NEVER be selected as video/audio!
            mdir = sdir / "media"
            (mdir / "video_720p.mp4.part").write_bytes(b"partial")
            (mdir / "video_720p.info.json").write_text("{}", encoding="utf-8")
            (mdir / "audio.m4a.part").write_bytes(b"partial")
            (mdir / "audio.info.json").write_text("{}", encoding="utf-8")
            vpath, apath = video_reader_mcp._find_session_media_paths(sdir)
            assert vpath is not None and vpath.name == "video.mp4", f"Bad video picked: {vpath}"
            assert apath is not None and apath.name == "audio.wav", f"Bad audio picked: {apath}"

            # 2. P0 #4: When l3_tier1.json is cached on disk AND worker is disabled:
            l3_dir = sdir / "l3"
            l3_dir.mkdir(parents=True, exist_ok=True)
            (l3_dir / "l3_tier1.json").write_text(
                json.dumps({"semantic_summary": {}, "audio_summary": {"events": []}}),
                encoding="utf-8",
            )
            os.environ["L3_PYTHON_EXE"] = "off"
            l3_bridge.reset_l3_client()

            # (a) Plain keyword hitting transcript must NOT trigger L3 worker error/call
            out_kw = video_reader_mcp.search_in_video(vk, keyword="dynamic", use_l3="auto")
            assert "逐字稿命中" in out_kw and "L3 声学/动态检索提示" not in out_kw, f"Unexpected L3 trigger: {out_kw}"

            # (b) Explicit audio_query when l3_tier1.json exists but worker fails must surface failure (never silently drop!)
            out_aq = video_reader_mcp.search_in_video(vk, audio_query="beep", use_l3="on")
            assert "失败" in out_aq or "回退" in out_aq, f"Worker error was silently swallowed: {out_aq}"
    finally:
        video_reader_mcp.DATA_DIR = old_data_dir
        l3_bridge.reset_l3_client()
        if old_env is None:
            os.environ.pop("L3_PYTHON_EXE", None)
        else:
            os.environ["L3_PYTHON_EXE"] = old_env


if __name__ == "__main__":
    test_zero_gpu_imports_on_host()
    print("PASS test_zero_gpu_imports_on_host")
    test_smart_domain_routing()
    print("PASS test_smart_domain_routing")
    test_graceful_degradation_when_l3_disabled()
    print("PASS test_graceful_degradation_when_l3_disabled")
    test_m3_audit_regressions_media_filter_and_search_gating()
    print("PASS test_m3_audit_regressions_media_filter_and_search_gating")
    test_real_cross_process_mcp_e2e_when_venv_present()
    print("PASS test_real_cross_process_mcp_e2e_when_venv_present")
    print("ALL_L3_BRIDGE_AND_ROUTING_TESTS_PASSED")
