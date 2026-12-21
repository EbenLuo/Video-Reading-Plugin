"""Offline unit tests for L3 foundation: config, ModelHost, PyAV media_io, and HttpxRangeFile."""

from __future__ import annotations

import http.server
import math
import socketserver
import sys
import tempfile
import threading
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from l3.config import get_l3_paths  # noqa: E402
from l3.media_io import (  # noqa: E402
    HttpxRangeFile,
    cut_clip_av,
    decode_audio_to_16k_mono,
    decode_video_rgb_pts,
    probe_clip_integrity,
)
from l3.model_host import ModelHost  # noqa: E402


def _make_synthetic_video_and_audio(tmp: Path, duration_sec: float = 6.0, fps: int = 24) -> tuple[Path, Path]:
    vpath = tmp / "video_only.mp4"
    apath = tmp / "audio_only.m4a"
    n_frames = int(duration_sec * fps)

    with av.open(str(vpath), mode="w", format="mp4", options={"movflags": "faststart"}) as out:
        s = out.add_stream("libx264", rate=fps)
        s.width = 640
        s.height = 360
        s.pix_fmt = "yuv420p"
        s.options = {"preset": "ultrafast", "crf": "23"}
        for i in range(n_frames):
            img = np.zeros((360, 640, 3), dtype=np.uint8)
            x = int((i / max(1, n_frames - 1)) * 500)
            img[120:240, x : x + 80] = (240, 60, 40)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuv420p")
            frame.pts = i
            frame.time_base = Fraction(1, fps)
            for p in s.encode(frame):
                out.mux(p)
        for p in s.encode(None):
            out.mux(p)

    # Separate 48 kHz stereo 440 Hz tone in m4a (mimics Bilibili/YouTube separate DASH audio)
    sr = 48000
    total_samples = int(duration_sec * sr)
    t = np.arange(total_samples, dtype=np.float32) / sr
    tone = (0.25 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    stereo = np.stack([tone, tone], axis=0)

    with av.open(str(apath), mode="w", format="ipod", options={"movflags": "faststart"}) as out:
        a = out.add_stream("aac", rate=sr)
        a.layout = "stereo"
        pos = 0
        while pos < total_samples:
            chunk = stereo[:, pos : pos + 1024]
            if chunk.shape[1] < 1024:
                chunk = np.pad(chunk, ((0, 0), (0, 1024 - chunk.shape[1])))
            af = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
            af.sample_rate = sr
            af.pts = pos
            af.time_base = Fraction(1, sr)
            pos += 1024
            for p in a.encode(af):
                out.mux(p)
        for p in a.encode(None):
            out.mux(p)

    return vpath, apath


def test_dual_stream_clip_and_slowmo() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        vpath, apath = _make_synthetic_video_and_audio(tmp, duration_sec=6.0, fps=24)

        # 1. Decode RGB + PTS
        frames, ts, meta = decode_video_rgb_pts(vpath, target_fps=2.0, max_width=512, dim_align=16)
        assert len(frames) >= 10, f"Expected >=10 frames, got {len(frames)}"
        assert frames[0].shape[2] == 3 and frames[0].shape[1] % 16 == 0 and frames[0].shape[0] % 16 == 0
        assert meta["has_audio"] is False

        # 2. Decode 16k mono audio
        wav, adur = decode_audio_to_16k_mono(apath)
        assert wav.dtype == np.float32 and wav.ndim == 1
        assert abs(adur - 6.0) < 0.25

        # 3. Dual-stream frame-accurate cut [1.5, 4.5] (3.0s)
        clip_path = tmp / "clip_1x.mp4"
        res = cut_clip_av(vpath, clip_path, 1.5, 4.5, audio_source=apath)
        probe = probe_clip_integrity(clip_path)
        assert probe["moov_before_mdat"] is True, f"faststart missing: {probe}"
        assert probe["video"]["codec"] == "h264"
        assert probe["video"]["pix_fmt"] == "yuv420p"
        assert probe["audio"]["codec"] == "aac"
        assert abs(probe["duration_sec"] - 3.0) <= 0.15, f"Duration off: {probe}"
        assert probe["av_start_drift_ms"] <= 50.0, f"A/V drift too large: {probe}"
        assert res.has_audio is True and res.size_bytes <= 10 * 1024 * 1024

        # 4. 0.25x slowmo companion clip [2.0, 3.0] -> ~4.0s silent MP4
        slow_path = tmp / "clip_slowmo.mp4"
        sres = cut_clip_av(vpath, slow_path, 2.0, 3.0, audio_source=apath, slowmo_factor=0.25)
        sprobe = probe_clip_integrity(slow_path)
        assert sres.has_audio is False
        assert sprobe["audio"] == {}
        assert abs(sprobe["duration_sec"] - 4.0) <= 0.25, f"Slowmo duration off: {sprobe}"


def test_httpx_range_file_partial_fetch() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        vpath, _ = _make_synthetic_video_and_audio(tmp, duration_sec=6.0, fps=24)
        blob = vpath.read_bytes()

        class RangeHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def do_GET(self):
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    a_s, b_s = rng[6:].split("-", 1)
                    a = int(a_s)
                    b = int(b_s) if b_s else len(blob) - 1
                    b = min(b, len(blob) - 1)
                    part = blob[a : b + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {a}-{b}/{len(blob)}")
                    self.send_header("Content-Length", str(len(part)))
                    self.end_headers()
                    self.wfile.write(part)
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)

        with socketserver.TCPServer(("127.0.0.1", 0), RangeHandler) as srv:
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                rf = HttpxRangeFile(f"http://127.0.0.1:{port}/video.mp4", chunk_size=32_768)
                try:
                    out_clip = tmp / "range_clip.mp4"
                    res = cut_clip_av(rf, out_clip, 2.0, 4.0)
                    assert res.frame_count >= 40
                    assert rf.range_requests >= 2
                    assert rf.bytes_fetched > 0
                finally:
                    rf.close()
            finally:
                srv.shutdown()


def test_model_host_serial_lifecycle() -> None:
    host = ModelHost(keep_cpu_cache=False)
    events: list[str] = []

    class DummyModel:
        def __init__(self, name: str) -> None:
            self.name = name

        def to(self, dev: str) -> DummyModel:
            events.append(f"{self.name}->to({dev})")
            return self

    with host.stage("s1", "m1", lambda: DummyModel("m1"), on_gpu=True, unload_after=True) as (m1, r1):
        assert m1.name == "m1" and host.active_name == "m1"
        assert r1.stage == "s1"
    assert host.active_name is None
    assert "m1->to(cpu)" in events
    assert get_l3_paths().root.name == "video-l3-data"


if __name__ == "__main__":
    test_dual_stream_clip_and_slowmo()
    print("PASS test_dual_stream_clip_and_slowmo")
    test_httpx_range_file_partial_fetch()
    print("PASS test_httpx_range_file_partial_fetch")
    test_model_host_serial_lifecycle()
    print("PASS test_model_host_serial_lifecycle")
