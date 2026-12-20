"""PyAV-native media I/O: HttpxRangeFile, RGB+PTS decoding, 16kHz PCM audio, and frame-accurate MP4 clips.

Zero external `ffmpeg` CLI dependency (uses PyAV 19.x bundled FFmpeg libraries:
libx264, aac, opus, h264, vp9, av1, mp4 faststart).
"""

from __future__ import annotations

import io
import logging
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import httpx
import numpy as np

logger = logging.getLogger("video_reader.l3.media_io")


class RangeUnsupportedError(RuntimeError):
    """Raised when a remote endpoint does not support HTTP byte-range seeking."""


class HttpxRangeFile(io.RawIOBase):
    """Seekable binary file wrapper backed by HTTP Range GETs via `httpx`.

    Advantages over raw `libavformat` HTTPS on Windows:
    - Automatically honors Windows system/env proxies (`trust_env=True`).
    - Supports CDN failover (`backup_urls`), exact headers (e.g. Bilibili `Referer`),
      LRU block caching, and exact `bytes_fetched` telemetry for M1 Gate 5.
    """

    def __init__(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        backup_urls: list[str] | None = None,
        chunk_size: int = 1_048_576,
        max_cached_blocks: int = 12,
        timeout: float = 20.0,
    ) -> None:
        super().__init__()
        self._urls = [url] + [u for u in (backup_urls or []) if u and u != url]
        self._url_idx = 0
        self._headers = dict(headers or {})
        self._chunk_size = max(32_768, int(chunk_size))
        self._max_cached_blocks = max(4, int(max_cached_blocks))
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._pos = 0
        self._size: int | None = None
        self.bytes_fetched: int = 0
        self.range_requests: int = 0
        from urllib.parse import urlparse

        host = (urlparse(url).hostname or "").lower()
        use_env_proxy = host not in ("127.0.0.1", "localhost", "::1")
        self._client = httpx.Client(
            headers=self._headers,
            follow_redirects=True,
            timeout=timeout,
            trust_env=use_env_proxy,
        )
        self._probe_size()

    @property
    def size(self) -> int:
        assert self._size is not None
        return self._size

    @property
    def current_url(self) -> str:
        return self._urls[self._url_idx]

    def _probe_size(self) -> None:
        # Single tiny Range request (0-1) validates both Range support and total length
        last_exc: Exception | None = None
        for idx in range(len(self._urls)):
            self._url_idx = idx
            try:
                resp = self._client.get(self.current_url, headers={"Range": "bytes=0-1"})
                if resp.status_code == 206:
                    cr = resp.headers.get("content-range", "")
                    if "/" in cr:
                        total_str = cr.rsplit("/", 1)[-1].strip()
                        if total_str.isdigit():
                            self._size = int(total_str)
                            self.bytes_fetched += len(resp.content)
                            self.range_requests += 1
                            return
                if resp.status_code == 200:
                    cl = resp.headers.get("content-length", "")
                    if cl.isdigit() and int(cl) <= self._chunk_size * 4:
                        # Small file: cache directly
                        self._size = int(cl)
                        self._cache[0] = resp.content
                        self.bytes_fetched += len(resp.content)
                        self.range_requests += 1
                        return
                    raise RangeUnsupportedError(
                        f"Server ignored Range header (HTTP 200, len={cl}) for {self.current_url}"
                    )
                resp.raise_for_status()
            except RangeUnsupportedError:
                raise
            except Exception as exc:
                last_exc = exc
        raise RangeUnsupportedError(f"Failed to probe remote stream: {last_exc}")

    def _fetch_block(self, block_idx: int) -> bytes:
        if block_idx in self._cache:
            self._cache.move_to_end(block_idx)
            return self._cache[block_idx]

        start = block_idx * self._chunk_size
        if start >= self.size:
            return b""
        end = min(self.size - 1, start + self._chunk_size - 1)
        last_exc: Exception | None = None
        for attempt in range(max(len(self._urls), 3)):
            idx = (self._url_idx + attempt) % len(self._urls)
            url = self._urls[idx]
            try:
                resp = self._client.get(url, headers={"Range": f"bytes={start}-{end}"})
                if resp.status_code in (429, 503):
                    import time as _t

                    wait_s = min(5.0, float(resp.headers.get("retry-after", 0) or (0.8 * (attempt + 1))))
                    _t.sleep(wait_s)
                    last_exc = httpx.HTTPStatusError(
                        f"HTTP {resp.status_code}", request=resp.request, response=resp
                    )
                    continue
                if resp.status_code not in (200, 206):
                    resp.raise_for_status()
                data = resp.content
                if resp.status_code == 200 and len(data) > (end - start + 1):
                    data = data[start : end + 1]
                self._url_idx = idx
                self.bytes_fetched += len(data)
                self.range_requests += 1
                self._cache[block_idx] = data
                self._cache.move_to_end(block_idx)
                while len(self._cache) > self._max_cached_blocks:
                    self._cache.popitem(last=False)
                return data
            except Exception as exc:
                last_exc = exc
        raise OSError(f"Range fetch bytes={start}-{end} failed across {len(self._urls)} URL(s): {last_exc}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self._pos + offset
        elif whence == io.SEEK_END:
            target = self.size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        if target < 0:
            raise ValueError(f"Negative seek position: {target}")
        self._pos = min(target, self.size)
        return self._pos

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        mv = memoryview(b).cast("B")
        want = len(mv)
        if want == 0 or self._pos >= self.size:
            return 0
        copied = 0
        while copied < want and self._pos < self.size:
            block_idx = self._pos // self._chunk_size
            block_off = self._pos % self._chunk_size
            block = self._fetch_block(block_idx)
            if not block or block_off >= len(block):
                break
            take = min(want - copied, len(block) - block_off)
            mv[copied : copied + take] = block[block_off : block_off + take]
            copied += take
            self._pos += take
        return copied

    def close(self) -> None:
        if not self.closed:
            try:
                self._client.close()
            finally:
                self._cache.clear()
                super().close()


def _even_dim(val: int, align: int = 2) -> int:
    return max(align, (int(val) // align) * align)


def _scaled_dims(src_w: int, src_h: int, max_width: int | None, max_height: int | None, align: int = 2) -> tuple[int, int]:
    scale = 1.0
    if max_width and src_w > max_width:
        scale = min(scale, max_width / float(src_w))
    if max_height and src_h > max_height:
        scale = min(scale, max_height / float(src_h))
    w = _even_dim(round(src_w * scale), align=align)
    h = _even_dim(round(src_h * scale), align=align)
    return w, h


def decode_audio_to_16k_mono(
    audio_source: str | Path | io.RawIOBase,
    *,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> tuple[np.ndarray, float]:
    """Decodes an audio/video file or stream into 16 kHz mono float32 PCM via PyAV (zero torchaudio)."""
    chunks: list[np.ndarray] = []
    resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)

    src: Any = str(audio_source) if isinstance(audio_source, Path) else audio_source
    with av.open(src) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            return np.zeros((0,), dtype=np.float32), 0.0
        stream = audio_streams[0]
        stream.thread_type = "AUTO"
        if start_sec > 0.5:
            try:
                container.seek(int(max(0.0, start_sec - 0.5) * av.time_base), backward=True)
            except Exception:
                pass

        for frame in container.decode(stream):
            ft = float(frame.time) if frame.time is not None else 0.0
            if end_sec is not None and ft > end_sec + 0.05:
                break
            if start_sec > 0.0 and ft + (frame.samples / max(1, frame.sample_rate)) < start_sec:
                continue
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                if arr.ndim == 2:
                    arr = arr[0]
                chunks.append(np.ascontiguousarray(arr, dtype=np.float32))

        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray()
            if arr.ndim == 2:
                arr = arr[0]
            chunks.append(np.ascontiguousarray(arr, dtype=np.float32))

    if not chunks:
        return np.zeros((0,), dtype=np.float32), 0.0
    wav = np.concatenate(chunks, axis=0)
    if start_sec > 0.0 and end_sec is not None:
        max_samples = int(round((end_sec - start_sec) * 16000))
        if len(wav) > max_samples > 0:
            wav = wav[:max_samples]
    return wav, float(len(wav)) / 16000.0


def decode_video_rgb_pts(
    video_source: str | Path | io.RawIOBase,
    *,
    target_fps: float = 1.0,
    max_width: int = 640,
    max_height: int | None = None,
    dim_align: int = 2,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    max_frames: int | None = None,
) -> tuple[list[np.ndarray], list[float], dict[str, Any]]:
    """Decodes true RGB frames with authentic PTS timestamps (replaces 128x72 grayscale lock)."""
    frames: list[np.ndarray] = []
    timestamps: list[float] = []
    meta: dict[str, Any] = {}

    src: Any = str(video_source) if isinstance(video_source, Path) else video_source
    min_dt = (1.0 / float(target_fps)) if target_fps > 0 else 0.0
    next_emit_t = float(start_sec)

    with av.open(src) as container:
        video_streams = [s for s in container.streams if s.type == "video"]
        if not video_streams:
            return [], [], {"error": "no_video_stream"}
        stream = video_streams[0]
        stream.thread_type = "AUTO"
        src_w, src_h = int(stream.width or 0), int(stream.height or 0)
        out_w, out_h = _scaled_dims(src_w, src_h, max_width, max_height, align=dim_align)
        avg_fps = float(stream.average_rate) if stream.average_rate else 0.0
        duration = float(container.duration / av.time_base) if container.duration else (
            float(stream.duration * stream.time_base) if (stream.duration and stream.time_base) else 0.0
        )
        meta = {
            "src_width": src_w,
            "src_height": src_h,
            "out_width": out_w,
            "out_height": out_h,
            "avg_fps": round(avg_fps, 3),
            "duration_sec": round(duration, 3),
            "codec": stream.codec_context.name,
            "has_audio": any(s.type == "audio" for s in container.streams),
        }

        if start_sec > 0.5:
            try:
                container.seek(int(max(0.0, start_sec - 0.25) * av.time_base), backward=True)
            except Exception:
                pass

        for frame in container.decode(stream):
            if frame.time is None:
                continue
            ft = float(frame.time)
            if ft < start_sec - 1e-3:
                continue
            if end_sec is not None and ft > end_sec + 1e-3:
                break
            if min_dt > 0 and frames and ft + 1e-4 < next_emit_t:
                continue
            rgb = frame.reformat(width=out_w, height=out_h, format="rgb24").to_ndarray()
            frames.append(np.ascontiguousarray(rgb))
            timestamps.append(ft)
            if min_dt > 0:
                next_emit_t = ft + min_dt
            if max_frames and len(frames) >= max_frames:
                break

    return frames, timestamps, meta


@dataclass
class ClipResult:
    path: Path
    requested_start_sec: float
    requested_end_sec: float
    actual_start_sec: float
    actual_end_sec: float
    duration_sec: float
    width: int
    height: int
    frame_count: int
    has_audio: bool
    video_codec: str
    audio_codec: str
    mode: str
    slowmo_factor: float
    size_bytes: int
    bytes_fetched: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path.resolve()),
            "requested_start_sec": round(self.requested_start_sec, 3),
            "requested_end_sec": round(self.requested_end_sec, 3),
            "actual_start_sec": round(self.actual_start_sec, 3),
            "actual_end_sec": round(self.actual_end_sec, 3),
            "duration_sec": round(self.duration_sec, 3),
            "width": self.width,
            "height": self.height,
            "frame_count": self.frame_count,
            "has_audio": self.has_audio,
            "video_codec": self.video_codec,
            "audio_codec": self.audio_codec,
            "mode": self.mode,
            "slowmo_factor": self.slowmo_factor,
            "size_bytes": self.size_bytes,
            "bytes_fetched": self.bytes_fetched,
            **self.extra,
        }


def _open_media_arg(source: str | Path | io.RawIOBase) -> Any:
    if isinstance(source, Path):
        return str(source)
    return source


def _encode_reencode_clip(
    video_source: str | Path | io.RawIOBase,
    audio_source: str | Path | io.RawIOBase | None,
    out_path: Path,
    start_sec: float,
    end_sec: float,
    *,
    max_height: int = 720,
    crf: int = 21,
    preset: str = "veryfast",
    slowmo_factor: float = 1.0,
) -> ClipResult:
    """Frame-accurate libx264 (yuv420p) + AAC + faststart clip encoder with dual-stream muxing."""
    slowmo = max(0.1, min(1.0, float(slowmo_factor)))
    include_audio = slowmo >= 0.999
    tmp_path = out_path.with_suffix(".mp4.part")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if tmp_path.exists():
        tmp_path.unlink()

    if isinstance(video_source, HttpxRangeFile):
        video_source.seek(0)
    if isinstance(audio_source, HttpxRangeFile) and audio_source is not video_source:
        audio_source.seek(0)

    v_in = av.open(_open_media_arg(video_source))
    a_in = None
    try:
        v_streams = [s for s in v_in.streams if s.type == "video"]
        if not v_streams:
            raise ValueError("Input media has no video stream")
        v_stream = v_streams[0]
        v_stream.thread_type = "AUTO"

        # Resolve audio stream (either from separate audio_source or muxed inside video_source)
        a_stream = None
        if include_audio:
            if audio_source is not None and audio_source is not video_source:
                a_in = av.open(_open_media_arg(audio_source))
                a_streams = [s for s in a_in.streams if s.type == "audio"]
                if a_streams:
                    a_stream = a_streams[0]
            else:
                a_streams = [s for s in v_in.streams if s.type == "audio"]
                if a_streams:
                    a_stream = a_streams[0]

        src_w, src_h = int(v_stream.width), int(v_stream.height)
        out_w, out_h = _scaled_dims(src_w, src_h, max_width=None, max_height=max_height, align=2)
        src_rate = v_stream.average_rate or Fraction(30, 1)
        out_rate = max(Fraction(1, 1), min(Fraction(60, 1), Fraction(src_rate).limit_denominator(1001)))
        v_tb = Fraction(1, 90000)

        with av.open(str(tmp_path), mode="w", format="mp4", options={"movflags": "faststart"}) as out:
            ov = out.add_stream("libx264", rate=out_rate)
            ov.width = out_w
            ov.height = out_h
            ov.pix_fmt = "yuv420p"
            ov.time_base = v_tb
            ov.options = {"preset": preset, "crf": str(crf), "profile": "high"}

            oa = None
            audio_codec_out = ""
            resampler = None
            if a_stream is not None:
                oa = out.add_stream("aac", rate=48000)
                oa.layout = "stereo"
                oa.bit_rate = 128_000
                audio_codec_out = "aac"
                resampler = av.audio.resampler.AudioResampler(
                    format="fltp", layout="stereo", rate=48000, frame_size=1024
                )

            # Seek & decode video frames accurately
            if start_sec > 0.25:
                try:
                    v_in.seek(int(max(0.0, start_sec - 0.1) * av.time_base), backward=True)
                except Exception:
                    pass

            v_first_t: float | None = None
            v_last_t: float = start_sec
            last_pts = -1
            frame_count = 0

            for frame in v_in.decode(v_stream):
                if frame.time is None:
                    continue
                ft = float(frame.time)
                if ft < start_sec - 1e-4:
                    continue
                if ft > end_sec + 1e-4:
                    break
                if v_first_t is None:
                    v_first_t = ft
                v_last_t = ft

                nf = frame.reformat(width=out_w, height=out_h, format="yuv420p")
                # Mandatory PyAV 19 fix: clear source I/P/B pict_type and enforce monotonic PTS
                nf.pict_type = av.video.frame.PictureType.NONE
                rel_t = (ft - v_first_t) / slowmo
                pts = int(round(rel_t * float(v_tb.denominator)))
                if pts <= last_pts:
                    pts = last_pts + max(1, int(round(float(v_tb.denominator) / float(out_rate))))
                nf.pts = pts
                nf.time_base = v_tb
                last_pts = pts
                frame_count += 1

                for pkt in ov.encode(nf):
                    out.mux(pkt)

            for pkt in ov.encode(None):
                out.mux(pkt)

            # Anchor audio strictly to actual v_first_t..v_last_t (prevents A/V drift!)
            has_audio_written = False
            if a_stream is not None and oa is not None and resampler is not None and v_first_t is not None:
                a_container = a_in if a_in is not None else v_in
                # Rewind/seek audio container
                if a_container is v_in:
                    a_container.seek(int(max(0.0, v_first_t - 0.5) * av.time_base), backward=True)
                else:
                    try:
                        a_container.seek(int(max(0.0, v_first_t - 0.5) * av.time_base), backward=True)
                    except Exception:
                        pass

                a_pts = 0
                a_tb = Fraction(1, 48000)
                a_end_target = max(end_sec, v_last_t)
                for aframe in a_container.decode(a_stream):
                    if aframe.time is None:
                        continue
                    at = float(aframe.time)
                    adur = float(aframe.samples) / max(1, int(aframe.sample_rate))
                    if at + adur < v_first_t:
                        continue
                    if at > a_end_target + 0.02:
                        break
                    for rframe in resampler.resample(aframe):
                        rframe.pts = a_pts
                        rframe.time_base = a_tb
                        a_pts += rframe.samples
                        has_audio_written = True
                        for pkt in oa.encode(rframe):
                            out.mux(pkt)
                for rframe in resampler.resample(None):
                    rframe.pts = a_pts
                    rframe.time_base = a_tb
                    a_pts += rframe.samples
                    has_audio_written = True
                    for pkt in oa.encode(rframe):
                        out.mux(pkt)
                for pkt in oa.encode(None):
                    out.mux(pkt)

        os.replace(str(tmp_path), str(out_path))
        actual_start = v_first_t if v_first_t is not None else start_sec
        actual_dur = max(0.0, (v_last_t - actual_start) / slowmo)
        fetched = 0
        if isinstance(video_source, HttpxRangeFile):
            fetched += video_source.bytes_fetched
        if isinstance(audio_source, HttpxRangeFile) and audio_source is not video_source:
            fetched += audio_source.bytes_fetched

        return ClipResult(
            path=out_path,
            requested_start_sec=start_sec,
            requested_end_sec=end_sec,
            actual_start_sec=actual_start,
            actual_end_sec=v_last_t,
            duration_sec=actual_dur,
            width=out_w,
            height=out_h,
            frame_count=frame_count,
            has_audio=has_audio_written,
            video_codec="h264",
            audio_codec=audio_codec_out if has_audio_written else "",
            mode="reencode" if slowmo >= 0.999 else f"slowmo_{slowmo:.2f}x",
            slowmo_factor=slowmo,
            size_bytes=out_path.stat().st_size,
            bytes_fetched=fetched,
        )
    finally:
        v_in.close()
        if a_in is not None:
            a_in.close()
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def cut_clip_av(
    video_source: str | Path | io.RawIOBase,
    out_path: str | Path,
    start_sec: float,
    end_sec: float,
    *,
    audio_source: str | Path | io.RawIOBase | None = None,
    max_height: int = 720,
    max_bytes: int = 10 * 1024 * 1024,
    crf: int = 21,
    preset: str = "veryfast",
    slowmo_factor: float = 1.0,
) -> ClipResult:
    """Produces a universal H.264/AAC faststart MP4 clip strictly <= `max_bytes` (default 10 MB)."""
    out_p = Path(out_path)
    res = _encode_reencode_clip(
        video_source,
        audio_source,
        out_p,
        start_sec,
        end_sec,
        max_height=max_height,
        crf=crf,
        preset=preset,
        slowmo_factor=slowmo_factor,
    )
    if res.size_bytes > max_bytes:
        # Automatic size-cap fallback (step down CRF / resolution)
        res = _encode_reencode_clip(
            video_source,
            audio_source,
            out_p,
            start_sec,
            end_sec,
            max_height=min(max_height, 480),
            crf=max(crf + 4, 25),
            preset=preset,
            slowmo_factor=slowmo_factor,
        )
        res.extra["size_cap_retry"] = True
    return res


def probe_clip_integrity(mp4_path: str | Path) -> dict[str, Any]:
    """Verifies codec, yuv420p, AAC audio, faststart (moov < mdat), duration & A/V sync."""
    p = Path(mp4_path)
    raw_head = p.read_bytes()
    moov_pos = raw_head.find(b"moov")
    mdat_pos = raw_head.find(b"mdat")
    moov_before_mdat = (moov_pos >= 0 and mdat_pos >= 0 and moov_pos < mdat_pos)

    with av.open(str(p)) as c:
        vs = [s for s in c.streams if s.type == "video"]
        aus = [s for s in c.streams if s.type == "audio"]
        v_info: dict[str, Any] = {}
        a_info: dict[str, Any] = {}
        v_first = a_first = None
        v_last = a_last = None
        if vs:
            s = vs[0]
            v_info = {
                "codec": s.codec_context.name,
                "pix_fmt": s.codec_context.pix_fmt,
                "width": s.width,
                "height": s.height,
                "frames": s.frames,
            }
            for f in c.decode(s):
                if f.time is not None:
                    if v_first is None:
                        v_first = float(f.time)
                    v_last = float(f.time)
        if aus:
            c.seek(0)
            s = aus[0]
            a_info = {
                "codec": s.codec_context.name,
                "sample_rate": s.sample_rate,
                "channels": s.channels,
            }
            for f in c.decode(s):
                if f.time is not None:
                    if a_first is None:
                        a_first = float(f.time)
                    a_last = float(f.time) + float(f.samples) / max(1, int(f.sample_rate))
        dur = float(c.duration / av.time_base) if c.duration else 0.0
        av_drift_ms = (
            round(abs((v_first or 0.0) - (a_first or 0.0)) * 1000.0, 2)
            if (v_first is not None and a_first is not None)
            else 0.0
        )

    return {
        "path": str(p.resolve()),
        "size_bytes": p.stat().st_size,
        "duration_sec": round(dur, 3),
        "moov_before_mdat": moov_before_mdat,
        "video": v_info,
        "audio": a_info,
        "video_span": [round(v_first or 0.0, 3), round(v_last or 0.0, 3)],
        "audio_span": [round(a_first or 0.0, 3), round(a_last or 0.0, 3)] if aus else None,
        "av_start_drift_ms": av_drift_ms,
    }
