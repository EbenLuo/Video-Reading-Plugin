"""PyAV-native media I/O: HttpxRangeFile, RGB+PTS decoding, 16kHz PCM audio, and frame-accurate MP4 clips.

Zero external `ffmpeg` CLI dependency (uses PyAV 19.x bundled FFmpeg libraries:
libx264, aac, opus, h264, vp9, av1, mp4 faststart).
"""

from __future__ import annotations

import email.utils
import io
import logging
import math
import os
import struct
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import av
import httpx
import numpy as np

logger = logging.getLogger("video_reader.l3.media_io")


class RangeUnsupportedError(RuntimeError):
    """Raised when a remote endpoint does not support HTTP byte-range seeking."""


def _parse_retry_after(header_val: str | None, default_sec: float) -> float:
    """Safely parses numeric or RFC HTTP-date Retry-After headers into [0.0, 5.0] seconds."""
    if not header_val:
        return min(5.0, max(0.0, default_sec))
    raw = header_val.strip()
    if not raw:
        return min(5.0, max(0.0, default_sec))
    try:
        val = float(raw)
        if not math.isfinite(val):
            return min(5.0, max(0.0, default_sec))
        return min(5.0, max(0.0, val))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return min(5.0, max(0.0, delta))
    except Exception:
        return min(5.0, max(0.0, default_sec))


class HttpxRangeFile(io.RawIOBase):
    """Thread-safe seekable binary file wrapper backed by streaming HTTP Range GETs via `httpx`.

    Advantages over raw `libavformat` HTTPS on Windows:
    - Honors Windows system/env proxies (`trust_env=True`, bypassed for loopback).
    - Streaming `_probe_size()` inspects HTTP status/Content-Length BEFORE reading body (no 200 OOM bomb).
    - Full CDN failover across `backup_urls` (including on HTTP 200 / RangeUnsupported & 429/503 retries).
    - Exact wire-level `bytes_fetched` telemetry and LRU block caching.
    """

    def __init__(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        backup_urls: list[str] | None = None,
        chunk_size: int = 1_048_576,
        max_cached_blocks: int = 24,
        timeout: float = 20.0,
    ) -> None:
        super().__init__()
        self._urls = [url] + [u for u in (backup_urls or []) if u and u != url]
        self._url_idx = 0
        self._headers = dict(headers or {})
        self._chunk_size = max(32_768, int(chunk_size))
        self._max_cached_blocks = max(4, int(max_cached_blocks))
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._full_file_cached = False
        self._pos = 0
        self._size: int | None = None
        self.bytes_fetched: int = 0
        self.range_requests: int = 0
        self._lock = threading.RLock()

        host = (urlparse(url).hostname or "").lower()
        use_env_proxy = host not in ("127.0.0.1", "localhost", "::1")
        self._client = httpx.Client(
            headers=self._headers,
            follow_redirects=True,
            timeout=timeout,
            trust_env=use_env_proxy,
        )
        try:
            self._probe_size()
        except Exception:
            self._client.close()
            super().close()
            raise

    @property
    def size(self) -> int:
        assert self._size is not None
        return self._size

    @property
    def current_url(self) -> str:
        return self._urls[self._url_idx]

    def _check_not_closed(self) -> None:
        if self.closed:
            raise ValueError("I/O operation on closed HttpxRangeFile.")

    def _store_full_body_into_blocks(self, body: bytes) -> None:
        """Splits a small HTTP-200 body into aligned `_chunk_size` blocks so zero re-fetches occur."""
        n_blocks = max(1, (len(body) + self._chunk_size - 1) // self._chunk_size)
        if self._max_cached_blocks < n_blocks:
            self._max_cached_blocks = n_blocks
        for bi in range(n_blocks):
            s = bi * self._chunk_size
            self._cache[bi] = body[s : s + self._chunk_size]
        self._full_file_cached = True

    def _probe_size(self) -> None:
        # Streaming tiny Range request (0-1) validates Range support & size WITHOUT downloading huge HTTP 200s!
        last_exc: Exception | None = None
        small_limit = self._chunk_size * 4
        for idx, url in enumerate(self._urls):
            self._url_idx = idx
            for attempt in range(3):
                try:
                    with self._client.stream("GET", url, headers={"Range": "bytes=0-1"}) as resp:
                        if resp.status_code in (429, 503):
                            wait_s = _parse_retry_after(resp.headers.get("retry-after"), 0.8 * (attempt + 1))
                            last_exc = httpx.HTTPStatusError(
                                f"HTTP {resp.status_code}", request=resp.request, response=resp
                            )
                            time.sleep(wait_s)
                            continue
                        if resp.status_code == 206:
                            cr = resp.headers.get("content-range", "")
                            if "/" in cr:
                                total_str = cr.rsplit("/", 1)[-1].strip()
                                if total_str.isdigit():
                                    body = resp.read()
                                    self._size = int(total_str)
                                    self.bytes_fetched += len(body)
                                    self.range_requests += 1
                                    return
                            last_exc = RangeUnsupportedError(
                                f"Malformed Content-Range header {cr!r} for {url}"
                            )
                            break
                        if resp.status_code == 200:
                            cl = resp.headers.get("content-length", "").strip()
                            if cl.isdigit() and int(cl) <= small_limit:
                                # Small file: read once safely and split into all aligned cache blocks
                                body = resp.read()
                                self._size = len(body)
                                self._store_full_body_into_blocks(body)
                                self.bytes_fetched += len(body)
                                self.range_requests += 1
                                return
                            # Reject WITHOUT reading body (prevents OOM bomb) and try backup URLs!
                            last_exc = RangeUnsupportedError(
                                f"Server ignored Range header (HTTP 200, len={cl or 'unknown'}) for {url}"
                            )
                            break
                        resp.raise_for_status()
                except RangeUnsupportedError as exc:
                    last_exc = exc
                    break
                except Exception as exc:
                    last_exc = exc
                    break
        if isinstance(last_exc, RangeUnsupportedError):
            raise last_exc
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
                with self._client.stream("GET", url, headers={"Range": f"bytes={start}-{end}"}) as resp:
                    if resp.status_code in (429, 503):
                        wait_s = _parse_retry_after(resp.headers.get("retry-after"), 0.8 * (attempt + 1))
                        last_exc = httpx.HTTPStatusError(
                            f"HTTP {resp.status_code}", request=resp.request, response=resp
                        )
                        time.sleep(wait_s)
                        continue
                    if resp.status_code == 200:
                        cl = resp.headers.get("content-length", "").strip()
                        if cl.isdigit() and int(cl) > self._chunk_size * 4:
                            last_exc = RangeUnsupportedError(
                                f"Server returned full HTTP 200 (len={cl}) during Range fetch for {url}"
                            )
                            continue
                        raw = resp.read()
                        self._url_idx = idx
                        self.bytes_fetched += len(raw)
                        self.range_requests += 1
                        self._store_full_body_into_blocks(raw)
                        return self._cache.get(block_idx, b"")
                    if resp.status_code != 206:
                        resp.raise_for_status()
                    data = resp.read()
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
        with self._lock:
            self._check_not_closed()
            return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        with self._lock:
            self._check_not_closed()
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
        with self._lock:
            self._check_not_closed()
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
        with self._lock:
            if not self.closed:
                try:
                    self._client.close()
                finally:
                    self._cache.clear()
                    super().close()


def _rewind_if_stream(source: Any) -> Any:
    if isinstance(source, Path):
        return str(source)
    if isinstance(source, io.IOBase) and source.seekable():
        source.seek(0)
    return source


def _even_dim(val: int, align: int = 2) -> int:
    align_i = int(align)
    if align_i < 1:
        raise ValueError(f"dim_align must be >= 1, got {align!r}")
    return max(align_i, (int(val) // align_i) * align_i)


def _scaled_dims(
    src_w: int,
    src_h: int,
    max_width: int | None,
    max_height: int | None,
    align: int = 2,
) -> tuple[int, int]:
    if int(align) < 1:
        raise ValueError(f"dim_align must be >= 1, got {align!r}")
    scale = 1.0
    if max_width and src_w > max_width:
        scale = min(scale, max_width / float(src_w))
    if max_height and src_h > max_height:
        scale = min(scale, max_height / float(src_h))
    w = _even_dim(round(src_w * scale), align=align)
    h = _even_dim(round(src_h * scale), align=align)
    return w, h


def decode_audio_to_16k_mono(
    audio_source: str | Path | io.IOBase,
    *,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> tuple[np.ndarray, float]:
    """Decodes an audio/video file or stream into 16 kHz mono float32 PCM via PyAV (zero torchaudio)."""
    if end_sec is not None and end_sec <= start_sec:
        return np.zeros((0,), dtype=np.float32), 0.0

    chunks: list[np.ndarray] = []
    resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)

    src = _rewind_if_stream(audio_source)
    first_chunk_t: float | None = None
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
            fdur = float(frame.samples) / max(1, int(frame.sample_rate))
            if end_sec is not None and ft > end_sec + 0.05:
                break
            if start_sec > 0.0 and ft + fdur < start_sec:
                continue
            if first_chunk_t is None:
                first_chunk_t = ft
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

    # Trim leading excess if the first decoded packet began before `start_sec`
    if first_chunk_t is not None and first_chunk_t < start_sec:
        lead_trim = int(round((start_sec - first_chunk_t) * 16000.0))
        if 0 < lead_trim < len(wav):
            wav = wav[lead_trim:]

    # Trim trailing excess whenever `end_sec` is specified (including when `start_sec == 0.0`)
    if end_sec is not None:
        max_samples = int(round(max(0.0, end_sec - max(0.0, start_sec)) * 16000.0))
        if len(wav) > max_samples > 0:
            wav = wav[:max_samples]

    return wav, float(len(wav)) / 16000.0


def _try_parallel_gop_decode_rgb_pts(
    local_path: Path,
    *,
    target_fps: float,
    max_width: int | None,
    max_height: int | None,
    dim_align: int,
    start_sec: float,
    end_sec: float | None,
    max_frames: int | None,
    max_workers: int = 6,
    min_span_sec: float = 30.0,
) -> tuple[list[np.ndarray], list[float], dict[str, Any]] | None:
    """Bit-exact (`max_px_diff == 0`) keyframe-aligned parallel GOP chunk decoder for local >=30s videos.

    Guarantees:
    - Closed-GOP IDR verification (`min_pts_from[idx] == pkt_pts`) prevents open-GOP missing-reference artifacts.
    - Every worker opens and closes its own `av.open(...)` inside a `with` block before thread join,
      eliminating Windows `WinError 32` file-handle leaks on `shutil.rmtree`.
    - Returns `None` to fall back cleanly to sequential decode on short clips, missing/duplicate PTS, or <4 IDR GOPs.
    """
    if target_fps <= 0 or max_workers <= 1:
        return None
    min_dt = 1.0 / float(target_fps)

    demux_pts: list[int] = []
    demux_is_key: list[bool] = []
    meta: dict[str, Any] = {}
    out_w = out_h = 0
    stream_tb: Fraction | None = None

    try:
        with av.open(str(local_path)) as container:
            video_streams = [s for s in container.streams if s.type == "video"]
            if not video_streams:
                return [], [], {"error": "no_video_stream"}
            stream = video_streams[0]
            if stream.time_base is None:
                return None
            stream_tb = Fraction(stream.time_base)
            src_w, src_h = int(stream.width or 0), int(stream.height or 0)
            if src_w <= 0 or src_h <= 0:
                return None
            out_w, out_h = _scaled_dims(src_w, src_h, max_width, max_height, align=dim_align)
            avg_fps = float(stream.average_rate) if stream.average_rate else 0.0
            duration = (
                float(container.duration / av.time_base)
                if container.duration
                else (
                    float(stream.duration * stream.time_base)
                    if (stream.duration and stream.time_base)
                    else 0.0
                )
            )
            eff_end = (
                min(duration, float(end_sec))
                if (end_sec is not None and duration > 0.0)
                else (float(end_sec) if end_sec is not None else duration)
            )
            if (eff_end - float(start_sec)) < float(min_span_sec):
                return None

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

            for pkt in container.demux(stream):
                if pkt.size == 0 and pkt.pts is None and pkt.dts is None:
                    continue
                if pkt.pts is None:
                    return None
                demux_pts.append(int(pkt.pts))
                demux_is_key.append(bool(pkt.is_keyframe))
    except Exception:
        return None

    n_pkts = len(demux_pts)
    if n_pkts < 16 or stream_tb is None or len(set(demux_pts)) != n_pkts:
        return None

    # Identify strictly closed-GOP IDR seek boundaries (`min(demux_pts[i:]) == demux_pts[i]`)
    closed_key_pts: list[int] = []
    running_min = demux_pts[-1]
    for idx in range(n_pkts - 1, -1, -1):
        p_cur = demux_pts[idx]
        if p_cur < running_min:
            running_min = p_cur
        if demux_is_key[idx] and p_cur == running_min:
            closed_key_pts.append(p_cur)
    closed_key_pts.reverse()
    closed_key_pts = sorted(set(closed_key_pts))
    if len(closed_key_pts) < 4:
        return None

    all_pts_sorted = sorted(demux_pts)
    wanted_pts: list[int] = []
    next_emit_t = float(start_sec)
    for p_i in all_pts_sorted:
        ft = float(p_i * stream_tb)
        if ft < start_sec - 1e-3:
            continue
        if end_sec is not None and ft > end_sec + 1e-3:
            break
        if wanted_pts and ft + 1e-4 < next_emit_t:
            continue
        wanted_pts.append(p_i)
        next_emit_t = ft + min_dt
        if max_frames and len(wanted_pts) >= max_frames:
            break

    if not wanted_pts:
        return [], [], meta
    if len(wanted_pts) < 8:
        return None

    first_wanted = wanted_pts[0]
    last_wanted = wanted_pts[-1]
    # Keep only closed-GOP keyframes spanning `[key_at_or_before(first_wanted) .. last_wanted]`
    start_ki = 0
    for ki, kp in enumerate(closed_key_pts):
        if kp <= first_wanted:
            start_ki = ki
        else:
            break
    relevant_keys = [kp for kp in closed_key_pts[start_ki:] if kp <= last_wanted]
    if start_ki == 0 and closed_key_pts[0] > first_wanted:
        relevant_keys = [all_pts_sorted[0]] + relevant_keys
    if len(relevant_keys) < 2:
        return None

    k_eff = min(int(max_workers), len(relevant_keys))
    if k_eff < 2:
        return None
    step_k = max(1, (len(relevant_keys) + k_eff - 1) // k_eff)
    chunk_bounds: list[tuple[bool, int, int | None]] = []
    for ci in range(0, len(relevant_keys), step_k):
        p_lo = relevant_keys[ci]
        p_hi = relevant_keys[ci + step_k] if (ci + step_k) < len(relevant_keys) else None
        can_seek = p_lo > all_pts_sorted[0]
        chunk_bounds.append((can_seek, p_lo, p_hi))

    wanted_set = set(wanted_pts)
    per_worker_threads = max(2, min(4, (os.cpu_count() or 8) // k_eff))

    def _decode_gop_chunk(spec: tuple[bool, int, int | None]) -> dict[int, tuple[np.ndarray, float]]:
        can_seek, p_lo, p_hi = spec
        chunk_wanted = {
            p for p in wanted_set if p >= p_lo and (p_hi is None or p < p_hi)
        }
        if not chunk_wanted:
            return {}
        max_wanted_p = max(chunk_wanted)
        out_map: dict[int, tuple[np.ndarray, float]] = {}
        reformatter = av.video.reformatter.VideoReformatter()
        with av.open(str(local_path)) as c:
            vs = [s for s in c.streams if s.type == "video"][0]
            vs.codec_context.thread_type = "AUTO"
            vs.codec_context.thread_count = per_worker_threads
            if can_seek and p_lo > 0:
                c.seek(p_lo, stream=vs, backward=True, any_frame=False)
            for frame in c.decode(vs):
                if frame.pts is None or frame.time is None:
                    continue
                fp = int(frame.pts)
                if fp < p_lo:
                    continue
                if fp in chunk_wanted:
                    rgb = reformatter.reformat(frame, width=out_w, height=out_h, format="rgb24").to_ndarray()
                    if not rgb.flags["C_CONTIGUOUS"]:
                        rgb = np.ascontiguousarray(rgb)
                    out_map[fp] = (rgb, float(frame.time))
                    if len(out_map) >= len(chunk_wanted):
                        break
                elif fp > max_wanted_p:
                    break
        return out_map

    merged_map: dict[int, tuple[np.ndarray, float]] = {}
    try:
        with ThreadPoolExecutor(max_workers=len(chunk_bounds), thread_name_prefix="pyav-gop") as pool:
            for part in pool.map(_decode_gop_chunk, chunk_bounds):
                merged_map.update(part)
    except Exception:
        return None

    if len(merged_map) != len(wanted_pts):
        return None

    frames_out = [merged_map[p][0] for p in wanted_pts]
    ts_out = [merged_map[p][1] for p in wanted_pts]
    return frames_out, ts_out, meta


def decode_video_rgb_pts(
    video_source: str | Path | io.IOBase,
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
    if int(dim_align) < 1:
        raise ValueError(f"dim_align must be >= 1, got {dim_align!r}")
    if not math.isfinite(target_fps) or target_fps < 0:
        raise ValueError(f"target_fps must be >= 0, got {target_fps!r}")
    if end_sec is not None and end_sec <= start_sec:
        return [], [], {"warning": "empty_window", "start_sec": start_sec, "end_sec": end_sec}

    if isinstance(video_source, (str, Path)) and target_fps > 0:
        local_p = Path(video_source)
        try:
            is_local_file = local_p.is_file()
        except OSError:
            is_local_file = False
        if is_local_file:
            par_res = _try_parallel_gop_decode_rgb_pts(
                local_p,
                target_fps=target_fps,
                max_width=max_width,
                max_height=max_height,
                dim_align=dim_align,
                start_sec=start_sec,
                end_sec=end_sec,
                max_frames=max_frames,
            )
            if par_res is not None:
                return par_res

    frames: list[np.ndarray] = []
    timestamps: list[float] = []
    meta: dict[str, Any] = {}

    src = _rewind_if_stream(video_source)
    min_dt = (1.0 / float(target_fps)) if target_fps > 0 else 0.0
    next_emit_t = float(start_sec)
    reformatter = av.video.reformatter.VideoReformatter()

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
            rgb = reformatter.reformat(frame, width=out_w, height=out_h, format="rgb24").to_ndarray()
            if not rgb.flags["C_CONTIGUOUS"]:
                rgb = np.ascontiguousarray(rgb)
            frames.append(rgb)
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


def _encode_reencode_clip(
    video_source: str | Path | io.IOBase,
    audio_source: str | Path | io.IOBase | None,
    out_path: Path,
    start_sec: float,
    end_sec: float,
    *,
    max_height: int = 720,
    crf: int = 21,
    preset: str = "veryfast",
    slowmo_factor: float = 1.0,
) -> ClipResult:
    """Frame-accurate libx264 (yuv420p) + AAC + faststart clip encoder with dual-stream sync."""
    if not math.isfinite(start_sec) or not math.isfinite(end_sec):
        raise ValueError(f"start_sec and end_sec must be finite, got {start_sec!r}, {end_sec!r}")
    if start_sec < 0.0:
        raise ValueError(f"start_sec must be >= 0, got {start_sec!r}")
    if end_sec <= start_sec:
        raise ValueError(f"Invalid clip window: end_sec ({end_sec}) must be > start_sec ({start_sec})")
    if not math.isfinite(slowmo_factor) or not (0.1 <= float(slowmo_factor) <= 1.0):
        raise ValueError(f"slowmo_factor must be in [0.1, 1.0], got {slowmo_factor!r}")

    slowmo = float(slowmo_factor)
    include_audio = slowmo >= 0.999
    tmp_path = out_path.with_suffix(".mp4.part")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if tmp_path.exists():
        tmp_path.unlink()

    v_arg = _rewind_if_stream(video_source)
    a_arg = _rewind_if_stream(audio_source) if (audio_source is not None and audio_source is not video_source) else None

    v_in = av.open(v_arg)
    a_in = None
    source_av_offset_ms: float | None = None
    try:
        v_streams = [s for s in v_in.streams if s.type == "video"]
        if not v_streams:
            raise ValueError("Input media has no video stream")
        v_stream = v_streams[0]
        v_stream.thread_type = "AUTO"

        # Resolve audio stream (either from separate audio_source or muxed inside video_source)
        a_stream = None
        if include_audio:
            if a_arg is not None:
                a_in = av.open(a_arg)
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
            ov.codec_context.width = out_w
            ov.codec_context.height = out_h
            ov.codec_context.pix_fmt = "yuv420p"
            ov.codec_context.time_base = v_tb
            ov.codec_context.options = {"preset": preset, "crf": str(crf), "profile": "high"}

            oa = None
            audio_codec_out = ""
            resampler = None
            if a_stream is not None:
                oa = out.add_stream("aac", rate=48000)
                oa.codec_context.layout = "stereo"
                oa.codec_context.bit_rate = 128_000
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

            if frame_count == 0 or v_first_t is None:
                raise ValueError(
                    f"No video frames decoded in requested window [{start_sec:.3f}, {end_sec:.3f}]"
                )

            for pkt in ov.encode(None):
                out.mux(pkt)

            # Anchor audio strictly to actual video span [v_first_t, v_last_t + 1 frame]
            # preserving authentic start offset (trim early samples; pad/offset late audio!)
            has_audio_written = False
            if a_stream is not None and oa is not None and resampler is not None:
                a_container = a_in if a_in is not None else v_in
                try:
                    a_container.seek(int(max(0.0, v_first_t - 0.5) * av.time_base), backward=True)
                except Exception:
                    pass

                a_tb = Fraction(1, 48000)
                v_frame_dur = 1.0 / float(out_rate)
                # NEVER exceed actual video duration when video ends earlier than requested end_sec
                a_end_target = min(end_sec, v_last_t + v_frame_dur)
                max_audio_samples = max(0, int(round((a_end_target - v_first_t) * 48000.0)))

                pcm_chunks: list[np.ndarray] = []
                first_a_t: float | None = None
                for aframe in a_container.decode(a_stream):
                    if aframe.time is None:
                        continue
                    at = float(aframe.time)
                    adur = float(aframe.samples) / max(1, int(aframe.sample_rate))
                    if at + adur <= v_first_t:
                        continue
                    if at >= a_end_target + 0.01:
                        break
                    if first_a_t is None:
                        first_a_t = at
                    for rframe in resampler.resample(aframe):
                        arr = np.ascontiguousarray(rframe.to_ndarray(), dtype=np.float32)
                        pcm_chunks.append(arr)
                for rframe in resampler.resample(None):
                    arr = np.ascontiguousarray(rframe.to_ndarray(), dtype=np.float32)
                    pcm_chunks.append(arr)

                if pcm_chunks and first_a_t is not None and max_audio_samples > 0:
                    pcm = np.concatenate(pcm_chunks, axis=1)  # (2, N) fltp stereo
                    source_av_offset_ms = round((first_a_t - v_first_t) * 1000.0, 2)

                    # Case 1: first decoded audio frame started slightly BEFORE v_first_t -> trim exact lead samples
                    if first_a_t < v_first_t:
                        trim_n = int(round((v_first_t - first_a_t) * 48000.0))
                        if trim_n >= pcm.shape[1]:
                            pcm = np.zeros((2, 0), dtype=np.float32)
                        elif trim_n > 0:
                            pcm = pcm[:, trim_n:]
                        start_pts = 0
                    # Case 2: audio genuinely starts AFTER v_first_t -> preserve true timeline position via PTS offset
                    # (so audio does NOT play early by 1500ms, AND probe_clip_integrity measures real sync offset!)
                    elif first_a_t > v_first_t + 0.005:
                        offset_samples = int(round((first_a_t - v_first_t) * 48000.0))
                        # Prepend exact silence ONLY if caller wants continuous PCM? No: use PTS offset so
                        # container edit-list starts audio cleanly at (first_a_t - v_first_t) without fake sound,
                        # and clip remaining audio so audio_span never exceeds video_span!
                        start_pts = offset_samples
                        max_audio_samples = max(0, max_audio_samples - offset_samples)
                    else:
                        start_pts = 0

                    if pcm.shape[1] > max_audio_samples:
                        pcm = pcm[:, :max_audio_samples]

                    a_pts = start_pts
                    pos = 0
                    total_s = pcm.shape[1]
                    while pos < total_s:
                        chunk = np.ascontiguousarray(pcm[:, pos : pos + 1024], dtype=np.float32)
                        af_out = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
                        af_out.sample_rate = 48000
                        af_out.pts = a_pts
                        af_out.time_base = a_tb
                        a_pts += chunk.shape[1]
                        pos += chunk.shape[1]
                        has_audio_written = True
                        for pkt in oa.encode(af_out):
                            out.mux(pkt)
                    if has_audio_written:
                        for pkt in oa.encode(None):
                            out.mux(pkt)

        if not tmp_path.exists():
            raise RuntimeError(f"PyAV failed to materialize encoded MP4 at {tmp_path}")
        os.replace(str(tmp_path), str(out_path))

        actual_start = v_first_t
        actual_dur = max(0.0, (v_last_t - actual_start) / slowmo)
        fetched = 0
        if isinstance(video_source, HttpxRangeFile):
            fetched += video_source.bytes_fetched
        if isinstance(audio_source, HttpxRangeFile) and audio_source is not video_source:
            fetched += audio_source.bytes_fetched

        extra_out: dict[str, Any] = {}
        if source_av_offset_ms is not None:
            extra_out["source_av_offset_ms"] = source_av_offset_ms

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
            extra=extra_out,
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
    video_source: str | Path | io.IOBase,
    out_path: str | Path,
    start_sec: float,
    end_sec: float,
    *,
    audio_source: str | Path | io.IOBase | None = None,
    max_height: int = 720,
    max_bytes: int = 10 * 1024 * 1024,
    crf: int = 21,
    preset: str = "veryfast",
    slowmo_factor: float = 1.0,
    strict_max_bytes: bool = False,
) -> ClipResult:
    """Produces a universal H.264/AAC faststart MP4 clip targeting <= `max_bytes` (default 10 MB).

    If Pass 1 exceeds `max_bytes`, progressive downscale/CRF retries transcode strictly from
    Pass 1's ALREADY-LOCAL file (zero second remote HTTP Range fetch!).
    """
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
        # Preserve original fetch & window metadata while transcoding locally from Pass-1 MP4!
        orig_bytes_fetched = res.bytes_fetched
        orig_actual_start = res.actual_start_sec
        orig_actual_end = res.actual_end_sec
        orig_av_offset = res.extra.get("source_av_offset_ms")
        local_src = out_p.with_suffix(".pass1.tmp.mp4")
        os.replace(str(out_p), str(local_src))
        ladder = [
            (min(max_height, 480), max(crf + 5, 26)),
            (min(max_height, 360), max(crf + 9, 30)),
            (min(max_height, 240), max(crf + 13, 34)),
        ]
        try:
            retries = 0
            local_dur = max(0.1, res.duration_sec + 0.5)
            for h_step, crf_step in ladder:
                retries += 1
                res = _encode_reencode_clip(
                    local_src,
                    None,
                    out_p,
                    0.0,
                    local_dur,
                    max_height=h_step,
                    crf=crf_step,
                    preset=preset,
                    slowmo_factor=1.0,  # slowmo already baked into local_src!
                )
                res.requested_start_sec = start_sec
                res.requested_end_sec = end_sec
                res.actual_start_sec = orig_actual_start
                res.actual_end_sec = orig_actual_end
                res.slowmo_factor = float(slowmo_factor)
                res.mode = "reencode" if slowmo_factor >= 0.999 else f"slowmo_{slowmo_factor:.2f}x"
                res.bytes_fetched = orig_bytes_fetched
                res.extra["size_cap_retry"] = True
                res.extra["size_cap_retry_steps"] = retries
                if orig_av_offset is not None:
                    res.extra["source_av_offset_ms"] = orig_av_offset
                if res.size_bytes <= max_bytes:
                    break
        finally:
            if local_src.exists():
                try:
                    local_src.unlink()
                except OSError:
                    pass

        if res.size_bytes > max_bytes:
            res.extra["size_cap_exceeded"] = True
            res.extra["max_bytes"] = int(max_bytes)
            if strict_max_bytes:
                raise ValueError(
                    f"Clip size ({res.size_bytes} B) still exceeds max_bytes ({max_bytes} B) "
                    f"after {res.extra.get('size_cap_retry_steps', 0)} downscale retries."
                )
    return res


def _walk_mp4_top_level_boxes(mp4_path: Path) -> dict[str, int]:
    """Walks ISO-BMFF top-level box headers in O(boxes) time and O(1) RAM (zero full-file read)."""
    offsets: dict[str, int] = {}
    file_size = mp4_path.stat().st_size
    with mp4_path.open("rb") as f:
        pos = 0
        while pos + 8 <= file_size:
            f.seek(pos)
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            box_size, box_type_b = struct.unpack(">I4s", hdr)
            box_type = box_type_b.decode("latin1", errors="ignore")
            if box_type not in offsets:
                offsets[box_type] = pos
            if box_size == 1:
                ext = f.read(8)
                if len(ext) < 8:
                    break
                box_size = struct.unpack(">Q", ext)[0]
                if box_size < 16:
                    break
            elif box_size == 0:
                # Box extends to EOF
                break
            elif box_size < 8:
                break
            pos += box_size
    return offsets


def probe_clip_integrity(mp4_path: str | Path) -> dict[str, Any]:
    """Verifies codec, yuv420p, AAC audio, true ISO-BMFF faststart (moov < mdat), duration & A/V sync."""
    p = Path(mp4_path)
    boxes = _walk_mp4_top_level_boxes(p)
    moov_pos = boxes.get("moov", -1)
    mdat_pos = boxes.get("mdat", -1)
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
            try:
                c.seek(0)
            except Exception:
                pass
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
        "video_span": [round(v_first or 0.0, 3), round(v_last or 0.0, 3)] if vs else None,
        "audio_span": [round(a_first or 0.0, 3), round(a_last or 0.0, 3)] if aus else None,
        "av_start_drift_ms": av_drift_ms,
    }
