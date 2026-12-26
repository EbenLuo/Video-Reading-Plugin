"""Tier-1 Whole-Video L3 Indexing Orchestrator (P1-Lite + P3 SigLIP2 NaFlex + P4 CED-Mini).

Enforces strict serial GPU execution via ModelHost and saves:
- `l3_tier1.json`   (schema_version="2.0-l3", camera shots, merged audio events, onset-visual clicks, novelty peaks, telemetry)
- `l3_semantic.npz` (SigLIP 2 Base-NaFlex float16 embeddings + logit_scale/bias + shot_ids + blank_mask)
- `l3_audio.npz`    (RMS dB + spectral flux z-score envelopes)
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .active_foveation import discover_l3_action_hotspots
from .audio_events import AudioAnalysisResult, analyze_audio_events, match_onset_visual_clicks
from .camera_motion import CameraMotionReport, analyze_camera_motion
from .config import apply_l3_cache_env
from .json_utils import dumps_strict_json
from .media_io import decode_audio_to_16k_mono, decode_video_rgb_pts
from .model_host import ModelHost, get_model_host
from .semantic_index import (
    DEFAULT_SIGLIP2_MODEL_ID,
    SigLIP2SemanticIndex,
    build_siglip2_index,
)

_SIBLING_AUDIO_EXTS = (".m4a", ".m4s", ".mp3", ".wav", ".opus", ".webm", ".aac", ".ogg", ".flac")


def _resolve_effective_tier1_duration(
    *,
    vmeta: dict[str, Any] | None,
    cam_report: CameraMotionReport,
    sem_idx: SigLIP2SemanticIndex | None,
    audio_res: AudioAnalysisResult | None,
    audio_summary: dict[str, Any] | None,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> float:
    """Computes robust media duration immune to under-reported/zero WebM or MPEG-TS container headers."""
    raw_meta = (vmeta or {}).get("duration_sec")
    try:
        meta_dur = float(raw_meta) if raw_meta is not None else 0.0
        if not math.isfinite(meta_dur) or meta_dur < 0.0:
            meta_dur = 0.0
    except (TypeError, ValueError):
        meta_dur = 0.0

    observed_peaks: list[float] = []
    if cam_report.timestamps:
        for t in cam_report.timestamps:
            if math.isfinite(float(t)):
                observed_peaks.append(float(t))
    for sh in cam_report.shots:
        if math.isfinite(float(sh.end_sec)):
            observed_peaks.append(float(sh.end_sec))
    if sem_idx is not None and len(sem_idx.timestamps) > 0:
        sem_max = float(np.nanmax(sem_idx.timestamps))
        if math.isfinite(sem_max):
            observed_peaks.append(sem_max)
    if audio_res is not None and math.isfinite(float(audio_res.duration_sec)) and audio_res.duration_sec > 0.0:
        observed_peaks.append(max(0.0, float(start_sec)) + float(audio_res.duration_sec))
    if isinstance(audio_summary, dict):
        as_dur = audio_summary.get("duration_sec")
        if as_dur is not None:
            try:
                fd = float(as_dur)
                if math.isfinite(fd) and fd > 0.0:
                    observed_peaks.append(max(0.0, float(start_sec)) + fd)
            except (TypeError, ValueError):
                pass
        for ev in audio_summary.get("events") or []:
            if isinstance(ev, dict):
                for ek in ("end_sec", "peak_sec"):
                    ev_t = ev.get(ek)
                    if ev_t is not None:
                        try:
                            ft = float(ev_t)
                            if math.isfinite(ft):
                                observed_peaks.append(ft)
                        except (TypeError, ValueError):
                            pass
        for clk in audio_summary.get("onset_visual_clicks") or []:
            if isinstance(clk, dict):
                for ck in ("visual_t", "t"):
                    ct = clk.get(ck)
                    if ct is not None:
                        try:
                            ft = float(ct)
                            if math.isfinite(ft):
                                observed_peaks.append(ft)
                        except (TypeError, ValueError):
                            pass

    max_observed_ts = max(observed_peaks, default=0.0)
    true_dur = max(meta_dur, max_observed_ts)
    if end_sec is not None and end_sec > start_sec:
        return min(float(end_sec), true_dur) if true_dur > 0.0 else float(end_sec)
    return true_dur


def _find_sibling_audio(video_path: Path) -> Path | None:
    """Auto-detects Bilibili/YouTube sibling separate audio files (e.g. `media/audio.m4a`) when video is video-only.

    Requires stem-matched `{stem}_audio{ext}` or `{stem}{ext}` in arbitrary user directories so a silent
    local file (e.g. `D:\\Downloads\\silent.mp4`) never ingests an unrelated `audio.mp3`; generic `audio{ext}`
    is permitted strictly inside `media/` session cache folders or `video*` split-stream filenames.
    """
    parent = video_path.parent
    stem = video_path.stem
    allow_generic_audio = parent.name.lower() == "media" or stem.lower().startswith("video")
    candidates: list[Path] = []
    for ext in _SIBLING_AUDIO_EXTS:
        candidates.append(parent / f"{stem}_audio{ext}")
        candidates.append(parent / f"{stem}{ext}")
        if allow_generic_audio:
            candidates.append(parent / f"audio{ext}")
    for c in candidates:
        if c != video_path and c.exists() and c.stat().st_size > 0:
            return c
    return None


def _assign_shot_ids(
    timestamps: list[float],
    cam: CameraMotionReport,
    *,
    frame_indices: list[int] | None = None,
) -> list[int]:
    """Maps each semantic frame cleanly to its shot_id without falling through gaps to the last shot."""
    if not cam.shots:
        return [-1] * len(timestamps)

    if frame_indices is not None and len(frame_indices) == len(timestamps):
        out_idx: list[int] = []
        for fi in frame_indices:
            matched = None
            for sh in cam.shots:
                if sh.start_idx <= fi <= sh.end_idx:
                    matched = sh.shot_id
                    break
            if matched is None:
                # Nearest shot by index distance
                matched = min(
                    cam.shots,
                    key=lambda sh: min(abs(fi - sh.start_idx), abs(fi - sh.end_idx)),
                ).shot_id
            out_idx.append(matched)
        return out_idx

    out: list[int] = []
    for t in timestamps:
        matched_sid = None
        for sh in cam.shots:
            if sh.start_sec - 1e-3 <= t <= sh.end_sec + 1e-3:
                matched_sid = sh.shot_id
                break
        if matched_sid is None:
            # Nearest shot boundary in time (NEVER silently jump to cam.shots[-1]!)
            matched_sid = min(
                cam.shots,
                key=lambda sh: min(abs(t - sh.start_sec), abs(t - sh.end_sec)),
            ).shot_id
        out.append(matched_sid)
    return out


def run_tier1_index(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    audio_path: str | Path | None = None,
    speech_cues: list[dict[str, Any]] | None = None,
    camera_fps: float = 2.0,
    semantic_fps: float = 1.0,
    max_num_patches: int = 256,
    siglip_batch_size: int = 32,
    siglip_model_id: str = DEFAULT_SIGLIP2_MODEL_ID,
    run_siglip: bool = True,
    run_audio: bool = True,
    host: ModelHost | None = None,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> dict[str, Any]:
    """Runs the complete Tier-1 L3 indexing pipeline on a local video/audio pair."""
    apply_l3_cache_env()
    vpath = Path(video_path)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    mh = host or get_model_host()
    t_total = time.perf_counter()

    # Stage 1: Single RGB decode @ camera_fps (512px wide) -> P1-Lite Camera Motion & Shot Cuts
    t0 = time.perf_counter()
    frames_cam, ts_cam, vmeta = decode_video_rgb_pts(
        vpath,
        target_fps=camera_fps,
        max_width=512,
        dim_align=2,
        start_sec=start_sec,
        end_sec=end_sec,
    )
    t_decode = time.perf_counter() - t0

    t0 = time.perf_counter()
    cam_report = analyze_camera_motion(frames_cam, ts_cam, work_width=512)
    t_cam = time.perf_counter() - t0

    # Extract semantic subset early and release full `frames_cam` list to reduce peak RAM!
    sem_frames: list[np.ndarray] = []
    sem_ts: list[float] = []
    sem_shots: list[int] = []
    if run_siglip and frames_cam:
        min_dt = (1.0 / float(semantic_fps)) if semantic_fps > 0 else 0.0
        shot_starts = {sh.start_idx for sh in cam_report.shots}
        sel_idx: list[int] = []
        last_t = -1e9
        for i, t in enumerate(ts_cam):
            if (i in shot_starts) or (t - last_t >= min_dt - 1e-3):
                sel_idx.append(i)
                last_t = t
        sem_frames = [frames_cam[i] for i in sel_idx]
        sem_ts = [ts_cam[i] for i in sel_idx]
        sem_shots = _assign_shot_ids(sem_ts, cam_report, frame_indices=sel_idx)
    frames_cam.clear()

    # Stage 2 (CPU ONNX CED-Mini + transients/prosody, 0 VRAM) & Stage 3 (GPU SigLIP 2 BF16 via ModelHost):
    # Overlap pure-CPU audio analysis with GPU SigLIP 2 visual indexing in a 1-worker ThreadPoolExecutor!
    audio_res: AudioAnalysisResult | None = None
    audio_npz_path: Path | None = None
    resolved_audio_path: Path | None = None
    onset_visual_clicks: list[dict[str, float]] = []
    t_audio = 0.0

    def _run_audio_stage() -> tuple[AudioAnalysisResult | None, Path | None, Path | None, float]:
        t_a0 = time.perf_counter()
        a_res_loc: AudioAnalysisResult | None = None
        a_npz_loc: Path | None = None
        res_a_loc: Path | None = None
        if audio_path is not None and Path(audio_path).exists():
            res_a_loc = Path(audio_path)
            a_src: Path = res_a_loc
        elif not vmeta.get("has_audio"):
            sib = _find_sibling_audio(vpath)
            res_a_loc = sib
            a_src = sib if sib is not None else vpath
        else:
            a_src = vpath

        wav, _ = decode_audio_to_16k_mono(a_src, start_sec=start_sec, end_sec=end_sec)
        if len(wav) > 0:
            a_res_loc = analyze_audio_events(wav, speech_cues=speech_cues, run_neural_tagger=True)
            a_npz_loc = a_res_loc.save_npz(out_p / "l3_audio.npz")
        return a_res_loc, a_npz_loc, res_a_loc, (time.perf_counter() - t_a0)

    sem_idx: SigLIP2SemanticIndex | None = None
    sem_npz_path: Path | None = None
    sem_telemetry: dict[str, Any] = {}
    novelty_peaks: list[dict[str, Any]] = []

    need_siglip = bool(run_siglip and sem_frames)
    audio_pool: ThreadPoolExecutor | None = None
    audio_fut: Future[tuple[AudioAnalysisResult | None, Path | None, Path | None, float]] | None = None
    try:
        if run_audio and need_siglip:
            audio_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="l3-tier1-audio")
            audio_fut = audio_pool.submit(_run_audio_stage)

        if need_siglip:
            sem_idx, sem_telemetry = build_siglip2_index(
                sem_frames,
                sem_ts,
                shot_ids=sem_shots,
                model_id=siglip_model_id,
                max_num_patches=max_num_patches,
                batch_size=siglip_batch_size,
                host=mh,
                unload_after=True,
            )
            sem_frames.clear()
            sem_npz_path = sem_idx.save_npz(out_p / "l3_semantic.npz")

            nz = sem_idx.novelty["novelty_z"]
            for idx in np.argsort(-nz)[:25]:
                zi = float(nz[int(idx)])
                if zi >= 1.5:
                    novelty_peaks.append(
                        {
                            "t": round(float(sem_idx.timestamps[int(idx)]), 3),
                            "novelty_z": round(zi, 3),
                            "shot_id": int(sem_idx.shot_ids[int(idx)]),
                        }
                    )
            novelty_peaks.sort(key=lambda x: x["t"])

        if audio_fut is not None:
            audio_res, audio_npz_path, resolved_audio_path, t_audio = audio_fut.result()
        elif run_audio:
            audio_res, audio_npz_path, resolved_audio_path, t_audio = _run_audio_stage()
    finally:
        if audio_pool is not None:
            audio_pool.shutdown(wait=True)

    if audio_res is not None and cam_report.frame_motion_energy:
        onset_visual_clicks = match_onset_visual_clicks(
            audio_res.onset_peaks,
            cam_report.timestamps,
            cam_report.frame_motion_energy,
        )

    total_elapsed = time.perf_counter() - t_total
    t_res_mb = max(
        float(sem_telemetry.get("torch_peak_reserved_mb") or 0.0),
        float(sem_telemetry.get("torch_peak_alloc_mb") or 0.0),
    )
    p_proc_mb = float(sem_telemetry.get("nvml_proc_peak_mb") or 0.0)
    nvml_peak_mb = (
        max(t_res_mb, p_proc_mb)
        if (t_res_mb > 0.0 or p_proc_mb > 0.0)
        else float(sem_telemetry.get("nvml_device_delta_mb") or 0.0)
    )
    nvml_device_peak_mb = float(sem_telemetry.get("nvml_device_peak_mb") or 0.0)

    audio_summary: dict[str, Any] = (
        audio_res.to_summary_dict() if audio_res else {"event_count": 0, "note": "no_audio"}
    )
    if onset_visual_clicks:
        audio_summary["onset_visual_clicks"] = onset_visual_clicks[:60]

    eff_duration_sec = _resolve_effective_tier1_duration(
        vmeta=vmeta,
        cam_report=cam_report,
        sem_idx=sem_idx,
        audio_res=audio_res,
        audio_summary=audio_summary,
        start_sec=start_sec,
        end_sec=end_sec,
    )

    novelty_curve: dict[str, Any] | None = None
    if sem_idx is not None and len(sem_idx.timestamps) > 0:
        novelty_curve = {
            "timestamps": sem_idx.timestamps,
            "novelty_norm": sem_idx.novelty["novelty_norm"],
        }

    action_hotspots = discover_l3_action_hotspots(
        cam_report=cam_report,
        audio_summary=audio_summary,
        novelty_peaks=novelty_peaks,
        novelty_curve=novelty_curve,
        speech_cues=speech_cues,
        duration_sec=eff_duration_sec,
    )

    manifest: dict[str, Any] = {
        "schema_version": "2.0-l3",
        "video_path": str(vpath.resolve()),
        "audio_path": str(resolved_audio_path.resolve()) if resolved_audio_path else None,
        "video_meta": vmeta,
        "camera_motion": cam_report.to_dict(),
        "audio_summary": audio_summary,
        "action_hotspots": action_hotspots,
        "action_hotspot_count": len(action_hotspots),
        "semantic_summary": {
            "model_id": siglip_model_id,
            "max_num_patches": max_num_patches,
            "indexed_frames": len(sem_idx.timestamps) if sem_idx else 0,
            "blank_frames": int(sem_idx.frame_is_blank.sum()) if sem_idx else 0,
            "logit_scale": round(sem_idx.logit_scale, 4) if sem_idx else None,
            "logit_bias": round(sem_idx.logit_bias, 4) if sem_idx else None,
            "novelty_peaks": novelty_peaks,
            "npz_path": str(sem_npz_path.resolve()) if sem_npz_path else None,
        },
        "audio_npz_path": str(audio_npz_path.resolve()) if audio_npz_path else None,
        "telemetry": {
            "total_elapsed_sec": round(total_elapsed, 3),
            "decode_sec": round(t_decode, 3),
            "camera_motion_sec": round(t_cam, 3),
            "audio_events_sec": round(t_audio, 3),
            "siglip2_stage": sem_telemetry,
            "effective_vram_peak_mb": round(nvml_peak_mb, 1),
            "nvml_device_peak_mb": round(nvml_device_peak_mb, 1),
        },
    }
    json_path = out_p / "l3_tier1.json"
    json_path.write_text(dumps_strict_json(manifest, indent=2), encoding="utf-8")
    return manifest
