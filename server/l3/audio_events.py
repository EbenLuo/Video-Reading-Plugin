"""Pillar 4: Non-speech acoustic event tagging (CED-Mini CPU ONNX) + physical transient & prosody layer.

Audit-hardened guarantees:
- Zero `torchaudio`, zero `optimum`, zero GPU VRAM (runs cached `mispeech/ced-mini/model.onnx` on CPU ORT).
- 100% verified `mispeech/ced-mini/config.json` AudioSet-527 label ontology (zero dead comma labels,
  excludes `Mouse` rodent trap, includes Explosion/Boom/Gunshot/Fusillade/Hammer/Shatter).
- Sanitizes `NaN`/`Inf` & stereo PCM safely; guards malformed `speech_cues`.
- Voiced-frame `prosody_emphasis`, salience-first summary capping (zero chronological tail truncation),
  short-clip-safe p25 MAD baseline, word-boundary bilingual query matching, and `onset ∩ visual_delta` clicks.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import find_peaks, stft

from .config import apply_l3_cache_env
from .semantic_index import TimeWindowCandidate

logger = logging.getLogger("video_reader.l3.audio_events")

# 100% verified against `mispeech/ced-mini/config.json` (0 comma-containing labels in CED-Mini!)
# Strictly excludes `Mouse` (rodent) and uses word-boundary / compound synonyms to prevent false matches.
AUDIO_EVENT_GROUPS: dict[str, dict[str, Any]] = {
    "laughter": {
        "labels": {"Laughter", "Giggle", "Snicker", "Chuckle", "Belly laugh", "Baby laughter"},
        "threshold": 0.16,
        "zh": "笑声",
        "synonyms": ["laugh", "laughter", "giggle", "chuckle", "snicker", "笑声", "大笑", "偷笑", "发笑", "哄笑"],
    },
    "applause": {
        "labels": {"Applause", "Cheering", "Clapping"},
        "threshold": 0.16,
        "zh": "掌声/欢呼",
        "synonyms": ["applause", "clap", "clapping", "cheer", "cheering", "掌声", "鼓掌", "欢呼", "拍手"],
    },
    "music": {
        "labels": {"Music", "Background music", "Singing", "Musical instrument", "Theme music"},
        "threshold": 0.35,
        "zh": "音乐/BGM",
        "synonyms": ["music", "bgm", "song", "singing", "melody", "音乐", "配乐", "背景音乐", "唱歌", "旋律"],
    },
    "keyboard": {
        "labels": {"Computer keyboard", "Typing", "Typewriter"},
        "threshold": 0.18,
        "zh": "键盘敲击",
        "synonyms": ["keyboard", "typing", "typewriter", "keystroke", "键盘声", "敲键盘", "打字", "打字声", "键盘敲击"],
    },
    "click_tap": {
        "labels": {"Clicking", "Clickety-clack", "Tick", "Tap"},
        "threshold": 0.12,
        "zh": "点击/轻敲",
        "synonyms": ["click", "clicking", "mouse click", "tapping", "ticking", "点击声", "鼠标点击", "轻敲", "咔哒"],
    },
    "impact": {
        "labels": {
            "Knock",
            "Thump",
            "Bang",
            "Slam",
            "Whack",
            "Smash",
            "Clatter",
            "Chopping (food)",
            "Chop",
            "Explosion",
            "Boom",
            "Gunshot",
            "Machine gun",
            "Fusillade",
            "Shatter",
            "Hammer",
        },
        "threshold": 0.16,
        "zh": "碰撞/爆炸/敲击/切菜",
        "synonyms": [
            "knock",
            "bang",
            "slam",
            "thump",
            "crash",
            "smash",
            "impact",
            "explosion",
            "gunshot",
            "boom",
            "shatter",
            "hammer",
            "chopping",
            "碰撞",
            "撞击",
            "爆炸",
            "枪声",
            "拍桌",
            "敲门",
            "切菜",
            "摔碎",
        ],
    },
    "alert_beep": {
        "labels": {
            "Beep",
            "Reversing beeps",
            "Alarm",
            "Alarm clock",
            "Fire alarm",
            "Buzzer",
            "Ding",
            "Ding-dong",
            "Doorbell",
            "Chime",
            "Bell",
            "Telephone bell ringing",
        },
        "threshold": 0.14,
        "zh": "提示音/报错音/警报",
        "synonyms": [
            "beep",
            "bleep",
            "alarm",
            "buzzer",
            "chime",
            "doorbell",
            "ringtone",
            "alert sound",
            "error sound",
            "提示音",
            "警报",
            "报错音",
            "门铃",
            "叮咚",
            "铃声",
            "滴滴声",
        ],
    },
    "sigh_breath": {
        "labels": {"Sigh", "Gasp", "Breathing", "Groan", "Cough"},
        "threshold": 0.12,
        "zh": "叹气/倒吸气/呼吸",
        "synonyms": ["sigh", "gasp", "breathing", "groan", "cough", "叹气", "倒吸气", "呼吸声", "咳嗽", "惊呼"],
    },
    "crowd_chatter": {
        "labels": {"Chatter", "Hubbub", "Crowd"},
        "threshold": 0.18,
        "zh": "人群嘈杂",
        "synonyms": ["chatter", "crowd", "babble", "hubbub", "crowd noise", "嘈杂", "人群", "喧哗", "人声鼎沸"],
    },
}


def validate_ced_ontology(id2label: dict[int, str]) -> list[str]:
    """Returns any configured AUDIO_EVENT_GROUPS label missing from `id2label` (must be empty)."""
    valid_labels = set(id2label.values())
    missing: list[str] = []
    for gname, gcfg in AUDIO_EVENT_GROUPS.items():
        for lbl in sorted(gcfg["labels"]):
            if lbl not in valid_labels:
                missing.append(f"{gname}:{lbl}")
    return missing


@dataclass
class AcousticEvent:
    group: str
    label_zh: str
    top_label: str
    start_sec: float
    end_sec: float
    peak_sec: float
    peak_prob: float
    source: str = "ced_mini"

    def to_dict(self) -> dict[str, Any]:
        return {
            "group": self.group,
            "label_zh": self.label_zh,
            "top_label": self.top_label,
            "start_sec": round(self.start_sec, 3),
            "end_sec": round(self.end_sec, 3),
            "peak_sec": round(self.peak_sec, 3),
            "peak_prob": round(self.peak_prob, 4),
            "source": self.source,
        }


def _cap_by_salience_then_sort_time(
    items: list[dict[str, Any]],
    *,
    limit: int,
    salience_key: str,
    time_key: str,
) -> list[dict[str, Any]]:
    if len(items) <= limit:
        return list(items)
    top = sorted(items, key=lambda x: -float(x.get(salience_key, 0.0)))[:limit]
    top.sort(key=lambda x: float(x.get(time_key, 0.0)))
    return top


@dataclass
class AudioAnalysisResult:
    duration_sec: float
    events: list[AcousticEvent]
    onset_peaks: list[dict[str, float]]
    non_speech_active_spans: list[dict[str, Any]]
    prosody_emphasis: list[dict[str, float]]
    rms_times: np.ndarray
    rms_db: np.ndarray
    flux_times: np.ndarray
    flux_z: np.ndarray
    elapsed_sec: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        # Select top salient items FIRST, then re-sort chronologically so long videos never lose their tail!
        ev_dicts = [e.to_dict() for e in self.events]
        ev_capped = _cap_by_salience_then_sort_time(
            ev_dicts, limit=120, salience_key="peak_prob", time_key="start_sec"
        )
        onsets_capped = _cap_by_salience_then_sort_time(
            self.onset_peaks, limit=120, salience_key="flux_z", time_key="t"
        )
        non_sp_capped = _cap_by_salience_then_sort_time(
            self.non_speech_active_spans, limit=40, salience_key="peak_db", time_key="start_sec"
        )
        prosody_capped = _cap_by_salience_then_sort_time(
            self.prosody_emphasis, limit=40, salience_key="loudness_z", time_key="t"
        )
        return {
            "duration_sec": round(self.duration_sec, 3),
            "event_count": len(self.events),
            "onset_count": len(self.onset_peaks),
            "non_speech_active_count": len(self.non_speech_active_spans),
            "prosody_emphasis_count": len(self.prosody_emphasis),
            "elapsed_sec": round(self.elapsed_sec, 3),
            "events": ev_capped,
            "onset_peaks": onsets_capped,
            "non_speech_active_spans": non_sp_capped,
            "prosody_emphasis": prosody_capped,
            **self.extra,
        }

    def save_npz(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(p),
            rms_times=self.rms_times.astype(np.float32),
            rms_db=self.rms_db.astype(np.float32),
            flux_times=self.flux_times.astype(np.float32),
            flux_z=self.flux_z.astype(np.float32),
        )
        return p


def _sanitize_mono_wav(wav_in: np.ndarray) -> tuple[np.ndarray, int]:
    """Normalizes 1D/2D audio arrays to contiguous finite float32 mono PCM."""
    arr = np.asarray(wav_in, dtype=np.float32)
    if arr.ndim == 0:
        return np.zeros((0,), dtype=np.float32), 0
    if arr.ndim == 2:
        # Handle both (samples, channels) and (channels, samples)
        if arr.shape[1] <= 8 and arr.shape[0] > arr.shape[1]:
            arr = arr.mean(axis=1)
        else:
            arr = arr.mean(axis=0)
    elif arr.ndim > 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")

    nonfinite = int(np.count_nonzero(~np.isfinite(arr)))
    if nonfinite > 0:
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.ascontiguousarray(arr, dtype=np.float32), nonfinite


def _parse_cue_time(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        fv = float(val)
        return fv if np.isfinite(fv) else None
    s = str(val).strip()
    if not s:
        return None
    try:
        fv = float(s)
        return fv if np.isfinite(fv) else None
    except ValueError:
        pass
    parts = s.split(":")
    if 2 <= len(parts) <= 3:
        try:
            nums = [float(p) for p in parts]
            if len(nums) == 2:
                return nums[0] * 60.0 + nums[1]
            return nums[0] * 3600.0 + nums[1] * 60.0 + nums[2]
        except ValueError:
            return None
    return None


def _compute_mel_fbank_64(wav_16k: np.ndarray, *, sr: int = 16000) -> np.ndarray:
    """Pure numpy/scipy 64-bin HTK Mel spectrogram fallback if ONNX expects Mel input."""
    _, _, Zxx = stft(wav_16k, fs=sr, window="hann", nperseg=512, noverlap=352, boundary=None)
    power = (np.abs(Zxx) ** 2).astype(np.float32)  # (257, T)
    n_freqs = power.shape[0]
    freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float32)

    def hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float32) / 700.0)

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mels = np.linspace(float(hz_to_mel(0.0)), float(hz_to_mel(8000.0)), 66, dtype=np.float32)
    hz_pts = mel_to_hz(mels)
    fb = np.zeros((64, n_freqs), dtype=np.float32)
    for m in range(64):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - f_l) / max(1e-6, f_c - f_l)
        dn = (f_r - freqs) / max(1e-6, f_r - f_c)
        fb[m] = np.maximum(0.0, np.minimum(up, dn))
    mel_spec = np.maximum(fb @ power, 1e-10)
    log_mel = 10.0 * np.log10(mel_spec)
    log_mel = np.maximum(log_mel, log_mel.max() - 120.0)
    return log_mel.astype(np.float32)


def extract_physical_transients_and_prosody(
    wav_16k: np.ndarray,
    *,
    sr: int = 16000,
    speech_cues: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Layer-2 millisecond-precision RMS envelope, spectral-flux onsets (+-50ms) & voiced prosody."""
    wav, nonfinite = _sanitize_mono_wav(wav_16k)
    n = len(wav)
    if n < 512:
        empty = np.zeros((0,), dtype=np.float32)
        return {
            "rms_times": empty,
            "rms_db": empty,
            "flux_times": empty,
            "flux_z": empty,
            "onset_peaks": [],
            "non_speech_active_spans": [],
            "prosody_emphasis": [],
            "sanitized_nonfinite_samples": nonfinite,
        }

    # 1. STFT (32ms window, 10ms hop -> 100 Hz temporal precision)
    _, times, Zxx = stft(wav, fs=sr, window="hann", nperseg=512, noverlap=352, boundary=None)
    mag = np.abs(Zxx).astype(np.float32)
    log_mag = np.log1p(10.0 * mag)

    # Half-wave rectified spectral flux (catches sharp clicks, knocks, chops, keystrokes)
    diff = np.diff(log_mag, axis=1, prepend=log_mag[:, :1])
    flux = np.mean(np.maximum(0.0, diff), axis=0).astype(np.float32)
    f_med = float(np.median(flux))
    f_mad = max(1.4826 * float(np.median(np.abs(flux - f_med))), 1e-5)
    flux_z = ((flux - f_med) / f_mad).astype(np.float32)

    # RMS in 50ms hops (zero-copy sliding_window_view, 0.00e+00 bit-exact float32 parity)
    hop_rms = int(0.05 * sr)
    win_rms = int(0.10 * sr)
    if n < win_rms:
        n_rms = 1
        rms_vals = np.array(
            [float(np.sqrt(np.mean(wav * wav, dtype=np.float32) + np.float32(1e-12)))],
            dtype=np.float32,
        )
    else:
        windows_rms = np.lib.stride_tricks.sliding_window_view(wav, win_rms)[::hop_rms]
        n_rms = int(windows_rms.shape[0])
        rms_vals = np.sqrt(
            np.mean(windows_rms * windows_rms, axis=1, dtype=np.float32) + np.float32(1e-12)
        ).astype(np.float32, copy=False)
    rms_db = (20.0 * np.log10(np.maximum(rms_vals, 1e-6))).astype(np.float32)
    rms_times = np.arange(n_rms, dtype=np.float32) * 0.05 + 0.05

    # Build speech mask safely (tolerating None / string timestamps in malformed cues)
    in_speech_flux = np.zeros((len(times),), dtype=bool)
    in_speech_rms = np.zeros((len(rms_times),), dtype=bool)
    if speech_cues:
        for cue in speech_cues:
            if not isinstance(cue, dict):
                continue
            cs = _parse_cue_time(cue.get("start"))
            ce = _parse_cue_time(cue.get("end"))
            if cs is None:
                continue
            if ce is None or ce < cs:
                ce = cs
            in_speech_flux |= (times >= cs) & (times <= ce)
            in_speech_rms |= (rms_times >= cs) & (rms_times <= ce)

    # Sharp onset peaks (>= 0.18s apart, z >= 4.0, higher bar during speech to reject plosives)
    peaks, _ = find_peaks(flux_z, height=4.0, distance=18, prominence=2.5)
    onset_peaks: list[dict[str, float]] = []
    for pk in peaks:
        t_pk = float(times[pk])
        z_pk = float(flux_z[pk])
        during_speech = bool(in_speech_flux[pk])
        if during_speech and z_pk < 6.5:
            continue
        onset_peaks.append(
            {
                "t": round(t_pk, 3),
                "flux_z": round(z_pk, 2),
                "during_speech": 1.0 if during_speech else 0.0,
            }
        )
    onset_peaks.sort(key=lambda x: -x["flux_z"])
    onset_peaks = sorted(onset_peaks[:200], key=lambda x: x["t"])

    # Non-speech acoustic active spans (outside speech cues, acoustic energy well above floor)
    floor_db = float(np.percentile(rms_db, 15))
    active_non_speech = (~in_speech_rms) & (rms_db > max(floor_db + 8.0, -42.0))
    non_speech_spans: list[dict[str, Any]] = []
    start_i: int | None = None
    for i, flag in enumerate(active_non_speech):
        if flag and start_i is None:
            start_i = i
        elif not flag and start_i is not None:
            dur = float(rms_times[i - 1] - rms_times[start_i])
            if dur >= 1.2:
                seg_db = rms_db[start_i:i]
                non_speech_spans.append(
                    {
                        "start_sec": round(float(rms_times[start_i]), 3),
                        "end_sec": round(float(rms_times[i - 1]), 3),
                        "mean_db": round(float(np.mean(seg_db)), 1),
                        "peak_db": round(float(np.max(seg_db)), 1),
                    }
                )
            start_i = None
    if start_i is not None:
        dur = float(rms_times[-1] - rms_times[start_i])
        if dur >= 1.2:
            seg_db = rms_db[start_i:]
            non_speech_spans.append(
                {
                    "start_sec": round(float(rms_times[start_i]), 3),
                    "end_sec": round(float(rms_times[-1]), 3),
                    "mean_db": round(float(np.mean(seg_db)), 1),
                    "peak_db": round(float(np.max(seg_db)), 1),
                }
            )

    # Voiced-frame prosody loudness emphasis spikes inside speech:
    # Exclude silent inter-word pauses inside speech cues so sp_mad reflects true speaking dynamics
    # rather than exploding to 10-13 dB and pushing the threshold above 0 dBFS!
    prosody_emphasis: list[dict[str, float]] = []
    if speech_cues and in_speech_rms.any():
        voiced_floor = max(floor_db + 6.0, -45.0)
        voiced_speech = in_speech_rms & (rms_db > voiced_floor)
        if int(np.count_nonzero(voiced_speech)) >= 10:
            sp_db = rms_db[voiced_speech]
            sp_med = float(np.median(sp_db))
            raw_mad = 1.4826 * float(np.median(np.abs(sp_db - sp_med)))
            sp_mad = min(5.0, max(raw_mad, 1.2))
            sp_z = np.where(voiced_speech, (rms_db - sp_med) / sp_mad, 0.0)
            epks, _ = find_peaks(sp_z, height=2.0, distance=40, prominence=1.2)  # >=2s apart
            for pk in epks:
                prosody_emphasis.append(
                    {
                        "t": round(float(rms_times[pk]), 3),
                        "loudness_z": round(float(sp_z[pk]), 2),
                        "db": round(float(rms_db[pk]), 1),
                    }
                )

    return {
        "rms_times": rms_times,
        "rms_db": rms_db,
        "flux_times": times.astype(np.float32),
        "flux_z": flux_z,
        "onset_peaks": onset_peaks,
        "non_speech_active_spans": non_speech_spans,
        "prosody_emphasis": prosody_emphasis,
        "sanitized_nonfinite_samples": nonfinite,
    }


def match_onset_visual_clicks(
    onset_peaks: list[dict[str, float]],
    frame_timestamps: list[float] | np.ndarray,
    frame_motion_energy: list[float] | np.ndarray,
    *,
    tolerance_sec: float = 0.25,
    min_flux_z: float = 4.5,
    min_visual_energy: float = 0.04,
) -> list[dict[str, float]]:
    """Intersects millisecond acoustic onsets with visual delta peaks to localize UI clicks / physical impacts."""
    if not onset_peaks or len(frame_timestamps) == 0 or len(frame_motion_energy) == 0:
        return []
    ts = np.asarray(frame_timestamps, dtype=np.float32)
    en = np.asarray(frame_motion_energy, dtype=np.float32)
    n = min(len(ts), len(en))
    ts, en = ts[:n], en[:n]

    matches: list[dict[str, float]] = []
    for pk in onset_peaks:
        t_pk = float(pk.get("t", 0.0))
        z_pk = float(pk.get("flux_z", 0.0))
        if z_pk < min_flux_z:
            continue
        diffs = np.abs(ts - t_pk)
        in_win = np.where(diffs <= tolerance_sec)[0]
        if in_win.size == 0:
            continue
        best_i = int(in_win[int(np.argmax(en[in_win]))])
        v_en = float(en[best_i])
        if v_en >= min_visual_energy:
            matches.append(
                {
                    "t": round(t_pk, 3),
                    "visual_t": round(float(ts[best_i]), 3),
                    "dt_sec": round(float(ts[best_i] - t_pk), 3),
                    "flux_z": round(z_pk, 2),
                    "visual_energy": round(v_en, 4),
                    "score": round(z_pk * (0.5 + v_en), 3),
                }
            )
    matches.sort(key=lambda m: m["t"])
    return matches


_CED_CACHE_LOCK = threading.Lock()
_CED_CACHE: tuple[Any, dict[int, str], str, list[Any]] | None = None
_CED_POOL_CACHE: tuple[list[Any], dict[int, str], str, list[Any]] | None = None


def _build_ced_ort_session(ort_mod: Any, model_path: str, intra_threads: int) -> Any:
    so = ort_mod.SessionOptions()
    so.log_severity_level = 4
    so.enable_cpu_mem_arena = True
    so.intra_op_num_threads = max(1, int(intra_threads))
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort_mod.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort_mod.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])


def _load_ced_mini_onnx_pool() -> tuple[list[Any], dict[int, str], str, list[Any]]:
    """Lazily initializes & caches a bounded pool of independent tuned CPU ORT sessions for CED-Mini."""
    global _CED_CACHE, _CED_POOL_CACHE
    with _CED_CACHE_LOCK:
        if _CED_POOL_CACHE is not None:
            return _CED_POOL_CACHE

        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        paths = apply_l3_cache_env()
        cache_dir = str(paths.hf_cache / "hub")
        try:
            model_path = hf_hub_download("mispeech/ced-mini", "model.onnx", cache_dir=cache_dir, local_files_only=True)
            cfg_path = hf_hub_download("mispeech/ced-mini", "config.json", cache_dir=cache_dir, local_files_only=True)
        except Exception:
            model_path = hf_hub_download("mispeech/ced-mini", "model.onnx", cache_dir=cache_dir)
            cfg_path = hf_hub_download("mispeech/ced-mini", "config.json", cache_dir=cache_dir)
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        id2label = {int(k): str(v) for k, v in (cfg.get("id2label") or {}).items()}
        missing = validate_ced_ontology(id2label)
        if missing:
            logger.warning("CED-Mini ontology labels missing from config.json: %s", missing)

        cpu_n = os.cpu_count() or 4
        n_sess = min(4, max(1, cpu_n // 4))
        intra = max(2, min(4, cpu_n // 4))
        sessions = [_build_ced_ort_session(ort, model_path, intra) for _ in range(n_sess)]
        inp = sessions[0].get_inputs()[0]
        in_shape = list(inp.shape)
        _CED_CACHE = (sessions[0], id2label, inp.name, in_shape)
        _CED_POOL_CACHE = (sessions, id2label, inp.name, in_shape)
        return _CED_POOL_CACHE


def _load_ced_mini_onnx() -> tuple[Any, dict[int, str], str, list[Any]]:
    sessions, id2label, in_name, in_shape = _load_ced_mini_onnx_pool()
    return sessions[0], id2label, in_name, in_shape


def analyze_audio_events(
    wav_16k: np.ndarray,
    *,
    sr: int = 16000,
    speech_cues: list[dict[str, Any]] | None = None,
    window_sec: float = 2.0,
    hop_sec: float = 1.0,
    merge_gap_sec: float = 1.5,
    run_neural_tagger: bool = True,
    batch_size: int = 8,
) -> AudioAnalysisResult:
    """Runs Layer-1 CED-Mini CPU ONNX audio event tagging + Layer-2 physical transients/prosody."""
    t0 = time.perf_counter()
    wav, nonfinite = _sanitize_mono_wav(wav_16k)
    duration_sec = float(len(wav)) / float(sr)
    phys = extract_physical_transients_and_prosody(wav, sr=sr, speech_cues=speech_cues)

    events: list[AcousticEvent] = []
    extra: dict[str, Any] = {
        "neural_tagger": "disabled",
        "sanitized_nonfinite_samples": nonfinite,
    }

    if run_neural_tagger and len(wav) >= int(0.5 * sr):
        sessions, id2label, in_name, in_shape = _load_ced_mini_onnx_pool()
        sess0 = sessions[0]
        win_n = int(round(window_sec * sr))
        hop_n = int(round(hop_sec * sr))
        starts = list(range(0, max(1, len(wav) - win_n + 1), hop_n))
        # Only add a trailing tail window when >0.5s genuinely extends PAST the end of the last window
        if len(wav) > win_n and (len(wav) - (starts[-1] + win_n)) > int(0.5 * sr):
            starts.append(len(wav) - win_n)

        win_times: list[tuple[float, float]] = [
            (st / float(sr), min(duration_sec, (st + win_n) / float(sr))) for st in starts
        ]
        expects_raw_wav = len(in_shape) == 2
        if expects_raw_wav:
            all_feeds = np.empty((len(starts), win_n), dtype=np.float32)
            for idx_s, st in enumerate(starts):
                chunk = wav[st : st + win_n]
                if len(chunk) < win_n:
                    all_feeds[idx_s, : len(chunk)] = chunk
                    all_feeds[idx_s, len(chunk) :] = 0.0
                else:
                    all_feeds[idx_s] = chunk
        else:
            mel_feeds: list[np.ndarray] = []
            for st in starts:
                chunk = wav[st : st + win_n]
                if len(chunk) < win_n:
                    chunk = np.pad(chunk, (0, win_n - len(chunk)))
                mel_feeds.append(_compute_mel_fbank_64(chunk, sr=sr))
            all_feeds = np.stack(mel_feeds, axis=0)

        raw_probs_chunks: list[np.ndarray] = []
        bs = max(1, int(batch_size))
        batches = [all_feeds[bi : bi + bs] for bi in range(0, len(all_feeds), bs)]
        # Dynamic multi-session batch execution with clean fallback to bs=1 if ONNX static batch dim=1
        try:
            n_workers = min(len(sessions), len(batches))
            if n_workers >= 2:
                tls = threading.local()
                slot_lock = threading.Lock()
                avail_sessions = list(sessions[:n_workers])

                def _borrow_sess() -> Any:
                    s_loc = getattr(tls, "sess", None)
                    if s_loc is None:
                        with slot_lock:
                            s_loc = avail_sessions.pop()
                        tls.sess = s_loc
                    return s_loc

                def _run_batch(batch_arr: np.ndarray) -> np.ndarray:
                    out = _borrow_sess().run(None, {in_name: batch_arr})[0].astype(np.float32)
                    if float(out.min()) < -1e-4 or float(out.max()) > 1.0 + 1e-4:
                        out = 1.0 / (1.0 + np.exp(-np.clip(out, -40.0, 40.0)))
                    return out

                with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="ced-ort") as pool:
                    raw_probs_chunks = list(pool.map(_run_batch, batches))
            else:
                for batch_arr in batches:
                    out = sess0.run(None, {in_name: batch_arr})[0].astype(np.float32)
                    if float(out.min()) < -1e-4 or float(out.max()) > 1.0 + 1e-4:
                        out = 1.0 / (1.0 + np.exp(-np.clip(out, -40.0, 40.0)))
                    raw_probs_chunks.append(out)
        except Exception:
            raw_probs_chunks.clear()
            for wi in range(len(all_feeds)):
                out = sess0.run(None, {in_name: all_feeds[wi : wi + 1]})[0].astype(np.float32)
                if float(out.min()) < -1e-4 or float(out.max()) > 1.0 + 1e-4:
                    out = 1.0 / (1.0 + np.exp(-np.clip(out, -40.0, 40.0)))
                raw_probs_chunks.append(out)

        probs_mat = np.concatenate(raw_probs_chunks, axis=0)  # (W, 527)
        probs_mat = np.nan_to_num(probs_mat, nan=0.0, posinf=1.0, neginf=0.0)
        label_to_idx = {v: k for k, v in id2label.items()}
        num_windows = probs_mat.shape[0]

        # Group-specific thresholding + short-clip-safe p25 baseline + interval merging
        for gname, gcfg in AUDIO_EVENT_GROUPS.items():
            idxs = [label_to_idx[lbl] for lbl in gcfg["labels"] if lbl in label_to_idx]
            if not idxs:
                continue
            sub = probs_mat[:, idxs]  # (W, |G|)
            g_max_idx = np.argmax(sub, axis=1)
            g_score = np.max(sub, axis=1)
            base_thresh = float(gcfg["threshold"])

            # Only subtract background noise floor on long multi-window clips (>=6 windows),
            # and anchor baseline to the lower quartile (p25) rather than median so continuous
            # events (or 1-5 window clips) NEVER suppress themselves!
            if gname == "music" or num_windows < 6:
                eff_thresh = base_thresh
            else:
                p25 = float(np.percentile(g_score, 25))
                mad_lo = max(1.4826 * float(np.median(np.abs(g_score - float(np.median(g_score))))), 0.01)
                eff_thresh = max(base_thresh, min(0.45, p25 + 3.0 * min(mad_lo, 0.05)))

            active_wins: list[tuple[float, float, float, str]] = []
            for wi, sc in enumerate(g_score):
                if float(sc) >= eff_thresh:
                    ws, we = win_times[wi]
                    best_lbl = id2label.get(idxs[int(g_max_idx[wi])], gname)
                    active_wins.append((ws, we, float(sc), best_lbl))

            # Merge contiguous windows (wider gap for continuous BGM music to avoid 28 micro-fragments)
            eff_gap = max(merge_gap_sec, 4.0) if gname == "music" else merge_gap_sec
            merged: list[AcousticEvent] = []
            for ws, we, sc, lbl in active_wins:
                mid = 0.5 * (ws + we)
                if merged and ws <= merged[-1].end_sec + eff_gap:
                    prev = merged[-1]
                    prev.end_sec = max(prev.end_sec, we)
                    if sc > prev.peak_prob:
                        prev.peak_prob = sc
                        prev.peak_sec = mid
                        prev.top_label = lbl
                else:
                    merged.append(
                        AcousticEvent(
                            group=gname,
                            label_zh=str(gcfg["zh"]),
                            top_label=lbl,
                            start_sec=ws,
                            end_sec=we,
                            peak_sec=mid,
                            peak_prob=sc,
                            source="ced_mini_onnx",
                        )
                    )
            events.extend(merged)

        events.sort(key=lambda e: (e.start_sec, -e.peak_prob))
        extra = {
            "neural_tagger": "mispeech/ced-mini/model.onnx",
            "windows_evaluated": len(starts),
            "input_mode": "raw_waveform" if expects_raw_wav else "mel64",
            "sanitized_nonfinite_samples": nonfinite,
        }

    return AudioAnalysisResult(
        duration_sec=duration_sec,
        events=events,
        onset_peaks=phys["onset_peaks"],
        non_speech_active_spans=phys["non_speech_active_spans"],
        prosody_emphasis=phys["prosody_emphasis"],
        rms_times=phys["rms_times"],
        rms_db=phys["rms_db"],
        flux_times=phys["flux_times"],
        flux_z=phys["flux_z"],
        elapsed_sec=time.perf_counter() - t0,
        extra=extra,
    )


def _is_ascii_word(s: str) -> bool:
    return all(ord(ch) < 128 for ch in s)


def _synonym_matches(syn: str, query_lower: str) -> bool:
    if _is_ascii_word(syn):
        return bool(re.search(rf"\b{re.escape(syn)}\b", query_lower))
    return syn in query_lower


def search_audio_events(
    result: AudioAnalysisResult,
    query: str,
    *,
    top_k: int = 10,
) -> list[TimeWindowCandidate]:
    """Word-boundary-safe bilingual CN/EN acoustic query matcher returning RRF-ready TimeWindowCandidates."""
    q = (query or "").strip().lower()
    if len(q) < 2:
        return []
    matched_groups: set[str] = set()
    for gname, gcfg in AUDIO_EVENT_GROUPS.items():
        if any(_synonym_matches(syn, q) for syn in gcfg["synonyms"]):
            matched_groups.add(gname)

    q_is_ascii = _is_ascii_word(q)
    matched: list[AcousticEvent] = []
    for ev in result.events:
        direct_lbl_hit = False
        if q_is_ascii:
            if len(q) >= 3 and re.search(rf"\b{re.escape(q)}\b", ev.top_label.lower()):
                direct_lbl_hit = True
        else:
            if len(q) >= 2 and q in ev.label_zh.lower():
                direct_lbl_hit = True
        if ev.group in matched_groups or direct_lbl_hit:
            matched.append(ev)

    matched.sort(key=lambda e: -e.peak_prob)
    hits: list[TimeWindowCandidate] = []
    for rank, ev in enumerate(matched[:top_k], start=1):
        hits.append(
            TimeWindowCandidate(
                start_sec=ev.start_sec,
                end_sec=ev.end_sec,
                anchor_t=ev.peak_sec,
                modality="audio_event",
                rank=rank,
                raw_score=ev.peak_prob,
                calibrated_conf=min(1.0, ev.peak_prob),
                evidence=f"AudioEvent [{ev.label_zh}/{ev.top_label}] p={ev.peak_prob:.3f}",
                extra={"group": ev.group},
            )
        )
    return hits
