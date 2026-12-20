"""Pillar 4: Non-speech acoustic event tagging (CED-Mini CPU ONNX) + physical transient & prosody layer.

Audit-hardened design:
- Zero `torchaudio`, zero `optimum`, zero GPU VRAM (runs `mispeech/ced-mini/model.onnx` on CPU ORT).
- True multi-label activation check (NEVER `argmax`/`softmax`; applies `sigmoid` when output is logits).
- Accurate AudioSet 527 ontology mapping (drops `Mouse` rodent trap; routes mouse clicks & impacts
  to Layer-2 +-50ms spectral-flux onset peaks + visual delta; honestly labels `crowd_chatter`).
- Per-group thresholds + per-video baseline MAD subtraction + contiguous window merging.
- Bilingual CN/EN acoustic query dictionary for RRF fusion.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import find_peaks, stft

from .config import apply_l3_cache_env
from .semantic_index import TimeWindowCandidate

# Clean AudioSet 527 group mapping (strictly excluding `Mouse` rodent!)
AUDIO_EVENT_GROUPS: dict[str, dict[str, Any]] = {
    "laughter": {
        "labels": {"Laughter", "Giggle", "Snicker", "Chuckle, chortle", "Belly laugh", "Baby laughter"},
        "threshold": 0.16,
        "zh": "笑声",
        "synonyms": ["laugh", "laughter", "giggle", "chuckle", "funny", "笑", "笑声", "大笑", "偷笑", "发笑"],
    },
    "applause": {
        "labels": {"Applause", "Cheering", "Clapping"},
        "threshold": 0.16,
        "zh": "掌声/欢呼",
        "synonyms": ["applause", "clap", "clapping", "cheer", "掌声", "鼓掌", "欢呼", "拍手"],
    },
    "music": {
        "labels": {"Music", "Background music", "Singing", "Musical instrument", "Theme music"},
        "threshold": 0.35,
        "zh": "音乐/BGM",
        "synonyms": ["music", "bgm", "song", "singing", "melody", "音乐", "配乐", "背景音乐", "唱歌", "旋律"],
    },
    "keyboard": {
        "labels": {"Computer keyboard", "Typing", "Typewriter"},
        "threshold": 0.15,
        "zh": "键盘敲击",
        "synonyms": ["keyboard", "typing", "type", "keystroke", "键盘", "打字", "敲键盘", "敲击"],
    },
    "click_tap": {
        "labels": {"Clicking", "Clickety-clack", "Tick", "Tap"},
        "threshold": 0.10,
        "zh": "点击/轻敲",
        "synonyms": ["click", "clicking", "tap", "tick", "mouse click", "点击", "鼠标", "轻敲", "咔哒"],
    },
    "impact": {
        "labels": {"Knock", "Thump, thud", "Bang", "Slam", "Whack, thwack", "Smash, crash", "Clatter", "Chopping (food)"},
        "threshold": 0.14,
        "zh": "碰撞/敲击/切菜",
        "synonyms": ["knock", "bang", "slam", "thump", "crash", "impact", "chop", "hit", "碰撞", "撞击", "拍桌", "敲门", "切菜", "摔"],
    },
    "alert_beep": {
        "labels": {"Beep, bleep", "Alarm", "Buzzer", "Ding", "Chime", "Bell", "Telephone bell ringing"},
        "threshold": 0.10,
        "zh": "提示音/报错音/警报",
        "synonyms": ["beep", "alarm", "buzzer", "ding", "bell", "alert", "error sound", "提示音", "警报", "报错音", "叮", "铃声", "滴滴"],
    },
    "sigh_breath": {
        "labels": {"Sigh", "Gasp", "Breathing", "Groan", "Cough"},
        "threshold": 0.10,
        "zh": "叹气/倒吸气/呼吸",
        "synonyms": ["sigh", "gasp", "breath", "groan", "cough", "叹气", "倒吸气", "呼吸", "咳嗽", "惊呼"],
    },
    "crowd_chatter": {
        "labels": {"Chatter", "Hubbub, speech noise, speech babble"},
        "threshold": 0.18,
        "zh": "人群嘈杂",
        "synonyms": ["chatter", "crowd", "babble", "noise", "嘈杂", "人群", "喧哗"],
    },
}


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
        return {
            "duration_sec": round(self.duration_sec, 3),
            "event_count": len(self.events),
            "onset_count": len(self.onset_peaks),
            "non_speech_active_count": len(self.non_speech_active_spans),
            "prosody_emphasis_count": len(self.prosody_emphasis),
            "elapsed_sec": round(self.elapsed_sec, 3),
            "events": [e.to_dict() for e in self.events],
            "onset_peaks": self.onset_peaks[:120],
            "non_speech_active_spans": self.non_speech_active_spans[:40],
            "prosody_emphasis": self.prosody_emphasis[:40],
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
    """Layer-2 millisecond-precision RMS envelope, spectral-flux onsets (+-50ms) & non-speech activity."""
    n = len(wav_16k)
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
        }

    # 1. STFT (32ms window, 10ms hop -> 100 Hz temporal precision)
    _, times, Zxx = stft(wav_16k, fs=sr, window="hann", nperseg=512, noverlap=352, boundary=None)
    mag = np.abs(Zxx).astype(np.float32)
    log_mag = np.log1p(10.0 * mag)

    # Half-wave rectified spectral flux (catches sharp clicks, knocks, chops, keystrokes)
    diff = np.diff(log_mag, axis=1, prepend=log_mag[:, :1])
    flux = np.mean(np.maximum(0.0, diff), axis=0).astype(np.float32)
    f_med = float(np.median(flux))
    f_mad = max(1.4826 * float(np.median(np.abs(flux - f_med))), 1e-5)
    flux_z = ((flux - f_med) / f_mad).astype(np.float32)

    # RMS in 50ms hops (5x downsample of 10ms hop)
    hop_rms = int(0.05 * sr)
    win_rms = int(0.10 * sr)
    n_rms = max(1, (n - win_rms) // hop_rms + 1)
    rms_vals = np.empty((n_rms,), dtype=np.float32)
    for i in range(n_rms):
        seg = wav_16k[i * hop_rms : i * hop_rms + win_rms]
        rms_vals[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    rms_db = (20.0 * np.log10(np.maximum(rms_vals, 1e-6))).astype(np.float32)
    rms_times = (np.arange(n_rms, dtype=np.float32) * 0.05 + 0.05)

    # Build speech mask on 10ms grid (if cues provided)
    in_speech_flux = np.zeros((len(times),), dtype=bool)
    in_speech_rms = np.zeros((len(rms_times),), dtype=bool)
    if speech_cues:
        for cue in speech_cues:
            cs = float(cue.get("start", 0.0))
            ce = float(cue.get("end", cs))
            in_speech_flux |= (times >= cs) & (times <= ce)
            in_speech_rms |= (rms_times >= cs) & (rms_times <= ce)

    # Sharp onset peaks (>= 0.18s apart, z >= 4.5, higher bar during speech to reject plosives)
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

    # Prosody loudness emphasis spikes inside speech
    prosody_emphasis: list[dict[str, float]] = []
    if speech_cues and in_speech_rms.any():
        sp_db = rms_db[in_speech_rms]
        sp_med = float(np.median(sp_db))
        sp_mad = max(1.4826 * float(np.median(np.abs(sp_db - sp_med))), 1.5)
        sp_z = np.where(in_speech_rms, (rms_db - sp_med) / sp_mad, 0.0)
        epks, _ = find_peaks(sp_z, height=2.6, distance=40, prominence=1.5)  # >=2s apart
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
    }


def _load_ced_mini_onnx() -> tuple[Any, dict[int, str], str, list[Any]]:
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
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    return sess, id2label, inp.name, list(inp.shape)


def analyze_audio_events(
    wav_16k: np.ndarray,
    *,
    sr: int = 16000,
    speech_cues: list[dict[str, Any]] | None = None,
    window_sec: float = 2.0,
    hop_sec: float = 1.0,
    merge_gap_sec: float = 1.5,
    run_neural_tagger: bool = True,
) -> AudioAnalysisResult:
    """Runs Layer-1 CED-Mini CPU ONNX audio event tagging + Layer-2 physical transients/prosody."""
    t0 = time.perf_counter()
    duration_sec = float(len(wav_16k)) / float(sr)
    phys = extract_physical_transients_and_prosody(wav_16k, sr=sr, speech_cues=speech_cues)

    events: list[AcousticEvent] = []
    extra: dict[str, Any] = {"neural_tagger": "disabled"}

    if run_neural_tagger and len(wav_16k) >= int(0.5 * sr):
        sess, id2label, in_name, in_shape = _load_ced_mini_onnx()
        win_n = int(round(window_sec * sr))
        hop_n = int(round(hop_sec * sr))
        starts = list(range(0, max(1, len(wav_16k) - win_n + 1), hop_n))
        if len(wav_16k) > win_n and (len(wav_16k) - starts[-1]) > int(0.5 * sr):
            starts.append(len(wav_16k) - win_n)

        win_times: list[tuple[float, float]] = []
        raw_probs_list: list[np.ndarray] = []
        expects_raw_wav = len(in_shape) == 2

        for st in starts:
            chunk = wav_16k[st : st + win_n]
            if len(chunk) < win_n:
                chunk = np.pad(chunk, (0, win_n - len(chunk)))
            if expects_raw_wav:
                feed = chunk.astype(np.float32)[None, :]
            else:
                feed = _compute_mel_fbank_64(chunk, sr=sr)[None, :, :]
            out = sess.run(None, {in_name: feed})[0][0].astype(np.float32)
            # Multi-label safety: apply sigmoid if output appears to be raw logits
            if float(out.min()) < -1e-4 or float(out.max()) > 1.0 + 1e-4:
                out = 1.0 / (1.0 + np.exp(-np.clip(out, -40.0, 40.0)))
            raw_probs_list.append(out)
            win_times.append((st / float(sr), min(duration_sec, (st + win_n) / float(sr))))

        probs_mat = np.stack(raw_probs_list, axis=0)  # (W, 527)
        label_to_idx = {v: k for k, v in id2label.items()}

        # Group-specific thresholding + per-video baseline MAD subtraction + interval merging
        for gname, gcfg in AUDIO_EVENT_GROUPS.items():
            idxs = [label_to_idx[lbl] for lbl in gcfg["labels"] if lbl in label_to_idx]
            if not idxs:
                continue
            sub = probs_mat[:, idxs]  # (W, |G|)
            g_max_idx = np.argmax(sub, axis=1)
            g_score = np.max(sub, axis=1)
            med = float(np.median(g_score))
            mad = max(1.4826 * float(np.median(np.abs(g_score - med))), 0.01)
            # For continuous music, don't let high median suppress the entire track
            if gname == "music":
                eff_thresh = float(gcfg["threshold"])
            else:
                eff_thresh = max(float(gcfg["threshold"]), min(0.55, med + 3.0 * mad))

            active_wins: list[tuple[float, float, float, str]] = []
            for wi, sc in enumerate(g_score):
                if float(sc) >= eff_thresh:
                    ws, we = win_times[wi]
                    best_lbl = id2label.get(idxs[int(g_max_idx[wi])], gname)
                    active_wins.append((ws, we, float(sc), best_lbl))

            # Merge contiguous windows within merge_gap_sec
            merged: list[AcousticEvent] = []
            for ws, we, sc, lbl in active_wins:
                mid = 0.5 * (ws + we)
                if merged and ws <= merged[-1].end_sec + merge_gap_sec:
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


def search_audio_events(
    result: AudioAnalysisResult,
    query: str,
    *,
    top_k: int = 10,
) -> list[TimeWindowCandidate]:
    """Bilingual CN/EN acoustic query matcher returning RRF-ready TimeWindowCandidates."""
    q = (query or "").strip().lower()
    if not q:
        return []
    matched_groups: set[str] = set()
    for gname, gcfg in AUDIO_EVENT_GROUPS.items():
        if any(syn in q for syn in gcfg["synonyms"]):
            matched_groups.add(gname)

    matched: list[AcousticEvent] = []
    for ev in result.events:
        if ev.group in matched_groups or q in ev.top_label.lower() or q in ev.label_zh.lower():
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
