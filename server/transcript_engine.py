"""Full-video transcript extraction (YouTube, Bilibili, yt-dlp subs, and offline Whisper ASR fallback)."""

from __future__ import annotations

import html
import json
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any

import httpx
import yt_dlp

from utils import (
    DEFAULT_HEADERS,
    ResolvedVideoTarget,
    StderrYtdlpLogger,
    apply_cookie_opts,
    build_timestamp_url,
    format_timestamp,
    logger,
    parse_timestamp_str,
)

_VTT_TIME_RE = re.compile(
    r"((?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{1,3})\s*-->\s*((?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{1,3})"
)
_INLINE_TAG_RE = re.compile(r"<[^>]+>")


def _clean_caption_text(text: str) -> str:
    cleaned = html.unescape(_INLINE_TAG_RE.sub("", text or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _parse_vtt_or_srt_time(raw: str) -> float:
    raw = raw.strip().replace(",", ".")
    return parse_timestamp_str(raw)


_NON_SPEECH_MARKER_RE = re.compile(
    r"^(?:\[(?:music|applause|laughter|cheering|sigh|cough|alarm|beep|音乐|掌声|笑声)\]|♪+)$",
    re.IGNORECASE,
)


def extract_non_speech_caption_markers(raw_cues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Preserves caption non-speech sound cues (`[Music]`, `[Applause]`, `♪`, etc.) for P4 fusion."""
    markers: list[dict[str, Any]] = []
    for cue in raw_cues:
        txt = _clean_caption_text(str(cue.get("text") or ""))
        if not txt or not _NON_SPEECH_MARKER_RE.match(txt):
            continue
        start = float(cue.get("start") or 0.0)
        end = float(cue.get("end") or (start + 2.0))
        if end < start:
            end = start + 1.5
        markers.append({"start": round(start, 2), "end": round(end, 2), "marker": txt})
    return markers


def deduplicate_and_compact_cues(
    raw_cues: list[dict[str, Any]],
    *,
    non_speech_out: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Removes rolling karaoke overlap from auto-captions and merges micro-fragments cleanly.

    If `non_speech_out` list is provided, non-speech caption markers (`[Music]`, `[Applause]`, `♪`)
    are appended there instead of being discarded so P4 acoustic indexing can leverage them.
    """
    cleaned: list[dict[str, Any]] = []
    for cue in raw_cues:
        txt = _clean_caption_text(str(cue.get("text") or ""))
        if not txt:
            continue
        if _NON_SPEECH_MARKER_RE.match(txt):
            if non_speech_out is not None:
                st = float(cue.get("start") or 0.0)
                en = float(cue.get("end") or (st + 2.0))
                non_speech_out.append({"start": round(st, 2), "end": round(max(en, st), 2), "marker": txt})
            continue
        start = float(cue.get("start") or 0.0)
        end = float(cue.get("end") or (start + 2.0))
        if end < start:
            end = start + 1.5

        # Preserve compact word-level timestamps when text is not rewritten by rolling overlap
        raw_words = cue.get("words") if isinstance(cue.get("words"), list) else None
        words_clean: list[list[Any]] | None = None
        if raw_words:
            parsed_w: list[list[Any]] = []
            for w in raw_words:
                if isinstance(w, (list, tuple)) and len(w) >= 3:
                    w_txt = str(w[2])
                    if w_txt.strip():
                        parsed_w.append([round(float(w[0]), 2), round(float(w[1]), 2), w_txt])
                elif isinstance(w, dict) and str(w.get("word") or "").strip():
                    parsed_w.append(
                        [round(float(w.get("start") or start), 2), round(float(w.get("end") or end), 2), str(w["word"])]
                    )
            if parsed_w:
                words_clean = parsed_w

        if cleaned:
            prev = cleaned[-1]
            prev_txt = prev["text"]
            # Exact duplicate within short gap
            if txt == prev_txt and (start - prev["end"]) < 3.0:
                prev["end"] = max(prev["end"], end)
                continue
            # Rolling YouTube auto-VTT where current cue starts with previous cue's full text
            if txt.startswith(prev_txt) and (start - prev["start"]) < 6.0:
                prev["text"] = txt
                prev["end"] = max(prev["end"], end)
                if words_clean:
                    prev["words"] = words_clean
                else:
                    prev.pop("words", None)
                continue
            # Previous cue already contains current cue as trailing suffix
            if prev_txt.endswith(txt) and (start - prev["start"]) < 4.0:
                prev["end"] = max(prev["end"], end)
                continue
            # Prefix-suffix overlap between consecutive rolling captions
            max_overlap = min(len(prev_txt), len(txt))
            trimmed = False
            for k in range(max_overlap, 4, -1):
                if prev_txt.endswith(txt[:k]):
                    remainder = txt[k:].strip()
                    if not remainder:
                        prev["end"] = max(prev["end"], end)
                        trimmed = True
                    else:
                        txt = remainder
                        words_clean = None  # trimmed rolling caption no longer aligns 1:1
                    break
            if trimmed:
                continue

        entry: dict[str, Any] = {"start": round(start, 2), "end": round(end, 2), "text": txt}
        if words_clean:
            entry["words"] = words_clean
        cleaned.append(entry)

    # Merge ultra-short consecutive fragments (< 35 chars and < 1.2s gap) for readability
    compacted: list[dict[str, Any]] = []
    for cue in cleaned:
        if compacted:
            prev = compacted[-1]
            gap = cue["start"] - prev["end"]
            duration_span = cue["end"] - prev["start"]
            if (
                gap <= 0.8
                and duration_span <= 6.0
                and len(prev["text"]) + len(cue["text"]) <= 55
                and not prev["text"].endswith(("。", "！", "？", ".", "!", "?"))
            ):
                sep = "" if re.search(r"[\u4e00-\u9fff]$", prev["text"]) else " "
                prev["text"] = f"{prev['text']}{sep}{cue['text']}".strip()
                prev["end"] = cue["end"]
                if prev.get("words") and cue.get("words"):
                    prev["words"] = list(prev["words"]) + list(cue["words"])
                else:
                    prev.pop("words", None)
                continue
        compacted.append(cue)
    return compacted


_TEXT_SUBTITLE_CODECS = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text", "utf8"}


def _read_subtitle_text_auto_encoding(path: Path) -> str:
    """Decodes subtitle files across UTF-16 (with or without BOM), UTF-8/UTF-8-BOM, and Windows GB18030/GBK cleanly."""
    raw_bytes = path.read_bytes()
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw_bytes.decode("utf-16")
        except UnicodeDecodeError:
            pass

    # Detect BOM-less UTF-16LE / UTF-16BE via interleaved NUL-byte distribution in first 512 bytes
    sample = raw_bytes[:512]
    if len(sample) >= 8:
        half = len(sample) // 2
        if half > 0:
            even_nuls = sum(1 for b in sample[0 : half * 2 : 2] if b == 0)
            odd_nuls = sum(1 for b in sample[1 : half * 2 : 2] if b == 0)
            if (even_nuls / half) >= 0.30 and (odd_nuls / half) <= 0.05:
                try:
                    return raw_bytes.decode("utf-16-be")
                except UnicodeDecodeError:
                    pass
            if (odd_nuls / half) >= 0.30 and (even_nuls / half) <= 0.05:
                try:
                    return raw_bytes.decode("utf-16-le")
                except UnicodeDecodeError:
                    pass

    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    try:
        return raw_bytes.decode("gb18030")
    except UnicodeDecodeError:
        pass
    return raw_bytes.decode("utf-8", errors="replace")


def parse_subtitle_file(path: Path) -> list[dict[str, Any]]:
    """Parses json3, Bilibili json, vtt, or srt subtitle files into [{start, end, text}]."""
    raw_text = _read_subtitle_text_auto_encoding(path)
    suffix = path.suffix.lower()

    # JSON3 (YouTube) or Bilibili subtitle JSON
    if suffix in (".json3", ".json") or raw_text.lstrip().startswith("{"):
        try:
            obj = json.loads(raw_text)
            # Bilibili subtitle format: {"body": [{"from": 0.4, "to": 2.1, "content": "..."}]}
            if isinstance(obj.get("body"), list):
                cues = [
                    {
                        "start": float(item.get("from") or 0),
                        "end": float(item.get("to") or 0),
                        "text": item.get("content") or "",
                    }
                    for item in obj["body"]
                ]
                return deduplicate_and_compact_cues(cues)

            # YouTube json3 format: {"events": [{"tStartMs": 120, "dDurationMs": 2000, "segs": [{"utf8": "...", "tOffsetMs": 0}]}]}
            if isinstance(obj.get("events"), list):
                cues = []
                for ev in obj["events"]:
                    segs = ev.get("segs")
                    if not segs:
                        continue
                    txt = "".join(s.get("utf8") or "" for s in segs).replace("\n", " ").strip()
                    if not txt:
                        continue
                    st = float(ev.get("tStartMs") or 0) / 1000.0
                    dur = float(ev.get("dDurationMs") or 2000) / 1000.0
                    ev_words: list[list[Any]] = []
                    for s_idx, seg in enumerate(segs):
                        w_txt = str(seg.get("utf8") or "").replace("\n", " ").strip()
                        if not w_txt:
                            continue
                        w_st = st + float(seg.get("tOffsetMs") or 0.0) / 1000.0
                        if s_idx + 1 < len(segs) and segs[s_idx + 1].get("tOffsetMs") is not None:
                            w_et = st + float(segs[s_idx + 1]["tOffsetMs"]) / 1000.0
                        else:
                            w_et = st + dur
                        ev_words.append([round(w_st, 2), round(max(w_st, w_et), 2), w_txt])
                    item: dict[str, Any] = {"start": st, "end": st + dur, "text": txt}
                    if len(ev_words) >= 2:
                        item["words"] = ev_words
                    cues.append(item)
                return deduplicate_and_compact_cues(cues)
        except Exception as exc:
            logger.debug("JSON subtitle parse fallback on %s: %s", path.name, exc)

    # VTT / SRT parser
    cues = []
    lines = raw_text.splitlines()
    idx = 0
    while idx < len(lines):
        m = _VTT_TIME_RE.search(lines[idx])
        if not m:
            idx += 1
            continue
        st = _parse_vtt_or_srt_time(m.group(1))
        et = _parse_vtt_or_srt_time(m.group(2))
        idx += 1
        text_lines: list[str] = []
        while idx < len(lines) and lines[idx].strip() != "" and not _VTT_TIME_RE.search(lines[idx]):
            line_str = lines[idx].strip()
            if not line_str.isdigit():
                text_lines.append(line_str)
            idx += 1
        joined = " ".join(text_lines).strip()
        if joined:
            cues.append({"start": st, "end": et, "text": joined})
    return deduplicate_and_compact_cues(cues)


def _expand_lang_prefs(preferred_langs: str) -> list[str]:
    tokens = [t.strip() for t in (preferred_langs or "zh,en").split(",") if t.strip()]
    expanded: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low.startswith("zh"):
            expanded.extend(["zh-Hans", "zh-CN", "zh", "zh-Hant", "zh-TW", "zh-HK", "ai-zh"])
        elif low.startswith("en"):
            expanded.extend(["en", "en-US", "en-GB", "ai-en"])
        else:
            expanded.append(tok)
    # Deduplicate preserving order
    seen: set[str] = set()
    out: list[str] = []
    for lang in expanded:
        if lang not in seen:
            seen.add(lang)
            out.append(lang)
    return out


def _try_youtube_transcript_api(
    video_id: str, lang_prefs: list[str]
) -> tuple[list[dict[str, Any]], str, str]:
    """Tier 1: Fast native YouTube Transcript API extraction."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        return [], "", ""

    try:
        ytt = YouTubeTranscriptApi()
        t_list = ytt.list(video_id)
        chosen = None
        source_kind = "youtube_manual"

        try:
            chosen = t_list.find_manually_created_transcript(lang_prefs)
            source_kind = "youtube_manual"
        except Exception:
            try:
                chosen = t_list.find_generated_transcript(lang_prefs)
                source_kind = "youtube_auto"
            except Exception:
                # Pick first available manual or generated transcript in original language
                all_tracks = list(t_list)
                manual_tracks = [t for t in all_tracks if not getattr(t, "is_generated", False)]
                if manual_tracks:
                    chosen = manual_tracks[0]
                    source_kind = "youtube_manual"
                elif all_tracks:
                    chosen = all_tracks[0]
                    source_kind = "youtube_auto"

        if chosen is None:
            return [], "", ""

        fetched = chosen.fetch()
        raw_cues: list[dict[str, Any]] = []
        for item in fetched:
            if isinstance(item, dict):
                st = float(item.get("start") or 0)
                dur = float(item.get("duration") or 2.0)
                txt = item.get("text") or ""
            else:
                st = float(getattr(item, "start", 0) or 0)
                dur = float(getattr(item, "duration", 2.0) or 2.0)
                txt = getattr(item, "text", "") or ""
            raw_cues.append({"start": st, "end": st + dur, "text": txt})

        cues = deduplicate_and_compact_cues(raw_cues)
        lang_code = getattr(chosen, "language_code", "unknown")
        return cues, source_kind, lang_code
    except Exception as exc:
        logger.debug("YouTubeTranscriptApi lookup skipped for %s: %s", video_id, exc)
        return [], "", ""


def _try_bilibili_subtitles(
    metadata: dict[str, Any], lang_prefs: list[str]
) -> tuple[list[dict[str, Any]], str, str]:
    """Tier 2: Direct Bilibili CC / AI JSON subtitle download."""
    subs = metadata.get("_bilibili_subtitles") or []
    if not subs:
        return [], "", ""

    chosen = None
    for pref in lang_prefs:
        for s in subs:
            if (s.get("lang") or "").lower() == pref.lower():
                chosen = s
                break
        if chosen:
            break
    if not chosen:
        chosen = subs[0]

    sub_url = chosen.get("url") or ""
    if not sub_url:
        return [], "", ""

    try:
        with httpx.Client(headers=DEFAULT_HEADERS, follow_redirects=True, timeout=12.0) as client:
            resp = client.get(sub_url)
            obj = resp.json()
            cues = [
                {
                    "start": float(item.get("from") or 0),
                    "end": float(item.get("to") or 0),
                    "text": item.get("content") or "",
                }
                for item in (obj.get("body") or [])
            ]
            compacted = deduplicate_and_compact_cues(cues)
            kind = "bilibili_ai_cc" if chosen.get("is_ai") else "bilibili_cc"
            return compacted, kind, chosen.get("lang") or "zh"
    except Exception as exc:
        logger.warning("Bilibili subtitle download failed: %s", exc)
        return [], "", ""


def _try_ytdlp_subtitles(
    target: ResolvedVideoTarget,
    lang_prefs: list[str],
    cookies_from_browser: str = "",
    cookie_file: str = "",
) -> tuple[list[dict[str, Any]], str, str]:
    """Tier 3: Universal yt-dlp subtitle extraction across YouTube, Bilibili, and other sites."""
    with tempfile.TemporaryDirectory(prefix="vr_subs_") as tmpdir:
        tmp_path = Path(tmpdir)
        base_opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": lang_prefs + ["all"],
            "subtitlesformat": "json3/vtt/srt/best",
            "noplaylist": True,
            "outtmpl": str(tmp_path / "sub.%(ext)s"),
            "logger": StderrYtdlpLogger(),
        }
        opts = apply_cookie_opts(base_opts, cookies_from_browser, cookie_file)
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([target.canonical_url])
        except Exception as exc:
            if cookies_from_browser:
                logger.warning("yt-dlp subtitle with browser cookies failed (%s), retrying plain...", exc)
                try:
                    with yt_dlp.YoutubeDL(base_opts) as ydl:
                        ydl.download([target.canonical_url])
                except Exception as inner_exc:
                    logger.debug("yt-dlp subtitle fallback failed: %s", inner_exc)
                    return [], "", ""
            else:
                logger.debug("yt-dlp subtitle extraction skipped: %s", exc)
                return [], "", ""

        sub_files = [
            p
            for p in tmp_path.iterdir()
            if p.is_file() and p.suffix.lower() in (".json3", ".json", ".vtt", ".srt")
        ]
        if not sub_files:
            return [], "", ""

        # Rank subtitle files by preferred language order and format (json3 > vtt > srt)
        def _rank_file(p: Path) -> tuple[int, int]:
            name_low = p.name.lower()
            lang_rank = 999
            for idx, pref in enumerate(lang_prefs):
                if f".{pref.lower()}." in name_low:
                    lang_rank = idx
                    break
            ext_rank = {".json3": 0, ".json": 1, ".vtt": 2, ".srt": 3}.get(p.suffix.lower(), 9)
            return (lang_rank, ext_rank)

        sub_files.sort(key=_rank_file)
        best_file = sub_files[0]
        cues = parse_subtitle_file(best_file)
        parts = best_file.name.split(".")
        detected_lang = parts[1] if len(parts) >= 3 else "unknown"
        return cues, "ytdlp_subtitle", detected_lang


def _decode_audio_to_16k_mono(audio_path: Path) -> Any:
    """Decodes any media file to 16kHz mono float32 numpy array via PyAV (compatible with all PyAV versions)."""
    import av
    import numpy as np

    resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
    chunks: list[np.ndarray] = []
    with av.open(str(audio_path), mode="r") as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            return np.zeros(0, dtype=np.float32)
        stream = audio_streams[0]
        for frame in container.decode(stream):
            resampled = resampler.resample(frame)
            if not isinstance(resampled, list):
                resampled = [resampled]
            for rframe in resampled:
                if rframe is None:
                    continue
                arr = rframe.to_ndarray()
                if arr.ndim > 1:
                    arr = arr[0]
                chunks.append(arr.astype(np.float32, copy=False))
        # Flush resampler
        flushed = resampler.resample(None)
        if flushed:
            if not isinstance(flushed, list):
                flushed = [flushed]
            for rframe in flushed:
                if rframe is None:
                    continue
                arr = rframe.to_ndarray()
                if arr.ndim > 1:
                    arr = arr[0]
                chunks.append(arr.astype(np.float32, copy=False))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks)


def split_long_asr_segment(
    start: float,
    end: float,
    text: str,
    words: list[Any] | None = None,
    max_sec: float = 7.5,
    max_chars: int = 65,
) -> list[dict[str, Any]]:
    """Splits overly long ASR segments (> 7.5s or > 65 chars) into crisp timestamped sub-cues."""
    clean_txt = (text or "").strip()
    if not clean_txt:
        return []
    span = max(0.0, float(end) - float(start))

    # Normalize optional Whisper word-level timestamps into compact [start, end, word] entries
    norm_words: list[list[Any]] = []
    if words:
        cur_t = float(start)
        for w in words:
            if isinstance(w, (list, tuple)) and len(w) >= 3:
                w_txt = str(w[2])
                w_st, w_et = float(w[0]), float(w[1])
            elif isinstance(w, dict):
                w_txt = str(w.get("word", ""))
                w_st = float(w.get("start", cur_t))
                w_et = float(w.get("end", w_st + 0.2))
            else:
                w_txt = str(getattr(w, "word", ""))
                w_st = float(getattr(w, "start", cur_t))
                w_et = float(getattr(w, "end", w_st + 0.2))
            if not w_txt.strip():
                continue
            w_et = max(w_st, w_et)
            cur_t = max(cur_t, w_et)
            norm_words.append([round(w_st, 2), round(w_et, 2), w_txt])

    if span <= max_sec and len(clean_txt) <= max_chars:
        item: dict[str, Any] = {"start": round(float(start), 2), "end": round(float(end), 2), "text": clean_txt}
        if norm_words:
            item["words"] = norm_words
        return [item]

    # Path 1: Accurate word-level timestamps from faster-whisper (word_timestamps=True)
    if norm_words:
        chunks: list[dict[str, Any]] = []
        buf_words: list[str] = []
        buf_entries: list[list[Any]] = []
        buf_start: float | None = None
        buf_end: float = float(start)
        for w_st, w_et, w_txt in norm_words:
            if buf_start is None:
                buf_start = w_st
            buf_words.append(w_txt)
            buf_entries.append([w_st, w_et, w_txt])
            buf_end = max(buf_end, w_et)
            joined = "".join(buf_words).strip()
            hit_punct = joined.endswith(("。", "！", "？", "；", "，", ".", "!", "?", ";", ","))
            cur_span = buf_end - buf_start
            if (cur_span >= max_sec or len(joined) >= max_chars) or (hit_punct and cur_span >= 3.5):
                chunks.append(
                    {"start": round(buf_start, 2), "end": round(buf_end, 2), "text": joined, "words": list(buf_entries)}
                )
                buf_words = []
                buf_entries = []
                buf_start = None
        if buf_words and buf_start is not None:
            joined = "".join(buf_words).strip()
            if joined:
                chunks.append(
                    {"start": round(buf_start, 2), "end": round(buf_end, 2), "text": joined, "words": list(buf_entries)}
                )
        if chunks:
            return chunks

    # Path 2: Proportional interpolation respecting BOTH max_chars AND max_sec duration
    effective_char_budget = max_chars
    if span > max_sec > 0:
        time_based_budget = max(14, int(len(clean_txt) * (max_sec / span)))
        effective_char_budget = min(max_chars, time_based_budget)

    parts = [p.strip() for p in re.split(r"(?<=[。！？；，.!?;,])\s*", clean_txt) if p.strip()]
    if len(parts) <= 1:
        step = max(16, effective_char_budget)
        parts = [clean_txt[i : i + step].strip() for i in range(0, len(clean_txt), step)]

    merged_parts: list[str] = []
    for p in parts:
        if merged_parts and len(merged_parts[-1]) + len(p) <= effective_char_budget:
            merged_parts[-1] += p
        else:
            merged_parts.append(p)

    total_len = max(1, sum(len(p) for p in merged_parts))
    out: list[dict[str, Any]] = []
    cursor = float(start)
    for p in merged_parts:
        frac = len(p) / total_len
        p_end = min(float(end), cursor + span * frac)
        out.append({"start": round(cursor, 2), "end": round(max(cursor + 0.5, p_end), 2), "text": p})
        cursor = p_end
    return out


def _looks_english_only(text: str) -> bool:
    """Returns True only when text contains ASCII English words and zero non-ASCII script/accented letters."""
    s = (text or "").strip()
    if not s:
        return False
    # Exclude CJK, Kana, Hangul, Cyrillic, Arabic, and accented European Latin letters (é/ü/ñ/à...)
    if any(ord(ch) > 127 and ch.isalpha() for ch in s):
        return False
    return bool(re.search(r"[A-Za-z]{3,}", s))


def choose_adaptive_whisper_model(
    requested_model: str,
    preferred_langs: str,
    duration_sec: float,
    title: str = "",
) -> str:
    """Selects optimal Whisper model when `requested_model == 'auto'` based on language and duration."""
    req = (requested_model or "auto").strip().lower()
    if req and req != "auto":
        return req

    has_cjk_title = bool(re.search(r"[\u4e00-\u9fff]", title or ""))
    en_only_title = _looks_english_only(title)
    pref_first = (preferred_langs or "zh,en").split(",")[0].strip().lower()
    if en_only_title or (pref_first.startswith("en") and not has_cjk_title):
        return "base.en"
    if 0 < duration_sec <= 600:
        return "small"
    return "base"


def _try_local_subtitles(
    video_path: Path,
    lang_prefs: list[str],
) -> tuple[list[dict[str, Any]], str, str]:
    """Extracts subtitles for a local video file: checks sibling `.srt`/`.vtt` first, then PyAV embedded text subtitles."""
    parent = video_path.parent
    stem = video_path.stem
    stem_low = stem.lower()

    candidates: list[tuple[int, int, str, Path]] = []
    if parent.is_dir():
        try:
            entries = list(parent.iterdir())
        except OSError:
            entries = []
        for cand in entries:
            if not cand.is_file():
                continue
            ext = cand.suffix.lower()
            if ext not in (".srt", ".vtt"):
                continue
            name_no_ext = cand.name[: -len(ext)]
            lang_tag = ""
            if name_no_ext.lower() == stem_low:
                lang_rank = len(lang_prefs)  # Right after explicit preferred-language sibling tracks
                lang_tag = "default"
            elif (
                len(name_no_ext) > len(stem) + 1
                and name_no_ext[: len(stem)].lower() == stem_low
                and name_no_ext[len(stem)] == "."
            ):
                lang_tag = name_no_ext[len(stem) + 1 :].strip()
                lang_low = lang_tag.lower()
                lang_rank = len(lang_prefs) + 1
                for idx, pref in enumerate(lang_prefs):
                    p_low = pref.lower()
                    if lang_low == p_low or lang_low.startswith(p_low + "-") or p_low.startswith(lang_low + "-"):
                        lang_rank = idx
                        break
            else:
                continue
            ext_rank = 0 if ext == ".vtt" else 1
            candidates.append((lang_rank, ext_rank, lang_tag, cand))

    candidates.sort(key=lambda item: (item[0], item[1], item[3].name.lower()))
    for _, _, lang_tag, sub_path in candidates:
        try:
            cues = parse_subtitle_file(sub_path)
            if cues:
                det_lang = lang_tag
                if det_lang in ("", "default", "und"):
                    sample_txt = " ".join(c["text"] for c in cues[:15])
                    det_lang = "zh" if re.search(r"[\u4e00-\u9fff]", sample_txt) else "en"
                return cues, "local_subtitle_file", det_lang
        except Exception as exc:
            logger.debug("Failed to parse sibling subtitle %s: %s", sub_path, exc)

    # Tier 1b: Embedded text subtitle stream inside MKV/MP4/MOV container via PyAV
    # Strictly filter to text codecs (rejecting PGS/DVD/DVB/XSUB bitmap subtitle streams!)
    try:
        import av

        with av.open(str(video_path), mode="r") as container:
            text_sub_streams: list[tuple[Any, str]] = []
            for s in container.streams.subtitles:
                c_name = str(
                    getattr(getattr(s, "codec_context", None), "name", "")
                    or getattr(s, "name", "")
                    or ""
                ).strip().lower()
                if c_name in _TEXT_SUBTITLE_CODECS:
                    text_sub_streams.append((s, c_name))

            if text_sub_streams:
                chosen_s, chosen_codec = text_sub_streams[0]
                best_rank = 999
                for s, c_name in text_sub_streams:
                    s_lang = str((s.metadata or {}).get("language") or "").lower()
                    for idx, pref in enumerate(lang_prefs):
                        if s_lang and (s_lang == pref.lower() or pref.lower().startswith(s_lang)):
                            if idx < best_rank:
                                best_rank = idx
                                chosen_s = s
                                chosen_codec = c_name
                            break
                tb = float(chosen_s.time_base) if chosen_s.time_base else 0.001
                raw_cues: list[dict[str, Any]] = []
                ass_dialogue_re = re.compile(r"^(?:[^,]*,){8}(.*)$")
                ass_override_re = re.compile(r"\{\\[^}]*\}")
                for pkt in container.demux(chosen_s):
                    if pkt.pts is None:
                        continue
                    st = max(0.0, float(pkt.pts) * tb)
                    dur = max(0.5, float(pkt.duration) * tb) if pkt.duration else 2.0
                    txt_parts: list[str] = []
                    decoded_ok = False
                    try:
                        for sub_set in pkt.decode():
                            rects = getattr(sub_set, "rects", None) or sub_set
                            for rect in rects:
                                r_txt = getattr(rect, "text", None) or getattr(rect, "ass", None)
                                if r_txt:
                                    s_val = r_txt.decode("utf-8", errors="replace") if isinstance(r_txt, bytes) else str(r_txt)
                                    m_ass = ass_dialogue_re.match(s_val.strip())
                                    if m_ass:
                                        s_val = m_ass.group(1)
                                    s_val = ass_override_re.sub("", s_val).replace("\\N", " ").replace("\\n", " ")
                                    txt_parts.append(s_val)
                                    decoded_ok = True
                    except Exception:
                        decoded_ok = False
                    if not decoded_ok:
                        raw_bytes = bytes(pkt)
                        if raw_bytes:
                            if chosen_codec == "mov_text":
                                # 3GPP TS 26.245 `tx3g` / `mov_text`: 2-byte big-endian uint16 text length
                                # followed by UTF-8 bytes and optional trailing modifier boxes (`styl`, `hlit`, etc.)
                                if len(raw_bytes) < 2:
                                    continue
                                txt_len = int.from_bytes(raw_bytes[:2], "big")
                                if txt_len <= 0:
                                    continue
                                payload = raw_bytes[2 : 2 + txt_len] if txt_len <= len(raw_bytes) - 2 else raw_bytes[2:]
                            else:
                                payload = raw_bytes
                            s_val = payload.decode("utf-8", errors="ignore").strip()
                            s_val = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", s_val)
                            m_ass = ass_dialogue_re.match(s_val.strip())
                            if m_ass:
                                s_val = m_ass.group(1)
                            s_val = ass_override_re.sub("", s_val).replace("\\N", " ").replace("\\n", " ")
                            if s_val.strip():
                                txt_parts.append(s_val)
                    joined = _clean_caption_text(" ".join(txt_parts))
                    if joined:
                        raw_cues.append({"start": st, "end": st + dur, "text": joined})
                if raw_cues:
                    compacted = deduplicate_and_compact_cues(raw_cues)
                    if compacted:
                        s_lang = str((chosen_s.metadata or {}).get("language") or "auto")
                        return compacted, "local_embedded_subtitle", s_lang
    except Exception as exc:
        logger.debug("Embedded PyAV subtitle probe skipped for %s: %s", video_path, exc)

    return [], "", ""


def ensure_audio_file(
    target: ResolvedVideoTarget,
    media_cache_dir: Path,
    *,
    cookies_from_browser: str = "",
    cookie_file: str = "",
) -> Path | None:
    """Ensures a lightweight audio track (`audio.*`) is cached locally for ASR and L3 Pillar 4 audio events."""
    if target.platform == "local":
        local_p = Path(target.canonical_url)
        if not local_p.is_file():
            return None
        try:
            import av

            with av.open(str(local_p), mode="r") as container:
                if container.streams.audio:
                    return local_p.resolve()
                return None
        except Exception as exc:
            logger.debug("Local media audio stream check failed for %s: %s", local_p, exc)
            return None

    media_cache_dir.mkdir(parents=True, exist_ok=True)
    existing_audio = [p for p in media_cache_dir.glob("audio.*") if not p.name.endswith(".part") and p.stat().st_size > 0]
    if existing_audio:
        return existing_audio[0]

    base_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "format": "bestaudio[abr<=96]/bestaudio/worst",
        "noplaylist": True,
        "outtmpl": str(media_cache_dir / "audio.%(ext)s"),
        "logger": StderrYtdlpLogger(),
    }
    opts = apply_cookie_opts(base_opts, cookies_from_browser, cookie_file)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([target.canonical_url])
    except Exception as exc:
        if cookies_from_browser:
            try:
                with yt_dlp.YoutubeDL(base_opts) as ydl:
                    ydl.download([target.canonical_url])
            except Exception:
                pass
        elif target.platform != "bilibili":
            raise exc
    downloaded = [p for p in media_cache_dir.glob("audio.*") if not p.name.endswith(".part") and p.stat().st_size > 0]
    if not downloaded and target.platform == "bilibili":
        from providers import download_bilibili_public_stream

        bili_audio = download_bilibili_public_stream(target, media_cache_dir=media_cache_dir, kind="audio")
        if bili_audio is not None:
            downloaded = [bili_audio]
    return downloaded[0] if downloaded else None


_WHISPER_CACHE_LOCK = threading.Lock()
_WHISPER_MODEL_CACHE: dict[tuple[str, str, str], Any] = {}
_WHISPER_CACHE_MAX = 2


def clear_whisper_model_cache() -> None:
    """Clears the in-process CTranslate2 `WhisperModel` singleton cache (for tests or memory reclamation)."""
    with _WHISPER_CACHE_LOCK:
        _WHISPER_MODEL_CACHE.clear()


def _get_cached_whisper_model(
    whisper_cls: Any,
    model_name: str,
    device: str,
    compute_type: str,
    cpu_threads: int,
) -> Any:
    """Returns a cached `WhisperModel` instance on CPU (LRU-bounded to 2 models) to eliminate 1.5-3.0s disk reloads.

    Skips caching when `device != "cpu"` (e.g. `"cuda"`) so Host Python never permanently pins GPU VRAM away from L3 Worker.
    """
    dev_norm = (device or "cpu").strip().lower() or "cpu"
    if dev_norm != "cpu":
        return whisper_cls(
            model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )
    key = (model_name, dev_norm, compute_type)
    with _WHISPER_CACHE_LOCK:
        cached = _WHISPER_MODEL_CACHE.get(key)
        if cached is not None:
            _WHISPER_MODEL_CACHE.pop(key, None)
            _WHISPER_MODEL_CACHE[key] = cached
            return cached
        inst = whisper_cls(
            model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )
        if len(_WHISPER_MODEL_CACHE) >= _WHISPER_CACHE_MAX:
            oldest_key = next(iter(_WHISPER_MODEL_CACHE))
            _WHISPER_MODEL_CACHE.pop(oldest_key, None)
        _WHISPER_MODEL_CACHE[key] = inst
        return inst


def _transcribe_with_local_whisper(
    target: ResolvedVideoTarget,
    media_cache_dir: Path,
    whisper_model: str = "auto",
    preferred_langs: str = "zh,en",
    duration_sec: float = 0.0,
    context_hint: str = "",
    cookies_from_browser: str = "",
    cookie_file: str = "",
    predecoded_audio: Any = None,
) -> tuple[list[dict[str, Any]], str, str]:
    """Tier 4: Downloads lightweight audio and transcribes full speech offline via faster-whisper."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        logger.warning("faster-whisper is not installed; skipping offline ASR fallback.")
        return [], "", ""

    audio_path: Path | None = None
    if predecoded_audio is None:
        audio_path = ensure_audio_file(
            target,
            media_cache_dir,
            cookies_from_browser=cookies_from_browser,
            cookie_file=cookie_file,
        )
        if audio_path is None:
            return [], "", ""

    selected_model = choose_adaptive_whisper_model(
        whisper_model, preferred_langs=preferred_langs, duration_sec=duration_sec, title=context_hint
    )
    logger.info("Running offline faster-whisper (%s) on %s ...", selected_model, audio_path.name if audio_path else "predecoded_16k")
    audio_input: Any
    if predecoded_audio is not None:
        audio_input = predecoded_audio
    else:
        assert audio_path is not None
        try:
            audio_input = _decode_audio_to_16k_mono(audio_path)
            if hasattr(audio_input, "size") and int(audio_input.size) == 0:
                return [], "", ""
        except Exception as dec_exc:
            logger.warning("Custom PyAV decode fallback to file path (%s)", dec_exc)
            audio_input = str(audio_path)

    cpu_threads = min(16, max(4, os.cpu_count() or 4))
    whisper_device = os.environ.get("VIDEO_READER_WHISPER_DEVICE", "cpu").strip() or "cpu"
    compute_type = "float16" if whisper_device == "cuda" else "int8"

    try:
        model = _get_cached_whisper_model(
            WhisperModel,
            selected_model,
            device=whisper_device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )
    except Exception as load_exc:
        if selected_model != "base":
            logger.warning("Failed to load Whisper model '%s' (%s), falling back to 'base'.", selected_model, load_exc)
            selected_model = "base"
            model = _get_cached_whisper_model(
                WhisperModel,
                "base",
                device=whisper_device,
                compute_type=compute_type,
                cpu_threads=cpu_threads,
            )
        else:
            raise

    hint_snippet = f" 视频主题与术语参考：{context_hint[:200]}。" if context_hint else ""
    pref_first = (preferred_langs or "zh,en").split(",")[0].strip().lower()
    has_cjk_hint = bool(re.search(r"[\u4e00-\u9fff]", context_hint or ""))
    en_only_hint = _looks_english_only(context_hint)
    if selected_model.endswith(".en") or en_only_hint:
        init_prompt = (
            f"Technical tutorial and educational presentation with accurate domain terminology. "
            f"Topic: {context_hint[:180]}"
        )
    elif has_cjk_hint or (not (context_hint or "").strip() and pref_first.startswith("zh")):
        init_prompt = (
            f"以下是标准普通话简体中文教学视频，请全程使用简体中文和规范中文标点符号，并准确保留英文专业术语与代码符号。{hint_snippet}"
        )
    else:
        init_prompt = f"Technical educational lecture with accurate punctuation and terminology. {context_hint[:180]}"

    raw_beam = os.environ.get("VIDEO_READER_WHISPER_BEAM_SIZE", "1").strip()
    try:
        beam_size = max(1, min(5, int(raw_beam)))
    except ValueError:
        beam_size = 1

    transcribe_kwargs: dict[str, Any] = {
        "beam_size": beam_size,
        "condition_on_previous_text": False,
        "word_timestamps": True,
        "initial_prompt": init_prompt,
    }
    try:
        segments_iter, info = model.transcribe(
            audio_input,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            **transcribe_kwargs,
        )
    except Exception as vad_exc:
        logger.warning("Whisper VAD/word_timestamps fallback (%s), retrying minimal...", vad_exc)
        transcribe_kwargs["word_timestamps"] = False
        segments_iter, info = model.transcribe(audio_input, vad_filter=False, **transcribe_kwargs)

    raw_cues: list[dict[str, Any]] = []
    try:
        for seg in segments_iter:
            txt = (seg.text or "").strip()
            if not txt:
                continue
            sub_cues = split_long_asr_segment(
                start=float(seg.start),
                end=float(seg.end),
                text=txt,
                words=getattr(seg, "words", None),
            )
            raw_cues.extend(sub_cues)
        lang = getattr(info, "language", "auto") or "auto"
    finally:
        if whisper_device.strip().lower() != "cpu":
            del segments_iter
            del model

    cues = deduplicate_and_compact_cues(raw_cues)
    return cues, f"faster_whisper_{selected_model}", lang


def extract_full_transcript(
    target: ResolvedVideoTarget,
    metadata: dict[str, Any],
    media_cache_dir: Path,
    preferred_langs: str = "zh,en",
    enable_asr_fallback: bool = True,
    whisper_model: str = "auto",
    cookies_from_browser: str = "",
    cookie_file: str = "",
) -> dict[str, Any]:
    """Extracts 100% full-video timestamped transcript using 4-tier cascade."""
    lang_prefs = _expand_lang_prefs(preferred_langs)

    cues: list[dict[str, Any]] = []
    source = ""
    lang = ""

    # Tier 0: Local video file -> sibling `.srt`/`.vtt` first, then embedded PyAV text subtitle stream
    if target.platform == "local":
        local_p = Path(target.canonical_url)
        if local_p.is_file():
            cues, source, lang = _try_local_subtitles(local_p.resolve(), lang_prefs)
    else:
        # Tier 1: YouTube Transcript API
        if target.platform == "youtube":
            cues, source, lang = _try_youtube_transcript_api(target.video_id, lang_prefs)

        # Tier 2: Bilibili CC / AI JSON API
        if not cues and target.platform == "bilibili":
            cues, source, lang = _try_bilibili_subtitles(metadata, lang_prefs)

        # Tier 3: yt-dlp subtitle tracks
        if not cues:
            cues, source, lang = _try_ytdlp_subtitles(
                target, lang_prefs, cookies_from_browser=cookies_from_browser, cookie_file=cookie_file
            )

    # Tier 4: Offline Whisper ASR fallback for videos with NO subtitles
    if not cues and enable_asr_fallback:
        try:
            desc_hint = str(metadata.get("description") or "").replace("\n", " ")[:120]
            full_hint = f"{metadata.get('title') or ''} {desc_hint}".strip()
            cues, source, lang = _transcribe_with_local_whisper(
                target,
                media_cache_dir=media_cache_dir,
                whisper_model=whisper_model,
                preferred_langs=preferred_langs,
                duration_sec=float(metadata.get("duration_sec") or 0),
                context_hint=full_hint,
                cookies_from_browser=cookies_from_browser,
                cookie_file=cookie_file,
            )
        except Exception as exc:
            logger.error("Whisper ASR fallback failed: %s", exc)

    total_chars = sum(len(c["text"]) for c in cues)
    return {
        "cues": cues,
        "cue_count": len(cues),
        "total_chars": total_chars,
        "source": source or "unavailable",
        "language": lang or "unknown",
    }


def build_video_segments(
    target: ResolvedVideoTarget,
    cues: list[dict[str, Any]],
    chapters: list[dict[str, Any]],
    total_duration: float,
    keyframes: list[dict[str, Any]] | None = None,
    window_sec: float = 480.0,
    max_chapter_sec: float = 720.0,
) -> list[dict[str, Any]]:
    """Partitions the full video timeline into lossless, chronological study segments."""
    if total_duration <= 0 and cues:
        total_duration = max(c["end"] for c in cues)
    if total_duration <= 0:
        total_duration = window_sec

    # Build time windows from chapters (splitting overly long chapters > 12 min) or uniform 8-min windows
    raw_windows: list[tuple[float, float, str]] = []
    if chapters:
        for ch in chapters:
            st = float(ch["start_time"])
            et = float(ch["end_time"])
            title = ch["title"]
            span = et - st
            if span > max_chapter_sec:
                parts_cnt = int(span // window_sec) + 1
                step = span / parts_cnt
                for p_idx in range(parts_cnt):
                    p_st = st + p_idx * step
                    p_et = st + (p_idx + 1) * step if p_idx + 1 < parts_cnt else et
                    raw_windows.append((p_st, p_et, f"{title} (Part {p_idx + 1}/{parts_cnt})"))
            else:
                raw_windows.append((st, et, title))
    else:
        cursor = 0.0
        idx = 1
        while cursor < total_duration:
            nxt = min(total_duration, cursor + window_sec)
            # Avoid leaving a tiny < 60s tail segment
            if total_duration - nxt < 60.0:
                nxt = total_duration
            raw_windows.append(
                (cursor, nxt, f"第 {idx} 段 ({format_timestamp(cursor)} - {format_timestamp(nxt)})")
            )
            cursor = nxt
            idx += 1

    keyframes = keyframes or []
    segments: list[dict[str, Any]] = []
    for seg_idx, (st, et, title) in enumerate(raw_windows, start=1):
        is_last = seg_idx == len(raw_windows)
        seg_cues = [
            c
            for c in cues
            if (c["start"] >= st and (c["start"] < et or (is_last and c["start"] <= et + 5.0)))
        ]
        # Catch cues slightly before first chapter marker (e.g., cold open at 0.0s before 00:05 chapter)
        if seg_idx == 1 and st > 0:
            early = [c for c in cues if c["start"] < st]
            seg_cues = early + seg_cues

        seg_frames = [
            kf
            for kf in keyframes
            if (kf["timestamp"] >= st - 1.0 and (kf["timestamp"] < et + 1.0 or is_last))
        ]
        lines = [f"[{format_timestamp(c['start'])}] {c['text']}" for c in seg_cues]
        full_text = "\n".join(lines)
        segments.append(
            {
                "segment_index": seg_idx,
                "title": title,
                "start_time": round(st, 2),
                "end_time": round(et, 2),
                "start_label": format_timestamp(st),
                "end_label": format_timestamp(et),
                "deep_link": build_timestamp_url(target, st),
                "cue_count": len(seg_cues),
                "char_count": len(full_text),
                "transcript": full_text,
                "keyframes": seg_frames,
            }
        )
    return segments


_LEXICON_CACHE: dict[str, dict[str, list[str]]] | None = None


def load_anchors_lexicon(lexicon_path: Path | None = None) -> dict[str, dict[str, list[str]]]:
    """Loads the Chinese/English spoken anchor lexicon (deictic / correction / emphasis)."""
    global _LEXICON_CACHE
    if lexicon_path is None and _LEXICON_CACHE is not None:
        return _LEXICON_CACHE
    path = lexicon_path or (Path(__file__).resolve().parent / "anchors_lexicon.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to load anchors lexicon from %s: %s", path, exc)
        data = {}
    if lexicon_path is None:
        _LEXICON_CACHE = data
    return data


def _find_anchor_match(text: str, lang_dict: dict[str, list[str]]) -> tuple[int, str] | None:
    """Returns (char_offset, matched_phrase) for the earliest lexicon hit in `text`, or None."""
    best_pos = -1
    best_phrase = ""
    for phrase in lang_dict.get("zh") or []:
        if not phrase:
            continue
        pos = text.find(phrase)
        if pos != -1 and (best_pos == -1 or pos < best_pos or (pos == best_pos and len(phrase) > len(best_phrase))):
            best_pos = pos
            best_phrase = phrase

    low = text.lower()
    for phrase in lang_dict.get("en") or []:
        if not phrase:
            continue
        m = re.search(rf"\b{re.escape(phrase.lower())}\b", low)
        if m and (best_pos == -1 or m.start() < best_pos or (m.start() == best_pos and len(phrase) > len(best_phrase))):
            best_pos = m.start()
            best_phrase = phrase

    return (best_pos, best_phrase) if best_pos >= 0 else None


def _resolve_anchor_timestamp(cue: dict[str, Any], txt: str, pos: int, st: float, span: float) -> float:
    """Resolves anchor timestamp using exact Whisper word-level timestamps when available,
    falling back to character-proportion interpolation only when word timings are absent."""
    words = cue.get("words")
    if isinstance(words, list) and words:
        parsed: list[tuple[float, float, int]] = []
        total_w_nws = 0
        for w in words:
            if isinstance(w, (list, tuple)) and len(w) >= 3:
                w_st, w_et, w_txt = float(w[0]), float(w[1]), str(w[2])
            elif isinstance(w, dict):
                w_st = float(w.get("start") or st)
                w_et = float(w.get("end") or w_st)
                w_txt = str(w.get("word") or "")
            else:
                continue
            nws = len(re.sub(r"\s+", "", w_txt))
            if nws > 0:
                parsed.append((w_st, max(w_st, w_et), nws))
                total_w_nws += nws
        total_txt_nws = len(re.sub(r"\s+", "", txt))
        if parsed and total_txt_nws > 0 and abs(total_w_nws - total_txt_nws) <= max(2, int(0.20 * total_txt_nws)):
            target_nws = len(re.sub(r"\s+", "", txt[:pos]))
            acc = 0
            for w_st, w_et, nws in parsed:
                if acc + nws > target_nws:
                    inner_ratio = (target_nws - acc) / max(1, nws)
                    return round(w_st + inner_ratio * (w_et - w_st), 2)
                acc += nws
            return round(parsed[-1][0], 2)

    ratio = pos / max(1, len(txt))
    return round(st + ratio * span, 2)


def detect_audio_anchors(
    cues: list[dict[str, Any]],
    total_duration: float = 0.0,
    lexicon: dict[str, dict[str, list[str]]] | None = None,
    min_silence_sec: float = 2.8,
) -> list[dict[str, Any]]:
    """Extracts spoken visual-attention anchors and silent gaps purely from transcript cues.

    Anchor types:
    - `deictic`: speaker points to screen content ("看这里", "this line")
    - `correction`: self-correction, undo, counterexample ("不对", "等一下", "oops")
    - `emphasis`: key takeaway ("重点", "一定要", "important")
    - `silence_gap`: speech pause >= `min_silence_sec` (candidate for silent operation when fused with visuals)
    """
    if not cues:
        return []
    lex = lexicon if lexicon is not None else load_anchors_lexicon()
    ordered = sorted(cues, key=lambda c: float(c.get("start") or 0.0))
    anchors: list[dict[str, Any]] = []

    for cue in ordered:
        txt = str(cue.get("text") or "").strip()
        if not txt:
            continue
        st = float(cue.get("start") or 0.0)
        et = float(cue.get("end") or (st + 2.0))
        span = max(0.0, et - st)
        for anchor_type in ("deictic", "correction", "emphasis"):
            lang_dict = lex.get(anchor_type) or {}
            hit = _find_anchor_match(txt, lang_dict)
            if hit is None:
                continue
            pos, phrase = hit
            est_t = _resolve_anchor_timestamp(cue, txt, pos, st, span)
            anchors.append(
                {
                    "t": est_t,
                    "start": round(st, 2),
                    "end": round(et, 2),
                    "type": anchor_type,
                    "matched": phrase,
                    "text": txt,
                }
            )

    # Detect inter-cue silence gaps (potential silent screen operations)
    if ordered and float(ordered[0].get("start") or 0.0) >= max(6.0, min_silence_sec * 2.0):
        gap_end = float(ordered[0]["start"])
        anchors.append(
            {
                "t": 0.0,
                "start": 0.0,
                "end": round(gap_end, 2),
                "duration": round(gap_end, 2),
                "type": "silence_gap",
                "matched": "",
                "text": "",
            }
        )

    for prev, cur in zip(ordered, ordered[1:]):
        prev_end = float(prev.get("end") or prev.get("start") or 0.0)
        cur_start = float(cur.get("start") or 0.0)
        gap = cur_start - prev_end
        if gap >= min_silence_sec:
            anchors.append(
                {
                    "t": round(prev_end, 2),
                    "start": round(prev_end, 2),
                    "end": round(cur_start, 2),
                    "duration": round(gap, 2),
                    "type": "silence_gap",
                    "matched": "",
                    "text": "",
                }
            )

    if total_duration > 0 and ordered:
        last_end = float(ordered[-1].get("end") or ordered[-1].get("start") or 0.0)
        tail_gap = float(total_duration) - last_end
        if tail_gap >= max(6.0, min_silence_sec * 2.0):
            anchors.append(
                {
                    "t": round(last_end, 2),
                    "start": round(last_end, 2),
                    "end": round(float(total_duration), 2),
                    "duration": round(tail_gap, 2),
                    "type": "silence_gap",
                    "matched": "",
                    "text": "",
                }
            )

    anchors.sort(key=lambda a: (float(a["t"]), a["type"]))
    return anchors
