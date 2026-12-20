"""Lazy Clean-Deck Local OCR Index & Multimodal Video Search helpers (v1.8).

Builds an offline on-screen text index over a video's Clean Final-State Deck (`clean_deck_indices`)
on first visual search and persists it inside `session.json` so repeat searches execute in <5ms.
Primary engine: RapidOCR (ONNX PaddleOCR v4, high accuracy on Chinese/English/code/math).
Fallback on Windows: native `Windows.Media.Ocr` (zero pip dependencies).
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from utils import ResolvedVideoTarget, build_timestamp_url, format_timestamp

logger = logging.getLogger("video-reader-mcp")

_RAPID_OCR_SINGLETON: Any = None
_RAPID_OCR_CHECKED = False


def _get_rapid_ocr() -> Any:
    """Lazily initializes and caches a single RapidOCR instance per server process."""
    global _RAPID_OCR_SINGLETON, _RAPID_OCR_CHECKED
    if not _RAPID_OCR_CHECKED:
        _RAPID_OCR_CHECKED = True
        try:
            from rapidocr_onnxruntime import RapidOCR

            ocr = RapidOCR()
            if hasattr(ocr, "use_angle_cls"):
                ocr.use_angle_cls = False
            _RAPID_OCR_SINGLETON = ocr
        except Exception as exc:
            logger.info("RapidOCR unavailable (%s); will try platform fallback if needed.", exc)
            _RAPID_OCR_SINGLETON = None
    return _RAPID_OCR_SINGLETON


_SYNTHETIC_BADGE_LINE_RE = re.compile(r"^\s*#\d{1,3}\s*\[\s*\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?\s*\]\s*$")
_SYNTHETIC_BADGE_PREFIX_RE = re.compile(r"^\s*#\d{1,3}\s*\[\s*\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?\s*\]\s*")


def _detect_synthetic_badge_rect(img: np.ndarray) -> tuple[int, int, int, int] | None:
    """Detects the tight bounding box of the plugin's synthetic top-left `#01 [00:02]` badge
    (dark navy fill `(15,23,42)` + bright sky-blue outline `(56,189,248)` anchored at `(10,10)`).

    Returns `(x0, y0, x1, y1)` tightly enclosing ONLY the badge pill, or `None` if no synthetic
    badge is present — avoiding blind erasure of IDE tabs, URL bars, or slide titles.
    """
    h, w = img.shape[:2]
    if h < 40 or w < 80:
        return None
    max_h = min(h, max(64, int(h * 0.12)))
    max_w = min(w, max(240, int(w * 0.28)))
    roi = img[:max_h, :max_w]

    # OpenCV BGR for sky-blue outline RGB (56, 189, 248) -> BGR (248, 189, 56), tolerant to JPEG compression
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    cyan = (b >= 170) & (g >= 135) & (r <= 125) & ((b - r) >= 80)

    # Confirm an outline anchored near (10, 10) on both top (y in 8..14) and left (x in 8..14)
    top_band = cyan[8:min(15, max_h), 10:max_w]
    left_band = cyan[10:max_h, 8:min(15, max_w)]
    if int(np.count_nonzero(top_band)) < 16 or int(np.count_nonzero(left_band)) < 10:
        return None

    # Find connected component of the badge outline touching the (8..15, 8..15) anchor zone
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cyan.astype(np.uint8), connectivity=8)
    best_box: tuple[int, int, int, int] | None = None
    best_area = 0
    for lid in range(1, num_lbl):
        bx = int(stats[lid, cv2.CC_STAT_LEFT])
        by = int(stats[lid, cv2.CC_STAT_TOP])
        bw = int(stats[lid, cv2.CC_STAT_WIDTH])
        bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        area = int(stats[lid, cv2.CC_STAT_AREA])
        if bx <= 14 and by <= 14 and bw >= 50 and bh >= 16 and area > best_area:
            # Verify dark navy badge interior so an unrelated cyan UI icon isn't masked
            ix0, iy0 = min(max_w - 1, bx + 4), min(max_h - 1, by + 4)
            ix1, iy1 = max(ix0 + 1, min(max_w, bx + bw - 4)), max(iy0 + 1, min(max_h, by + bh - 4))
            interior = roi[iy0:iy1, ix0:ix1]
            if interior.size > 0 and float(np.median(interior)) < 95.0:
                best_area = area
                best_box = (max(0, bx - 2), max(0, by - 2), min(w, bx + bw + 3), min(h, by + bh + 3))
    return best_box


def _strip_synthetic_badge_text(text: str) -> str:
    """Belt-and-suspenders filter removing any leaked `#01 [00:02]` badge tokens from OCR text."""
    return _SYNTHETIC_BADGE_PREFIX_RE.sub("", text or "").strip()


def _load_image_without_badge(img_path: str) -> np.ndarray | None:
    """Loads a keyframe image and tightly masks ONLY the synthetic `#01 [00:02]` badge pill when present."""
    p = Path(img_path)
    if not p.is_file():
        return None
    # Handle non-ASCII Windows paths cleanly via numpy fromfile + imdecode
    try:
        raw = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except Exception:
        img = cv2.imread(str(p))
    if img is None or img.size == 0:
        return None
    rect = _detect_synthetic_badge_rect(img)
    if rect is not None:
        x0, y0, x1, y1 = rect
        h, w = img.shape[:2]
        sample_y = min(h - 1, y1)
        sample_x = min(w - 1, x1)
        fill_val = img[sample_y, sample_x].copy()
        img[y0:y1, x0:x1] = fill_val
    return img


def _run_windows_native_ocr(paths: list[str]) -> dict[str, str]:
    """Zero-dependency Windows 10/11 native OCR fallback via PowerShell + WinRT FileStream."""
    if os.name != "nt" or not paths:
        return {}
    ps_script = r"""
param([string]$ListFile)
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}
[Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime] | Out-Null
$lang = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | Where-Object { $_.LanguageTag -like 'zh*' } | Select-Object -First 1
$engine = if ($lang) { [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang) } else { [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages() }
if (-not $engine) { exit 0 }
$paths = Get-Content -LiteralPath $ListFile -Encoding UTF8
foreach ($p in $paths) {
    if (-not $p -or -not (Test-Path -LiteralPath $p)) { continue }
    $fs = [System.IO.File]::OpenRead($p)
    try {
        $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fs)
        $dec = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bmp = Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $res = Await ($engine.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
        $stream.Dispose()
        Write-Output ("OCR_ITEM:" + $p + "`t" + ($res.Text -replace "`r|`n", " "))
    } finally {
        $fs.Dispose()
    }
}
"""
    out: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        ps_file = tmp_p / "win_ocr.ps1"
        lst_file = tmp_p / "paths.txt"
        ps_file.write_text(ps_script, encoding="utf-8")

        # Pass tightly badge-masked temp copies so Windows OCR matches RapidOCR behavior cleanly
        masked_to_orig: dict[str, str] = {}
        eval_paths: list[str] = []
        for i, orig in enumerate(paths):
            masked_img = _load_image_without_badge(orig)
            if masked_img is not None:
                mpath = tmp_p / f"masked_{i:03d}.png"
                ok, buf = cv2.imencode(".png", masked_img)
                if ok:
                    mpath.write_bytes(buf.tobytes())
                    m_str = str(mpath)
                    masked_to_orig[m_str] = orig
                    eval_paths.append(m_str)
                    continue
            masked_to_orig[orig] = orig
            eval_paths.append(orig)

        lst_file.write_text("\n".join(eval_paths), encoding="utf-8")
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_file), str(lst_file)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            if proc.returncode == 0:
                for ln in proc.stdout.splitlines():
                    if ln.startswith("OCR_ITEM:") and "\t" in ln:
                        p_str, txt = ln[9:].split("\t", 1)
                        # Collapse spaces inserted between adjacent CJK characters by zh-Hans WinRT OCR
                        clean = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", txt).strip()
                        clean = _strip_synthetic_badge_text(clean)
                        orig_key = masked_to_orig.get(p_str, p_str)
                        out[orig_key] = clean
            else:
                logger.warning("Windows native OCR returned non-zero (%s): %s", proc.returncode, (proc.stderr or "")[:200])
        except Exception as exc:
            logger.warning("Windows native OCR fallback failed/timed out: %s", exc)
    return out


def build_clean_deck_ocr_index(session: dict[str, Any], max_frames: int = 30) -> dict[str, Any]:
    """Lazily builds an on-screen text index over the session's Clean Final-State Deck keyframes."""
    keyframes: list[dict[str, Any]] = session.get("keyframes") or []
    if not keyframes:
        return {"engine": "none", "frame_count": 0, "elapsed_sec": 0.0, "items": []}

    wm = session.get("screen_world_model") or {}
    deck_indices: list[int] = list(wm.get("clean_deck_indices") or [])
    kf_by_idx = {int(kf["index"]): kf for kf in keyframes if kf.get("index") is not None}

    if deck_indices:
        selected = [kf_by_idx[i] for i in deck_indices if i in kf_by_idx]
    else:
        selected = list(keyframes)
    selected = selected[: max(1, int(max_frames))]

    valid_frames = [kf for kf in selected if kf.get("path") and Path(str(kf["path"])).is_file()]
    if not valid_frames:
        return {"engine": "none", "frame_count": 0, "elapsed_sec": 0.0, "items": []}

    t0 = time.perf_counter()
    ocr = _get_rapid_ocr()
    items: list[dict[str, Any]] = []
    engine_name = "unavailable"

    if ocr is not None:
        engine_name = "rapidocr_onnxruntime"
        for kf in valid_frames:
            img = _load_image_without_badge(str(kf["path"]))
            if img is None:
                continue
            try:
                res, _ = ocr(img, use_cls=False)
            except TypeError:
                res, _ = ocr(img)
            except Exception as exc:
                logger.debug("RapidOCR failed on %s: %s", kf.get("path"), exc)
                res = None
            lines = [
                str(r[1]).strip()
                for r in (res or [])
                if len(r) >= 3
                and float(r[2]) >= 0.45
                and str(r[1]).strip()
                and not _SYNTHETIC_BADGE_LINE_RE.match(str(r[1]).strip())
            ]
            text = " | ".join(lines)
            items.append(
                {
                    "index": int(kf.get("index") or 0),
                    "timestamp": float(kf.get("timestamp") or 0.0),
                    "timestamp_label": str(kf.get("timestamp_label") or format_timestamp(float(kf.get("timestamp") or 0.0))),
                    "state_id": str(kf.get("state_id") or ""),
                    "path": str(kf.get("path") or ""),
                    "text": text,
                }
            )
    else:
        win_map = _run_windows_native_ocr([str(kf["path"]) for kf in valid_frames])
        if win_map:
            engine_name = "windows_media_ocr"
            for kf in valid_frames:
                p_str = str(kf["path"])
                items.append(
                    {
                        "index": int(kf.get("index") or 0),
                        "timestamp": float(kf.get("timestamp") or 0.0),
                        "timestamp_label": str(kf.get("timestamp_label") or format_timestamp(float(kf.get("timestamp") or 0.0))),
                        "state_id": str(kf.get("state_id") or ""),
                        "path": p_str,
                        "text": win_map.get(p_str, ""),
                    }
                )

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "engine": engine_name,
        "frame_count": len(items),
        "elapsed_sec": elapsed,
        "items": items,
    }


def _compact_norm(text: str) -> str:
    """Lowercases and collapses spaces so OCR spacing differences (e.g. `X900 - A` or CJK gaps) still match."""
    return re.sub(r"\s+", "", text or "").lower()


def _extract_snippet(text: str, terms: list[str], radius: int = 70) -> str:
    low = text.lower()
    pos = -1
    for term in terms:
        p = low.find(term)
        if p >= 0:
            pos = p
            break
    if pos < 0:
        return (text[: radius * 2] + "…") if len(text) > radius * 2 else text
    lo = max(0, pos - radius)
    hi = min(len(text), pos + radius + 30)
    prefix = "…" if lo > 0 else ""
    suffix = "…" if hi < len(text) else ""
    return f"{prefix}{text[lo:hi].strip()}{suffix}"


def search_ocr_records(
    ocr_index: dict[str, Any] | None,
    keyword: str,
    max_hits: int = 10,
    window_pad_sec: float = 2.0,
) -> list[dict[str, Any]]:
    """Structured OCR search returning scored time-window records for L3 multi-modal RRF fusion."""
    idx = ocr_index or {}
    items: list[dict[str, Any]] = idx.get("items") or []
    raw_kw = (keyword or "").strip()
    if not items or not raw_kw:
        return []

    terms = [t.lower() for t in raw_kw.split() if t.strip()]
    compact_kw = _compact_norm(raw_kw)
    scored: list[tuple[int, float, dict[str, Any]]] = []

    for it in items:
        txt = str(it.get("text") or "").strip()
        if not txt:
            continue
        low = txt.lower()
        comp = _compact_norm(txt)
        phrase_hit = (raw_kw.lower() in low) or (len(compact_kw) >= 2 and compact_kw in comp)
        term_hits = sum(1 for t in terms if (t in low) or (_compact_norm(t) in comp))
        if not phrase_hit and term_hits == 0:
            continue
        score = (100 if phrase_hit else 0) + term_hits * 10
        ts = float(it.get("timestamp") or 0.0)
        snippet = _extract_snippet(txt, terms)
        rec = {
            "start_sec": max(0.0, ts - window_pad_sec),
            "end_sec": ts + window_pad_sec,
            "anchor_t": ts,
            "score": float(score),
            "calibrated_conf": min(1.0, score / 120.0),
            "state_id": str(it.get("state_id") or ""),
            "index": int(it.get("index") or 0),
            "path": str(it.get("path") or ""),
            "evidence": f"OCR #{int(it.get('index') or 0):02d}: {snippet}",
        }
        scored.append((score, ts, rec))

    scored.sort(key=lambda x: (-x[0], x[1]))
    out: list[dict[str, Any]] = []
    for rank, (_, _, rec) in enumerate(scored[: max(1, int(max_hits))], start=1):
        rec["rank"] = rank
        out.append(rec)
    return out


def search_ocr_index(
    ocr_index: dict[str, Any] | None,
    keyword: str,
    target: ResolvedVideoTarget,
    max_hits: int = 10,
) -> list[str]:
    """Searches cached clean-deck OCR text with both multi-term token matching and compact-space matching."""
    idx = ocr_index or {}
    items: list[dict[str, Any]] = idx.get("items") or []
    raw_kw = (keyword or "").strip()
    if not items or not raw_kw:
        return []

    terms = [t.lower() for t in raw_kw.split() if t.strip()]
    compact_kw = _compact_norm(raw_kw)
    scored: list[tuple[int, float, str]] = []

    for it in items:
        txt = str(it.get("text") or "").strip()
        if not txt:
            continue
        low = txt.lower()
        comp = _compact_norm(txt)
        phrase_hit = (raw_kw.lower() in low) or (len(compact_kw) >= 2 and compact_kw in comp)
        term_hits = sum(1 for t in terms if (t in low) or (_compact_norm(t) in comp))
        if not phrase_hit and term_hits == 0:
            continue
        score = (100 if phrase_hit else 0) + term_hits * 10
        ts = float(it.get("timestamp") or 0.0)
        ts_lbl = str(it.get("timestamp_label") or format_timestamp(ts))
        link = build_timestamp_url(target, ts)
        sid = f" `{it['state_id']}`" if it.get("state_id") else ""
        kf_num = int(it.get("index") or 0)
        snippet = _extract_snippet(txt, terms)
        line = f"- [`{ts_lbl}`]({link}) **#{kf_num:02d}**{sid} 画面文字: {snippet}\n  - 关键帧: `{it.get('path', '')}`"
        scored.append((score, ts, line))

    scored.sort(key=lambda x: (-x[0], x[1]))
    return [line for _, _, line in scored[: max(1, int(max_hits))]]


_EVENT_TYPE_ALIASES = {
    "silent": "silent_active",
    "silent_active": "silent_active",
    "correction": "correction",
    "undo": "correction",
    "counterexample": "correction",
    "scroll": "scroll",
    "revisit": "revisit",
    "motion": "continuous_motion",
    "continuous_motion": "continuous_motion",
    "uncovered": "uncovered_screen",
    "uncovered_screen": "uncovered_screen",
    "transient": "uncovered_screen",
    "blindspot": "uncovered_screen",
    "deictic": "deictic",
    "emphasis": "emphasis",
    "scene_cut": "scene_cut",
    "local_change": "local_change",
    "all": "all",
}


def query_visual_events(
    session: dict[str, Any],
    target: ResolvedVideoTarget,
    event_type: str = "",
    max_hits: int = 20,
) -> list[str]:
    """Queries visual events and spoken audio anchors by type with clickable links & ready zoom specs."""
    raw = (event_type or "").strip().lower()
    norm = _EVENT_TYPE_ALIASES.get(raw, raw)
    if not norm:
        return []

    events: list[dict[str, Any]] = session.get("visual_events") or []
    anchors: list[dict[str, Any]] = session.get("audio_anchors") or []
    dur = float((session.get("metadata") or {}).get("duration_sec") or 0.0)
    rows: list[tuple[float, str]] = []

    for ev in events:
        et = str(ev.get("type") or "")
        if norm != "all" and et != norm:
            continue
        st = float(ev.get("start", ev.get("t", 0.0)))
        en = float(ev.get("end", st))
        span = max(0.0, en - st)
        st_lbl, en_lbl = format_timestamp(st), format_timestamp(en)
        link = build_timestamp_url(target, st)
        loc = f"（{ev['loc']}）" if ev.get("loc") else ""
        if et == "uncovered_screen":
            t_best = float(ev.get("t", en))
            z = format_timestamp(t_best) if span <= 1.5 else f"{st_lbl}, {format_timestamp(t_best)}"
            rows.append((st, f"- [`{st_lbl}`]({link}) `uncovered_screen` 关键帧空窗清晰画面（差异度 {ev.get('novelty', 0)}）→ `zoom_timestamps=\"{z}\"`"))
        elif et == "silent_active":
            step = 0.5 if span <= 12.0 else 1.0
            z_en = min(dur or en, st + min(span, step * 16.0))
            rows.append((st, f"- [`{st_lbl}-{en_lbl}`]({link}) `silent_active`{loc} 无讲解操作 {span:.0f}s → `zoom_timestamps=\"{st_lbl}-{format_timestamp(z_en)}@{step:g}\"`"))
        elif et == "scroll":
            d_zh = "向下" if ev.get("dir") == "down" else ("向上" if ev.get("dir") == "up" else "")
            step = 0.5 if span <= 6.0 else 1.0
            z_st = max(0.0, st - 0.5)
            z_en = min(dur or (en + 0.5), z_st + min(span + 1.0, step * 16.0))
            rows.append((st, f"- [`{st_lbl}-{en_lbl}`]({link}) `scroll`{loc} {d_zh}滚动 {span:.0f}s → `zoom_timestamps=\"{format_timestamp(z_st)}-{format_timestamp(z_en)}@{step:g}\", zoom_mode=\"panorama\"`"))
        elif et == "revisit":
            ref_t = ev.get("revisit_of_t")
            ref_s = f"（回到 `{format_timestamp(float(ref_t))}`）" if ref_t is not None else ""
            rows.append((st, f"- [`{st_lbl}`]({link}) `revisit` 回到旧画面{ref_s}"))
        elif et == "continuous_motion":
            step = 0.25 if span <= 6.0 else 0.5
            z_en = min(dur or en, st + min(span, step * 16.0))
            rows.append((st, f"- [`{st_lbl}-{en_lbl}`]({link}) `continuous_motion`{loc} 连续动作 {span:.1f}s → `zoom_timestamps=\"{st_lbl}-{format_timestamp(z_en)}@{step:g}\"`"))
        else:
            rows.append((st, f"- [`{st_lbl}`]({link}) `{et}`{loc}"))

    for anc in anchors:
        at = str(anc.get("type") or "")
        if norm != "all" and at != norm:
            continue
        if at == "silence_gap":
            continue
        t = float(anc.get("t", anc.get("start", 0.0)))
        link = build_timestamp_url(target, t)
        matched = anc.get("matched") or ""
        snippet = str(anc.get("text") or "").strip()[:50]
        if at == "correction":
            b_t, a_t = max(0.0, t - 2.0), min(dur or (t + 4.0), t + 4.0)
            rows.append((t, f"- [`{format_timestamp(t)}`]({link}) `correction` 「{matched}」（{snippet}）→ `zoom_timestamps=\"{format_timestamp(b_t)}, {format_timestamp(a_t)}\"`"))
        else:
            rows.append((t, f"- [`{format_timestamp(t)}`]({link}) `{at}` 「{matched}」（{snippet}）→ `zoom_timestamps=\"{format_timestamp(t + 1.0)}\"`"))

    rows.sort(key=lambda x: x[0])
    return [line for _, line in rows[: max(1, int(max_hits))]]


def query_screen_state(
    session: dict[str, Any],
    target: ResolvedVideoTarget,
    state_id: str,
) -> str:
    """Returns full metadata, visits, keyframes, and any cached OCR text for a Screen State (e.g. `S5`)."""
    sid = (state_id or "").strip().upper()
    if sid.isdigit():
        sid = f"S{sid}"
    wm = session.get("screen_world_model") or {}
    states: list[dict[str, Any]] = wm.get("states") or []
    match = next((s for s in states if str(s.get("state_id", "")).upper() == sid), None)
    if not match:
        avail = ", ".join(str(s.get("state_id")) for s in states[:25]) or "无"
        return f"未找到屏幕状态 `{state_id}`（当前可用状态：{avail}）。"

    kf_by_idx = {int(k["index"]): k for k in (session.get("keyframes") or []) if k.get("index") is not None}
    final_idx = int(match["final_keyframe_index"])
    final_kf = kf_by_idx.get(final_idx) or {}
    final_ts = float(match.get("final_timestamp") or 0.0)
    final_link = build_timestamp_url(target, final_ts)

    lines = [
        f"# 屏幕状态详情：`{sid}`（{match.get('kind_zh', '')}）",
        f"- **总占比 / 访问次数**: `{match.get('time_share_pct', 0)}%`（约 {match.get('total_sec', 0)}s）/ 访问 `{match.get('visit_count', 1)}` 次",
        f"- **终态代表帧**: **#{final_idx:02d}** [`{match.get('final_timestamp_label', '')}`]({final_link}) → `{final_kf.get('path', '')}`",
    ]
    if match.get("progressive_label"):
        lines.append(f"- **渐进构建区间**: `{match['progressive_label']}`")
    visits = match.get("visits") or []
    if visits:
        v_str = ", ".join(f"`{format_timestamp(v[0])}–{format_timestamp(v[1])}`" for v in visits)
        lines.append(f"- **出现时段**: {v_str}")
    mem_kfs = [kf_by_idx[i] for i in (match.get("keyframe_indices") or []) if i in kf_by_idx]
    if mem_kfs:
        lines.append("\n## 包含关键帧")
        for kf in mem_kfs:
            lk = build_timestamp_url(target, float(kf["timestamp"]))
            mark = " **[终态]**" if int(kf["index"]) == final_idx else ""
            lines.append(f"- **#{int(kf['index']):02d}** [`{kf['timestamp_label']}`]({lk}){mark}: `{kf['path']}`")

    ocr_items = (session.get("ocr_index") or {}).get("items") or []
    ocr_hit = next((it for it in ocr_items if int(it.get("index") or -1) == final_idx), None)
    if ocr_hit and ocr_hit.get("text"):
        lines.append(f"\n## 终态画面识别文字（OCR）\n{ocr_hit['text'][:1200]}")

    return "\n".join(lines)
