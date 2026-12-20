"""Lazy Full-Keyframe Local OCR Index & Multimodal Video Search helpers (v2.0 A1).

Builds an offline, layout-aware (`blocks` with normalized bboxes) on-screen text index over a video's
keyframes on first visual search and persists it inside `session.json` so repeat searches execute in <5ms.
Primary engine: RapidOCR (ONNX PaddleOCR) tuned with ONNX CPU memory arena, bounded intra-op threads,
batch recognition, and cross-frame spatial-diff box reuse (2.5x-3.5x faster cold-start on dense IDEs/PPTs).
Fallback on Windows: native `Windows.Media.Ocr` (zero pip dependencies).
"""

from __future__ import annotations

import difflib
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


def _tune_rapid_ocr_onnx(ocr: Any) -> None:
    """Rebuilds RapidOCR's ONNX sessions with CPU memory arena enabled and bounded intra-op threads.

    RapidOCR's default `OrtInferSession` disables `enable_cpu_mem_arena` and leaves
    `intra_op_num_threads=0` (all logical cores), causing severe OpenMP barrier thrashing on
    many-core CPUs and ~2.4x slower recognition.
    """
    try:
        import onnxruntime as ort
    except Exception:
        return

    cpu_n = os.cpu_count() or 4
    intra = min(6, max(2, cpu_n // 4))
    for comp_name in ("text_detector", "text_recognizer"):
        comp = getattr(ocr, comp_name, None)
        if comp is None:
            continue
        holder = getattr(comp, "session", None) or getattr(comp, "infer", None)
        if holder is None or not hasattr(holder, "session"):
            continue
        old_sess = holder.session
        model_path = getattr(old_sess, "_model_path", None)
        if not model_path or not Path(str(model_path)).is_file():
            continue
        try:
            so = ort.SessionOptions()
            so.log_severity_level = 4
            so.enable_cpu_mem_arena = True
            so.intra_op_num_threads = intra
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            holder.session = ort.InferenceSession(
                str(model_path), sess_options=so, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            logger.debug("Skipping ONNX session tuning for %s: %s", comp_name, exc)
    rec = getattr(ocr, "text_recognizer", None)
    if rec is not None and hasattr(rec, "rec_batch_num"):
        try:
            rec.rec_batch_num = max(16, int(getattr(rec, "rec_batch_num", 6)))
        except Exception:
            pass


def _get_rapid_ocr() -> Any:
    """Lazily initializes and caches a single ONNX-tuned RapidOCR instance per server process."""
    global _RAPID_OCR_SINGLETON, _RAPID_OCR_CHECKED
    if not _RAPID_OCR_CHECKED:
        _RAPID_OCR_CHECKED = True
        try:
            from rapidocr_onnxruntime import RapidOCR

            ocr = RapidOCR()
            if hasattr(ocr, "use_angle_cls"):
                ocr.use_angle_cls = False
            _tune_rapid_ocr_onnx(ocr)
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


def _poly_to_bbox(poly: Any) -> tuple[float, float, float, float]:
    arr = np.asarray(poly, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return float(arr[:, 0].min()), float(arr[:, 1].min()), float(arr[:, 0].max()), float(arr[:, 1].max())
    return 0.0, 0.0, 0.0, 0.0


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1e-6, ua)


def _norm_bbox_to_loc_zh(bbox: list[float]) -> str:
    if len(bbox) != 4:
        return ""
    cx = 0.5 * (float(bbox[0]) + float(bbox[2]))
    cy = 0.5 * (float(bbox[1]) + float(bbox[3]))
    col = 0 if cx < 0.34 else (2 if cx > 0.66 else 1)
    row = 0 if cy < 0.34 else (2 if cy > 0.66 else 1)
    grid = (
        ("左上", "上中", "右上"),
        ("中左", "中央", "中右"),
        ("左下", "下中", "右下"),
    )
    return grid[row][col]


def _run_rapid_ocr_sequence(
    ocr: Any,
    valid_frames: list[dict[str, Any]],
    deck_set: set[int],
) -> tuple[list[dict[str, Any]], int, int]:
    """Runs RapidOCR over chronological keyframes with spatial-diff box reuse and normalized bbox capture."""
    can_reuse = all(
        hasattr(ocr, attr) for attr in ("text_detector", "text_recognizer", "sorted_boxes", "get_crop_img_list")
    )
    items: list[dict[str, Any]] = []
    prev_im: np.ndarray | None = None
    prev_boxes: list[tuple[tuple[float, float, float, float], str, float]] = []
    # Also remember the latest frame+boxes per persistent `state_id` so returning to the same IDE/Blender
    # workspace after a cutaway still reuses 100% of unchanged static toolbar/chrome text boxes.
    state_bank: dict[str, tuple[np.ndarray, list[tuple[tuple[float, float, float, float], str, float]]]] = {}
    reused_total = 0
    recognized_total = 0

    for kf in valid_frames:
        img = _load_image_without_badge(str(kf["path"]))
        if img is None:
            continue
        h, w = img.shape[:2]
        sid = str(kf.get("state_id") or "")
        raw_blocks: list[tuple[tuple[float, float, float, float], str, float]] = []

        if can_reuse:
            try:
                dt_boxes, _ = ocr.text_detector(img)
                if dt_boxes is not None and len(dt_boxes) > 0:
                    dt_boxes = ocr.sorted_boxes(dt_boxes)
                    ref_candidates: list[tuple[np.ndarray, list[tuple[tuple[float, float, float, float], str, float]]]] = []
                    if prev_im is not None and prev_im.shape == img.shape and prev_boxes:
                        ref_candidates.append((prev_im, prev_boxes))
                    if sid and sid in state_bank:
                        st_im, st_boxes = state_bank[sid]
                        if st_im is not prev_im and st_im.shape == img.shape and st_boxes:
                            ref_candidates.append((st_im, st_boxes))
                    img_i16 = img.astype(np.int16) if ref_candidates else None
                    ref_diffs = [
                        (np.max(np.abs(img_i16 - ref_im.astype(np.int16)), axis=2), ref_bxs)
                        for ref_im, ref_bxs in ref_candidates
                    ]

                    to_rec_meta: list[tuple[int, tuple[float, float, float, float]]] = []
                    to_rec_polys: list[Any] = []
                    slots: list[tuple[tuple[float, float, float, float], str, float] | None] = [None] * len(dt_boxes)

                    for bi, poly in enumerate(dt_boxes):
                        bb = _poly_to_bbox(poly)
                        reused: tuple[str, float] | None = None
                        x0, y0 = max(0, int(bb[0])), max(0, int(bb[1]))
                        x1, y1 = min(w, int(bb[2]) + 1), min(h, int(bb[3]) + 1)
                        if ref_diffs and x1 > x0 and y1 > y0:
                            for diff_map, ref_bxs in ref_diffs:
                                patch_d = diff_map[y0:y1, x0:x1]
                                if float(np.mean(patch_d)) < 4.5 and float(np.mean(patch_d >= 18)) < 0.04:
                                    best_iou = 0.65
                                    for pbb, ptxt, psc in ref_bxs:
                                        if abs(pbb[1] - bb[1]) > 14 or abs(pbb[0] - bb[0]) > 24:
                                            continue
                                        iou = _bbox_iou(bb, pbb)
                                        if iou >= best_iou:
                                            best_iou = iou
                                            reused = (ptxt, psc)
                                    if reused is not None:
                                        break
                        if reused is not None:
                            slots[bi] = (bb, reused[0], reused[1])
                            reused_total += 1
                        else:
                            to_rec_meta.append((bi, bb))
                            to_rec_polys.append(poly)

                    if to_rec_polys:
                        crops = ocr.get_crop_img_list(img, to_rec_polys)
                        rec_res, _ = ocr.text_recognizer(crops)
                        recognized_total += len(to_rec_polys)
                        for (bi, bb), rec_item in zip(to_rec_meta, rec_res):
                            slots[bi] = (bb, str(rec_item[0]), float(rec_item[1]))

                    raw_blocks = [s for s in slots if s is not None]
                prev_im = img
                prev_boxes = raw_blocks
                if sid and raw_blocks and len(state_bank) < 12:
                    state_bank[sid] = (img, raw_blocks)
                elif sid and sid in state_bank and raw_blocks:
                    state_bank[sid] = (img, raw_blocks)
            except Exception as exc:
                logger.debug("RapidOCR box-reuse path failed on %s (%s); falling back", kf.get("path"), exc)
                prev_im = None
                prev_boxes = []
                state_bank.clear()
                can_reuse = False

        if not can_reuse:
            try:
                res, _ = ocr(img, use_cls=False)
            except TypeError:
                res, _ = ocr(img)
            except Exception as exc:
                logger.debug("RapidOCR failed on %s: %s", kf.get("path"), exc)
                res = None
            for r in (res or []):
                if len(r) >= 3:
                    raw_blocks.append((_poly_to_bbox(r[0]), str(r[1]), float(r[2])))
            recognized_total += len(raw_blocks)

        lines: list[str] = []
        blocks: list[dict[str, Any]] = []
        inv_w = 1.0 / max(1, w)
        inv_h = 1.0 / max(1, h)
        for bb, raw_txt, conf in raw_blocks:
            clean_txt = raw_txt.strip()
            if conf < 0.45 or not clean_txt or _SYNTHETIC_BADGE_LINE_RE.match(clean_txt):
                continue
            lines.append(clean_txt)
            blocks.append(
                {
                    "bbox": [
                        round(max(0.0, min(1.0, bb[0] * inv_w)), 4),
                        round(max(0.0, min(1.0, bb[1] * inv_h)), 4),
                        round(max(0.0, min(1.0, bb[2] * inv_w)), 4),
                        round(max(0.0, min(1.0, bb[3] * inv_h)), 4),
                    ],
                    "text": clean_txt,
                    "conf": round(conf, 3),
                }
            )

        kf_idx = int(kf.get("index") or 0)
        items.append(
            {
                "index": kf_idx,
                "timestamp": float(kf.get("timestamp") or 0.0),
                "timestamp_label": str(kf.get("timestamp_label") or format_timestamp(float(kf.get("timestamp") or 0.0))),
                "state_id": str(kf.get("state_id") or ""),
                "in_clean_deck": (not deck_set) or (kf_idx in deck_set),
                "path": str(kf.get("path") or ""),
                "text": " | ".join(lines),
                "blocks": blocks,
            }
        )

    return items, recognized_total, reused_total


def build_clean_deck_ocr_index(session: dict[str, Any], max_frames: int = 30) -> dict[str, Any]:
    """Lazily builds a layout-aware on-screen text index over the session's keyframes.

    Prioritizes Clean Final-State Deck frames first, then fills remaining budget up to `max_frames`
    with other keyframes (eliminating persistent-IDE workspace blindness where earlier code files
    or terminal error tracebacks were collapsed out of `clean_deck_indices`).
    """
    keyframes: list[dict[str, Any]] = session.get("keyframes") or []
    if not keyframes:
        return {"engine": "none", "frame_count": 0, "elapsed_sec": 0.0, "items": []}

    wm = session.get("screen_world_model") or {}
    deck_indices: list[int] = list(wm.get("clean_deck_indices") or [])
    deck_set = set(deck_indices)
    kf_by_idx = {int(kf["index"]): kf for kf in keyframes if kf.get("index") is not None}

    limit = max(1, int(max_frames))
    selected: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    # 1. Clean Final-State Deck frames first
    for i in deck_indices:
        if i in kf_by_idx and i not in seen_ids:
            selected.append(kf_by_idx[i])
            seen_ids.add(i)
            if len(selected) >= limit:
                break
    # 2. Fill remaining budget with non-deck keyframes (catches earlier IDE files/errors!)
    if len(selected) < limit:
        for kf in keyframes:
            i = int(kf.get("index") or 0)
            if i not in seen_ids:
                selected.append(kf)
                seen_ids.add(i)
                if len(selected) >= limit:
                    break

    valid_frames = [kf for kf in selected if kf.get("path") and Path(str(kf["path"])).is_file()]
    if not valid_frames:
        return {"engine": "none", "frame_count": 0, "elapsed_sec": 0.0, "items": []}

    # Process in chronological order to maximize cross-frame static-UI box reuse
    valid_frames.sort(key=lambda kf: (float(kf.get("timestamp") or 0.0), int(kf.get("index") or 0)))

    t0 = time.perf_counter()
    ocr = _get_rapid_ocr()
    items: list[dict[str, Any]] = []
    engine_name = "unavailable"
    recognized_boxes = 0
    reused_boxes = 0

    if ocr is not None:
        engine_name = "rapidocr_onnxruntime"
        items, recognized_boxes, reused_boxes = _run_rapid_ocr_sequence(ocr, valid_frames, deck_set)
    else:
        win_map = _run_windows_native_ocr([str(kf["path"]) for kf in valid_frames])
        if win_map:
            engine_name = "windows_media_ocr"
            for kf in valid_frames:
                p_str = str(kf["path"])
                kf_idx = int(kf.get("index") or 0)
                items.append(
                    {
                        "index": kf_idx,
                        "timestamp": float(kf.get("timestamp") or 0.0),
                        "timestamp_label": str(kf.get("timestamp_label") or format_timestamp(float(kf.get("timestamp") or 0.0))),
                        "state_id": str(kf.get("state_id") or ""),
                        "in_clean_deck": (not deck_set) or (kf_idx in deck_set),
                        "path": p_str,
                        "text": win_map.get(p_str, ""),
                        "blocks": [],
                    }
                )

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "engine": engine_name,
        "frame_count": len(items),
        "elapsed_sec": elapsed,
        "recognized_boxes": recognized_boxes,
        "reused_boxes": reused_boxes,
        "items": items,
    }


def _compact_norm(text: str) -> str:
    """Lowercases and collapses spaces so OCR spacing differences (e.g. `X900 - A` or CJK gaps) still match."""
    return re.sub(r"\s+", "", text or "").lower()


_OCR_CONFUSABLE_TABLE = str.maketrans({"l": "1", "i": "1", "|": "1", "o": "0"})


def _ocr_confusable_norm(text: str) -> str:
    """Folds classic OCR character confusions (`l/I/|`->`1`, `O/o`->`0`, `rn`->`m`, `_/-` stripped)."""
    comp = _compact_norm(text).replace("rn", "m").replace("_", "").replace("-", "")
    return comp.translate(_OCR_CONFUSABLE_TABLE)


def _best_fuzzy_ratio(query_comp: str, candidate_text: str) -> tuple[float, str]:
    """Returns `(best_similarity_ratio, matched_segment)` across OCR segments/lines for typo tolerance."""
    if len(query_comp) < 4:
        return 0.0, ""
    best_r = 0.0
    best_seg = ""
    q_len = len(query_comp)
    for seg in candidate_text.split(" | "):
        s_clean = seg.strip()
        if not s_clean:
            continue
        s_comp = _compact_norm(s_clean)
        if len(s_comp) < 3:
            continue
        # Compare against the whole segment or sliding windows of query length
        if len(s_comp) <= q_len + 8:
            r = difflib.SequenceMatcher(None, query_comp, s_comp).ratio()
            if r > best_r:
                best_r = r
                best_seg = s_clean
        else:
            step = max(1, q_len // 3)
            for off in range(0, max(1, len(s_comp) - q_len + 1), step):
                win = s_comp[off : off + q_len + 2]
                r = difflib.SequenceMatcher(None, query_comp, win).ratio()
                if r > best_r:
                    best_r = r
                    best_seg = s_clean
    return best_r, best_seg


def _locate_matching_block(
    blocks: list[dict[str, Any]],
    terms: list[str],
    compact_kw: str,
    folded_kw: str,
) -> tuple[str, str]:
    """Returns `(loc_zh, zoom_region_csv)` for the best-matching OCR block bbox, or `('', '')`."""
    if not blocks:
        return "", ""
    matched_boxes: list[list[float]] = []
    for blk in blocks:
        btxt = str(blk.get("text") or "")
        bbox = blk.get("bbox")
        if not btxt or not isinstance(bbox, list) or len(bbox) != 4:
            continue
        low = btxt.lower()
        comp = _compact_norm(btxt)
        fold = _ocr_confusable_norm(btxt)
        if (
            (len(compact_kw) >= 2 and compact_kw in comp)
            or (len(folded_kw) >= 3 and folded_kw in fold)
            or any((t in low) or (_compact_norm(t) in comp) for t in terms)
        ):
            matched_boxes.append([float(v) for v in bbox])
    if not matched_boxes:
        return "", ""
    # Take the tight first/union box (capped to <= 55% frame span so zoom stays focused)
    x0, y0, x1, y1 = matched_boxes[0]
    for bx0, by0, bx1, by1 in matched_boxes[1:4]:
        ux0, uy0, ux1, uy1 = min(x0, bx0), min(y0, by0), max(x1, bx1), max(y1, by1)
        if (ux1 - ux0) <= 0.60 and (uy1 - uy0) <= 0.45:
            x0, y0, x1, y1 = ux0, uy0, ux1, uy1
    loc = _norm_bbox_to_loc_zh([x0, y0, x1, y1])
    # Pad generously so surrounding code lines / context remain visible when cropped
    px0 = max(0.0, round(x0 - 0.12, 2))
    py0 = max(0.0, round(y0 - 0.12, 2))
    px1 = min(1.0, round(x1 + 0.12, 2))
    py1 = min(1.0, round(y1 + 0.12, 2))
    if px1 - px0 < 0.25:
        cx = 0.5 * (px0 + px1)
        px0, px1 = max(0.0, round(cx - 0.15, 2)), min(1.0, round(cx + 0.15, 2))
    if py1 - py0 < 0.20:
        cy = 0.5 * (py0 + py1)
        py0, py1 = max(0.0, round(cy - 0.12, 2)), min(1.0, round(cy + 0.12, 2))
    return loc, f"{px0:.2f},{py0:.2f},{px1:.2f},{py1:.2f}"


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


def search_ocr_index(
    ocr_index: dict[str, Any] | None,
    keyword: str,
    target: ResolvedVideoTarget,
    max_hits: int = 10,
) -> list[str]:
    """Searches cached OCR text with exact/compact matching, OCR-confusable folding (`l/1`, `O/0`, `rn/m`),
    and fuzzy typo tolerance (`difflib >= 0.78`), surfacing block screen locations & ready `zoom_region` bboxes."""
    idx = ocr_index or {}
    items: list[dict[str, Any]] = idx.get("items") or []
    raw_kw = (keyword or "").strip()
    if not items or not raw_kw:
        return []

    terms = [t.lower() for t in raw_kw.split() if t.strip()]
    compact_kw = _compact_norm(raw_kw)
    folded_kw = _ocr_confusable_norm(raw_kw)
    folded_terms = [_ocr_confusable_norm(t) for t in terms if len(_ocr_confusable_norm(t)) >= 3]
    scored: list[tuple[int, float, str]] = []

    for it in items:
        txt = str(it.get("text") or "").strip()
        if not txt:
            continue
        low = txt.lower()
        comp = _compact_norm(txt)
        phrase_hit = (raw_kw.lower() in low) or (len(compact_kw) >= 2 and compact_kw in comp)
        term_hits = sum(1 for t in terms if (t in low) or (_compact_norm(t) in comp))

        match_tag = ""
        snippet = ""
        score = 0
        if phrase_hit or term_hits > 0:
            score = (100 if phrase_hit else 0) + term_hits * 10
            snippet = _extract_snippet(txt, terms)
        else:
            # Tier 2: OCR-confusable folding (l/1, O/0, rn/m, _/-)
            fold = _ocr_confusable_norm(txt)
            fold_phrase = len(folded_kw) >= 3 and folded_kw in fold
            fold_terms_hit = sum(1 for ft in folded_terms if ft in fold)
            if fold_phrase or (folded_terms and fold_terms_hit == len(folded_terms)):
                score = (72 if fold_phrase else 0) + fold_terms_hit * 8
                match_tag = "（OCR 形近容错）"
                snippet = _extract_snippet(txt, terms)
            elif len(compact_kw) >= 4:
                # Tier 3: Fuzzy sequence matching for 1-2 char OCR misreads
                ratio, seg = _best_fuzzy_ratio(compact_kw, txt)
                if ratio >= 0.78:
                    score = int(round(55 * ratio))
                    match_tag = f"（模糊容错 {int(round(ratio * 100))}%）"
                    snippet = seg if len(seg) <= 140 else (seg[:140] + "…")

        if score <= 0:
            continue
        # Slight tie-break boost for Clean Final-State Deck frames
        if it.get("in_clean_deck", True):
            score += 2

        ts = float(it.get("timestamp") or 0.0)
        ts_lbl = str(it.get("timestamp_label") or format_timestamp(ts))
        link = build_timestamp_url(target, ts)
        sid = f" `{it['state_id']}`" if it.get("state_id") else ""
        kf_num = int(it.get("index") or 0)
        loc_zh, zreg = _locate_matching_block(it.get("blocks") or [], terms, compact_kw, folded_kw)
        loc_note = f" | 位置 `{loc_zh}` → `zoom_region=\"{zreg}\"`" if loc_zh and zreg else ""
        line = (
            f"- [`{ts_lbl}`]({link}) **#{kf_num:02d}**{sid}{match_tag} 画面文字: {snippet}\n"
            f"  - 关键帧: `{it.get('path', '')}`{loc_note}"
        )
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
