"""Structured Region Code/Formula/UI Text Diff & Cursor/Highlight Localization (v2.0 A3).

Solves the 2D screen-tutorial blindspots exposed by the dynamic-vision audit:
1. Full-resolution RGB + HSV chromatic diff catches single-character edits (`-` -> `+`, `k=60` -> `k=10`),
   16x16 checkboxes, and isoluminant color highlights (red/green LEDs, syntax selection, active-line highlight)
   that are mathematically invisible to 128x72 grayscale MAD.
2. Runs local RapidOCR ONLY on the tight changed region crops (~80-200ms) to reconstruct reading-order lines
   and emit an exact unified text diff (`- before` / `+ after`) + crisp before/after visual diff card.
3. Tracks compact pointer/cursor sprites across static-screen UI bursts and grounds click hotspots where a
   cursor dwell immediately precedes a nearby UI state change.
"""

from __future__ import annotations

import difflib
import hashlib
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ocr_index import _get_rapid_ocr, _load_image_without_badge, _norm_bbox_to_loc_zh, _poly_to_bbox
from visual_engine import _load_badge_font, _sanitize_badge_ascii


def _is_subtitle_band(x0: int, y0: int, x1: int, y1: int, w: int, h: int) -> bool:
    """Identifies typical burned-in hard-subtitle bars near the bottom center of a video frame."""
    bw = x1 - x0
    bh = y1 - y0
    cx = 0.5 * (x0 + x1)
    return (
        y0 >= int(h * 0.78)
        and bh <= int(h * 0.16)
        and bw >= int(w * 0.14)
        and (0.20 * w) <= cx <= (0.80 * w)
    )


def _merge_boxes(
    boxes: list[tuple[int, int, int, int]],
    pad_x: int = 24,
    pad_y: int = 12,
    w: int = 1280,
    h: int = 720,
) -> list[tuple[int, int, int, int]]:
    """Merges nearby or same-line changed boxes into clean padded crops."""
    if not boxes:
        return []
    expanded = [
        (max(0, x0 - pad_x), max(0, y0 - pad_y), min(w, x1 + pad_x), min(h, y1 + pad_y))
        for x0, y0, x1, y1 in boxes
    ]
    merged = True
    while merged:
        merged = False
        out: list[tuple[int, int, int, int]] = []
        used = [False] * len(expanded)
        for i in range(len(expanded)):
            if used[i]:
                continue
            ax0, ay0, ax1, ay1 = expanded[i]
            used[i] = True
            for j in range(i + 1, len(expanded)):
                if used[j]:
                    continue
                bx0, by0, bx1, by1 = expanded[j]
                if ax0 <= bx1 and bx0 <= ax1 and ay0 <= by1 and by0 <= ay1:
                    ax0, ay0 = min(ax0, bx0), min(ay0, by0)
                    ax1, ay1 = max(ax1, bx1), max(ay1, by1)
                    used[j] = True
                    merged = True
            out.append((ax0, ay0, ax1, ay1))
        expanded = out
    expanded.sort(key=lambda b: (b[1], b[0]))
    return expanded


def detect_highres_changes(
    rgb_a: np.ndarray,
    rgb_b: np.ndarray,
    *,
    max_regions: int = 6,
) -> dict[str, Any]:
    """Detects full-resolution RGB + HSV chromatic changes between two frames (down to single-char / 16px edits).

    Distinguishes:
    - `text_or_ui_edit`: crisp pixel/text/parameter change
    - `color_highlight`: isoluminant or chromatic highlight shift (status LED, active-line selection, syntax color)
    - `cursor_move`: compact high-contrast pointer displacement
    """
    if rgb_a.shape != rgb_b.shape:
        rgb_b = cv2.resize(rgb_b, (rgb_a.shape[1], rgb_a.shape[0]), interpolation=cv2.INTER_AREA)
    h, w = rgb_a.shape[:2]

    # Per-channel max RGB diff (catches red->green even when grayscale luminance is identical!)
    diff_rgb = np.max(np.abs(rgb_b.astype(np.int16) - rgb_a.astype(np.int16)), axis=2).astype(np.uint8)
    gray_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2GRAY).astype(np.int16)
    gray_b = cv2.cvtColor(rgb_b, cv2.COLOR_RGB2GRAY).astype(np.int16)
    diff_gray = np.abs(gray_b - gray_a).astype(np.uint8)

    # HSV saturation/hue chromatic shift for subtle syntax/selection highlights
    # Gate strictly by luminance floor (V >= 35) and RGB delta (>= 18) so dark H.264 chroma noise cannot explode!
    hsv_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2HSV).astype(np.int16)
    hsv_b = cv2.cvtColor(rgb_b, cv2.COLOR_RGB2HSV).astype(np.int16)
    sat_diff = np.abs(hsv_b[:, :, 1] - hsv_a[:, :, 1])
    hue_raw = np.abs(hsv_b[:, :, 0] - hsv_a[:, :, 0])
    hue_diff = np.minimum(hue_raw, 180 - hue_raw)
    vivid = (hsv_a[:, :, 1] >= 45) | (hsv_b[:, :, 1] >= 45)
    lit = (hsv_a[:, :, 2] >= 35) | (hsv_b[:, :, 2] >= 35)
    chroma_mask = (
        ((sat_diff >= 32) & (diff_rgb >= 18) & lit)
        | (vivid & (hue_diff >= 18) & (diff_rgb >= 18) & lit)
    )

    changed_mask = ((diff_rgb >= 24) | chroma_mask).astype(np.uint8) * 255
    changed_frac = float(np.mean(changed_mask > 0))
    if changed_frac < 1e-6:
        return {"changed_frac": 0.0, "is_full_cut": False, "regions": [], "cursor_move": None}

    is_full_cut = changed_frac >= 0.55
    # Close small intra-character gaps so single-character edits form one clean blob
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
    closed = cv2.morphologyEx(changed_mask, cv2.MORPH_CLOSE, k_close)
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

    raw_boxes: list[tuple[int, int, int, int, int]] = []
    small_sprites: list[tuple[int, int, int, int, int]] = []
    for lid in range(1, num_lbl):
        bx = int(stats[lid, cv2.CC_STAT_LEFT])
        by = int(stats[lid, cv2.CC_STAT_TOP])
        bw = int(stats[lid, cv2.CC_STAT_WIDTH])
        bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
        area = int(stats[lid, cv2.CC_STAT_AREA])
        # Keep micro-changes down to 12px (catches `-` -> `+`, dot, checkbox) + crisp 1px horizontal strokes (`>= 8px`)
        is_crisp_stroke = bw >= 8 and area >= 8 and int(np.max(diff_rgb[by : by + bh, bx : bx + bw])) >= 40
        if (area < 12 or (bw < 3 and bh < 3)) and not is_crisp_stroke:
            continue
        raw_boxes.append((bx, by, bx + bw, by + bh, area))
        if 36 <= area <= 1800 and 5 <= bw <= 48 and 5 <= bh <= 52:
            aspect = bw / max(1.0, float(bh))
            if 0.35 <= aspect <= 2.4:
                small_sprites.append((bx, by, bx + bw, by + bh, area))

    # Detect cursor/pointer displacement when screen is otherwise static and two compact sprites match
    cursor_move: dict[str, Any] | None = None
    cursor_matched_boxes: set[tuple[int, int, int, int]] = set()
    if (not is_full_cut) and changed_frac < 0.12 and 2 <= len(small_sprites) <= 8:
        small_sprites.sort(key=lambda b: b[4], reverse=True)
        for i in range(min(len(small_sprites), 6)):
            ax0, ay0, ax1, ay1, aa = small_sprites[i]
            for j in range(i + 1, min(len(small_sprites), 6)):
                bx0, by0, bx1, by1, ba = small_sprites[j]
                dist = math.hypot((ax0 + ax1 - bx0 - bx1) * 0.5, (ay0 + ay1 - by0 - by1) * 0.5)
                if dist < 18.0:
                    continue
                ratio = max(aa, ba) / max(1.0, min(aa, ba))
                if ratio <= 2.2:
                    # Determine which position had the pointer in A vs B via local edge energy
                    pa_a = cv2.Laplacian(gray_a[ay0:ay1, ax0:ax1].astype(np.float32), cv2.CV_32F).var()
                    pa_b = cv2.Laplacian(gray_b[ay0:ay1, ax0:ax1].astype(np.float32), cv2.CV_32F).var()
                    pb_a = cv2.Laplacian(gray_a[by0:by1, bx0:bx1].astype(np.float32), cv2.CV_32F).var()
                    pb_b = cv2.Laplacian(gray_b[by0:by1, bx0:bx1].astype(np.float32), cv2.CV_32F).var()
                    if pa_a > pa_b * 1.35 and pb_b > pb_a * 1.35:
                        from_box, to_box = (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1)
                    elif pa_b > pa_a * 1.35 and pb_a > pb_b * 1.35:
                        from_box, to_box = (bx0, by0, bx1, by1), (ax0, ay0, ax1, ay1)
                    else:
                        continue
                    cursor_matched_boxes.add(from_box)
                    cursor_matched_boxes.add(to_box)
                    fx, fy = round(0.5 * (from_box[0] + from_box[2]) / w, 3), round(0.5 * (from_box[1] + from_box[3]) / h, 3)
                    tx, ty = round(0.5 * (to_box[0] + to_box[2]) / w, 3), round(0.5 * (to_box[1] + to_box[3]) / h, 3)
                    cursor_move = {
                        "from_pos": [fx, fy],
                        "to_pos": [tx, ty],
                        "from_loc": _norm_bbox_to_loc_zh([fx, fy, fx, fy]),
                        "to_loc": _norm_bbox_to_loc_zh([tx, ty, tx, ty]),
                        "to_bbox_px": list(to_box),
                    }
                    break
            if cursor_move:
                break

    # Exclude matched pointer-sprite boxes so pure cursor movement doesn't trigger bogus OCR boxes
    filtered_boxes = [
        (x0, y0, x1, y1)
        for x0, y0, x1, y1, _ in raw_boxes
        if (x0, y0, x1, y1) not in cursor_matched_boxes
    ]
    merged = _merge_boxes(
        filtered_boxes,
        pad_x=max(24, int(w * 0.03)),
        pad_y=max(10, int(h * 0.018)),
        w=w,
        h=h,
    )

    scored_regions: list[tuple[int, float, dict[str, Any]]] = []
    for x0, y0, x1, y1 in merged:
        sub_mask = changed_mask[y0:y1, x0:x1] > 0
        if not np.any(sub_mask):
            continue
        changed_px = int(np.count_nonzero(sub_mask))
        mean_rgb_d = float(np.mean(diff_rgb[y0:y1, x0:x1][sub_mask]))
        mean_gray_d = float(np.mean(diff_gray[y0:y1, x0:x1][sub_mask]))
        chroma_frac = float(np.mean(chroma_mask[y0:y1, x0:x1][sub_mask]))
        is_sub = (not is_full_cut) and _is_subtitle_band(x0, y0, x1, y1, w, h)
        # Isoluminant color flip or highlight bar: strong RGB/chroma shift while luminance barely changed
        is_color_hl = (chroma_frac >= 0.45 and mean_gray_d <= 0.45 * max(1.0, mean_rgb_d)) or (
            chroma_frac >= 0.65 and mean_gray_d < 16.0
        )
        kind = "subtitle_change" if is_sub else ("color_highlight" if is_color_hl else "text_or_ui_edit")
        norm_bb = [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)]
        impact = float(changed_px) * max(1.0, mean_rgb_d)
        scored_regions.append(
            (
                1 if is_sub else 0,
                -impact,
                {
                    "kind": kind,
                    "bbox_px": [x0, y0, x1, y1],
                    "bbox_norm": norm_bb,
                    "loc": _norm_bbox_to_loc_zh(norm_bb),
                    "changed_px": changed_px,
                    "mean_rgb_diff": round(mean_rgb_d, 1),
                    "mean_gray_diff": round(mean_gray_d, 1),
                },
            )
        )

    # Rank by visual impact descending (with subtitle strips deprioritized to the end) BEFORE capping
    scored_regions.sort(key=lambda item: (item[0], item[1]))
    regions = [item[2] for item in scored_regions[: max(1, int(max_regions))]]

    return {
        "changed_frac": round(changed_frac, 4),
        "is_full_cut": is_full_cut,
        "regions": regions,
        "cursor_move": cursor_move,
    }


def _ocr_crop_to_lines(ocr: Any, crop_rgb: np.ndarray) -> list[str]:
    """Runs local RapidOCR on a tight RGB crop and reconstructs reading-order text lines."""
    if ocr is None or crop_rgb.size == 0:
        return []
    ch, cw = crop_rgb.shape[:2]
    # Upscale tiny code-line crops slightly so single characters (`-`, `+`, `0`, `1`) recognize crisply
    scale = 1.0
    work = crop_rgb
    if ch < 90 or cw < 240:
        scale = min(2.0, max(1.5, 110.0 / max(1, ch)))
        work = cv2.resize(
            crop_rgb,
            (int(round(cw * scale)), int(round(ch * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
    # Pad with border color so edge-touching letters aren't clipped by the DB text detector
    pad = 16
    bgr = cv2.cvtColor(work, cv2.COLOR_RGB2BGR)
    bgr = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    try:
        res, _ = ocr(bgr, use_cls=False)
    except TypeError:
        res, _ = ocr(bgr)
    except Exception:
        return []
    if not res:
        return []

    items: list[tuple[float, float, float, str]] = []
    for r in res:
        if len(r) < 3 or float(r[2]) < 0.40:
            continue
        txt = str(r[1]).strip()
        if not txt:
            continue
        x0, y0, x1, y1 = _poly_to_bbox(r[0])
        cy = 0.5 * (y0 + y1)
        bh = max(8.0, y1 - y0)
        items.append((cy, x0, bh, txt))
    if not items:
        return []

    # Group tokens on the same visual row into reading-order lines
    items.sort(key=lambda t: (t[0], t[1]))
    rows: list[list[tuple[float, float, float, str]]] = []
    for it in items:
        cy, x0, bh, _ = it
        placed = False
        for row in rows:
            ref_cy = float(np.mean([r[0] for r in row]))
            ref_h = float(np.mean([r[2] for r in row]))
            if abs(cy - ref_cy) <= 0.55 * max(bh, ref_h):
                row.append(it)
                placed = True
                break
        if not placed:
            rows.append([it])

    lines: list[str] = []
    for row in rows:
        row.sort(key=lambda r: r[1])
        lines.append(" ".join(r[3] for r in row))
    return lines


def _render_region_diff_card(
    rgb_a: np.ndarray,
    rgb_b: np.ndarray,
    ts_a_lbl: str,
    ts_b_lbl: str,
    regions: list[dict[str, Any]],
    cursor_move: dict[str, Any] | None,
    out_path: Path,
) -> str:
    """Renders a crisp annotated before/after side-by-side card + uniform-scaled enlarged crop strips."""
    if rgb_a.shape != rgb_b.shape:
        rgb_b = cv2.resize(rgb_b, (rgb_a.shape[1], rgb_a.shape[0]), interpolation=cv2.INTER_AREA)
    h, w = rgb_a.shape[:2]
    # Draw change boxes on thumbnails (half-width side-by-side overview)
    half_w = min(640, max(320, w // 2))
    half_h = int(round(h * (half_w / max(1, w))))
    ann_a = rgb_a.copy()
    ann_b = rgb_b.copy()
    sx_thick = max(2, w // 420)

    primary_regions = [r for r in regions if r.get("kind") != "subtitle_change"] or regions
    for idx, reg in enumerate(primary_regions[:4], start=1):
        x0, y0, x1, y1 = reg["bbox_px"]
        col_a = (239, 68, 68) if reg["kind"] == "text_or_ui_edit" else (245, 158, 11)
        col_b = (34, 197, 94) if reg["kind"] == "text_or_ui_edit" else (245, 158, 11)
        cv2.rectangle(ann_a, (x0, y0), (x1, y1), col_a, sx_thick)
        cv2.rectangle(ann_b, (x0, y0), (x1, y1), col_b, sx_thick)
        lbl_y = min(h - 6, y0 + 20) if y0 < 22 else max(18, y0 - 4)
        cv2.putText(ann_a, f"R{idx}", (x0 + 4, lbl_y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col_a, 2)
        cv2.putText(ann_b, f"R{idx}", (x0 + 4, lbl_y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col_b, 2)

    if cursor_move:
        fx = int(round(cursor_move["from_pos"][0] * w))
        fy = int(round(cursor_move["from_pos"][1] * h))
        tx = int(round(cursor_move["to_pos"][0] * w))
        ty = int(round(cursor_move["to_pos"][1] * h))
        cv2.circle(ann_a, (fx, fy), 10, (56, 189, 248), 2)
        cv2.arrowedLine(ann_b, (fx, fy), (tx, ty), (56, 189, 248), 2, tipLength=0.18)
        cv2.circle(ann_b, (tx, ty), 10, (56, 189, 248), 2)

    thumb_a = cv2.resize(ann_a, (half_w, half_h), interpolation=cv2.INTER_AREA)
    thumb_b = cv2.resize(ann_b, (half_w, half_h), interpolation=cv2.INTER_AREA)

    # Uniform-scale letterboxed zoom strips for top 2 non-subtitle changed regions (zero aspect-ratio distortion!)
    crop_rows: list[np.ndarray] = []
    zoom_candidates = [r for r in regions if r.get("kind") != "subtitle_change"][:2]
    for reg in zoom_candidates:
        x0, y0, x1, y1 = reg["bbox_px"]
        ey0, ey1 = max(0, y0 - 16), min(h, y1 + 16)
        ex0, ex1 = max(0, x0 - 20), min(w, x1 + 20)
        ca = rgb_a[ey0:ey1, ex0:ex1]
        cb = rgb_b[ey0:ey1, ex0:ex1]
        if ca.size == 0 or cb.size == 0:
            continue
        cw, ch = ca.shape[1], ca.shape[0]
        scale = min(half_w / max(1.0, float(cw)), 220.0 / max(1.0, float(ch)), 3.0)
        nw = max(1, min(half_w, int(round(cw * scale))))
        nh = max(1, min(220, int(round(ch * scale))))
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        ra_s = cv2.resize(ca, (nw, nh), interpolation=interp)
        rb_s = cv2.resize(cb, (nw, nh), interpolation=interp)
        row_h = max(72, nh)
        tile_a = np.full((row_h, half_w, 3), (20, 26, 38), dtype=np.uint8)
        tile_b = np.full((row_h, half_w, 3), (20, 26, 38), dtype=np.uint8)
        oy = (row_h - nh) // 2
        ox = (half_w - nw) // 2
        tile_a[oy : oy + nh, ox : ox + nw] = ra_s
        tile_b[oy : oy + nh, ox : ox + nw] = rb_s
        gap = np.full((row_h, 4, 3), (56, 189, 248), dtype=np.uint8)
        crop_rows.append(np.concatenate([tile_a, gap, tile_b], axis=1))

    header_h = 34
    total_w = half_w * 2 + 4
    body_h = half_h + sum(r.shape[0] + 6 for r in crop_rows)
    canvas = Image.new("RGB", (total_w, header_h + body_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    title = f"Region Diff | BEFORE [{ts_a_lbl}] (Red)  vs  AFTER [{ts_b_lbl}] (Green) | {len(regions)} changed region(s)"
    font, ok_cjk = _load_badge_font(15, has_non_ascii=any(ord(c) >= 128 for c in title))
    draw.text((10, 8), title if ok_cjk else _sanitize_badge_ascii(title), fill=(248, 250, 252), font=font)

    y_cur = header_h
    canvas.paste(Image.fromarray(thumb_a), (0, y_cur))
    canvas.paste(Image.fromarray(thumb_b), (half_w + 4, y_cur))
    y_cur += half_h
    for row_arr in crop_rows:
        y_cur += 6
        canvas.paste(Image.fromarray(row_arr), (0, y_cur))
        y_cur += row_arr.shape[0]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=92, optimize=True)
    return str(out_path.resolve())


def compute_structured_region_diff(
    rgb_a: np.ndarray,
    rgb_b: np.ndarray,
    *,
    ts_a: float,
    ts_b: float,
    ts_a_lbl: str,
    ts_b_lbl: str,
    out_dir: Path,
    run_ocr: bool = True,
    region_tag: str = "",
    skip_full_cut_card: bool = False,
) -> dict[str, Any]:
    """Compares two high-res frames and returns structured line-level OCR diff, color-highlight alerts,
    cursor motion, and a rendered before/after visual diff image."""
    if rgb_a.shape != rgb_b.shape:
        rgb_b = cv2.resize(rgb_b, (rgb_a.shape[1], rgb_a.shape[0]), interpolation=cv2.INTER_AREA)
    det = detect_highres_changes(rgb_a, rgb_b, max_regions=6)
    regions = det["regions"]
    cursor_move = det["cursor_move"]
    h, w = rgb_a.shape[:2]

    if not regions and not cursor_move:
        return {
            "has_changes": False,
            "changed_frac": det["changed_frac"],
            "is_full_cut": False,
            "regions": [],
            "text_diffs": [],
            "unified_diff": "",
            "cursor_move": None,
            "path": "",
        }

    ocr = _get_rapid_ocr() if run_ocr else None
    text_diffs: list[dict[str, Any]] = []
    unified_chunks: list[str] = []

    if ocr is not None and (not det["is_full_cut"]):
        ocr_targets = [r for r in regions if r.get("kind") != "subtitle_change"][:4]
        for idx, reg in enumerate(ocr_targets, start=1):
            x0, y0, x1, y1 = reg["bbox_px"]
            # Expand horizontally for full code/formula line while keeping vertical margin tight (±4px) to avoid neighbor lines
            lx0 = max(0, x0 - int(w * 0.12))
            lx1 = min(w, x1 + int(w * 0.12))
            ly0 = max(0, y0 - 4)
            ly1 = min(h, y1 + 4)
            lines_a = _ocr_crop_to_lines(ocr, rgb_a[ly0:ly1, lx0:lx1])
            lines_b = _ocr_crop_to_lines(ocr, rgb_b[ly0:ly1, lx0:lx1])
            if lines_a == lines_b:
                continue
            udiff = list(
                difflib.unified_diff(
                    lines_a,
                    lines_b,
                    fromfile=f"before@{ts_a_lbl} ({reg['loc']})",
                    tofile=f"after@{ts_b_lbl} ({reg['loc']})",
                    lineterm="",
                    n=1,
                )
            )
            if udiff:
                text_diffs.append(
                    {
                        "region_id": idx,
                        "loc": reg["loc"],
                        "kind": reg["kind"],
                        "before_lines": lines_a,
                        "after_lines": lines_b,
                        "diff_lines": udiff,
                    }
                )
                unified_chunks.append("\n".join(udiff))

    card_path = ""
    if not (det["is_full_cut"] and skip_full_cut_card):
        sa, ca = divmod(int(round(max(0.0, float(ts_a)) * 100)), 100)
        sb, cb = divmod(int(round(max(0.0, float(ts_b)) * 100)), 100)
        rhash = (
            "_" + hashlib.sha1(region_tag.strip().lower().encode("utf-8")).hexdigest()[:6]
            if (region_tag or "").strip()
            else ""
        )
        out_path = out_dir / f"diff_{sa:05d}s_{ca:02d}_{sb:05d}s_{cb:02d}{rhash}.jpg"
        card_path = _render_region_diff_card(rgb_a, rgb_b, ts_a_lbl, ts_b_lbl, regions, cursor_move, out_path)

    return {
        "has_changes": True,
        "changed_frac": det["changed_frac"],
        "is_full_cut": det["is_full_cut"],
        "regions": regions,
        "text_diffs": text_diffs,
        "unified_diff": "\n\n".join(unified_chunks),
        "cursor_move": cursor_move,
        "path": card_path,
    }


def track_cursor_in_burst(frames: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Detects compact mouse-cursor motion & causal click hotspots across a dense static-screen UI burst (>=3 frames).

    A causal click hotspot is flagged ONLY when the cursor moves smoothly along a consistent trajectory,
    decelerates/dwells, and immediately precedes a non-subtitle localized UI state change.
    """
    seq: list[tuple[float, np.ndarray]] = []
    for fr in frames:
        rgb = fr.get("rgb")
        if rgb is None and fr.get("path") and Path(str(fr["path"])).is_file():
            bgr = _load_image_without_badge(str(fr["path"]))
            if bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb is not None:
            seq.append((float(fr.get("timestamp") or 0.0), rgb))
    if len(seq) < 3:
        return None

    # Reject sparse time-lapses (>1.25s median frame gap cannot reliably track mouse pointer motion)
    ts_arr = [s[0] for s in seq]
    dts = [ts_arr[i + 1] - ts_arr[i] for i in range(len(ts_arr) - 1) if ts_arr[i + 1] > ts_arr[i]]
    if dts and float(np.median(dts)) > 1.25:
        return None

    h, w = seq[0][1].shape[:2]
    aligned = [
        s[1] if s[1].shape[:2] == (h, w) else cv2.resize(s[1], (w, h), interpolation=cv2.INTER_AREA)
        for s in seq
    ]
    stack = np.stack(aligned, axis=0)
    grays = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32) for im in aligned]
    step_diffs = [
        np.max(np.abs(stack[k + 1].astype(np.int16) - stack[k].astype(np.int16)), axis=2)
        for k in range(len(seq) - 1)
    ]
    step_fracs = [float(np.mean(d >= 22)) for d in step_diffs]
    # Reject bursts with global scene/camera motion (>12% median per-step diff)
    if float(np.median(step_fracs)) > 0.12:
        return None

    # Use consecutive step diffs (immune to median self-erasure when the cursor dwells at a click target!)
    pointer_by_frame: dict[int, tuple[float, float, float]] = {}  # frame_idx -> (ts, cx_n, cy_n)
    ui_changes: list[tuple[int, float, tuple[float, float, float, float]]] = []

    for k, diff in enumerate(step_diffs):
        mask = (diff >= 26).astype(np.uint8) * 255
        num_lbl, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        small_blobs: list[tuple[int, int, int, int, int, float, float]] = []
        for lid in range(1, num_lbl):
            area = int(stats[lid, cv2.CC_STAT_AREA])
            bw = int(stats[lid, cv2.CC_STAT_WIDTH])
            bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
            bx = int(stats[lid, cv2.CC_STAT_LEFT])
            by = int(stats[lid, cv2.CC_STAT_TOP])
            # Ignore burned-in bottom subtitle bars for both pointer sprites and UI click responses
            if by >= int(h * 0.80) and bh <= int(h * 0.15):
                continue
            if 45 <= area <= 1600 and 6 <= bw <= 48 and 6 <= bh <= 52 and 0.35 <= (bw / max(1.0, bh)) <= 2.4:
                small_blobs.append((bx, by, bx + bw, by + bh, area, float(cents[lid][0]) / w, float(cents[lid][1]) / h))
            elif area >= 1800 and not _is_subtitle_band(bx, by, bx + bw, by + bh, w, h):
                ui_changes.append((k + 1, seq[k + 1][0], (bx / w, by / h, (bx + bw) / w, (by + bh) / h)))

        # Reject noisy typing/scrolling steps (>10 small blobs means characters/scroll ticks, not a lone pointer)
        if not (2 <= len(small_blobs) <= 10):
            continue

        # Sort descending by area (favor real cursor sprites over tiny 20px noise specks)
        small_blobs.sort(key=lambda b: b[4], reverse=True)
        prev_pt = pointer_by_frame.get(k)
        best_pair: tuple[float, float, float, float, float] | None = None  # (score, from_x, from_y, to_x, to_y)
        for i in range(min(len(small_blobs), 6)):
            ax0, ay0, ax1, ay1, aa, acx, acy = small_blobs[i]
            for j in range(i + 1, min(len(small_blobs), 6)):
                bx0, by0, bx1, by1, ba, bcx, bcy = small_blobs[j]
                if max(aa, ba) / max(1.0, min(aa, ba)) > 2.2:
                    continue
                step_dist = math.hypot(acx - bcx, acy - bcy)
                if step_dist < 0.015 or step_dist > 0.65:
                    continue
                pa_0 = float(cv2.Laplacian(grays[k][ay0:ay1, ax0:ax1], cv2.CV_32F).var())
                pa_1 = float(cv2.Laplacian(grays[k + 1][ay0:ay1, ax0:ax1], cv2.CV_32F).var())
                pb_0 = float(cv2.Laplacian(grays[k][by0:by1, bx0:bx1], cv2.CV_32F).var())
                pb_1 = float(cv2.Laplacian(grays[k + 1][by0:by1, bx0:bx1], cv2.CV_32F).var())
                if pa_0 > pa_1 * 1.30 and pb_1 > pb_0 * 1.30:
                    fx, fy, tx, ty = acx, acy, bcx, bcy
                elif pa_1 > pa_0 * 1.30 and pb_0 > pb_1 * 1.30:
                    fx, fy, tx, ty = bcx, bcy, acx, acy
                else:
                    continue
                # Enforce temporal track continuity when we already tracked the pointer into frame k
                if prev_pt is not None:
                    cont_d = math.hypot(fx - prev_pt[1], fy - prev_pt[2])
                    if cont_d > 0.08:
                        continue
                    score = -cont_d
                else:
                    score = float(aa + ba)
                if best_pair is None or score > best_pair[0]:
                    best_pair = (score, fx, fy, tx, ty)
        if best_pair is not None:
            _, fx, fy, tx, ty = best_pair
            pointer_by_frame.setdefault(k, (seq[k][0], fx, fy))
            pointer_by_frame[k + 1] = (seq[k + 1][0], tx, ty)

    pointer_pts = [(k, v[0], v[1], v[2]) for k, v in sorted(pointer_by_frame.items())]
    if len(pointer_pts) < 2:
        return None

    # Keep the longest contiguous tracked run so isolated single-step glitches don't fabricate a track
    runs: list[list[tuple[int, float, float, float]]] = []
    for pt in pointer_pts:
        if not runs or pt[0] > runs[-1][-1][0] + 1:
            runs.append([pt])
        else:
            runs[-1].append(pt)
    pointer_pts = max(runs, key=len)
    if len(pointer_pts) < 2:
        return None

    # Ensure the pointer actually moved across frames (not a static blinking caret)
    xs = [p[2] for p in pointer_pts]
    ys = [p[3] for p in pointer_pts]
    travel = sum(math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]) for i in range(1, len(xs)))
    if travel < 0.04:
        return None

    # Ground click/dwell hotspot ONLY when cursor stops/dwells at the end of its track (or is near the changed UI)
    click_hotspot: dict[str, Any] | None = None
    last_k, last_ts, last_cx, last_cy = pointer_pts[-1]
    for uk, uts, ubb in ui_changes:
        if uk < last_k or (uk - last_k) > 2:
            continue
        # Confirm either cursor dwelled motionless after reaching last_k (uk > last_k) OR landed near/inside the UI box
        dwelled = (uk > last_k) and (last_k + 1 not in pointer_by_frame)
        ucx, ucy = 0.5 * (ubb[0] + ubb[2]), 0.5 * (ubb[1] + ubb[3])
        near_ui = (
            (ubb[0] - 0.15 <= last_cx <= ubb[2] + 0.15 and ubb[1] - 0.15 <= last_cy <= ubb[3] + 0.15)
            or math.hypot(last_cx - ucx, last_cy - ucy) <= 0.30
        )
        if dwelled or near_ui:
            click_hotspot = {
                "t": round(last_ts, 2),
                "pos": [round(last_cx, 3), round(last_cy, 3)],
                "loc": _norm_bbox_to_loc_zh([last_cx, last_cy, last_cx, last_cy]),
                "zoom_region": f"{max(0.0, last_cx - 0.18):.2f},{max(0.0, last_cy - 0.15):.2f},{min(1.0, last_cx + 0.18):.2f},{min(1.0, last_cy + 0.15):.2f}",
                "triggered_ui_loc": _norm_bbox_to_loc_zh(list(ubb)),
                "triggered_at": round(uts, 2),
            }
            break

    end_p = pointer_pts[-1]
    start_p = pointer_pts[0]

    # Classify hover hesitation: cursor deliberately moved onto a target and dwelled motionless
    # (>= 2 trailing frames / >= 0.4s) WITHOUT triggering any UI state change.
    hover_hesitation: dict[str, Any] | None = None
    if click_hotspot is None and last_k <= len(seq) - 3:
        dwell_sec = max(0.0, float(seq[-1][0]) - last_ts)
        if dwell_sec >= 0.4:
            hover_hesitation = {
                "start_t": round(last_ts, 2),
                "end_t": round(float(seq[-1][0]), 2),
                "dwell_sec": round(dwell_sec, 2),
                "pos": [round(last_cx, 3), round(last_cy, 3)],
                "loc": _norm_bbox_to_loc_zh([last_cx, last_cy, last_cx, last_cy]),
                "zoom_region": f"{max(0.0, last_cx - 0.18):.2f},{max(0.0, last_cy - 0.15):.2f},{min(1.0, last_cx + 0.18):.2f},{min(1.0, last_cy + 0.15):.2f}",
            }

    return {
        "tracked_frames": len(pointer_pts),
        "travel": round(travel, 3),
        "start_pos": [round(start_p[2], 3), round(start_p[3], 3)],
        "start_loc": _norm_bbox_to_loc_zh([start_p[2], start_p[3], start_p[2], start_p[3]]),
        "end_pos": [round(end_p[2], 3), round(end_p[3], 3)],
        "end_loc": _norm_bbox_to_loc_zh([end_p[2], end_p[3], end_p[2], end_p[3]]),
        "click_hotspot": click_hotspot,
        "hover_hesitation": hover_hesitation,
    }


def format_region_diff_markdown(diff_res: dict[str, Any], ts_a_lbl: str, ts_b_lbl: str) -> str:
    """Formats a structured region diff result into crisp Markdown for `read_video_segment`."""
    if not diff_res.get("has_changes"):
        return f"\n> 区域变化比对（`{ts_a_lbl}` → `{ts_b_lbl}`）：两帧画面基本一致（变化占比 `{diff_res.get('changed_frac', 0.0)*100:.2f}%`）。"

    regions = diff_res.get("regions") or []
    non_sub_regions = [r for r in regions if r.get("kind") != "subtitle_change"]
    sub_regions = [r for r in regions if r.get("kind") == "subtitle_change"]

    lines = [
        f"\n## 结构化区域差异比对（Region Diff：`{ts_a_lbl}` → `{ts_b_lbl}`，全分辨率 RGB + 色彩高亮 + 局部 OCR 行级 Diff）",
    ]
    if diff_res.get("path"):
        lines.append(
            f"- **前后对照差异图**: `{diff_res['path']}`（请用 `read_file` 查看，红框=变化前、绿框=变化后，底部附局部放大裁片）"
        )
    if diff_res.get("is_full_cut"):
        lines.append(
            f"- **变化概览**: 检测到全屏场景切换（全屏变化占比 `{diff_res['changed_frac']*100:.1f}%`，已跳过局部代码/UI OCR Diff，请直接对照上方前后差异图）"
        )
    else:
        sub_note = f"（另有 {len(sub_regions)} 处底部字幕变化已自动过滤）" if sub_regions else ""
        lines.append(
            f"- **变化概览**: 共检测到 `{len(non_sub_regions)}` 处有效局部变化{sub_note}（全屏变化占比 `{diff_res['changed_frac']*100:.1f}%`）"
        )
    hl_regions = [r for r in non_sub_regions if r.get("kind") == "color_highlight"]
    if hl_regions:
        locs = "、".join(sorted({r["loc"] for r in hl_regions}))
        lines.append(f"- **色彩/高亮状态变化（等亮度敏感检测）**: `{locs}`（可能为语法高亮、错误标红、状态灯切换或选中行变化）")
    if diff_res.get("cursor_move"):
        cm = diff_res["cursor_move"]
        lines.append(
            f"- **光标位移检测**: `{cm['from_loc']} {cm['from_pos']}` → `{cm['to_loc']} {cm['to_pos']}`"
        )
    if diff_res.get("unified_diff"):
        lines.append("\n### 局部代码 / 公式 / UI 文本行级 Diff")
        lines.append("```diff\n" + diff_res["unified_diff"] + "\n```")
    elif (not diff_res.get("is_full_cut")) and non_sub_regions:
        locs = "、".join(f"`{r['loc']}`({r['changed_px']}px)" for r in non_sub_regions[:4])
        lines.append(f"- **局部像素/图形变化位置**: {locs}（无文本增删或为纯图形/参数微调，请核对上方差异图底部放大裁片）")
    elif (not diff_res.get("is_full_cut")) and not non_sub_regions and not diff_res.get("cursor_move"):
        lines.append("- **说明**: 仅检测到画面底部硬字幕变化，主体代码/PPT/UI 区域保持不变。")
    return "\n".join(lines)
