"""Temporal visual synthesis: color-coded motion composites (onion-skin + trajectory + telemetry)
and seamless scroll panorama stitching for long code/document scrolling segments.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from visual_engine import _load_badge_font, _sanitize_badge_ascii, bbox_to_loc_zh

# Colorblind-friendly temporal gradient: Start (Royal Blue) -> Cyan -> Amber -> End (Crimson Red)
_COLOR_STOPS: list[tuple[float, tuple[int, int, int]]] = [
    (0.00, (37, 99, 235)),
    (0.33, (6, 182, 212)),
    (0.67, (245, 158, 11)),
    (1.00, (220, 38, 38)),
]


def _temporal_color(u: float) -> tuple[int, int, int]:
    """Interpolates RGB color along Blue -> Cyan -> Amber -> Red for normalized time u in [0, 1]."""
    u = max(0.0, min(1.0, float(u)))
    for (u0, c0), (u1, c1) in zip(_COLOR_STOPS, _COLOR_STOPS[1:]):
        if u <= u1 or u1 == 1.0:
            t = (u - u0) / max(1e-6, u1 - u0)
            return (
                int(round(c0[0] + t * (c1[0] - c0[0]))),
                int(round(c0[1] + t * (c1[1] - c0[1]))),
                int(round(c0[2] + t * (c1[2] - c0[2]))),
            )
    return _COLOR_STOPS[-1][1]


def _fmt_subsec_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    m, s = divmod(sec, 60.0)
    h, m = divmod(int(m), 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:05.2f}"
    return f"{m:02d}:{s:05.2f}"


def _direction_label_zh(dx: float, dy: float, straightness: float, path_len: float) -> str:
    if path_len < 0.03:
        return "基本静止/局部微动"
    net = math.hypot(dx, dy)
    if net < 0.04 or straightness < 0.45:
        return "往复/弧线/原地运动"
    angle = math.degrees(math.atan2(dy, dx))  # +x right, +y down
    if -22.5 <= angle <= 22.5:
        base = "向右"
    elif 22.5 < angle <= 67.5:
        base = "向右下方"
    elif 67.5 < angle <= 112.5:
        base = "向下"
    elif 112.5 < angle <= 157.5:
        base = "向左下方"
    elif angle > 157.5 or angle < -157.5:
        base = "向左"
    elif -157.5 <= angle < -112.5:
        base = "向左上方"
    elif -112.5 <= angle < -67.5:
        base = "向上"
    else:
        base = "向右上方"
    return f"{base}（弧线）" if straightness < 0.82 else base


def _pacing_label_zh(step_speeds: list[float]) -> str:
    if not step_speeds:
        return "未知"
    arr = np.asarray(step_speeds, dtype=np.float32)
    mean_v = float(np.mean(arr))
    if mean_v < 0.004:
        return "基本静止"
    cv = float(np.std(arr) / max(1e-6, mean_v))
    if cv < 0.22:
        return "匀速"
    n = len(arr)
    if n < 3:
        return "先慢后快（加速）" if arr[-1] > arr[0] * 1.25 else ("先快后慢（减速）" if arr[0] > arr[-1] * 1.25 else "匀速")
    t1 = max(1, n // 3)
    t2 = max(t1 + 1, (2 * n) // 3)
    first = float(np.mean(arr[:t1]))
    mid = float(np.mean(arr[t1:t2]))
    last = float(np.mean(arr[t2:]))
    ends = 0.5 * (first + last)
    if mid < min(first, last) * 0.72:
        return "两端快中间慢（高点悬停/停顿）"
    if mid > max(first, last) * 1.28:
        return "中间快两端慢（缓入缓出）"
    if last > first * 1.35:
        return "先慢后快（加速）"
    if first > last * 1.35:
        return "先快后慢（减速）"
    if abs(mid - ends) / max(1e-6, mean_v) > 0.35:
        return "节奏起伏"
    return "近似匀速"


def _load_rgb_sequence(
    frames: list[dict[str, Any]] | list[tuple[float, np.ndarray]],
    max_width: int = 1280,
) -> tuple[list[tuple[float, np.ndarray]], bool]:
    """Normalizes input frame dicts or raw (ts, rgb) tuples into uniform-size RGB arrays.

    Returns ([(ts, rgb), ...], came_from_badged_paths).
    """
    out: list[tuple[float, np.ndarray]] = []
    from_paths = False
    target_wh: tuple[int, int] | None = None

    for item in frames:
        if isinstance(item, dict):
            ts = float(item.get("timestamp", 0.0))
            if item.get("rgb") is not None:
                rgb = np.asarray(item["rgb"], dtype=np.uint8)
            else:
                from_paths = True
                with Image.open(item["path"]) as im:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        else:
            ts = float(item[0])
            rgb = np.asarray(item[1], dtype=np.uint8)

        h, w = rgb.shape[:2]
        if target_wh is None:
            if w > max_width:
                nh = max(2, int(round(h * (max_width / w))))
                target_wh = (max_width, nh)
            else:
                target_wh = (w, h)
        if (w, h) != target_wh:
            rgb = cv2.resize(rgb, target_wh, interpolation=cv2.INTER_AREA)
        out.append((ts, rgb))

    out.sort(key=lambda pair: pair[0])
    return out, from_paths


def _draw_arrow_cv(
    canvas: np.ndarray,
    p0: tuple[int, int],
    p1: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    tip_px: float = 12.0,
) -> None:
    """Draws an anti-aliased arrow with a fixed pixel-size arrowhead (never giant wings on long segments)."""
    dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    if dist < 5.0:
        return
    tip_frac = min(0.45, max(0.04, tip_px / dist))
    cv2.arrowedLine(canvas, p0, p1, color, thickness, line_type=cv2.LINE_AA, tipLength=tip_frac)


def _draw_header_with_gradient(
    img_rgb: np.ndarray,
    title: str,
    start_lbl: str,
    end_lbl: str,
    show_gradient: bool = True,
) -> tuple[Image.Image, int]:
    """Adds a clean non-overlapping header (auto-fit title on row 1, optional time gradient bar on row 2).

    Returns (pil_image, header_height_px).
    """
    h, w = img_rgb.shape[:2]
    has_non_ascii = any(ord(ch) >= 128 for ch in title)
    # Auto-fit title font size so it never clips or overlaps regardless of image width
    font_size = 16
    font, ok_cjk = _load_badge_font(font_size, has_non_ascii=has_non_ascii)
    render_title = title if (not has_non_ascii or ok_cjk) else _sanitize_badge_ascii(title)

    probe_draw = ImageDraw.Draw(Image.new("RGB", (max(64, w), 40)))
    while font_size > 11:
        tb = probe_draw.textbbox((0, 0), render_title, font=font)
        if (tb[2] - tb[0]) <= w - 24:
            break
        font_size -= 1
        font, ok_cjk = _load_badge_font(font_size, has_non_ascii=has_non_ascii)
        render_title = title if (not has_non_ascii or ok_cjk) else _sanitize_badge_ascii(title)

    # Truncate gracefully with ellipsis if still wider than narrow panorama
    tb = probe_draw.textbbox((0, 0), render_title, font=font)
    if (tb[2] - tb[0]) > w - 24:
        while len(render_title) > 12:
            render_title = render_title[:-2] + "…"
            tb = probe_draw.textbbox((0, 0), render_title, font=font)
            if (tb[2] - tb[0]) <= w - 24:
                break

    use_grad = show_gradient and w >= 260
    header_h = 58 if use_grad else 36
    canvas = Image.new("RGB", (w, h + header_h), (15, 23, 42))
    canvas.paste(Image.fromarray(img_rgb), (0, header_h))
    draw = ImageDraw.Draw(canvas)

    draw.text((12, 8), render_title, fill=(241, 245, 249), font=font)

    if use_grad:
        small_font, _ = _load_badge_font(12, has_non_ascii=False)
        lbl_s = f"Start {start_lbl}"
        lbl_e = f"{end_lbl} End"
        sb = draw.textbbox((0, 0), lbl_s, font=small_font)
        eb = draw.textbbox((0, 0), lbl_e, font=small_font)
        sw = sb[2] - sb[0]
        ew = eb[2] - eb[0]
        bar_x0 = 12 + sw + 10
        bar_x1 = min(w - 12 - ew - 10, bar_x0 + 300)
        bar_w = max(60, bar_x1 - bar_x0)
        bar_y0 = 36
        bar_h = 11
        draw.text((12, bar_y0 - 2), lbl_s, fill=(147, 197, 253), font=small_font)
        for px in range(bar_w):
            col = _temporal_color(px / max(1, bar_w - 1))
            draw.line([(bar_x0 + px, bar_y0), (bar_x0 + px, bar_y0 + bar_h)], fill=col)
        draw.rectangle((bar_x0, bar_y0, bar_x0 + bar_w, bar_y0 + bar_h), outline=(148, 163, 184), width=1)
        draw.text((bar_x0 + bar_w + 10, bar_y0 - 2), lbl_e, fill=(252, 165, 165), font=small_font)

    return canvas, header_h


def _detect_reversals(
    pts: list[tuple[int, float, float]],
    min_seg: float = 0.02,
    min_spacing: float = 0.04,
) -> list[tuple[int, float, float]]:
    """Finds sharp turning / reversal points (angle > ~110 deg) along a normalized track."""
    if len(pts) < 3:
        return []
    # Coalesce tiny jitter steps so resting / apex pauses don't emit false reversals
    key_pts: list[tuple[int, float, float]] = [pts[0]]
    for pt in pts[1:]:
        if math.hypot(pt[1] - key_pts[-1][1], pt[2] - key_pts[-1][2]) >= min_seg:
            key_pts.append(pt)
    if len(key_pts) < 3:
        return []

    reversals: list[tuple[int, float, float]] = []
    for i in range(1, len(key_pts) - 1):
        v0x = key_pts[i][1] - key_pts[i - 1][1]
        v0y = key_pts[i][2] - key_pts[i - 1][2]
        v1x = key_pts[i + 1][1] - key_pts[i][1]
        v1y = key_pts[i + 1][2] - key_pts[i][2]
        n0 = math.hypot(v0x, v0y)
        n1 = math.hypot(v1x, v1y)
        if n0 < 1e-6 or n1 < 1e-6:
            continue
        cos_a = (v0x * v1x + v0y * v1y) / (n0 * n1)
        if cos_a < -0.35:
            cand = key_pts[i]
            if not reversals or math.hypot(cand[1] - reversals[-1][1], cand[2] - reversals[-1][2]) >= min_spacing:
                reversals.append(cand)
    return reversals


def _build_subject_tracks(
    frame_comps: list[list[tuple[int, float, float, np.ndarray]]],
    w: int,
    h: int,
    m: int,
    timestamps: list[float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Associates moving components across frames into up to 3 coherent subject tracks using
    timestamp-accurate linear-velocity prediction + appearance color consistency (prevents identity
    swaps when two subjects cross paths or under VFR / irregular burst timestamps).

    Returns (coherent_tracks_sorted, longest_fallback_track_or_None).
    """
    use_ts = bool(timestamps and len(timestamps) == m)
    if use_ts:
        diffs = [max(1e-3, float(timestamps[i + 1]) - float(timestamps[i])) for i in range(m - 1)]
        med_dt = float(np.median(diffs)) if diffs else 1.0
        if med_dt <= 1e-4:
            use_ts = False
            med_dt = 1.0
    else:
        med_dt = 1.0

    def _dt(k_prev: int, k_cur: int) -> float:
        if use_ts and timestamps is not None:
            return max(1e-3, float(timestamps[k_cur]) - float(timestamps[k_prev]))
        return float(max(1, k_cur - k_prev))

    active: list[list[tuple[int, float, float, float, np.ndarray]]] = []
    finished: list[list[tuple[int, float, float, float, np.ndarray]]] = []

    for k, comps in enumerate(frame_comps):
        # Retire stale tracks that haven't been seen in > 3 frames (tolerates 2-frame crossing occlusions)
        still_active: list[list[tuple[int, float, float, float, np.ndarray]]] = []
        for tr in active:
            if k - tr[-1][0] <= 3:
                still_active.append(tr)
            else:
                finished.append(tr)
        active = still_active

        if not comps:
            continue
        # Keep up to top 4 prominent components per frame
        top_comps = sorted(comps, key=lambda c: c[0], reverse=True)
        max_a = top_comps[0][0]
        top_comps = [c for c in top_comps[:4] if c[0] >= max(36, int(max_a * 0.12))]

        # Compute pairwise matching costs between active tracks and current components
        pairs: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(active):
            lk, lx, ly, la, lrgb = tr[-1]
            dt_cur = _dt(lk, k)
            dt_norm = max(0.5, dt_cur / med_dt)
            if len(tr) >= 2:
                pk, px, py, _, _ = tr[-2]
                dt_prev = _dt(pk, lk)
                vx = (lx - px) / dt_prev
                vy = (ly - py) / dt_prev
                pred_x = lx + vx * dt_cur
                pred_y = ly + vy * dt_cur
            else:
                pred_x, pred_y = lx, ly

            for ci, (ca, cx_px, cy_px, crgb) in enumerate(top_comps):
                cx_n, cy_n = cx_px / w, cy_px / h
                d_pred = math.hypot(cx_n - pred_x, cy_n - pred_y)
                d_last = math.hypot(cx_n - lx, cy_n - ly)
                d_pos = min(d_pred, d_last)
                r_a = max(ca, la) / max(1.0, min(ca, la))
                if d_pos > 0.28 * dt_norm or r_a > 3.2:
                    continue
                d_col = float(np.linalg.norm(crgb - lrgb)) / 255.0
                cost = d_pred * 0.8 + d_last * 0.2 + 0.14 * d_col + 0.04 * (r_a - 1.0)
                pairs.append((cost, ti, ci))

        pairs.sort(key=lambda item: item[0])
        used_t: set[int] = set()
        used_c: set[int] = set()
        for _, ti, ci in pairs:
            if ti in used_t or ci in used_c:
                continue
            ca, cx_px, cy_px, crgb = top_comps[ci]
            active[ti].append((k, cx_px / w, cy_px / h, float(ca), crgb))
            used_t.add(ti)
            used_c.add(ci)

        # Spawn new tracks for unmatched prominent components
        for ci, (ca, cx_px, cy_px, crgb) in enumerate(top_comps):
            if ci not in used_c and len(active) < 6:
                active.append([(k, cx_px / w, cy_px / h, float(ca), crgb)])

    all_tracks = finished + active
    if not all_tracks:
        return [], None

    evaluated: list[dict[str, Any]] = []
    for tr in all_tracks:
        pts = [(p[0], p[1], p[2]) for p in tr]
        areas = [p[3] for p in tr]
        speeds: list[float] = []
        jump_breaks = 0
        cont_ok = 0
        n_pairs = 0
        path_len = 0.0
        for i in range(1, len(tr)):
            k0, cx0, cy0, a0, _ = tr[i - 1]
            k1, cx1, cy1, a1, _ = tr[i]
            dk = max(1, k1 - k0)
            dt_step = _dt(k0, k1)
            dt_norm = max(0.5, dt_step / med_dt)
            step_d = math.hypot(cx1 - cx0, cy1 - cy0)
            path_len += step_d
            if step_d > 0.38:
                jump_breaks += 1
            else:
                speeds.append(step_d / dt_step)
            ratio = max(1.0, a1) / max(1.0, a0)
            d_px = math.hypot((cx1 - cx0) * w, (cy1 - cy0) * h)
            lim = max(3.0 * math.sqrt(max(a0, a1)), 0.12 * w) * dt_norm
            n_pairs += 1
            if 0.4 <= ratio <= 2.5 and d_px <= lim and dk <= 3:
                cont_ok += 1

        presence = len(tr) / max(1, m)
        continuity = cont_ok / max(1, n_pairs) if n_pairs > 0 else 0.0
        coherent_steps = len(speeds) >= 1 and jump_breaks <= max(1, len(tr) // 5)
        med_area_px = float(np.median(areas))
        is_valid = (
            len(tr) >= 3
            and coherent_steps
            and presence >= 0.55
            and continuity >= 0.70
            and path_len >= 0.03
        )
        evaluated.append(
            {
                "pts": pts,
                "areas": areas,
                "speeds": speeds,
                "path_len": path_len,
                "presence": presence,
                "continuity": continuity,
                "coherent": coherent_steps,
                "valid": is_valid,
                "score": len(tr) * math.sqrt(max(1.0, med_area_px)),
            }
        )

    evaluated.sort(key=lambda t: t["score"], reverse=True)
    valid_tracks = [t for t in evaluated if t["valid"]][:3]
    # Keep only genuinely distinct secondary tracks (avoid duplicate fragment of the same body)
    distinct: list[dict[str, Any]] = []
    for tr in valid_tracks:
        if not distinct:
            distinct.append(tr)
            continue
        # Compare mean distance over shared frames
        is_dup = False
        for kept in distinct:
            kmap = {p[0]: (p[1], p[2]) for p in kept["pts"]}
            dists = [
                math.hypot(p[1] - kmap[p[0]][0], p[2] - kmap[p[0]][1])
                for p in tr["pts"]
                if p[0] in kmap
            ]
            if dists and float(np.mean(dists)) < 0.06:
                is_dup = True
                break
        if not is_dup:
            distinct.append(tr)
    return distinct, evaluated[0]


def _draw_track_overlay(
    canvas: np.ndarray,
    pts: list[tuple[int, float, float]],
    reversals: list[tuple[int, float, float]],
    m: int,
    w: int,
    h: int,
    start_tag: str = "S",
    end_tag: str = "E",
    draw_turn_tags: bool = True,
) -> None:
    """Draws a trajectory polyline with parallel return-leg offset, reversal badges, and non-overlapping S/E markers."""
    if len(pts) < 2:
        return
    pts_px = [(k, int(round(cx * w)), int(round(cy * h)), cx, cy) for k, cx, cy in pts]
    rev_ks = {r[0] for r in reversals}

    # Assign leg index (increments at each reversal) and slightly offset return legs so outbound/return
    # arrows sit cleanly side-by-side instead of obliterating each other on out-and-back / pendulum paths.
    leg_offsets = [0.0, 6.0, -6.0, 11.0, -11.0]
    leg_idx = 0
    draw_pts: list[tuple[int, int, int, int]] = []  # (k, x_off, y_off, leg_idx)
    for idx_p, (k, px, py, _, _) in enumerate(pts_px):
        if idx_p > 0 and k in rev_ks:
            leg_idx += 1
        off = leg_offsets[leg_idx % len(leg_offsets)] if reversals else 0.0
        ox, oy = px, py
        if off != 0.0:
            # Local tangent -> perpendicular normal
            if idx_p < len(pts_px) - 1:
                tx = pts_px[idx_p + 1][1] - px
                ty = pts_px[idx_p + 1][2] - py
            else:
                tx = px - pts_px[idx_p - 1][1]
                ty = py - pts_px[idx_p - 1][2]
            tn = math.hypot(tx, ty)
            if tn >= 1.0:
                nx, ny = -ty / tn, tx / tn
                ox = int(round(max(8, min(w - 9, px + nx * off))))
                oy = int(round(max(8, min(h - 9, py + ny * off))))
        draw_pts.append((k, ox, oy, leg_idx))

    for idx_p in range(1, len(draw_pts)):
        k0, x0, y0, _ = draw_pts[idx_p - 1]
        k1, x1, y1, _ = draw_pts[idx_p]
        if math.hypot(pts_px[idx_p][3] - pts_px[idx_p - 1][3], pts_px[idx_p][4] - pts_px[idx_p - 1][4]) > 0.38:
            continue
        col_seg = _temporal_color(k1 / max(1, m - 1))
        cv2.line(canvas, (x0, y0), (x1, y1), (15, 23, 42), thickness=4, lineType=cv2.LINE_AA)
        is_leg_end = (idx_p == len(draw_pts) - 1) or (draw_pts[idx_p][0] in rev_ks)
        if is_leg_end or (idx_p % max(1, len(draw_pts) // 3) == 0):
            _draw_arrow_cv(canvas, (x0, y0), (x1, y1), col_seg, thickness=2, tip_px=11.0)
        else:
            cv2.line(canvas, (x0, y0), (x1, y1), col_seg, thickness=2, lineType=cv2.LINE_AA)

    # Intermediate pacing dots
    for idx_p in range(1, len(draw_pts) - 1):
        k, ox, oy, _ = draw_pts[idx_p]
        col_dot = _temporal_color(k / max(1, m - 1))
        cv2.circle(canvas, (ox, oy), 5, (15, 23, 42), -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (ox, oy), 4, col_dot, -1, lineType=cv2.LINE_AA)

    # Start & End badges with collision-avoidance offset when E returns close to S
    sk, sx, sy, _, _ = pts_px[0]
    ek, ex, ey, _, _ = pts_px[-1]
    s_bx, s_by = sx, sy
    e_bx, e_by = ex, ey
    if math.hypot(ex - sx, ey - sy) < 22.0:
        s_bx = max(12, min(w - 13, sx - 11))
        s_by = max(12, min(h - 13, sy - 11))
        e_bx = max(12, min(w - 13, ex + 11))
        e_by = max(12, min(h - 13, ey + 11))
        cv2.line(canvas, (sx, sy), (s_bx, s_by), (241, 245, 249), 1, lineType=cv2.LINE_AA)
        cv2.line(canvas, (ex, ey), (e_bx, e_by), (241, 245, 249), 1, lineType=cv2.LINE_AA)

    # Numbered reversal markers (T1, T2, ...): draw leader lines first so S/E badges stay crisp on top
    turn_boxes: list[tuple[int, int, int]] = []
    if draw_turn_tags and reversals:
        occupied = [(s_bx, s_by), (e_bx, e_by)]
        for ti, (rk, rcx, rcy) in enumerate(reversals[:4], start=1):
            rx = int(round(rcx * w))
            ry = int(round(rcy * h))
            dy_off = -24 if ry >= 34 else 28
            bx = max(10, min(w - 26, rx - 9))
            by = max(16, min(h - 8, ry + dy_off))
            for ox, oy in occupied:
                if abs((bx + 9) - ox) < 22 and abs((by - 4) - oy) < 18:
                    by = max(16, by - 18) if by > 34 else min(h - 8, by + 20)
            occupied.append((bx + 9, by - 4))
            ly_end = by + 3 if dy_off < 0 else by - 11
            cv2.line(canvas, (rx, ry), (bx + 9, ly_end), (15, 23, 42), 2, lineType=cv2.LINE_AA)
            cv2.line(canvas, (rx, ry), (bx + 9, ly_end), (250, 204, 21), 1, lineType=cv2.LINE_AA)
            turn_boxes.append((ti, bx, by))

    r_badge = 9 if len(start_tag) > 1 else 7
    s_col = _temporal_color(sk / max(1, m - 1))
    e_col = _temporal_color(ek / max(1, m - 1))
    for bx, by, col_b, tag in ((s_bx, s_by, s_col, start_tag), (e_bx, e_by, e_col, end_tag)):
        cv2.circle(canvas, (bx, by), r_badge + 1, (15, 23, 42), -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (bx, by), r_badge, col_b, -1, lineType=cv2.LINE_AA)
        tx_off = -7 if len(tag) > 1 else -4
        cv2.putText(canvas, tag, (bx + tx_off, by + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)

    for ti, bx, by in turn_boxes:
        cv2.rectangle(canvas, (bx - 2, by - 11), (bx + 19, by + 3), (15, 23, 42), -1)
        cv2.rectangle(canvas, (bx - 2, by - 11), (bx + 19, by + 3), (250, 204, 21), 1)
        cv2.putText(canvas, f"T{ti}", (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (254, 240, 138), 1, cv2.LINE_AA)


def _peek_timestamps_and_width(
    frames: list[dict[str, Any]] | list[tuple[float, np.ndarray]],
) -> tuple[list[float], int]:
    """Quickly extracts sorted timestamps and first-frame width without decoding/resizing all frames."""
    ts: list[float] = []
    w0 = 0
    for item in frames:
        if isinstance(item, dict):
            ts.append(float(item.get("timestamp", 0.0)))
            if w0 == 0:
                if item.get("rgb") is not None:
                    w0 = int(np.asarray(item["rgb"]).shape[1])
                elif item.get("path"):
                    with Image.open(item["path"]) as im:
                        w0 = int(im.size[0])
        else:
            ts.append(float(item[0]))
            if w0 == 0:
                w0 = int(np.asarray(item[1]).shape[1])
    ts.sort()
    return ts, w0


def build_motion_composite(
    frames: list[dict[str, Any]] | list[tuple[float, np.ndarray]],
    out_dir: Path,
    max_width: int = 1280,
    save_unreliable: bool = True,
    _gate_only: bool = False,
) -> dict[str, Any] | None:
    """Synthesizes a color-coded onion-skin motion composite + trajectory + telemetry from >= 3 burst frames.

    Color encodes time: Blue (Start) -> Cyan -> Amber -> Red (End).
    """
    if len(frames) < 3:
        return None

    ts_peek, src_w = _peek_timestamps_and_width(frames)
    dts_peek = [ts_peek[i + 1] - ts_peek[i] for i in range(len(ts_peek) - 1)]
    med_dt = float(np.median(dts_peek)) if dts_peek else 0.0
    span_dur = max(0.0, ts_peek[-1] - ts_peek[0])
    sparse_sampling = (med_dt > 1.25) or (span_dur > 15.0)

    # Fast short-circuit in auto mode for sparse time-lapse queries (e.g. @2 / @4 over 20-30s)
    if sparse_sampling and not save_unreliable:
        return {
            "path": "",
            "header_h": 0,
            "start": round(ts_peek[0], 2),
            "end": round(ts_peek[-1], 2),
            "duration_sec": round(span_dur, 2),
            "frame_count": len(ts_peek),
            "motion_coverage_pct": 0.0,
            "dominant_direction": "未知",
            "pacing": "未知",
            "net_dx": 0.0,
            "net_dy": 0.0,
            "path_length": 0.0,
            "straightness": 1.0,
            "start_pos": [0.5, 0.5],
            "end_pos": [0.5, 0.5],
            "start_loc": "全屏",
            "end_loc": "全屏",
            "tracked_points": 0,
            "reversals": 0,
            "subject_count": 0,
            "subjects": [],
            "reliable": False,
            "mode": "onion_skin",
            "unreliable_reasons": [f"时间采样过稀疏（帧间隔 {med_dt:.1f}s / 跨度 {span_dur:.1f}s），不适合连续残影合成"],
            "median_components": 0.0,
        }

    # Fast <=480px proxy pre-screen in auto mode: rejects unreliable 720p/1080p bursts in ~25ms instead of ~3.5s
    if not save_unreliable and not _gate_only and max_width > 640 and src_w > 640:
        proxy_res = build_motion_composite(
            frames,
            out_dir=out_dir,
            max_width=480,
            save_unreliable=False,
            _gate_only=True,
        )
        if proxy_res is not None and not proxy_res.get("reliable"):
            return proxy_res

    seq, from_badged = _load_rgb_sequence(frames, max_width=max_width)
    m = len(seq)
    if m < 3:
        return None

    if not _gate_only:
        out_dir.mkdir(parents=True, exist_ok=True)
    ts_list = [pair[0] for pair in seq]
    stack = np.stack([pair[1] for pair in seq], axis=0)  # (M, H, W, 3) uint8
    h, w = stack.shape[1], stack.shape[2]
    min_comp_area = max(6, int(round(16 * (w / 640.0) ** 2))) if w < 640 else 16

    # Clean static background via temporal median (slightly muted so temporal overlays pop)
    bg_f = np.median(stack, axis=0).astype(np.float32)
    canvas_f: np.ndarray | None = None
    if not _gate_only:
        bg_gray = cv2.cvtColor(bg_f.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        bg_muted = 0.85 * bg_f + 0.15 * bg_gray[:, :, None]
        canvas_f = bg_muted.copy()

    # Optional badge mask if loaded from pre-annotated JPEGs
    valid_roi = np.ones((h, w), dtype=bool)
    if from_badged:
        valid_roi[: int(h * 0.12), : int(w * 0.30)] = False

    # Precompute consecutive step diffs to eliminate resting-pose background-hole ghosts
    step_diffs: list[np.ndarray] = []
    for k in range(m - 1):
        d = np.max(np.abs(stack[k + 1].astype(np.int16) - stack[k].astype(np.int16)), axis=2).astype(np.uint8)
        step_diffs.append(d)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    frame_comps: list[list[tuple[int, float, float, np.ndarray]]] = []
    fg_areas: list[float] = []
    comp_counts: list[int] = []
    step_energy: list[float] = []
    frame_stds: list[float] = []
    union_fg = np.zeros((h, w), dtype=bool)
    start_fg_mask: np.ndarray | None = None
    start_contours: list[np.ndarray] = []
    start_overlapped = False

    for k in range(m):
        u = k / max(1, m - 1)
        col = np.array(_temporal_color(u), dtype=np.float32)
        cur_f = stack[k].astype(np.float32)
        frame_stds.append(float(np.std(cv2.cvtColor(stack[k], cv2.COLOR_RGB2GRAY))))

        diff_bg = np.max(np.abs(cur_f - bg_f), axis=2)
        if k == 0:
            adj_diff = step_diffs[0]
        elif k == m - 1:
            adj_diff = step_diffs[-1]
        else:
            adj_diff = np.maximum(step_diffs[k - 1], step_diffs[k])

        if k > 0:
            dt_k = max(0.05, float(ts_list[k]) - float(ts_list[k - 1]))
            se = (float(np.mean(step_diffs[k - 1][valid_roi])) / 255.0) / dt_k
            step_energy.append(se)

        p96 = float(np.percentile(diff_bg[valid_roi], 96)) if valid_roi.any() else 0.0
        thr_bg = max(18.0, p96 * 0.42)
        thr_step = max(16.0, thr_bg * 0.85)

        raw_mask = ((diff_bg >= thr_bg) & valid_roi).astype(np.uint8) * 255
        if np.count_nonzero(raw_mask) >= 12:
            raw_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel_open)
            raw_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel_close)

        # Keep only components with real adjacent-frame motion support (eliminates resting-pose empty ghosts)
        fg_mask = np.zeros((h, w), dtype=np.uint8)
        num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(raw_mask, connectivity=8)
        comp_candidates: list[tuple[int, float, float, np.ndarray]] = []
        for lid in range(1, num_lbl):
            area_px = int(stats[lid, cv2.CC_STAT_AREA])
            if area_px < min_comp_area:
                continue
            # Drop burned-in subtitle lines: wide, short components fully inside the bottom band
            bx, by, bw_c, bh_c = [int(v) for v in stats[lid, :4]]
            if by >= int(h * 0.76) and bw_c >= int(w * 0.15) and bh_c <= int(h * 0.14):
                continue
            comp_bool = labels == lid
            motion_support = float(np.mean(adj_diff[comp_bool] >= thr_step))
            if motion_support >= 0.15 or (k in (0, m - 1) and motion_support >= 0.08):
                fg_mask[comp_bool] = 255
                ys, xs = np.where(comp_bool)
                mean_rgb = cur_f[comp_bool].mean(axis=0)
                comp_candidates.append((area_px, float(xs.mean()), float(ys.mean()), mean_rgb))
        comp_counts.append(len(comp_candidates))

        fg_bool = fg_mask > 0
        area_frac = float(np.mean(fg_bool))
        fg_areas.append(area_frac)
        union_fg |= fg_bool
        frame_comps.append(comp_candidates if (comp_candidates and area_frac < 0.65) else [])

        # Paint time-tinted translucent silhouette + crisp 1px contour outline
        # (light tint keeps subject color readable; capped alpha <= 0.72 keeps early frames visible under returns)
        if canvas_f is not None and fg_bool.any():
            alpha = 0.50 + 0.22 * u
            tinted = 0.35 * col[None, :] + 0.65 * cur_f[fg_bool]
            canvas_f[fg_bool] = (1.0 - alpha) * canvas_f[fg_bool] + alpha * tinted
            contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if start_fg_mask is None and k <= 1:
                start_fg_mask = fg_bool.copy()
                start_contours = list(contours)
            elif start_fg_mask is not None and k >= max(2, m // 2):
                if int(np.count_nonzero(fg_bool & start_fg_mask)) >= 20:
                    start_overlapped = True
            col_int = tuple(int(c) for c in col)
            canvas_u8_tmp = np.clip(canvas_f, 0, 255).astype(np.uint8)
            cv2.drawContours(canvas_u8_tmp, contours, -1, col_int, thickness=max(1, w // 640), lineType=cv2.LINE_AA)
            canvas_f = canvas_u8_tmp.astype(np.float32)

    canvas = np.clip(canvas_f, 0, 255).astype(np.uint8) if canvas_f is not None else np.zeros((1, 1, 3), dtype=np.uint8)
    # If later frames painted back over the starting silhouette (out-and-back / loop), re-stroke the
    # starting blue contour on top so the initial pose remains clearly visible.
    if not _gate_only and start_overlapped and start_contours:
        cv2.drawContours(canvas, start_contours, -1, _temporal_color(0.0), thickness=max(1, w // 540), lineType=cv2.LINE_AA)

    valid_tracks, fallback_track = _build_subject_tracks(frame_comps, w=w, h=h, m=m, timestamps=ts_list)
    primary_track = valid_tracks[0] if valid_tracks else fallback_track
    centroids: list[tuple[int, float, float]] = primary_track["pts"] if primary_track else []

    # Accumulative content (hand drawing / whiteboard / progressive build) -> drawing-order map instead of
    # onion-skin: each newly added pixel is coloured by WHEN it first appeared and stayed.
    diff_to_first = [
        (np.max(np.abs(stack[k].astype(np.int16) - stack[0].astype(np.int16)), axis=2) > 30) & valid_roi
        for k in range(m)
    ]
    area_k = [int(np.count_nonzero(dk)) for dk in diff_to_first]
    union_cnt = max(1, int(np.count_nonzero(union_fg)))
    persist_frac = float(np.count_nonzero(diff_to_first[-1] & union_fg)) / union_cnt
    early_area = max(1, area_k[max(1, m // 3)])
    monotone = sum(1 for a, b in zip(area_k[1:], area_k[2:]) if b >= a * 0.97) / max(1, m - 2)
    is_drawing = (
        persist_frac >= 0.5
        and area_k[-1] >= 2.0 * early_area
        and monotone >= 0.75
        and area_k[-1] >= 0.002 * h * w
        and area_k[-1] <= 0.10 * h * w
    )
    if is_drawing:
        # Real drawing grows gradually across multiple frames (rejects 1-frame subtitle/banner popups),
        # uses thin connected strokes (rejects thick hands/arms and tiny disconnected typing glyphs).
        step_deltas = [max(0, b - a) for a, b in zip(area_k[:-1], area_k[1:])]
        max_jump_frac = (max(step_deltas) / max(1, area_k[-1])) if step_deltas else 1.0
        grow_steps = sum(1 for d in step_deltas if d >= 0.02 * area_k[-1])
        ink_u8 = diff_to_first[-1].astype(np.uint8)
        dist = cv2.distanceTransform(ink_u8, cv2.DIST_L2, 3)
        thick = 2.0 * float(np.percentile(dist[ink_u8 > 0], 90)) if np.any(ink_u8) else 99.0
        n_ink_lbl, _, ink_stats, _ = cv2.connectedComponentsWithStats(ink_u8, connectivity=8)
        ink_areas = sorted((int(ink_stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_ink_lbl)), reverse=True)
        top3_frac = sum(ink_areas[:3]) / max(1, area_k[-1])
        if (
            max_jump_frac > 0.40
            or grow_steps < max(3, (m - 1) // 2)
            or thick > max(10.0, 0.016 * w)
            or not ink_areas
            or ink_areas[0] < max(60 if w < 640 else 120, int(0.0005 * h * w))
            or top3_frac < 0.25
        ):
            is_drawing = False
    if is_drawing:
        if not _gate_only:
            ink = diff_to_first[-1]
            first_k = np.full((h, w), m - 1, dtype=np.int32)
            seen = np.zeros((h, w), dtype=bool)
            for k in range(1, m):
                newly = diff_to_first[k] & ~seen
                first_k[newly] = k
                seen |= diff_to_first[k]
            last_f = stack[-1].astype(np.float32)
            last_gray = cv2.cvtColor(stack[-1], cv2.COLOR_RGB2GRAY).astype(np.float32)
            canvas_f = 0.55 * last_f + 0.45 * (0.5 * last_gray[:, :, None] + 0.5 * 235.0)
            lut = np.array([_temporal_color(k / max(1, m - 1)) for k in range(m)], dtype=np.float32)
            ink_dil = cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
            fk = cv2.dilate(np.where(ink, first_k, 0).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.int32)
            canvas_f[ink_dil] = 0.15 * canvas_f[ink_dil] + 0.85 * lut[np.clip(fk[ink_dil], 0, m - 1)]
            canvas = np.clip(canvas_f, 0, 255).astype(np.uint8)
        centroids = []  # trajectory/S-E markers are meaningless for drawings
        valid_tracks = []
        primary_track = None

    # Orthogonal dense optical-flow diagnosis when whole-scene / camera motion dominates or foreground
    # tracking fails. Decomposes translation, radial zoom divergence, and rotational curl per step so
    # reciprocating/zoom/rotation motion never cancels to zero — and supplies lightweight camera-motion
    # telemetry even in auto mode when onion-skinning is omitted.
    med_area = float(np.median(fg_areas)) if fg_areas else 0.0
    coverage_pct_pre = round(float(np.mean(union_fg)) * 100.0, 1)
    need_flow_diag = (not is_drawing) and (not sparse_sampling) and (
        (med_area > 0.30) or (coverage_pct_pre > 40.0) or (save_unreliable and len(centroids) < 2)
    )
    flow_dx_list: list[float] = []
    flow_dy_list: list[float] = []
    camera_motion_label = ""
    if need_flow_diag:
        # Subsample to at most 9 frames so flow diagnosis stays fast (~10-18ms even on 36-frame bursts)
        f_idx = np.linspace(0, m - 1, min(m, 9)).round().astype(int).tolist()
        f_idx = sorted(set(f_idx))
        g_stack = [
            cv2.cvtColor(cv2.resize(seq[i][1], (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
            for i in f_idx
        ]
        ny_g, nx_g = np.mgrid[0:180, 0:320].astype(np.float32)
        nx_g = (nx_g - 159.5) / 160.0
        ny_g = (ny_g - 89.5) / 90.0
        r2 = nx_g * nx_g + ny_g * ny_g + 0.04
        outer_ring = (nx_g * nx_g + ny_g * ny_g) >= 0.16

        acc_fx = np.zeros((180, 320), dtype=np.float32)
        acc_fy = np.zeros((180, 320), dtype=np.float32)
        best_fx: np.ndarray | None = None
        best_fy: np.ndarray | None = None
        best_p75 = -1.0
        divs: list[float] = []
        curls: list[float] = []
        t_mags: list[float] = []
        n_pairs_f = max(1, len(g_stack) - 1)
        for k in range(len(g_stack) - 1):
            flow = cv2.calcOpticalFlowFarneback(g_stack[k], g_stack[k + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
            fx, fy = flow[:, :, 0], flow[:, :, 1]
            acc_fx += fx
            acc_fy += fy
            tx = float(np.median(fx))
            ty = float(np.median(fy))
            flow_dx_list.append(tx / 320.0)
            flow_dy_list.append(ty / 180.0)
            t_mags.append(math.hypot(tx, ty))

            rfx = fx - tx
            rfy = fy - ty
            div_k = float(np.median(((nx_g * rfx + ny_g * rfy) / r2)[outer_ring]))
            curl_k = float(np.median(((nx_g * rfy - ny_g * rfx) / r2)[outer_ring]))
            divs.append(div_k)
            curls.append(curl_k)

            p75_k = float(np.percentile(np.hypot(fx, fy), 75))
            if p75_k > best_p75:
                best_p75 = p75_k
                best_fx = fx
                best_fy = fy

        sum_tx = sum(dx * 320.0 for dx in flow_dx_list)
        sum_ty = sum(dy * 180.0 for dy in flow_dy_list)
        path_t = sum(t_mags)
        t_consistency = math.hypot(sum_tx, sum_ty) / max(1e-6, path_t) if path_t > 1e-4 else 0.0
        mean_t = path_t / n_pairs_f
        mean_div = float(np.mean(divs)) if divs else 0.0
        mean_curl = float(np.mean(curls)) if curls else 0.0
        peak_div = max((abs(d) for d in divs), default=0.0)
        peak_curl = max((abs(c) for c in curls), default=0.0)

        if abs(mean_div) >= 1.5 and abs(mean_div) >= 0.70 * max(1.0, mean_t):
            camera_motion_label = "镜头拉近/放大（Zoom In）" if mean_div > 0 else "镜头拉远/缩小（Zoom Out）"
        elif abs(mean_curl) >= 1.5 and abs(mean_curl) >= 0.70 * max(1.0, mean_t):
            camera_motion_label = "镜头顺时针旋转/视角转动" if mean_curl > 0 else "镜头逆时针旋转/视角转动"
        elif path_t >= 3.0:
            if t_consistency >= 0.55:
                pan_dir = _direction_label_zh(sum_tx / 320.0, sum_ty / 180.0, t_consistency, path_t / 250.0)
                camera_motion_label = f"全局平移（画面{pan_dir}）"
            else:
                camera_motion_label = "往复摆动/来回晃动"
        elif max(peak_div, peak_curl) >= 2.2:
            camera_motion_label = "往复缩放/3D 视口转动"
        elif best_p75 >= 1.8:
            camera_motion_label = "复杂大面积/3D 视口变化"

        # Draw optical flow arrows only when explicitly rendering unreliable motion composite (`zoom_mode="motion"`)
        # Uses coherent net flow when steady, or peak-step flow when motion reverses so arrows never cancel to zero!
        if save_unreliable and (not _gate_only):
            steady_flow = (t_consistency >= 0.55 and path_t >= 3.0) or abs(mean_div) >= 1.5 or abs(mean_curl) >= 1.5
            vis_fx = (acc_fx / n_pairs_f) if steady_flow else (best_fx if best_fx is not None else acc_fx / n_pairs_f)
            vis_fy = (acc_fy / n_pairs_f) if steady_flow else (best_fy if best_fy is not None else acc_fy / n_pairs_f)
            sx, sy = w / 320.0, h / 180.0
            for gy in range(18, 165, 22):
                for gx in range(24, 300, 32):
                    fx_v, fy_v = float(vis_fx[gy, gx]), float(vis_fy[gy, gx])
                    mag = math.hypot(fx_v, fy_v)
                    if mag >= 1.2:
                        p0 = (int(round(gx * sx)), int(round(gy * sy)))
                        scale = min(4.0, max(1.8, n_pairs_f * 0.45)) if steady_flow else 2.6
                        p1 = (int(round((gx + fx_v * scale) * sx)), int(round((gy + fy_v * scale) * sy)))
                        _draw_arrow_cv(canvas, p0, p1, (245, 158, 11), thickness=2, tip_px=10.0)

    # Draw trajectory overlay(s) for coherent subject track(s) (1..3 subjects)
    centroid_speeds: list[float] = primary_track["speeds"] if primary_track else []
    coherent_track = bool(primary_track and primary_track["coherent"])
    primary_reversals: list[tuple[int, float, float]] = []
    tracks_to_draw = valid_tracks if valid_tracks else ([primary_track] if (primary_track and coherent_track) else [])
    multi_subject = len(valid_tracks) >= 2
    subjects_meta: list[dict[str, Any]] = []

    for idx_t, tr in enumerate(tracks_to_draw, start=1):
        t_pts = tr["pts"]
        t_revs = _detect_reversals(t_pts)
        if idx_t == 1:
            primary_reversals = t_revs
        s_tag = f"S{idx_t}" if multi_subject else "S"
        e_tag = f"E{idx_t}" if multi_subject else "E"
        if not _gate_only:
            _draw_track_overlay(
                canvas,
                t_pts,
                t_revs,
                m=m,
                w=w,
                h=h,
                start_tag=s_tag,
                end_tag=e_tag,
                draw_turn_tags=not multi_subject,
            )
        if len(t_pts) >= 2:
            tdx = t_pts[-1][1] - t_pts[0][1]
            tdy = t_pts[-1][2] - t_pts[0][2]
            tplen = tr["path_len"]
            tstr = math.hypot(tdx, tdy) / max(1e-6, tplen) if tplen > 1e-4 else 1.0
            tdir = _direction_label_zh(tdx, tdy, tstr, tplen)
            if t_revs and tstr < 0.55:
                tdir = f"往复运动（{len(t_revs)}次折返）"
            subjects_meta.append(
                {
                    "id": idx_t,
                    "direction": tdir,
                    "pacing": _pacing_label_zh(tr["speeds"]),
                    "reversals": len(t_revs),
                    "start_pos": [round(t_pts[0][1], 3), round(t_pts[0][2], 3)],
                    "end_pos": [round(t_pts[-1][1], 3), round(t_pts[-1][2], 3)],
                }
            )

    # Compute structured motion telemetry
    if len(centroids) >= 2:
        sx_n, sy_n = centroids[0][1], centroids[0][2]
        ex_n, ey_n = centroids[-1][1], centroids[-1][2]
        net_dx = ex_n - sx_n
        net_dy = ey_n - sy_n
        path_len = primary_track["path_len"] if primary_track else 0.0
        net_disp = math.hypot(net_dx, net_dy)
        straightness = net_disp / max(1e-6, path_len) if path_len > 1e-4 else 1.0
        start_loc = bbox_to_loc_zh([sx_n - 0.05, sy_n - 0.05, sx_n + 0.05, sy_n + 0.05])
        end_loc = bbox_to_loc_zh([ex_n - 0.05, ey_n - 0.05, ex_n + 0.05, ey_n + 0.05])
        pacing = _pacing_label_zh(centroid_speeds)
    else:
        sx_n, sy_n, ex_n, ey_n = 0.5, 0.5, 0.5, 0.5
        net_dx = sum(flow_dx_list) if flow_dx_list else 0.0
        net_dy = sum(flow_dy_list) if flow_dy_list else 0.0
        path_len = sum(math.hypot(fx, fy) for fx, fy in zip(flow_dx_list, flow_dy_list)) if flow_dx_list else 0.0
        net_disp = math.hypot(net_dx, net_dy)
        straightness = net_disp / max(1e-6, path_len) if path_len > 1e-4 else 1.0
        start_loc = "全屏"
        end_loc = "全屏"
        pacing = _pacing_label_zh(step_energy)

    direction = _direction_label_zh(net_dx, net_dy, straightness, path_len)
    if primary_reversals and straightness < 0.55 and not multi_subject:
        direction = f"往复运动（{len(primary_reversals)}次折返）"
    elif multi_subject:
        direction = f"{len(subjects_meta)}个主体：" + " / ".join(f"#{s['id']} {s['direction']}" for s in subjects_meta)
    coverage_pct = round(float(np.mean(union_fg)) * 100.0, 1)

    # Reliability gate: the onion-skin + telemetry only make sense for coherent moving subject(s) over a
    # mostly static scene. Sparse sampling, fade-in/out transitions, camera moves, scene cuts, text editing
    # and multi-region UI changes are flagged.
    med_comps = float(np.median(comp_counts)) if comp_counts else 0.0
    mid_std = float(np.median(frame_stds)) if frame_stds else 0.0
    boundary_fade = (mid_std >= 8.0 and (frame_stds[0] < 0.65 * mid_std or frame_stds[-1] < 0.65 * mid_std)) or (
        (not is_drawing) and max(fg_areas[0], fg_areas[-1]) >= max(0.10, 5.0 * max(med_area, 0.005))
    )
    unreliable_reasons: list[str] = []
    if sparse_sampling:
        unreliable_reasons.append(f"时间采样过稀疏（帧间隔 {med_dt:.1f}s / 跨度 {span_dur:.1f}s），不适合连续残影合成")
    if boundary_fade:
        unreliable_reasons.append("首尾存在淡入/淡出或画面过渡")
    if med_area > 0.30 or coverage_pct > 40.0:
        if camera_motion_label:
            unreliable_reasons.append(f"全局/镜头运动或大面积画面变化（光流诊断：{camera_motion_label}）")
        else:
            unreliable_reasons.append("全局/镜头运动或大面积画面变化")
    if med_comps > 4.0:
        unreliable_reasons.append("多区域碎片化变化（如文字编辑/多面板 UI）")
    if len(centroids) < 3 or not coherent_track:
        unreliable_reasons.append("未能稳定追踪单一运动主体")
    elif not valid_tracks:
        unreliable_reasons.append("变化更像元素出现/淡入/切换，而非单一物体连续移动")
    reliable = not unreliable_reasons
    if is_drawing and not sparse_sampling:
        unreliable_reasons = []
        reliable = True
        direction = "逐步绘制/累积出现"
        pacing = "颜色=绘制先后"

    header_h = 0
    saved_path = ""
    if (not _gate_only) and (reliable or save_unreliable):
        st_lbl = _fmt_subsec_ts(ts_list[0])
        et_lbl = _fmt_subsec_ts(ts_list[-1])
        if is_drawing:
            title = f"Drawing Order | {st_lbl} -> {et_lbl} ({m}f) | 笔画颜色=出现先后：蓝(先) → 红(后)"
        elif reliable:
            title = f"Motion Composite | {st_lbl} -> {et_lbl} ({m}f) | {direction} · {pacing}"
        else:
            title = f"Motion Composite | {st_lbl} -> {et_lbl} ({m}f) | 低可信：{unreliable_reasons[0]}，请以连拍为准"
        final_pil, header_h = _draw_header_with_gradient(canvas, title, st_lbl[:5], et_lbl[:5], show_gradient=True)

        fname = f"motion_{int(ts_list[0]):05d}s_{int(ts_list[-1]):05d}s_{m}f.jpg"
        out_path = out_dir / fname
        final_pil.save(out_path, format="JPEG", quality=91, optimize=True)
        saved_path = str(out_path.resolve())

    return {
        "path": saved_path,
        "header_h": header_h,
        "start": round(ts_list[0], 2),
        "end": round(ts_list[-1], 2),
        "duration_sec": round(max(0.0, ts_list[-1] - ts_list[0]), 2),
        "frame_count": m,
        "motion_coverage_pct": coverage_pct,
        "dominant_direction": direction,
        "pacing": pacing,
        "net_dx": round(net_dx, 3),
        "net_dy": round(net_dy, 3),
        "path_length": round(path_len, 3),
        "straightness": round(straightness, 3),
        "start_pos": [round(sx_n, 3), round(sy_n, 3)],
        "end_pos": [round(ex_n, 3), round(ey_n, 3)],
        "start_loc": start_loc,
        "end_loc": end_loc,
        "tracked_points": len(centroids),
        "reversals": len(primary_reversals),
        "subject_count": len(subjects_meta) if reliable and not is_drawing else 0,
        "subjects": subjects_meta if multi_subject else [],
        "reliable": reliable,
        "mode": "drawing_order" if is_drawing else "onion_skin",
        "camera_motion": camera_motion_label,
        "unreliable_reasons": unreliable_reasons,
        "median_components": round(med_comps, 1),
    }


# ---------------------------------------------------------------------------
# Scroll Panorama Stitching
# ---------------------------------------------------------------------------


def _detect_scroll_viewport(grays: list[np.ndarray], from_badged: bool = False) -> tuple[int, int, int, int]:
    """Automatically isolates the scrolling viewport rectangle (excluding static chrome like sidebar/terminal)."""
    h, w = grays[0].shape
    acc = np.zeros((h, w), dtype=np.float32)
    acc_max = np.zeros((h, w), dtype=np.float32)
    for k in range(len(grays) - 1):
        d = np.abs(grays[k + 1] - grays[k])
        acc += d
        np.maximum(acc_max, d, out=acc_max)
    acc /= max(1, len(grays) - 1)
    if from_badged:
        acc[: int(h * 0.12), : int(w * 0.30)] = 0.0
        acc_max[: int(h * 0.12), : int(w * 0.30)] = 0.0

    nz = acc[acc > 1.5]
    if len(nz) < 100:
        return (0, 0, w, h)
    thr = max(3.5, float(np.percentile(nz, 35)))
    mask = (acc >= thr).astype(np.uint8) * 255
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, w // 32), max(9, h // 18)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    num_lbl, _labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best_box: tuple[int, int, int, int] | None = None
    best_area = 0
    for lid in range(1, num_lbl):
        x, y, bw, bh, area = [int(v) for v in stats[lid]]
        if bw >= int(w * 0.22) and bh >= int(h * 0.22) and area > best_area:
            best_area = area
            best_box = (x, y, x + bw, y + bh)

    if best_box is None:
        return (0, 0, w, h)
    x0, y0, x1, y1 = best_box
    # Extend horizontally to every column inside the viewport rows that changed at ANY step
    # (short code lines leave the right side quiet on average, but long lines still sweep through it)
    band = acc_max[y0:y1, :]
    col_active = np.mean(band >= 12.0, axis=0) >= 0.02
    cols = np.where(col_active)[0]
    if len(cols) > 0:
        # Grow contiguously from the core box, tolerating small text gaps (<= 24px)
        gx0, gx1 = x0, x1
        active_set = set(int(c) for c in cols)
        gap = 0
        c = x1
        while c < w:
            if c in active_set:
                gx1 = c + 1
                gap = 0
            else:
                gap += 1
                if gap > 24:
                    break
            c += 1
        gap = 0
        c = x0 - 1
        while c >= 0:
            if c in active_set:
                gx0 = c
                gap = 0
            else:
                gap += 1
                if gap > 24:
                    break
            c -= 1
        x0, x1 = gx0, gx1
    # Generous horizontal safety pad so outermost characters aren't clipped; keep vertical bounds tight
    pad_x = 10 if (x1 - x0 > 80) else 0
    pad_y = 2 if (y1 - y0 > 60) else 0
    return (
        max(0, x0 - pad_x),
        min(y1 - 16, y0 + pad_y),
        min(w, x1 + pad_x),
        max(y0 + 16, y1 - pad_y),
    )


def _overlap_ncc(prev_g: np.ndarray, cur_g: np.ndarray, dy: int) -> float:
    """NCC of the overlapping region implied by vertical shift dy (dy<0: content moved up)."""
    vh = prev_g.shape[0]
    ov = vh - abs(dy)
    if ov < max(12, int(vh * 0.18)):
        return -1.0
    if dy <= 0:
        a = prev_g[abs(dy):, :]
        b = cur_g[:ov, :]
    else:
        a = prev_g[:ov, :]
        b = cur_g[dy:, :]
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if den < 1e-6:
        return -1.0
    return float((a * b).sum() / den)


def _estimate_vertical_shift(prev_g: np.ndarray, cur_g: np.ndarray) -> tuple[int, int, float, float]:
    """Estimates vertical scroll shift (dy, dx, corr, gain) up to ~80% of viewport height.

    Multiple template strips propose candidate shifts; each candidate is VALIDATED by the NCC of the
    whole overlapping region (guards against false matches on repetitive code/text).
    Returned `corr` is the validated overlap NCC. Sign: dy < 0 means content moved UP (scrolled DOWN).
    """
    vh, vw = prev_g.shape
    if vh < 40 or vw < 40:
        return 0, 0, 0.0, 0.0

    pad_x = max(2, min(10, vw // 20))
    zero_ncc = _overlap_ncc(prev_g, cur_g, 0)
    candidates: dict[int, int] = {}

    def _propose(t_y0: int, t_y1: int, s_y0: int, s_y1: int, top_k: int = 3) -> None:
        tpl = prev_g[t_y0:t_y1, pad_x : vw - pad_x]
        if tpl.shape[0] < 10 or float(np.std(tpl)) < 2.5:
            return
        search = cur_g[s_y0:s_y1, :]
        if search.shape[0] < tpl.shape[0] or search.shape[1] < tpl.shape[1]:
            return
        res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
        col = res[:, :].max(axis=1)
        order = np.argsort(-col)[: top_k * 4]
        picked = 0
        for r_idx in order:
            dy = int(s_y0 + r_idx - t_y0)
            if any(abs(dy - e) <= 2 for e in candidates):
                continue
            dx = int(np.argmax(res[r_idx]) - pad_x)
            candidates[dy] = dx
            picked += 1
            if picked >= top_k:
                break

    # Strips: lower band (scroll down), upper band (scroll up), thin bottom/top bands for large shifts
    _propose(int(vh * 0.55), int(vh * 0.90), 0, int(vh * 0.90))
    _propose(int(vh * 0.10), int(vh * 0.45), int(vh * 0.10), vh)
    _propose(int(vh * 0.78), int(vh * 0.97), 0, int(vh * 0.97))
    _propose(int(vh * 0.03), int(vh * 0.22), int(vh * 0.03), vh)

    best_dy, best_dx, best_ncc, best_score = 0, 0, -1.0, -9.0
    for dy, dx in candidates.items():
        if abs(dy) < 2:
            continue
        ncc = _overlap_ncc(prev_g, cur_g, dy)
        # Tiny preference for larger overlaps when NCCs tie (repetitive text)
        score = ncc + 0.02 * (1.0 - abs(dy) / vh)
        if score > best_score:
            best_dy, best_dx, best_ncc, best_score = dy, dx, ncc, score
    if best_ncc <= -1.0:
        return 0, 0, 0.0, 0.0
    return best_dy, best_dx, float(best_ncc), float(best_ncc - zero_ncc)


def stitch_scroll_panorama(
    frames: list[dict[str, Any]] | list[tuple[float, np.ndarray]],
    out_dir: Path,
    viewport_bbox: tuple[float, float, float, float] | None = None,
    max_width: int = 1280,
    max_canvas_height: int = 6000,
    min_valid_steps: int = 2,
) -> dict[str, Any] | None:
    """Stitches consecutive scrolling frames into a single tall vertical panorama image.

    Automatically isolates the scrolling viewport (excluding fixed sidebars/bars/terminals),
    measures exact per-step vertical pixel displacement, and blends newly revealed strips
    with timestamp tick markers on a left gutter. Returns None if frames are not coherent scrolling.
    """
    if len(frames) < 2:
        return None

    # Fast <=480px proxy pre-screen for high-res inputs: rejects non-scrolling bursts in ~20ms instead of ~1.8s
    # while preserving exact full-resolution stitching whenever real scrolling is present.
    _, src_w = _peek_timestamps_and_width(frames)
    if max_width > 640 and src_w > 640:
        p_seq, p_badged = _load_rgb_sequence(frames, max_width=480)
        if len(p_seq) < 2:
            return None
        ph, pw = p_seq[0][1].shape[:2]
        p_grays = [cv2.cvtColor(pair[1], cv2.COLOR_RGB2GRAY).astype(np.float32) for pair in p_seq]
        if viewport_bbox is not None:
            px0 = max(0, int(round(viewport_bbox[0] * pw)))
            py0 = max(0, int(round(viewport_bbox[1] * ph)))
            px1 = min(pw, int(round(viewport_bbox[2] * pw)))
            py1 = min(ph, int(round(viewport_bbox[3] * ph)))
            if px1 - px0 < 40 or py1 - py0 < 40:
                px0, py0, px1, py1 = _detect_scroll_viewport(p_grays, from_badged=p_badged)
        else:
            px0, py0, px1, py1 = _detect_scroll_viewport(p_grays, from_badged=p_badged)
        p_crops = [g[py0:py1, px0:px1] for g in p_grays]
        p_hits = 0
        for k in range(1, len(p_crops)):
            dy, dx, corr, gain = _estimate_vertical_shift(p_crops[k - 1], p_crops[k])
            if abs(dy) >= 2 and abs(dx) <= max(4, int(abs(dy) * 0.30)) and corr >= 0.72 and gain >= 0.14:
                p_hits += 1
        if p_hits < min_valid_steps:
            return None

    seq, from_badged = _load_rgb_sequence(frames, max_width=max_width)
    m = len(seq)
    if m < 2:
        return None

    ts_list = [pair[0] for pair in seq]
    h, w = seq[0][1].shape[:2]
    grays = [cv2.cvtColor(pair[1], cv2.COLOR_RGB2GRAY).astype(np.float32) for pair in seq]

    if viewport_bbox is not None:
        vx0 = max(0, int(round(viewport_bbox[0] * w)))
        vy0 = max(0, int(round(viewport_bbox[1] * h)))
        vx1 = min(w, int(round(viewport_bbox[2] * w)))
        vy1 = min(h, int(round(viewport_bbox[3] * h)))
        if vx1 - vx0 < 40 or vy1 - vy0 < 40:
            vx0, vy0, vx1, vy1 = _detect_scroll_viewport(grays, from_badged=from_badged)
    else:
        vx0, vy0, vx1, vy1 = _detect_scroll_viewport(grays, from_badged=from_badged)

    vw, vh = vx1 - vx0, vy1 - vy0
    crops_rgb = [pair[1][vy0:vy1, vx0:vx1] for pair in seq]
    crops_g = [g[vy0:vy1, vx0:vx1] for g in grays]

    def _measure(cg: list[np.ndarray]) -> list[tuple[int, int, float, float]]:
        out_steps: list[tuple[int, int, float, float]] = []
        for k in range(1, m):
            dy, dx, corr, gain = _estimate_vertical_shift(cg[k - 1], cg[k])
            if abs(dy) >= 4 and abs(dx) <= max(4, int(abs(dy) * 0.25)) and corr >= 0.80 and gain >= 0.20:
                out_steps.append((k, dy, corr, gain))
        return out_steps

    # Measure pairwise vertical shifts
    step_shifts = _measure(crops_g)
    if len(step_shifts) < min_valid_steps:
        return None

    # Trim fixed bands at the top/bottom of the viewport (status bars, burned-in subtitles, sticky headers):
    # each top-half row looks inward (y + |dy|) and each bottom-half row looks inward (y - |dy|) so rows
    # that genuinely scrolled out of frame never falsely vote "fixed" on large scroll steps.
    fixed_votes = np.zeros(vh, dtype=np.float32)
    valid_votes = np.zeros(vh, dtype=np.float32)
    half_h = vh // 2
    for k, dy, _, _ in step_shifts:
        a, b = crops_g[k - 1], crops_g[k]
        s = abs(dy)
        err_static = np.abs(a - b).mean(axis=1)
        err_shift = np.zeros(vh, dtype=np.float32)
        has_shift = np.zeros(vh, dtype=bool)
        top_lim = min(half_h, vh - s)
        bot_start = max(half_h, s)
        if dy < 0:
            if top_lim > 0:
                err_shift[:top_lim] = np.abs(b[:top_lim] - a[s : s + top_lim]).mean(axis=1)
                has_shift[:top_lim] = True
            if bot_start < vh:
                err_shift[bot_start:] = np.abs(a[bot_start:] - b[bot_start - s : vh - s]).mean(axis=1)
                has_shift[bot_start:] = True
        else:
            if top_lim > 0:
                err_shift[:top_lim] = np.abs(a[:top_lim] - b[s : s + top_lim]).mean(axis=1)
                has_shift[:top_lim] = True
            if bot_start < vh:
                err_shift[bot_start:] = np.abs(b[bot_start:] - a[bot_start - s : vh - s]).mean(axis=1)
                has_shift[bot_start:] = True
        # A row votes "fixed" when staying put explains it (much) better than scrolling inward
        vote = has_shift & (err_static <= 12.0) & ((err_static + 2.0) < 0.6 * err_shift)
        fixed_votes += vote.astype(np.float32)
        valid_votes += has_shift.astype(np.float32)
    fixed_row = (valid_votes >= 1.0) & (fixed_votes >= 0.6 * np.maximum(1.0, valid_votes))
    top_cut = 0
    while top_cut < int(vh * 0.4) and fixed_row[top_cut]:
        top_cut += 1
    bot_cut = 0
    while bot_cut < int(vh * 0.4) and fixed_row[vh - 1 - bot_cut]:
        bot_cut += 1
    # Also cut an interior fixed band that touches the bottom edge region (subtitle above a status bar)
    if bot_cut == 0 or bot_cut < int(vh * 0.4):
        y = vh - 1 - bot_cut
        lowest_scroll_row = y
        tail_fixed = int(np.count_nonzero(fixed_row[int(vh * 0.6):]))
        if tail_fixed >= int(vh * 0.4 * 0.25):
            # find first row (from 60% height downward) after which >=70% of rows are fixed
            for yy in range(int(vh * 0.6), vh):
                if np.mean(fixed_row[yy:]) >= 0.7:
                    lowest_scroll_row = yy
                    break
            bot_cut = max(bot_cut, vh - lowest_scroll_row)
    if top_cut >= 6 or bot_cut >= 6:
        ny0, ny1 = top_cut, vh - bot_cut
        if ny1 - ny0 >= 60:
            crops_rgb = [c[ny0:ny1] for c in crops_rgb]
            crops_g = [c[ny0:ny1] for c in crops_g]
            vy0, vy1 = vy0 + ny0, vy0 + ny1
            vh = vy1 - vy0
            step_shifts = _measure(crops_g)
            if len(step_shifts) < min_valid_steps:
                return None

    # Determine dominant vertical scroll direction
    down_px = sum(-dy for _, dy, _, _ in step_shifts if dy < 0)
    up_px = sum(dy for _, dy, _, _ in step_shifts if dy > 0)
    if max(down_px, up_px) < max(20, int(vh * 0.20)):
        return None
    direction = "down" if down_px >= up_px else "up"

    # Build relative vertical positions via anchor-relative chaining so skipped blurry frames or
    # temporary back-scroll jitter NEVER accumulate stale (k-1)->k offsets onto an earlier anchor!
    raw_step_map: dict[tuple[int, int], tuple[int, float, float]] = {
        (k - 1, k): (dy, corr, gain) for k, dy, corr, gain in step_shifts
    }
    start_k = min((k - 1 for k, _, _, _ in step_shifts), default=0)
    placements: list[tuple[int, int]] = [(start_k, 0)]  # (frame_idx, doc_y)
    anchor_k = start_k
    anchor_y = 0
    min_cov_y = 0
    max_cov_y = 0
    valid_steps = 0
    corrs: list[float] = []
    gains: list[float] = []
    for k in range(start_k + 1, m):
        if (anchor_k, k) in raw_step_map:
            dy, corr, gain = raw_step_map[(anchor_k, k)]
        else:
            # Direct re-estimation against the actual last anchored frame `anchor_k`
            dy_est, dx_est, corr_est, gain_est = _estimate_vertical_shift(crops_g[anchor_k], crops_g[k])
            if not (
                abs(dy_est) >= 4
                and abs(dx_est) <= max(4, int(abs(dy_est) * 0.25))
                and corr_est >= 0.80
                and gain_est >= 0.20
            ):
                continue
            dy, corr, gain = dy_est, corr_est, gain_est

        # Content moving UP (dy < 0) means scrolling DOWN (+y in document space)
        new_y = anchor_y - dy
        if direction == "down":
            if new_y + vh > max_canvas_height:
                break
            if new_y < min_cov_y - vh:
                continue
            anchor_k = k
            anchor_y = new_y
            if new_y >= max_cov_y + 4:
                max_cov_y = new_y
                placements.append((k, new_y))
                valid_steps += 1
                corrs.append(corr)
                gains.append(gain)
        else:
            if abs(new_y) + vh > max_canvas_height:
                break
            if new_y > max_cov_y + vh:
                continue
            anchor_k = k
            anchor_y = new_y
            if new_y <= min_cov_y - 4:
                min_cov_y = new_y
                placements.append((k, new_y))
                valid_steps += 1
                corrs.append(corr)
                gains.append(gain)

    if valid_steps < min_valid_steps:
        return None
    # Single-step panoramas need extra-high confidence to prevent false matches on hand/camera shifts
    if valid_steps == 1 and (corrs[0] < 0.88 or gains[0] < 0.25):
        return None

    # Normalize offsets so top of document is y = 0
    min_y = min(y for _, y in placements)
    norm_placements = [(k, y - min_y) for k, y in placements]
    norm_placements.sort(key=lambda item: item[1])
    total_h = max(y + vh for _, y in norm_placements)
    total_scroll_px = total_h - vh

    # Composite cleanly onto raw document canvas with subtle seam feathering
    doc = np.zeros((total_h, vw, 3), dtype=np.float32)
    filled_bottom = 0
    ticks: list[tuple[int, str]] = []

    for idx_p, (k, y0) in enumerate(norm_placements):
        crop = crops_rgb[k].astype(np.float32)
        if idx_p == 0:
            doc[y0 : y0 + vh, :] = crop
            filled_bottom = y0 + vh
            ticks.append((y0 + 4, _fmt_subsec_ts(ts_list[k])[:5]))
        else:
            # Blend a thin seam band right above `filled_bottom` and paste newly revealed bottom strip cleanly
            new_start = max(y0, filled_bottom)
            feather = min(8, max(0, new_start - y0), max(0, filled_bottom - y0))
            if feather > 0:
                blend_y0 = new_start - feather
                w_ramp = np.linspace(0.0, 1.0, feather, dtype=np.float32)[:, None, None]
                src_slice = crop[blend_y0 - y0 : new_start - y0]
                doc[blend_y0:new_start] = (1.0 - w_ramp) * doc[blend_y0:new_start] + w_ramp * src_slice
            if y0 + vh > new_start:
                doc[new_start : y0 + vh] = crop[new_start - y0 : vh]
                ticks.append((new_start + 2, _fmt_subsec_ts(ts_list[k])[:5]))
                filled_bottom = y0 + vh

    doc_u8 = np.clip(doc, 0, 255).astype(np.uint8)

    # Compose annotated panorama with left timestamp gutter + header bar
    gutter_w = 64
    body = np.full((total_h, gutter_w + vw, 3), (22, 30, 46), dtype=np.uint8)
    body[:, gutter_w:] = doc_u8

    st_lbl = _fmt_subsec_ts(ts_list[0])[:5]
    et_lbl = _fmt_subsec_ts(ts_list[-1])[:5]
    dir_zh = "向下滚动" if direction == "down" else "向上滚动"
    ratio = round(total_h / max(1, vh), 2)
    title = f"Scroll Panorama | {st_lbl} -> {et_lbl} | {dir_zh} +{total_scroll_px}px ({ratio}x 视口)"
    final_pil, header_h = _draw_header_with_gradient(body, title, "", "", show_gradient=False)

    draw = ImageDraw.Draw(final_pil)
    tick_font, _ = _load_badge_font(12, has_non_ascii=False)
    last_tick_y = -999
    for ty, t_lbl in ticks:
        if ty - last_tick_y < 22:
            continue
        py = header_h + ty
        draw.line([(gutter_w - 8, py), (gutter_w, py)], fill=(56, 189, 248), width=2)
        draw.text((6, max(header_h + 2, py - 6)), t_lbl, fill=(148, 163, 184), font=tick_font)
        last_tick_y = ty
    draw.line([(gutter_w - 1, header_h), (gutter_w - 1, header_h + total_h)], fill=(51, 65, 85), width=1)

    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"panorama_{int(ts_list[0]):05d}s_{int(ts_list[-1]):05d}s.jpg"
    out_path = out_dir / fname
    final_pil.save(out_path, format="JPEG", quality=92, optimize=True)

    return {
        "path": str(out_path.resolve()),
        "start": round(ts_list[0], 2),
        "end": round(ts_list[-1], 2),
        "direction": direction,
        "total_scroll_px": int(total_scroll_px),
        "viewport_bbox": [round(vx0 / w, 3), round(vy0 / h, 3), round(vx1 / w, 3), round(vy1 / h, 3)],
        "viewport_h": int(vh),
        "viewport_w": int(vw),
        "stitched_h": int(total_h),
        "height_ratio": ratio,
        "stitched_steps": int(valid_steps),
        "mean_corr": round(float(np.mean(corrs)), 3),
        "gutter_w": gutter_w,
        "header_h": header_h,
    }
