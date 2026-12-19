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


def build_motion_composite(
    frames: list[dict[str, Any]] | list[tuple[float, np.ndarray]],
    out_dir: Path,
    max_width: int = 1280,
) -> dict[str, Any] | None:
    """Synthesizes a color-coded onion-skin motion composite + trajectory + telemetry from >= 3 burst frames.

    Color encodes time: Blue (Start) -> Cyan -> Amber -> Red (End).
    """
    seq, from_badged = _load_rgb_sequence(frames, max_width=max_width)
    m = len(seq)
    if m < 3:
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    ts_list = [pair[0] for pair in seq]
    stack = np.stack([pair[1] for pair in seq], axis=0)  # (M, H, W, 3) uint8
    h, w = stack.shape[1], stack.shape[2]

    # Clean static background via temporal median (slightly muted so temporal overlays pop)
    bg_f = np.median(stack, axis=0).astype(np.float32)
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

    centroids: list[tuple[int, float, float]] = []
    track_areas: list[float] = []
    fg_areas: list[float] = []
    comp_counts: list[int] = []
    step_energy: list[float] = []
    union_fg = np.zeros((h, w), dtype=bool)

    for k in range(m):
        u = k / max(1, m - 1)
        col = np.array(_temporal_color(u), dtype=np.float32)
        cur_f = stack[k].astype(np.float32)

        diff_bg = np.max(np.abs(cur_f - bg_f), axis=2)
        if k == 0:
            adj_diff = step_diffs[0]
        elif k == m - 1:
            adj_diff = step_diffs[-1]
        else:
            adj_diff = np.maximum(step_diffs[k - 1], step_diffs[k])

        if k > 0:
            se = float(np.mean(step_diffs[k - 1][valid_roi])) / 255.0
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
        comp_candidates: list[tuple[int, int, float, float]] = []
        for lid in range(1, num_lbl):
            area_px = int(stats[lid, cv2.CC_STAT_AREA])
            if area_px < 16:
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
                comp_candidates.append((area_px, lid, float(xs.mean()), float(ys.mean())))
        comp_counts.append(len(comp_candidates))

        fg_bool = fg_mask > 0
        area_frac = float(np.mean(fg_bool))
        fg_areas.append(area_frac)
        union_fg |= fg_bool

        if comp_candidates and area_frac < 0.65:
            # Track the largest coherent moving component (preferring spatial continuity over far UI clicks)
            if centroids:
                prev_cx, prev_cy = centroids[-1][1], centroids[-1][2]
                best_comp = max(
                    comp_candidates,
                    key=lambda c: c[0] / (1.0 + 4.0 * math.hypot(c[2] / w - prev_cx, c[3] / h - prev_cy)),
                )
            else:
                best_comp = max(comp_candidates, key=lambda c: c[0])
            centroids.append((k, best_comp[2] / w, best_comp[3] / h))
            track_areas.append(float(best_comp[0]))

        # Paint time-tinted translucent silhouette + crisp 1px contour outline
        # (light tint keeps the subject's own colour readable; time is carried mainly by the contour colour)
        if fg_bool.any():
            alpha = 0.55 + 0.35 * u
            tinted = 0.35 * col[None, :] + 0.65 * cur_f[fg_bool]
            canvas_f[fg_bool] = (1.0 - alpha) * canvas_f[fg_bool] + alpha * tinted
            contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            col_int = tuple(int(c) for c in col)
            canvas_u8_tmp = np.clip(canvas_f, 0, 255).astype(np.uint8)
            cv2.drawContours(canvas_u8_tmp, contours, -1, col_int, thickness=max(1, w // 640), lineType=cv2.LINE_AA)
            canvas_f = canvas_u8_tmp.astype(np.float32)

    canvas = np.clip(canvas_f, 0, 255).astype(np.uint8)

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
        # Real ink is thin connected strokes: reject thick blobs (hands/arms) AND tiny disconnected text glyphs (typing)
        ink_u8 = diff_to_first[-1].astype(np.uint8)
        dist = cv2.distanceTransform(ink_u8, cv2.DIST_L2, 3)
        thick = 2.0 * float(np.percentile(dist[ink_u8 > 0], 90)) if np.any(ink_u8) else 99.0
        n_ink_lbl, _, ink_stats, _ = cv2.connectedComponentsWithStats(ink_u8, connectivity=8)
        ink_areas = sorted((int(ink_stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_ink_lbl)), reverse=True)
        top3_frac = sum(ink_areas[:3]) / max(1, area_k[-1])
        if (
            thick > max(10.0, 0.016 * w)
            or not ink_areas
            or ink_areas[0] < max(120, int(0.0005 * h * w))
            or top3_frac < 0.25
        ):
            is_drawing = False
    if is_drawing:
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

    # Sparse optical flow arrows when whole-scene / camera motion dominates or foreground mask is fragmented
    med_area = float(np.median(fg_areas)) if fg_areas else 0.0
    use_flow_arrows = (not is_drawing) and ((med_area > 0.30) or (len(centroids) < 2))
    flow_dx_list: list[float] = []
    flow_dy_list: list[float] = []
    if use_flow_arrows:
        g_stack = [cv2.cvtColor(cv2.resize(pair[1], (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY) for pair in seq]
        acc_fx = np.zeros((180, 320), dtype=np.float32)
        acc_fy = np.zeros((180, 320), dtype=np.float32)
        for k in range(m - 1):
            flow = cv2.calcOpticalFlowFarneback(g_stack[k], g_stack[k + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
            acc_fx += flow[:, :, 0]
            acc_fy += flow[:, :, 1]
            flow_dx_list.append(float(np.median(flow[:, :, 0])) / 320.0)
            flow_dy_list.append(float(np.median(flow[:, :, 1])) / 180.0)
        mean_fx = acc_fx / max(1, m - 1)
        mean_fy = acc_fy / max(1, m - 1)
        sx, sy = w / 320.0, h / 180.0
        for gy in range(18, 165, 22):
            for gx in range(24, 300, 32):
                fx, fy = float(mean_fx[gy, gx]), float(mean_fy[gy, gx])
                mag = math.hypot(fx, fy)
                if mag >= 1.2:
                    p0 = (int(round(gx * sx)), int(round(gy * sy)))
                    scale = min(4.0, max(1.8, (m - 1) * 0.45))
                    p1 = (int(round((gx + fx * scale) * sx)), int(round((gy + fy * scale) * sy)))
                    _draw_arrow_cv(canvas, p0, p1, (245, 158, 11), thickness=2, tip_px=10.0)

    # Draw centroid trajectory polyline with spacing dots + Start/End markers (breaking on wild UI jumps)
    centroid_speeds: list[float] = []
    jump_breaks = 0
    coherent_track = False
    if len(centroids) >= 2:
        pts_px = [(k, int(round(cx * w)), int(round(cy * h)), cx, cy) for k, cx, cy in centroids]
        jump_breaks = 0
        for idx_p in range(1, len(pts_px)):
            k0, x0, y0, cx0, cy0 = pts_px[idx_p - 1]
            k1, x1, y1, cx1, cy1 = pts_px[idx_p]
            dk = max(1, k1 - k0)
            step_d = math.hypot(cx1 - cx0, cy1 - cy0)
            if step_d > 0.38:
                jump_breaks += 1
                continue
            centroid_speeds.append(step_d / dk)

        # Only draw connected trajectory lines if motion is coherent (not multi-panel UI focus jumping)
        coherent_track = len(centroid_speeds) >= 1 and jump_breaks <= max(1, len(pts_px) // 5)
        if coherent_track:
            for idx_p in range(1, len(pts_px)):
                k0, x0, y0, cx0, cy0 = pts_px[idx_p - 1]
                k1, x1, y1, cx1, cy1 = pts_px[idx_p]
                if math.hypot(cx1 - cx0, cy1 - cy0) > 0.38:
                    continue
                col_seg = _temporal_color(k1 / max(1, m - 1))
                cv2.line(canvas, (x0, y0), (x1, y1), (15, 23, 42), thickness=4, lineType=cv2.LINE_AA)
                if idx_p == len(pts_px) - 1 or (idx_p % max(1, len(pts_px) // 3) == 0):
                    _draw_arrow_cv(canvas, (x0, y0), (x1, y1), col_seg, thickness=2, tip_px=11.0)
                else:
                    cv2.line(canvas, (x0, y0), (x1, y1), col_seg, thickness=2, lineType=cv2.LINE_AA)

            for idx_p, (k, px, py, _, _) in enumerate(pts_px):
                col_dot = _temporal_color(k / max(1, m - 1))
                r = 7 if idx_p in (0, len(pts_px) - 1) else 4
                cv2.circle(canvas, (px, py), r + 1, (15, 23, 42), -1, lineType=cv2.LINE_AA)
                cv2.circle(canvas, (px, py), r, col_dot, -1, lineType=cv2.LINE_AA)
                if idx_p == 0:
                    cv2.putText(canvas, "S", (px - 4, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
                elif idx_p == len(pts_px) - 1:
                    cv2.putText(canvas, "E", (px - 4, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)

    # Compute structured motion telemetry
    if len(centroids) >= 2:
        sx_n, sy_n = centroids[0][1], centroids[0][2]
        ex_n, ey_n = centroids[-1][1], centroids[-1][2]
        net_dx = ex_n - sx_n
        net_dy = ey_n - sy_n
        path_len = sum(
            math.hypot(centroids[i][1] - centroids[i - 1][1], centroids[i][2] - centroids[i - 1][2])
            for i in range(1, len(centroids))
        )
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
    coverage_pct = round(float(np.mean(union_fg)) * 100.0, 1)

    # Reliability gate: the onion-skin + telemetry only make sense for a coherent moving subject over a
    # mostly static scene. Camera moves, scene cuts, text editing and multi-region UI changes are flagged.
    med_comps = float(np.median(comp_counts)) if comp_counts else 0.0
    unreliable_reasons: list[str] = []
    if med_area > 0.30 or coverage_pct > 40.0:
        unreliable_reasons.append("全局/镜头运动或大面积画面变化")
    if med_comps > 4.0:
        unreliable_reasons.append("多区域碎片化变化（如文字编辑/多面板 UI）")
    if len(centroids) < 3 or not coherent_track:
        unreliable_reasons.append("未能稳定追踪单一运动主体")
    else:
        # Subject continuity: a genuinely moving object is present in most frames with a stable size and
        # small per-step jumps. Pop-ins / fades / subtitle swaps produce unrelated blobs that the tracker
        # would otherwise chain into a fake trajectory.
        cont_ok = 0
        n_pairs = 0
        for i in range(1, len(centroids)):
            k0, cx0, cy0 = centroids[i - 1]
            k1, cx1, cy1 = centroids[i]
            a0, a1 = max(1.0, track_areas[i - 1]), max(1.0, track_areas[i])
            ratio = a1 / a0
            d_px = math.hypot((cx1 - cx0) * w, (cy1 - cy0) * h)
            lim = max(3.0 * math.sqrt(max(a0, a1)), 0.12 * w) * max(1, k1 - k0)
            n_pairs += 1
            if 0.4 <= ratio <= 2.5 and d_px <= lim and k1 - k0 <= 2:
                cont_ok += 1
        presence = len(centroids) / max(1, m)
        continuity = cont_ok / max(1, n_pairs)
        if presence < 0.6 or continuity < 0.7:
            unreliable_reasons.append("变化更像元素出现/淡入/切换，而非单一物体连续移动")
    reliable = not unreliable_reasons
    if is_drawing:
        unreliable_reasons = []
        reliable = True
        direction = "逐步绘制/累积出现"
        pacing = "颜色=绘制先后"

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

    return {
        "path": str(out_path.resolve()),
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
        "reliable": reliable,
        "mode": "drawing_order" if is_drawing else "onion_skin",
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

    def _measure(cg: list[np.ndarray]) -> list[tuple[int, int, float]]:
        out_steps: list[tuple[int, int, float]] = []
        for k in range(1, m):
            dy, dx, corr, gain = _estimate_vertical_shift(cg[k - 1], cg[k])
            if abs(dy) >= 4 and abs(dx) <= max(4, int(abs(dy) * 0.25)) and corr >= 0.80 and gain >= 0.20:
                out_steps.append((k, dy, corr))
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
    for k, dy, _ in step_shifts:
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
    down_px = sum(-dy for _, dy, _ in step_shifts if dy < 0)
    up_px = sum(dy for _, dy, _ in step_shifts if dy > 0)
    if max(down_px, up_px) < max(20, int(vh * 0.20)):
        return None
    direction = "down" if down_px >= up_px else "up"

    # Build relative vertical positions for each frame along dominant direction
    placements: list[tuple[int, int]] = [(0, 0)]  # (frame_idx, y_offset)
    cur_y = 0
    valid_steps = 0
    corrs: list[float] = []
    for k, dy, corr in step_shifts:
        if direction == "down" and dy < 0:
            step_px = -dy
            if cur_y + vh + step_px > max_canvas_height:
                break
            cur_y += step_px
            placements.append((k, cur_y))
            valid_steps += 1
            corrs.append(corr)
        elif direction == "up" and dy > 0:
            step_px = dy
            if abs(cur_y - step_px) + vh > max_canvas_height:
                break
            cur_y -= step_px
            placements.append((k, cur_y))
            valid_steps += 1
            corrs.append(corr)

    if valid_steps < min_valid_steps:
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
