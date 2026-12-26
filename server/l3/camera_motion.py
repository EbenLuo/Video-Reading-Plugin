"""Pillar 1-Lite: Robust UI chrome masking, shot boundary detection (hard + gradual),
unique-cel dedup, and Moving-Subset + Global Dual-Model (H vs F USAC_MAGSAC) camera classifier.

Hardened after adversarial real-video testing:
1. Robust p90-p10 static UI chrome mask + largest-connected-component viewport bbox + letterbox separation.
2. Moving-subset Dual H vs F rescues 3D viewport orbits inside Blender/CAD UI chrome where 80%+ of
   frame pixels are stationary grey background/panels.
3. dt/FPS-normalized displacement & strict jitter gating prevent 2fps DAVIS collapse into `handheld_shaky`
   and prevent static-tripod + moving-foreground shots (`breakdance`, `judo`) from being misclassified.
4. Supports vertical + horizontal 1D scroll (including borderless terminals) and gradual cuts (dissolve/fade).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
import threading
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

CAMERA_MODES = (
    "static_2d",
    "planar_pan_zoom",
    "scroll_1d",
    "3d_parallax_or_orbit",
    "handheld_shaky",
    "2d_animation_stepped",
    "scene_cut",
)


@dataclass
class ShotMotionSummary:
    shot_id: int
    start_idx: int
    end_idx: int
    start_sec: float
    end_sec: float
    camera_mode: str
    confidence: float
    has_static_ui_chrome: bool
    static_ui_ratio: float
    active_viewport_bbox: list[float]  # [x0, y0, x1, y1] normalized
    mean_h_inlier_ratio: float
    mean_f_inlier_ratio: float
    mean_tx_px: float
    mean_ty_px: float
    mean_scale_delta: float
    dup_cel_ratio: float
    flat_pixel_ratio: float
    jitter_ratio: float
    motion_energy_mean: float
    motion_energy_max: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "shot_id": self.shot_id,
            "start_idx": self.start_idx,
            "end_idx": self.end_idx,
            "start_sec": round(self.start_sec, 3),
            "end_sec": round(self.end_sec, 3),
            "camera_mode": self.camera_mode,
            "confidence": round(self.confidence, 3),
            "has_static_ui_chrome": self.has_static_ui_chrome,
            "static_ui_ratio": round(self.static_ui_ratio, 3),
            "active_viewport_bbox": [round(x, 4) for x in self.active_viewport_bbox],
            "mean_h_inlier_ratio": round(self.mean_h_inlier_ratio, 3),
            "mean_f_inlier_ratio": round(self.mean_f_inlier_ratio, 3),
            "mean_tx_px": round(self.mean_tx_px, 2),
            "mean_ty_px": round(self.mean_ty_px, 2),
            "mean_scale_delta": round(self.mean_scale_delta, 4),
            "dup_cel_ratio": round(self.dup_cel_ratio, 3),
            "flat_pixel_ratio": round(self.flat_pixel_ratio, 3),
            "jitter_ratio": round(self.jitter_ratio, 3),
            "motion_energy_mean": round(self.motion_energy_mean, 3),
            "motion_energy_max": round(self.motion_energy_max, 3),
        }


@dataclass
class CameraMotionReport:
    shots: list[ShotMotionSummary]
    cut_timestamps: list[float]
    frame_motion_energy: list[float]
    timestamps: list[float]
    dominant_mode: str
    extra: dict[str, Any] = field(default_factory=dict)
    frame_3d_orbit: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dominant_mode": self.dominant_mode,
            "shot_count": len(self.shots),
            "cut_timestamps": [round(t, 3) for t in self.cut_timestamps],
            "shots": [s.to_dict() for s in self.shots],
            **self.extra,
        }


def _normalize_rgb_u8(frame: np.ndarray) -> np.ndarray:
    """Coerces 2D grayscale, RGBA, or float frames safely into contiguous uint8 RGB."""
    arr = np.asarray(frame)
    if arr.ndim == 2:
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and float(np.nanmax(arr)) <= 1.0 + 1e-3:
                arr = np.clip(np.nan_to_num(arr) * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = np.clip(np.nan_to_num(arr), 0, 255).astype(np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and arr.size > 0 and float(np.nanmax(arr)) <= 1.0 + 1e-3:
                arr = np.clip(np.nan_to_num(arr) * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = np.clip(np.nan_to_num(arr), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)
    raise ValueError(f"Expected 2D grayscale or 3D RGB/RGBA frame, got shape {arr.shape}")


def compute_static_ui_mask(
    frames_rgb: list[np.ndarray],
    *,
    diff_thresh: float = 8.0,
) -> tuple[np.ndarray, float, list[float], bool]:
    """Identifies persistent static UI chrome across a frame sequence.

    Uses robust p90-p10 temporal spread (immune to H.264 compression flicker & brief popups),
    largest-connected-component viewport bounding box (immune to corner VTuber/webcam/subtitles),
    and texture-edge check to separate real UI chrome from solid black letterbox bars.

    Returns `(static_mask_bool_hw, static_ratio, active_bbox_norm [x0,y0,x1,y1], is_textured_ui_chrome)`.
    """
    if len(frames_rgb) < 4:
        h, w = frames_rgb[0].shape[:2] if frames_rgb else (1, 1)
        return np.zeros((h, w), dtype=bool), 0.0, [0.0, 0.0, 1.0, 1.0], False

    n = len(frames_rgb)
    n_sample = min(n, 30)
    idxs = np.linspace(0, n - 1, n_sample).round().astype(int).tolist()
    sampled = [frames_rgb[i] for i in idxs]
    h, w = sampled[0].shape[:2]
    scale = 1.0 if max(h, w) <= 320 else 320.0 / float(max(h, w))
    sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    stack_u8 = np.stack(
        [cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA) for f in sampled], axis=0
    )

    # Robust temporal spread (p90 - p10) ignores 1-frame glitches and brief popups;
    # uint8 axis-0 sort + float64 bracket interpolation matches np.percentile bit-for-bit (~14x faster).
    s_u8 = np.sort(stack_u8, axis=0)
    m_len = len(sampled)
    p10_pos = 0.10 * float(m_len - 1)
    p90_pos = 0.90 * float(m_len - 1)
    i10_lo, i10_hi = int(math.floor(p10_pos)), int(math.ceil(p10_pos))
    f10 = float(p10_pos - i10_lo)
    i90_lo, i90_hi = int(math.floor(p90_pos)), int(math.ceil(p90_pos))
    f90 = float(p90_pos - i90_lo)
    p10 = s_u8[i10_lo].astype(np.float64) * (1.0 - f10) + s_u8[i10_hi].astype(np.float64) * f10
    p90 = s_u8[i90_lo].astype(np.float64) * (1.0 - f90) + s_u8[i90_hi].astype(np.float64) * f90
    spread = (p90 - p10).max(axis=2)
    active_small = (spread >= float(diff_thresh)).astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))
    active_small = cv2.morphologyEx(active_small, cv2.MORPH_OPEN, k_open)
    active_small = cv2.morphologyEx(active_small, cv2.MORPH_CLOSE, k_close)
    static_small = (active_small == 0).astype(np.uint8)

    static_mask = cv2.resize(static_small, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    static_ratio = float(static_mask.mean())
    active = ~static_mask
    active_ratio = float(active.mean())

    # Separate real desktop UI chrome (flat uniform panels + crisp axis-aligned horizontal/vertical
    # borders/menus) from solid black letterbox bars (zero gradient) AND natural static-tripod
    # outdoor/indoor backgrounds (organic diagonal textures like `breakdance`/`judo`).
    is_textured_ui = False
    if static_ratio >= 0.14 and active_ratio >= 0.06:
        mid_gray = cv2.cvtColor(sampled[len(sampled) // 2], cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(mid_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(mid_gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(gx, gy)
        static_grad = grad_mag[static_mask]
        ui_edge_ratio = float(np.mean(static_grad > 20.0)) if static_grad.size else 0.0
        static_flat_ratio = float(np.mean(static_grad < 12.0)) if static_grad.size else 0.0
        edge_sel = static_mask & (grad_mag > 20.0)
        if edge_sel.any():
            ax_gx = np.abs(gx[edge_sel])
            ax_gy = np.abs(gy[edge_sel])
            axis_aligned_ratio = float(np.mean((ax_gx > 2.5 * ax_gy) | (ax_gy > 2.5 * ax_gx)))
        else:
            axis_aligned_ratio = 0.0
        # Check border persistence: UI chrome touches at least 2 frame borders
        border_static = float(
            np.mean(
                [
                    static_mask[0, :].mean() > 0.5,
                    static_mask[-1, :].mean() > 0.5,
                    static_mask[:, 0].mean() > 0.5,
                    static_mask[:, -1].mean() > 0.5,
                ]
            )
        )
        # Real software UI panels: textured (>0.018), flat panel fills (>=0.62), axis-aligned edges (>=0.45)
        is_textured_ui = (
            (ui_edge_ratio >= 0.018)
            and (static_flat_ratio >= 0.62)
            and (axis_aligned_ratio >= 0.45)
            and (border_static >= 0.5)
        )

    # Compute active viewport bbox from the LARGEST connected component when disjoint active
    # regions exist (prevents a 2.5% corner VTuber webcam from inflating bbox to [0,0,1,1]!)
    if static_ratio >= 0.14 and active_ratio >= 0.06:
        num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(active_small, connectivity=8)
        if num_cc > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            best_cc = int(np.argmax(areas)) + 1
            best_area = int(areas[best_cc - 1])
            total_act = int(areas.sum())
            if best_area >= 0.45 * total_act:
                x0 = int(stats[best_cc, cv2.CC_STAT_LEFT])
                y0 = int(stats[best_cc, cv2.CC_STAT_TOP])
                bw = int(stats[best_cc, cv2.CC_STAT_WIDTH])
                bh = int(stats[best_cc, cv2.CC_STAT_HEIGHT])
                bbox = [
                    float(x0) / sw,
                    float(y0) / sh,
                    float(x0 + bw) / sw,
                    float(y0 + bh) / sh,
                ]
            else:
                ys, xs = np.where(active)
                bbox = [
                    float(xs.min()) / w,
                    float(ys.min()) / h,
                    float(xs.max() + 1) / w,
                    float(ys.max() + 1) / h,
                ]
        else:
            bbox = [0.0, 0.0, 1.0, 1.0]
    else:
        bbox = [0.0, 0.0, 1.0, 1.0]

    return static_mask, static_ratio, bbox, is_textured_ui


def _color_hist_1d(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).astype(np.float32).ravel()
    s = float(hist.sum())
    return hist / s if s > 0 else hist


def _build_exact_hsv_bin_luts() -> tuple[np.ndarray, np.ndarray]:
    """Builds exact 256-entry uint8 -> 2D histogram bin LUTs matching `cv2.calcHist([16, 8], [0, 180, 0, 256])`."""
    h_lut = np.full(256, 128, dtype=np.int32)
    for hv in range(180):
        px = np.array([[[hv, 0, 0]]], dtype=np.uint8)
        hist = cv2.calcHist([px], [0, 1], None, [16, 8], [0, 180, 0, 256])
        h_lut[hv] = int(np.argmax(hist[:, 0])) * 8
    s_lut = np.zeros(256, dtype=np.int32)
    for sv in range(256):
        px = np.array([[[0, sv, 0]]], dtype=np.uint8)
        hist = cv2.calcHist([px], [0, 1], None, [16, 8], [0, 180, 0, 256])
        s_lut[sv] = int(np.argmax(hist[0, :]))
    return h_lut, s_lut


_H_BIN_LUT_X8, _S_BIN_LUT = _build_exact_hsv_bin_luts()
_GRID16_BIN_OFFSETS = np.arange(16, dtype=np.int32)[:, None] * 129
_HIST256_VALS_F64 = np.arange(256, dtype=np.float64)


def _fast_exact_mean_and_p99_u8(
    diff_u8: np.ndarray,
    mask_u8: np.ndarray | None = None,
) -> tuple[float, float]:
    """Computes exact mean and linear-interpolated 99th percentile of a 3-channel uint8 absdiff via C++ calcHist."""
    if diff_u8.size == 0:
        return 0.0, 0.0
    if diff_u8.size == 1:
        v = float(diff_u8.ravel()[0])
        return v, v
    h0 = cv2.calcHist([diff_u8], [0], mask_u8, [256], [0, 256])
    h1 = cv2.calcHist([diff_u8], [1], mask_u8, [256], [0, 256])
    h2 = cv2.calcHist([diff_u8], [2], mask_u8, [256], [0, 256])
    counts = (h0 + h1 + h2).ravel().astype(np.int64)
    total = int(counts.sum())
    if total <= 0:
        return 0.0, 0.0
    mean_v = float((counts * _HIST256_VALS_F64).sum() / float(total))
    if total == 1:
        return mean_v, float(int(np.argmax(counts > 0)))
    pos = 0.99 * float(total - 1)
    idx_lo = int(math.floor(pos))
    idx_hi = int(math.ceil(pos))
    frac = pos - float(idx_lo)
    cdf = np.cumsum(counts)
    v_lo = int(np.searchsorted(cdf, idx_lo + 1, side="left"))
    v_hi = int(np.searchsorted(cdf, idx_hi + 1, side="left"))
    return mean_v, float(v_lo) + frac * float(v_hi - v_lo)


def detect_shot_boundaries(
    frames_rgb: list[np.ndarray],
    timestamps: list[float],
    *,
    hist_thresh: float = 0.46,
    mad_thresh: float = 34.0,
    min_shot_frames: int = 2,
    _pool: ThreadPoolExecutor | None = None,
) -> tuple[list[tuple[int, int]], list[float]]:
    """Splits a sequence into shots across both hard cuts AND gradual transitions (dissolve/fade-to-black)."""
    n = len(frames_rgb)
    if n == 0:
        return [], []
    if n < 3:
        return [(0, n - 1)], []

    gh, gw = 90 // 4, 160 // 4  # 22, 40

    def _thumb_and_hists(f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(t, cv2.COLOR_RGB2HSV)
        g_hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).astype(np.float32).ravel()
        s = float(g_hist.sum())
        if s > 0:
            g_hist /= s
        h_idx = _H_BIN_LUT_X8[hsv[: 4 * gh, : 4 * gw, 0]]
        bmap = np.where(h_idx < 128, h_idx + _S_BIN_LUT[hsv[: 4 * gh, : 4 * gw, 1]], 128)
        cells = bmap.reshape(4, gh, 4, gw).transpose(0, 2, 1, 3).reshape(16, gh * gw)
        c_cnt = (
            np.bincount((cells + _GRID16_BIN_OFFSETS).ravel(), minlength=16 * 129)
            .reshape(16, 129)[:, :128]
            .astype(np.float32)
        )
        c_sums = c_cnt.sum(axis=1, keepdims=True)
        grid_h = np.divide(c_cnt, c_sums, out=np.zeros_like(c_cnt), where=c_sums > 0)
        return t, g_hist, grid_h

    if _pool is not None and n >= 16:
        th_out = list(_pool.map(_thumb_and_hists, frames_rgb))
    else:
        th_out = [_thumb_and_hists(f) for f in frames_rgb]

    thumbs_u8 = np.stack([x[0] for x in th_out], axis=0)
    hists_mat = np.stack([x[1] for x in th_out], axis=0)
    grid_hists_mat = np.stack([x[2] for x in th_out], axis=0)
    lumas = thumbs_u8.mean(axis=(1, 2, 3), dtype=np.float64).astype(np.float32).tolist()

    cut_indices: list[int] = []
    last_cut = 0

    # 1. Hard cuts: global HSV jump OR adaptive 4x4 spatial-grid temporal spike (catches same-palette
    #    angle/mirror flips & abrupt zoom cuts while keeping 0 false cuts on fast single-shot camera pans!)
    #    Vectorized Hellinger outer sqrt matches `cv2.HISTCMP_BHATTACHARYYA` to < 2e-5.
    step_mads = [0.0] + np.mean(
        np.abs(thumbs_u8[1:].astype(np.int16) - thumbs_u8[:-1].astype(np.int16)),
        axis=(1, 2, 3),
        dtype=np.float64,
    ).astype(float).tolist()
    bc_glob = np.sum(
        np.sqrt(hists_mat[:-1].astype(np.float64) * hists_mat[1:].astype(np.float64)),
        axis=1,
    )
    step_bhats = [0.0] + np.sqrt(np.maximum(0.0, 1.0 - bc_glob)).astype(float).tolist()
    bc_grid = np.sum(
        np.sqrt(grid_hists_mat[:-1].astype(np.float64) * grid_hists_mat[1:].astype(np.float64)),
        axis=2,
    )
    step_gbs = [0.0] + np.mean(np.sqrt(np.maximum(0.0, 1.0 - bc_grid)), axis=1).astype(float).tolist()

    for i in range(1, n):
        bhat = step_bhats[i]
        mad = step_mads[i]
        gb = step_gbs[i]
        is_spatial_spike = False
        if n >= 6 and gb >= 0.38 and mad >= mad_thresh:
            nb_idxs = [j for j in range(max(1, i - 3), min(n, i + 4)) if j != i]
            if len(nb_idxs) >= 2:
                med_gb = float(np.median([step_gbs[j] for j in nb_idxs]))
                med_mad = float(np.median([step_mads[j] for j in nb_idxs]))
                gb_ratio = gb / max(0.08, med_gb)
                mad_ratio = mad / max(8.0, med_mad)
                is_spatial_spike = (gb_ratio >= 2.35) and (mad_ratio >= 1.85)
        is_cut = (bhat >= hist_thresh and mad >= 16.0) or (mad >= mad_thresh and bhat >= 0.38) or is_spatial_spike
        if is_cut and (i - last_cut) >= min_shot_frames:
            cut_indices.append(i)
            last_cut = i

    # 2. Gradual transitions: fade-to-black valleys & multi-frame cross-dissolves
    if n >= 8:
        extra_cuts: list[int] = []
        # 2a. Fade-to-black valley
        i = 2
        while i < n - 2:
            if lumas[i] < 14.0:
                j = i
                while j < n - 1 and lumas[j] < 16.0:
                    j += 1
                pre_luma = max(lumas[max(0, i - 5) : i], default=0.0)
                post_luma = max(lumas[j : min(n, j + 5)], default=0.0)
                if pre_luma >= 28.0 and post_luma >= 28.0:
                    valley = i + int(np.argmin(lumas[i:j])) if j > i else i
                    extra_cuts.append(valley)
                i = max(j, i + 1)
            else:
                i += 1

        # 2b. Cross-dissolve: smooth multi-frame histogram transition without abrupt single-frame jump
        win = min(6, max(4, n // 5))
        for i in range(win, n):
            if any(abs(i - c) <= win for c in cut_indices) or any(abs(i - c) <= win for c in extra_cuts):
                continue
            bc_span = float(
                np.sum(np.sqrt(hists_mat[i - win].astype(np.float64) * hists_mat[i].astype(np.float64)))
            )
            b_span = math.sqrt(max(0.0, 1.0 - bc_span))
            m_span = float(np.mean(np.abs(thumbs_u8[i].astype(np.int16) - thumbs_u8[i - win].astype(np.int16))))
            max_step_mad = max(step_mads[i - win + 1 : i + 1])
            if b_span >= 0.58 and m_span >= 22.0 and max_step_mad < 20.0:
                # Verify monotonic histogram progression away from start frame
                prog_bc = np.sum(
                    np.sqrt(
                        hists_mat[i - win].astype(np.float64)[None, :]
                        * hists_mat[i - win + 1 : i + 1].astype(np.float64)
                    ),
                    axis=1,
                )
                prog = np.sqrt(np.maximum(0.0, 1.0 - prog_bc)).tolist()
                inc_steps = sum(1 for a, b in zip(prog, prog[1:]) if b >= a - 0.02)
                if inc_steps >= max(2, len(prog) - 2):
                    extra_cuts.append(i - win // 2)

        for c in sorted(extra_cuts):
            if c <= 0 or c >= n:
                continue
            if all(abs(c - ec) >= max(min_shot_frames, 3) for ec in cut_indices):
                cut_indices.append(c)
        cut_indices.sort()

    shots: list[tuple[int, int]] = []
    prev = 0
    for c in cut_indices:
        if c > prev:
            shots.append((prev, c - 1))
            prev = c
    shots.append((prev, n - 1))
    cut_ts = [float(timestamps[c]) for c in cut_indices if c < len(timestamps)]
    return shots, cut_ts


def deduplicate_stepped_cels(
    frames_rgb: list[np.ndarray],
    timestamps: list[float],
    *,
    mad_thresh: float = 1.5,
    p99_thresh: float = 8.0,
) -> tuple[list[np.ndarray], list[float], list[int]]:
    """Collapses consecutive duplicate cels (2D animation on twos/threes) preserving true PTS."""
    if len(frames_rgb) != len(timestamps):
        raise ValueError(f"frames_rgb length ({len(frames_rgb)}) != timestamps length ({len(timestamps)})")
    if not frames_rgb:
        return [], [], []
    kept_frames = [frames_rgb[0]]
    kept_ts = [timestamps[0]]
    kept_indices = [0]
    prev = frames_rgb[0].astype(np.int16)
    for i in range(1, len(frames_rgb)):
        cur = frames_rgb[i].astype(np.int16)
        diff = np.abs(cur - prev)
        if float(diff.mean()) < mad_thresh and float(np.percentile(diff, 99)) < p99_thresh:
            continue
        kept_frames.append(frames_rgb[i])
        kept_ts.append(timestamps[i])
        kept_indices.append(i)
        prev = cur
    return kept_frames, kept_ts, kept_indices


def _sampson_error(F: np.ndarray, pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """Computes symmetric Sampson epipolar distance (in pixels) for matched point pairs."""
    ones = np.ones((len(pts1), 1), dtype=np.float64)
    x1 = np.hstack([pts1.astype(np.float64), ones])
    x2 = np.hstack([pts2.astype(np.float64), ones])
    Fx1 = (F @ x1.T).T
    Ftx2 = (F.T @ x2.T).T
    num = np.sum(x2 * Fx1, axis=1) ** 2
    denom = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2 + 1e-12
    return np.sqrt(num / denom)


_ORB_TLS = threading.local()


def _get_thread_local_orb_and_bf() -> tuple[Any, Any]:
    orb = getattr(_ORB_TLS, "orb", None)
    bf = getattr(_ORB_TLS, "bf", None)
    if orb is None or bf is None:
        orb = cv2.ORB_create(nfeatures=800)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        _ORB_TLS.orb = orb
        _ORB_TLS.bf = bf
    return orb, bf


def _match_pair_points(
    g1: np.ndarray,
    g2: np.ndarray,
    valid_mask_u8: np.ndarray | None,
    *,
    lk_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extracts reliable correspondences via Shi-Tomasi + bidirectional LK, with ORB fallback for large motion."""
    pts0 = cv2.goodFeaturesToTrack(
        g1,
        maxCorners=350,
        qualityLevel=0.01,
        minDistance=7,
        mask=valid_mask_u8,
        blockSize=7,
    )
    if pts0 is None or len(pts0) < 12:
        h, w = g1.shape
        ys = np.linspace(h * 0.08, h * 0.92, 12)
        xs = np.linspace(w * 0.08, w * 0.92, 16)
        grid = np.array([[x, y] for y in ys for x in xs], dtype=np.float32)
        if valid_mask_u8 is not None:
            keep = [valid_mask_u8[int(y), int(x)] > 0 for x, y in grid]
            grid = grid[keep]
        if len(grid) < 12:
            return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
        pts0 = grid.reshape(-1, 1, 2)

    # Larger pyramid (maxLevel=5, winSize=25) tracks smoothly even at 2fps large displacements
    lk_params = dict(
        winSize=(25, 25),
        maxLevel=5,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    p1 = np.empty((0, 2), dtype=np.float32)
    p2 = np.empty((0, 2), dtype=np.float32)
    pts1, st1, _ = cv2.calcOpticalFlowPyrLK(g1, g2, pts0, None, **lk_params)
    if pts1 is not None and st1 is not None:
        pts0_back, st2, _ = cv2.calcOpticalFlowPyrLK(g2, g1, pts1, None, **lk_params)
        if pts0_back is not None and st2 is not None:
            fb_err = np.linalg.norm(pts0.reshape(-1, 2) - pts0_back.reshape(-1, 2), axis=1)
            ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < 2.2)
            p1 = pts0.reshape(-1, 2)[ok]
            p2 = pts1.reshape(-1, 2)[ok]

    # Large-displacement fallback: ORB + strict Lowe ratio (0.72) when LK loses track on 2fps fast action
    if not lk_only and len(p1) < 24:
        orb, bf = _get_thread_local_orb_and_bf()
        kp1, des1 = orb.detectAndCompute(g1, valid_mask_u8)
        kp2, des2 = orb.detectAndCompute(g2, valid_mask_u8)
        if des1 is not None and des2 is not None and len(kp1) >= 12 and len(kp2) >= 12:
            knn = bf.knnMatch(des1, des2, k=2)
            good = [m for pair in knn if len(pair) == 2 for m, n_m in [pair] if m.distance < 0.72 * n_m.distance]
            if len(good) > len(p1):
                p1 = np.array([kp1[m.queryIdx].pt for m in good], dtype=np.float32)
                p2 = np.array([kp2[m.trainIdx].pt for m in good], dtype=np.float32)
    return p1, p2


def _fit_h_and_f_pair(
    p1: np.ndarray,
    p2: np.ndarray,
    *,
    h_thresh: float = 2.0,
    f_thresh: float = 1.5,
    fit_f: bool = True,
) -> tuple[Any, float, Any, float]:
    H, mask_h = None, None
    try:
        H, mask_h = cv2.findHomography(p1, p2, cv2.USAC_MAGSAC, h_thresh, confidence=0.995, maxIters=2000)
    except cv2.error:
        try:
            H, mask_h = cv2.findHomography(p1, p2, cv2.RANSAC, h_thresh)
        except cv2.error:
            H, mask_h = None, None
    r_h = float(mask_h.mean()) if (H is not None and mask_h is not None) else 0.0

    F, r_f = None, 0.0
    if fit_f and len(p1) >= 15:
        mask_f = None
        try:
            F, mask_f = cv2.findFundamentalMat(p1, p2, cv2.USAC_MAGSAC, f_thresh, 0.995, 2000)
        except cv2.error:
            try:
                F, mask_f = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, f_thresh, 0.99)
            except cv2.error:
                F, mask_f = None, None
        if F is not None and F.shape == (3, 3):
            sampson = _sampson_error(F, p1, p2)
            r_f = float(np.mean(sampson < f_thresh))
        elif mask_f is not None:
            r_f = float(mask_f.mean())
    return H, r_h, F, r_f


def fit_dual_h_f(
    p1: np.ndarray,
    p2: np.ndarray,
    *,
    h_thresh: float = 2.0,
    f_thresh: float = 1.5,
    frame_diag: float = 588.0,
) -> dict[str, Any]:
    """Fits Global + Moving-Subset Homography H & Fundamental matrix F via USAC_MAGSAC."""
    n = len(p1)
    if n < 12:
        return {
            "n_pts": n,
            "r_h": 0.0,
            "r_f": 0.0,
            "med_disp": 0.0,
            "p90_disp": 0.0,
            "tx": 0.0,
            "ty": 0.0,
            "scale_delta": 0.0,
            "H": None,
            "F": None,
            "n_moving": 0,
            "mov_r_h": 0.0,
            "mov_r_f": 0.0,
            "mov_spread": 0.0,
            "mov_f_valid": False,
        }

    disp = p2 - p1
    mag = np.linalg.norm(disp, axis=1)
    med_disp = float(np.median(mag))
    p90_disp = float(np.percentile(mag, 90))
    tx = float(np.median(disp[:, 0]))
    ty = float(np.median(disp[:, 1]))

    H, r_h, F, r_f = _fit_h_and_f_pair(p1, p2, h_thresh=h_thresh, f_thresh=f_thresh, fit_f=(med_disp >= 1.0))

    scale_delta = 0.0
    if H is not None:
        det = float(np.linalg.det(H[:2, :2]))
        if det > 0:
            scale_delta = abs(float(np.sqrt(det)) - 1.0)

    # Moving-subset Dual H vs F: rescues 3D viewport orbits inside Blender/CAD screencasts
    # where 70-90% of tracked points sit on stationary UI chrome or flat grey viewport background!
    mov_mask = mag >= 1.2
    n_moving = int(mov_mask.sum())
    mov_r_h = 0.0
    mov_r_f = 0.0
    mov_spread = 0.0
    mov_f_valid = False
    if n_moving >= 16 and (n_moving / float(n)) < 0.75:
        mp1 = p1[mov_mask]
        mp2 = p2[mov_mask]
        span_x = float(mp1[:, 0].max() - mp1[:, 0].min())
        span_y = float(mp1[:, 1].max() - mp1[:, 1].min())
        mov_spread = math.hypot(span_x, span_y) / max(1.0, float(frame_diag))
        if mov_spread >= 0.10:
            _, mov_r_h, F_m, mov_r_f = _fit_h_and_f_pair(
                mp1, mp2, h_thresh=h_thresh, f_thresh=f_thresh, fit_f=True
            )
            mov_f_valid = F_m is not None

    return {
        "n_pts": n,
        "r_h": r_h,
        "r_f": r_f,
        "med_disp": med_disp,
        "p90_disp": p90_disp,
        "tx": tx,
        "ty": ty,
        "scale_delta": scale_delta,
        "H": H,
        "F": F,
        "n_moving": n_moving,
        "mov_r_h": mov_r_h,
        "mov_r_f": mov_r_f,
        "mov_spread": mov_spread,
        "mov_f_valid": mov_f_valid,
    }


def _flat_pixel_ratio(gray: np.ndarray, valid_mask: np.ndarray | None = None) -> float:
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    if valid_mask is not None and valid_mask.any():
        vals = mag[valid_mask]
    else:
        vals = mag.ravel()
    return float(np.mean(vals < 12.0)) if vals.size else 0.0


def _top8_color_coverage(rgb: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> float:
    """Measures graphic/cel/paper palette sparsity inside active ROI: top-8 3-bit RGB bin coverage."""
    src = rgb
    if roi is not None:
        vx0, vy0, vx1, vy1 = roi
        if (vx1 - vx0) >= 24 and (vy1 - vy0) >= 24:
            src = rgb[vy0:vy1, vx0:vx1]
    small = cv2.resize(src, (160, 90), interpolation=cv2.INTER_AREA)
    q = (small // 32).astype(np.int32)
    codes = q[:, :, 0] * 64 + q[:, :, 1] * 8 + q[:, :, 2]
    _, cnts = np.unique(codes, return_counts=True)
    if cnts.size <= 8:
        return 1.0
    cnts.sort()
    return float(cnts[-8:].sum()) / float(codes.size)


def analyze_camera_motion(
    frames_rgb: list[np.ndarray],
    timestamps: list[float],
    *,
    work_width: int = 512,
) -> CameraMotionReport:
    """Runs hardened P1-Lite analysis: shot detection, UI chrome mask, Dual H/F & 6-mode classification."""
    if len(frames_rgb) != len(timestamps):
        raise ValueError(f"frames_rgb length ({len(frames_rgb)}) != timestamps length ({len(timestamps)})")
    n = len(frames_rgb)
    if n == 0:
        return CameraMotionReport([], [], [], [], "static_2d")

    shared_pool = (
        ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 4))
        if n >= 16
        else None
    )

    try:
        norm_frames = [_normalize_rgb_u8(f) for f in frames_rgb]
        h0, w0 = norm_frames[0].shape[:2]
        scale = 1.0 if w0 <= work_width else float(work_width) / float(w0)
        ww = max(64, (int(round(w0 * scale)) // 2) * 2)
        wh = max(64, (int(round(h0 * scale)) // 2) * 2)
        frame_diag = math.hypot(ww, wh)

        def _prep_frame(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            wf = (
                f
                if (f.shape[1] == ww and f.shape[0] == wh)
                else cv2.resize(f, (ww, wh), interpolation=cv2.INTER_AREA)
            )
            return wf, cv2.cvtColor(wf, cv2.COLOR_RGB2GRAY)

        if shared_pool is not None:
            prepped = list(shared_pool.map(_prep_frame, norm_frames))
        else:
            prepped = [_prep_frame(f) for f in norm_frames]
        work_frames = [p[0] for p in prepped]
        grays = [p[1] for p in prepped]

        shots_idx, cut_ts = detect_shot_boundaries(work_frames, timestamps, _pool=shared_pool)
        frame_energy = [0.0] * n
        frame_3d_orbit = [0.0] * n
        shot_summaries: list[ShotMotionSummary] = []
        upper_h = max(16, int(round(wh * 0.80)))

        # Stage 1: Prepare per-shot static UI masks, viewport crops & static-pair Shi-Tomasi corner count in parallel
        def _prep_shot_context(item: tuple[int, tuple[int, int]]) -> dict[str, Any]:
            sid, (s0, s1) = item
            sub_rgb = work_frames[s0 : s1 + 1]
            static_mask, static_ratio, active_bbox, is_textured_ui = compute_static_ui_mask(sub_rgb)
            has_mask = static_ratio >= 0.14 and (1.0 - static_ratio) >= 0.06
            has_ui = is_textured_ui
            active_u8 = ((~static_mask).astype(np.uint8) * 255) if has_mask else None
            upper_active_mask = (~static_mask[:upper_h, :]) if has_mask else None
            upper_active_any = bool(upper_active_mask is not None and upper_active_mask.any())
            upper_active_u8 = (
                (upper_active_mask.astype(np.uint8) * 255)
                if (upper_active_any and upper_active_mask is not None)
                else None
            )

            # Strictly in-bounds active viewport crop for windowed phaseCorrelate (ZERO OOB crash!)
            vx0 = max(0, min(ww, int(round(active_bbox[0] * ww))))
            vy0 = max(0, min(wh, int(round(active_bbox[1] * wh))))
            vx1 = max(vx0, min(ww, int(round(active_bbox[2] * ww))))
            vy1 = max(vy0, min(wh, int(round(active_bbox[3] * wh))))
            cw, ch = vx1 - vx0, vy1 - vy0
            hann_win = cv2.createHanningWindow((cw, ch), cv2.CV_32F) if (cw >= 32 and ch >= 32) else None

            # P1-3: Compute representative static corner count once per shot so static short-circuit pairs
            # preserve realistic `mean_n_pts` (needed for `handheld_shaky`) and `r_f=0.0` (never `1.0`!).
            pts_s0 = cv2.goodFeaturesToTrack(
                grays[s0],
                maxCorners=320,
                qualityLevel=0.01,
                minDistance=7,
                blockSize=5,
                mask=active_u8,
            )
            static_n_pts = int(len(pts_s0)) if pts_s0 is not None else 0
            static_r_h = 1.0 if static_n_pts >= 12 else 0.0

            return {
                "sid": sid,
                "s0": s0,
                "s1": s1,
                "static_ratio": static_ratio,
                "active_bbox": active_bbox,
                "has_ui": has_ui,
                "active_u8": active_u8,
                "upper_active_u8": upper_active_u8,
                "vx0": vx0,
                "vy0": vy0,
                "vx1": vx1,
                "vy1": vy1,
                "cw": cw,
                "ch": ch,
                "hann_win": hann_win,
                "static_n_pts": static_n_pts,
                "static_r_h": static_r_h,
            }

        shot_items = list(enumerate(shots_idx))
        if shared_pool is not None and len(shot_items) >= 2:
            shot_ctxs = list(shared_pool.map(_prep_shot_context, shot_items))
        else:
            shot_ctxs = [_prep_shot_context(it) for it in shot_items]

        # Stage 2A: Flat cross-shot pair batch for C++ absdiff/hist-p99 & LK optical flow (zero per-shot barriers!)
        all_pair_specs: list[tuple[int, int]] = [
            (sid, k) for sid, (s0, s1) in shot_items for k in range(1, s1 - s0 + 1)
        ]

        def _stage_a_pair(spec: tuple[int, int]) -> dict[str, Any]:
            sid, k = spec
            ctx = shot_ctxs[sid]
            s0 = ctx["s0"]
            i_prev, i_cur = s0 + k - 1, s0 + k
            diff_u8 = cv2.absdiff(work_frames[i_cur], work_frames[i_prev])
            mad_k, p99_k = _fast_exact_mean_and_p99_u8(diff_u8, ctx["active_u8"])
            # Upper-80% active diff ignores burned-in bottom subtitles AND avoids UI chrome dilution
            u_mad_k, u_p99_k = _fast_exact_mean_and_p99_u8(diff_u8[:upper_h, :, :], ctx["upper_active_u8"])
            is_dup_k = bool(mad_k < 1.5 and p99_k < 8.0)

            if mad_k < 1.0 and p99_k < 5.0:
                return {
                    "sid": sid,
                    "k": k,
                    "mad": mad_k,
                    "u_mad": u_mad_k,
                    "u_p99": u_p99_k,
                    "is_dup": is_dup_k,
                    "trivial": True,
                    "needs_orb": False,
                    "p1": None,
                    "p2": None,
                }
            p1, p2 = _match_pair_points(grays[i_prev], grays[i_cur], ctx["active_u8"], lk_only=True)
            return {
                "sid": sid,
                "k": k,
                "mad": mad_k,
                "u_mad": u_mad_k,
                "u_p99": u_p99_k,
                "is_dup": is_dup_k,
                "trivial": False,
                "needs_orb": len(p1) < 24,
                "p1": p1,
                "p2": p2,
            }

        if shared_pool is not None and len(all_pair_specs) >= 2:
            stage_a_out = list(shared_pool.map(_stage_a_pair, all_pair_specs))
        else:
            stage_a_out = [_stage_a_pair(sp) for sp in all_pair_specs]

        # Stage 2B: Deduplicated ORB extraction — compute `orb.detectAndCompute` ONCE per unique needed frame!
        needed_orb_keys: set[tuple[int, int]] = set()
        for item in stage_a_out:
            if item["needs_orb"]:
                sid_o, k_o = item["sid"], item["k"]
                needed_orb_keys.add((sid_o, k_o - 1))
                needed_orb_keys.add((sid_o, k_o))

        orb_cache: dict[tuple[int, int], tuple[np.ndarray, Any]] = {}
        if needed_orb_keys:
            sorted_orb_keys = sorted(needed_orb_keys)

            def _compute_single_orb(key: tuple[int, int]) -> tuple[tuple[int, int], tuple[np.ndarray, Any]]:
                sid_o, rel_i = key
                ctx_o = shot_ctxs[sid_o]
                orb, _ = _get_thread_local_orb_and_bf()
                kps, des = orb.detectAndCompute(grays[ctx_o["s0"] + rel_i], ctx_o["active_u8"])
                pts = (
                    np.array([kp.pt for kp in kps], dtype=np.float32)
                    if kps
                    else np.empty((0, 2), dtype=np.float32)
                )
                return key, (pts, des)

            if shared_pool is not None and len(sorted_orb_keys) >= 2:
                for key_o, val_o in shared_pool.map(_compute_single_orb, sorted_orb_keys):
                    orb_cache[key_o] = val_o
            else:
                for key_o in sorted_orb_keys:
                    _, val_o = _compute_single_orb(key_o)
                    orb_cache[key_o] = val_o

        # Stage 2C: Flat cross-shot BF knnMatch + Dual H/F USAC_MAGSAC + windowed phaseCorrelate
        def _stage_c_pair(item: dict[str, Any]) -> dict[str, Any]:
            sid = item["sid"]
            k = item["k"]
            ctx = shot_ctxs[sid]
            mad_k = item["mad"]
            v_hit: tuple[float, float] | None = None
            h_hit: tuple[float, float] | None = None

            if item["trivial"]:
                geom_k: dict[str, Any] = {
                    "n_pts": ctx["static_n_pts"],
                    "r_h": ctx["static_r_h"],
                    "r_f": 0.0,
                    "med_disp": 0.0,
                    "p90_disp": 0.0,
                    "tx": 0.0,
                    "ty": 0.0,
                    "scale_delta": 0.0,
                    "H": None,
                    "F": None,
                    "n_moving": 0,
                    "mov_r_h": 0.0,
                    "mov_r_f": 0.0,
                    "mov_spread": 0.0,
                    "mov_f_valid": False,
                }
            else:
                p1, p2 = item["p1"], item["p2"]
                if item["needs_orb"]:
                    pts1, des1 = orb_cache[(sid, k - 1)]
                    pts2, des2 = orb_cache[(sid, k)]
                    if des1 is not None and des2 is not None and len(pts1) >= 12 and len(pts2) >= 12:
                        _, bf = _get_thread_local_orb_and_bf()
                        knn = bf.knnMatch(des1, des2, k=2)
                        good = [
                            m
                            for pair in knn
                            if len(pair) == 2
                            for m, n_m in [pair]
                            if m.distance < 0.72 * n_m.distance
                        ]
                        if len(good) > len(p1):
                            p1 = pts1[[m.queryIdx for m in good]]
                            p2 = pts2[[m.trainIdx for m in good]]

                geom_k = fit_dual_h_f(p1, p2, frame_diag=frame_diag)

                # Windowed phase correlation scroll check (supports BOTH vertical AND horizontal 1D scroll!)
                hann_win = ctx["hann_win"]
                if hann_win is not None:
                    s0 = ctx["s0"]
                    vy0, vy1, vx0, vx1 = ctx["vy0"], ctx["vy1"], ctx["vx0"], ctx["vx1"]
                    ch, cw = ctx["ch"], ctx["cw"]
                    a_crop = grays[s0 + k - 1][vy0:vy1, vx0:vx1].astype(np.float32)
                    b_crop = grays[s0 + k][vy0:vy1, vx0:vx1].astype(np.float32)
                    if a_crop.shape == (ch, cw) and b_crop.shape == (ch, cw):
                        (sx, sy), resp = cv2.phaseCorrelate(a_crop, b_crop, hann_win)
                        if resp >= 0.25:
                            if abs(sy) >= 2.2 and abs(sy) > abs(sx) * 3.0:
                                v_hit = (float(resp), float(sy))
                            elif abs(sx) >= 2.2 and abs(sx) > abs(sy) * 3.0:
                                h_hit = (float(resp), float(sx))

            e_val_k = min(1.0, (geom_k["p90_disp"] / 25.0) * 0.65 + (mad_k / 30.0) * 0.35)
            gap_g = 0.0
            if (
                geom_k["med_disp"] >= 1.0
                and geom_k["n_pts"] >= 15
                and geom_k["F"] is not None
                and geom_k["r_h"] < 0.78
                and geom_k["r_f"] >= 0.68
                and (geom_k["r_f"] - geom_k["r_h"]) >= 0.10
            ):
                gap_g = float(geom_k["r_f"] - geom_k["r_h"])
            gap_m = 0.0
            if (
                ctx["has_ui"]
                and geom_k["mov_f_valid"]
                and geom_k["mov_r_h"] < 0.78
                and geom_k["mov_r_f"] >= 0.68
                and (geom_k["mov_r_f"] - geom_k["mov_r_h"]) >= 0.10
            ):
                gap_m = float(geom_k["mov_r_f"] - geom_k["mov_r_h"])
            orbit_val_k = round(min(1.0, max(gap_g, gap_m) / 0.25), 4) if (gap_g > 0.0 or gap_m > 0.0) else 0.0
            return {
                "sid": sid,
                "k": k,
                "mad": mad_k,
                "u_mad": item["u_mad"],
                "u_p99": item["u_p99"],
                "is_dup": item["is_dup"],
                "geom": geom_k,
                "v_hit": v_hit,
                "h_hit": h_hit,
                "e_val": e_val_k,
                "orbit_val": orbit_val_k,
            }

        if shared_pool is not None and len(stage_a_out) >= 2:
            stage_c_out = list(shared_pool.map(_stage_c_pair, stage_a_out))
        else:
            stage_c_out = [_stage_c_pair(it) for it in stage_a_out]

        pairs_by_shot: dict[int, list[dict[str, Any]]] = {sid_i: [] for sid_i in range(len(shots_idx))}
        for pr_item in stage_c_out:
            pairs_by_shot[pr_item["sid"]].append(pr_item)

        def _analyze_single_shot(ctx: dict[str, Any]) -> None:
            sid = ctx["sid"]
            s0, s1 = ctx["s0"], ctx["s1"]
            sub_rgb = work_frames[s0 : s1 + 1]
            sub_gray = grays[s0 : s1 + 1]
            sub_ts = [float(timestamps[i]) for i in range(s0, s1 + 1)]
            dts = [max(0.01, b - a) for a, b in zip(sub_ts, sub_ts[1:])]
            med_dt = float(np.median(dts)) if dts else 0.5
            eff_fps = 1.0 / max(0.01, med_dt)

            static_ratio = ctx["static_ratio"]
            active_bbox = ctx["active_bbox"]
            has_ui = ctx["has_ui"]
            vx0, vy0, vx1, vy1 = ctx["vx0"], ctx["vy0"], ctx["vx1"], ctx["vy1"]
            cw, ch = ctx["cw"], ctx["ch"]

            r_hs: list[float] = []
            r_fs: list[float] = []
            f_valid_pairs: list[tuple[float, float]] = []
            mov_f_pairs: list[tuple[float, float]] = []
            n_pts_list: list[int] = []
            txs: list[float] = []
            tys: list[float] = []
            scales: list[float] = []
            med_disps: list[float] = []
            p90_disps: list[float] = []
            mads: list[float] = []
            upper_mads: list[float] = []
            upper_p99s: list[float] = []
            v_scroll_hits = 0
            h_scroll_hits = 0
            v_scroll_resps: list[float] = []
            h_scroll_resps: list[float] = []
            v_scroll_dys: list[float] = []
            h_scroll_dxs: list[float] = []
            dup_pairs = 0
            energies: list[float] = []

            pair_results = pairs_by_shot[sid]

            for pr in pair_results:
                k = int(pr["k"])
                geom = pr["geom"]
                upper_mads.append(pr["u_mad"])
                upper_p99s.append(pr["u_p99"])
                if pr["is_dup"]:
                    dup_pairs += 1
                mads.append(pr["mad"])
                n_pts_list.append(int(geom["n_pts"]))
                r_hs.append(geom["r_h"])
                r_fs.append(geom["r_f"])
                if geom["med_disp"] >= 1.0 and geom["n_pts"] >= 15 and geom["F"] is not None:
                    f_valid_pairs.append((geom["r_h"], geom["r_f"]))
                if geom["mov_f_valid"]:
                    mov_f_pairs.append((geom["mov_r_h"], geom["mov_r_f"]))
                txs.append(geom["tx"])
                tys.append(geom["ty"])
                scales.append(geom["scale_delta"])
                med_disps.append(geom["med_disp"])
                p90_disps.append(geom["p90_disp"])
                if pr["v_hit"] is not None:
                    v_scroll_hits += 1
                    v_scroll_resps.append(pr["v_hit"][0])
                    v_scroll_dys.append(pr["v_hit"][1])
                elif pr["h_hit"] is not None:
                    h_scroll_hits += 1
                    h_scroll_resps.append(pr["h_hit"][0])
                    h_scroll_dxs.append(pr["h_hit"][1])
                e_val = float(pr["e_val"])
                frame_energy[s0 + k] = round(e_val, 4)
                energies.append(e_val)
                if pr["orbit_val"] > 0.0:
                    frame_3d_orbit[s0 + k] = pr["orbit_val"]

            m = max(1, len(sub_rgb) - 1)
            dup_ratio = dup_pairs / float(m)
            sample_idxs = list(range(0, len(sub_gray), max(1, len(sub_gray) // 6)))
            roi_box = (vx0, vy0, vx1, vy1) if (cw >= 32 and ch >= 32) else None
            flat_ratio = float(
                np.mean(
                    [
                        _flat_pixel_ratio(
                            sub_gray[idx][vy0:vy1, vx0:vx1] if roi_box else sub_gray[idx],
                            None,
                        )
                        for idx in sample_idxs
                    ]
                )
            )
            # Compute palette coverage strictly inside active ROI so dark-gray Blender UI chrome
            # NEVER falsely classifies a 3D viewport as a 2D cartoon!
            top8_col = float(np.mean([_top8_color_coverage(sub_rgb[idx], roi=roi_box) for idx in sample_idxs]))
            upper_jump_ratio = sum(1 for up99 in upper_p99s if up99 >= 20.0) / float(m)
            upper_mad_mean = float(np.mean(upper_mads)) if upper_mads else 0.0

            # Camera-trajectory roughness (independent-axis reversals + acceleration)
            tx_arr = np.asarray(txs, dtype=np.float32)
            ty_arr = np.asarray(tys, dtype=np.float32)
            speeds = np.hypot(tx_arr, ty_arr)
            jitter_hits = 0
            active_steps = 0
            accel_ratios: list[float] = []
            for j in range(1, len(txs)):
                s_prev, s_cur = float(speeds[j - 1]), float(speeds[j])
                if s_prev >= 1.2 or s_cur >= 1.2:
                    active_steps += 1
                    dv = float(math.hypot(txs[j] - txs[j - 1], tys[j] - tys[j - 1]))
                    accel_ratios.append(dv / max(s_prev, s_cur, 1.0))
                    x_flip = abs(txs[j - 1]) >= 1.0 and abs(txs[j]) >= 1.0 and txs[j - 1] * txs[j] < 0
                    y_flip = abs(tys[j - 1]) >= 1.0 and abs(tys[j]) >= 1.0 and tys[j - 1] * tys[j] < 0
                    if x_flip or y_flip:
                        jitter_hits += 1
            jitter_ratio = jitter_hits / float(max(1, active_steps))
            mean_accel = float(np.mean(accel_ratios)) if accel_ratios else 0.0

            # Global Dual H/F stats (computed strictly on valid moving pairs so pauses don't dilute r_f)
            if f_valid_pairs:
                mov_rh = float(np.mean([a for a, _ in f_valid_pairs]))
                mov_rf = float(np.mean([b for _, b in f_valid_pairs]))
            else:
                mov_rh = float(np.mean(r_hs)) if r_hs else 0.0
                mov_rf = float(np.mean(r_fs)) if r_fs else 0.0

            # Moving-subset Dual H/F stats (specifically for 3D viewport orbits inside static UI chrome!)
            min_sub_pairs = 1 if m <= 4 else 2
            sub_3d_detected = False
            sub_rh = 0.0
            sub_rf = 0.0
            if has_ui and len(mov_f_pairs) >= min_sub_pairs:
                sub_rh = float(np.mean([a for a, _ in mov_f_pairs]))
                sub_rf = float(np.mean([b for _, b in mov_f_pairs]))
                if sub_rh < 0.78 and sub_rf >= 0.68 and (sub_rf - sub_rh) >= 0.10:
                    sub_3d_detected = True

            # Report the effective H/F ratios (surface moving-subset H/F when 3D viewport orbit is detected)
            mean_rh = sub_rh if (sub_3d_detected and not f_valid_pairs) else mov_rh
            mean_rf = sub_rf if (sub_3d_detected and not f_valid_pairs) else mov_rf

            mean_n_pts = float(np.mean(n_pts_list)) if n_pts_list else 0.0
            mean_med = float(np.mean(med_disps)) if med_disps else 0.0
            mean_p90 = float(np.mean(p90_disps)) if p90_disps else 0.0
            p75_p90 = float(np.percentile(p90_disps, 75)) if p90_disps else 0.0
            max_med = float(np.max(med_disps)) if med_disps else 0.0
            mean_tx = float(np.mean(txs)) if txs else 0.0
            mean_ty = float(np.mean(tys)) if tys else 0.0
            mean_scale = float(np.mean(scales)) if scales else 0.0

            # Choose stronger scroll axis (vertical or horizontal)
            is_horiz_scroll = h_scroll_hits > v_scroll_hits
            if not is_horiz_scroll:
                scroll_hits = v_scroll_hits
                scroll_resps = v_scroll_resps
                scroll_deltas = v_scroll_dys
            else:
                scroll_hits = h_scroll_hits
                scroll_resps = h_scroll_resps
                scroll_deltas = h_scroll_dxs
            scroll_ratio = scroll_hits / float(m)
            scroll_dir_consistent = (
                abs(sum(1 if d > 0 else -1 for d in scroll_deltas)) / float(len(scroll_deltas)) >= 0.7
                if scroll_deltas
                else False
            )
            # Include top8_col >= 0.72 so borderless dark-theme terminal scroll is recognized!
            is_scroll_canvas = has_ui or (flat_ratio >= 0.55) or (top8_col >= 0.72 and mean_scale < 0.01)

            # Strong global 3D parallax check: require >=2 sustained moving pairs (rejects 1-frame UI popups,
            # without demanding 12%+ continuous orbiting during long talk+orbit Blender modeling shots!)
            min_global_f_pairs = 1 if m <= 4 else 2
            is_strong_global_3d = (
                len(f_valid_pairs) >= min_global_f_pairs
                and mov_rh < 0.76
                and mov_rf >= 0.72
                and (mov_rf - mov_rh) >= 0.10
            )
            is_any_3d = is_strong_global_3d or sub_3d_detected
            # True 1D scroll has near-zero scale change (vertical repetitive text lines naturally yield
            # F=1.0 along vertical epipolar lines, while horizontal scroll must beat 3D turntable orbits)
            scroll_is_rigid_planar = (
                mean_scale < 0.03
                and ((not is_horiz_scroll) or ((not is_strong_global_3d) and mov_rh >= 0.75 and mean_scale < 0.015))
            )

            # Stepped 2D animation: requires genuine cel holds (NEVER dup_ratio == 0!), graphic palette,
            # repeated spatial jumps, and MUST NOT override a 3D orbit inside Blender/CAD UI chrome!
            min_dup = 0.14 if eff_fps <= 3.0 else 0.25
            has_repeated_spatial_motion = (p75_p90 >= 2.5) or (bool(f_valid_pairs) and mov_rh < 0.78)
            pure_flat_cel = (flat_ratio >= 0.80) and (top8_col >= 0.82) and (dup_ratio >= 0.30) and (not has_ui)
            is_stepped_2d = (
                (pure_flat_cel or (not is_any_3d))
                and dup_ratio >= min_dup
                and top8_col >= 0.72
                and upper_jump_ratio >= 0.12
                and has_repeated_spatial_motion
                and (
                    (flat_ratio >= 0.70)
                    or (
                        static_ratio >= 0.35
                        and abs(mean_tx) < 3.0
                        and abs(mean_ty) < 3.0
                        and dup_ratio >= 0.22
                    )
                )
            )

            # True camera shake check (NEVER fires with jitter_ratio == 0 or pure random noise!)
            low_fps = eff_fps <= 2.8
            has_coherent_tracks = mean_n_pts >= 16.0 and (mov_rh >= 0.35 or mean_med >= 3.0)
            is_true_shaky = (
                has_coherent_tracks
                and active_steps >= 3
                and (mean_med >= 1.2 or max_med >= 3.0)
                and jitter_ratio >= (0.50 if low_fps else 0.38)
                and mean_accel >= (0.85 if low_fps else 0.65)
                # At 2fps, coherent smooth pan/3D shots shouldn't flip to shaky from large-step ORB noise
                and ((not low_fps) or (mov_rh >= 0.45 and mean_med <= 28.0))
            )

            # 6-way camera_mode classification
            if len(sub_rgb) == 1:
                mode, conf = ("scene_cut", 0.90) if cut_ts else ("static_2d", 0.75)
            elif (
                scroll_ratio >= 0.35
                and scroll_dir_consistent
                and is_scroll_canvas
                and scroll_is_rigid_planar
                and scroll_resps
                and (float(np.mean(scroll_resps)) >= 0.28)
            ):
                mode, conf = "scroll_1d", min(0.95, 0.6 + scroll_ratio * 0.35)
            elif sub_3d_detected:
                mode, conf = "3d_parallax_or_orbit", min(0.92, 0.62 + (sub_rf - sub_rh))
            elif is_stepped_2d:
                mode, conf = "2d_animation_stepped", min(0.92, 0.58 + 0.32 * max(dup_ratio, upper_jump_ratio))
            elif is_true_shaky:
                mode, conf = "handheld_shaky", min(0.92, 0.55 + 0.35 * max(jitter_ratio, min(1.0, mean_accel)))
            elif is_strong_global_3d:
                mode, conf = "3d_parallax_or_orbit", min(0.92, 0.60 + (mov_rf - mov_rh))
            elif mov_rh >= 0.70 and (mean_med >= 1.2 or mean_scale >= 0.015):
                mode, conf = "planar_pan_zoom", min(0.94, 0.60 + mov_rh * 0.35)
            elif mean_med < 1.2 and (mov_rh >= 0.70 or (mean_p90 < 1.5 and upper_mad_mean < 6.0)):
                # Stationary camera (including static tripod filming moving foreground like `breakdance`/`judo`!)
                mode, conf = "static_2d", 0.88
            elif len(f_valid_pairs) >= min_global_f_pairs and (mov_rf - mov_rh) >= 0.08:
                mode, conf = "3d_parallax_or_orbit", 0.72
            elif mean_n_pts >= 16.0 and mean_med >= 1.5 and mov_rh >= 0.45:
                # Smooth large-displacement motion (e.g. 2fps sports pan where H inliers are 0.45..0.70)
                mode, conf = "planar_pan_zoom", 0.68
            elif len(f_valid_pairs) >= min_global_f_pairs and mov_rf >= 0.62 and mean_n_pts >= 16.0:
                mode, conf = "3d_parallax_or_orbit", 0.66
            else:
                mode, conf = "static_2d", 0.65

            if mode != "3d_parallax_or_orbit":
                for fi_z in range(s0, s1 + 1):
                    frame_3d_orbit[fi_z] = 0.0

            shot_summaries.append(
                ShotMotionSummary(
                    shot_id=sid,
                    start_idx=s0,
                    end_idx=s1,
                    start_sec=float(timestamps[s0]),
                    end_sec=float(timestamps[s1]),
                    camera_mode=mode,
                    confidence=conf,
                    has_static_ui_chrome=has_ui,
                    static_ui_ratio=static_ratio,
                    active_viewport_bbox=active_bbox,
                    mean_h_inlier_ratio=mean_rh,
                    mean_f_inlier_ratio=mean_rf,
                    mean_tx_px=mean_tx,
                    mean_ty_px=mean_ty,
                    mean_scale_delta=mean_scale,
                    dup_cel_ratio=dup_ratio,
                    flat_pixel_ratio=flat_ratio,
                    jitter_ratio=jitter_ratio,
                    motion_energy_mean=float(np.mean(energies)) if energies else 0.0,
                    motion_energy_max=float(np.max(energies)) if energies else 0.0,
                )
            )

        for ctx_i in shot_ctxs:
            _analyze_single_shot(ctx_i)
    finally:
        if shared_pool is not None:
            shared_pool.shutdown(wait=True)

    dur_by_mode: dict[str, float] = {}
    for sh in shot_summaries:
        dur_by_mode[sh.camera_mode] = dur_by_mode.get(sh.camera_mode, 0.0) + max(0.5, sh.end_sec - sh.start_sec)
    dominant = max(dur_by_mode.items(), key=lambda kv: kv[1])[0] if dur_by_mode else "static_2d"

    return CameraMotionReport(
        shots=shot_summaries,
        cut_timestamps=cut_ts,
        frame_motion_energy=frame_energy,
        timestamps=[float(t) for t in timestamps],
        dominant_mode=dominant,
        extra={"work_resolution": [ww, wh]},
        frame_3d_orbit=frame_3d_orbit,
    )
