"""Pillar 1-Lite: Static UI chrome masking, shot boundary detection, unique-cel dedup,
and Dual-Model (H vs F USAC_MAGSAC) camera mode classification.

Fixes three fatal flaws exposed by the Route B feasibility audit:
1. Static UI chrome (35-50% of Blender/IDE/Krita frames) no longer hijacks RANSAC into H ≈ I.
2. Non-planar 3D camera orbits are separated from planar pan/zoom via Dual H vs F Sampson error.
3. Stepped 2D animation ("on twos"/"on threes") is detected and deduplicated while preserving true PTS.
"""

from __future__ import annotations

import math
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "dominant_mode": self.dominant_mode,
            "shot_count": len(self.shots),
            "cut_timestamps": [round(t, 3) for t in self.cut_timestamps],
            "shots": [s.to_dict() for s in self.shots],
            **self.extra,
        }


def compute_static_ui_mask(frames_rgb: list[np.ndarray], *, diff_thresh: float = 4.0) -> tuple[np.ndarray, float, list[float]]:
    """Identifies persistent static UI chrome across a frame sequence.

    Returns `(static_mask_bool_hw, static_ratio, active_bbox_norm [x0,y0,x1,y1])`.
    """
    if len(frames_rgb) < 4:
        h, w = frames_rgb[0].shape[:2] if frames_rgb else (1, 1)
        return np.zeros((h, w), dtype=bool), 0.0, [0.0, 0.0, 1.0, 1.0]

    # Sample up to 24 evenly spaced frames in the shot to estimate temporal activity cleanly
    step = max(1, len(frames_rgb) // 24)
    sampled = frames_rgb[::step]
    h, w = sampled[0].shape[:2]
    scale = 1.0 if max(h, w) <= 320 else 320.0 / float(max(h, w))
    sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    stack = np.stack([cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA) for f in sampled], axis=0).astype(np.int16)
    # Use full range (max - min) across the shot so brief/thin moving text or orbiting objects aren't dropped
    spread = (stack.max(axis=0) - stack.min(axis=0)).max(axis=2)
    active_small = (spread >= diff_thresh).astype(np.uint8)
    # Close gaps inside the active viewport (e.g. blank lines between scrolling code or dark gaps in 3D view)
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    active_small = cv2.morphologyEx(active_small, cv2.MORPH_OPEN, k_open)
    active_small = cv2.morphologyEx(active_small, cv2.MORPH_CLOSE, k_close)
    static_small = (active_small == 0).astype(np.uint8)

    static_mask = cv2.resize(static_small, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    static_ratio = float(static_mask.mean())

    # Only treat as UI chrome when borders are predominantly static and an active viewport exists
    active = ~static_mask
    if static_ratio >= 0.15 and active.mean() >= 0.15:
        ys, xs = np.where(active)
        bbox = [
            float(xs.min()) / w,
            float(ys.min()) / h,
            float(xs.max() + 1) / w,
            float(ys.max() + 1) / h,
        ]
    else:
        bbox = [0.0, 0.0, 1.0, 1.0]
    return static_mask, static_ratio, bbox


def _color_hist_1d(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).astype(np.float32).ravel()
    s = float(hist.sum())
    return hist / s if s > 0 else hist


def detect_shot_boundaries(
    frames_rgb: list[np.ndarray],
    timestamps: list[float],
    *,
    hist_thresh: float = 0.42,
    mad_thresh: float = 28.0,
    min_shot_frames: int = 2,
) -> tuple[list[tuple[int, int]], list[float]]:
    """Splits a sequence into hard-cut-free shots using HSV histogram Bhattacharyya + RGB MAD."""
    n = len(frames_rgb)
    if n == 0:
        return [], []
    if n < 3:
        return [(0, n - 1)], []

    hists = [_color_hist_1d(cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA)) for f in frames_rgb]
    thumbs = [cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32) for f in frames_rgb]

    cut_indices: list[int] = []
    last_cut = 0
    for i in range(1, n):
        bhat = float(cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_BHATTACHARYYA))
        mad = float(np.mean(np.abs(thumbs[i] - thumbs[i - 1])))
        is_cut = (bhat >= hist_thresh and mad >= 14.0) or (mad >= mad_thresh and bhat >= 0.28)
        if is_cut and (i - last_cut) >= min_shot_frames:
            cut_indices.append(i)
            last_cut = i

    shots: list[tuple[int, int]] = []
    prev = 0
    for c in cut_indices:
        shots.append((prev, c - 1))
        prev = c
    shots.append((prev, n - 1))
    cut_ts = [timestamps[c] for c in cut_indices if c < len(timestamps)]
    return shots, cut_ts


def deduplicate_stepped_cels(
    frames_rgb: list[np.ndarray],
    timestamps: list[float],
    *,
    mad_thresh: float = 1.5,
    p99_thresh: float = 8.0,
) -> tuple[list[np.ndarray], list[float], list[int]]:
    """Collapses consecutive duplicate cels (2D animation on twos/threes) preserving true PTS."""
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


def _match_pair_points(
    g1: np.ndarray,
    g2: np.ndarray,
    valid_mask_u8: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extracts reliable correspondences via Shi-Tomasi + bidirectional LK, with ORB fallback for large motion."""
    pts0 = cv2.goodFeaturesToTrack(
        g1,
        maxCorners=300,
        qualityLevel=0.01,
        minDistance=8,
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

    lk_params = dict(
        winSize=(21, 21),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    pts1, st1, _ = cv2.calcOpticalFlowPyrLK(g1, g2, pts0, None, **lk_params)
    pts0_back, st2, _ = cv2.calcOpticalFlowPyrLK(g2, g1, pts1, None, **lk_params)
    p1 = np.empty((0, 2), dtype=np.float32)
    p2 = np.empty((0, 2), dtype=np.float32)
    if pts1 is not None and pts0_back is not None:
        fb_err = np.linalg.norm(pts0.reshape(-1, 2) - pts0_back.reshape(-1, 2), axis=1)
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < 2.0)
        p1 = pts0.reshape(-1, 2)[ok]
        p2 = pts1.reshape(-1, 2)[ok]

    # Large-displacement fallback: ORB + ratio test when LK loses track on fast pans/action
    if len(p1) < 16:
        orb = cv2.ORB_create(nfeatures=500)
        kp1, des1 = orb.detectAndCompute(g1, valid_mask_u8)
        kp2, des2 = orb.detectAndCompute(g2, valid_mask_u8)
        if des1 is not None and des2 is not None and len(kp1) >= 12 and len(kp2) >= 12:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING)
            knn = bf.knnMatch(des1, des2, k=2)
            good = [m for pair in knn if len(pair) == 2 for m, n_m in [pair] if m.distance < 0.78 * n_m.distance]
            if len(good) > len(p1):
                p1 = np.array([kp1[m.queryIdx].pt for m in good], dtype=np.float32)
                p2 = np.array([kp2[m.trainIdx].pt for m in good], dtype=np.float32)
    return p1, p2


def fit_dual_h_f(
    p1: np.ndarray,
    p2: np.ndarray,
    *,
    h_thresh: float = 2.0,
    f_thresh: float = 1.5,
) -> dict[str, Any]:
    """Fits both Homography H and Fundamental matrix F via USAC_MAGSAC on matched points."""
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
        }

    disp = p2 - p1
    mag = np.linalg.norm(disp, axis=1)
    med_disp = float(np.median(mag))
    p90_disp = float(np.percentile(mag, 90))
    tx = float(np.median(disp[:, 0]))
    ty = float(np.median(disp[:, 1]))

    H, mask_h = None, None
    try:
        H, mask_h = cv2.findHomography(p1, p2, cv2.USAC_MAGSAC, h_thresh, confidence=0.995, maxIters=2000)
    except cv2.error:
        try:
            H, mask_h = cv2.findHomography(p1, p2, cv2.RANSAC, h_thresh)
        except cv2.error:
            H, mask_h = None, None
    r_h = float(mask_h.mean()) if (H is not None and mask_h is not None) else 0.0

    scale_delta = 0.0
    if H is not None:
        det = float(np.linalg.det(H[:2, :2]))
        if det > 0:
            scale_delta = abs(float(np.sqrt(det)) - 1.0)

    r_f = 0.0
    F = None
    if med_disp >= 1.0 and n >= 15:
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
    }


def _flat_pixel_ratio(gray: np.ndarray, valid_mask: np.ndarray | None = None) -> float:
    # Mild Gaussian blur suppresses paper-canvas grain / JPEG mosquito noise on 2D hand-drawn art
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    if valid_mask is not None and valid_mask.any():
        vals = mag[valid_mask]
    else:
        vals = mag.ravel()
    return float(np.mean(vals < 12.0)) if vals.size else 0.0


def _top8_color_coverage(rgb: np.ndarray) -> float:
    """Measures graphic/cel/paper palette sparsity: fraction of pixels in the top-8 3-bit RGB bins."""
    small = cv2.resize(rgb, (160, 90), interpolation=cv2.INTER_AREA)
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
    """Runs full P1-Lite analysis: shot detection, static UI mask, Dual H/F & 6-mode classification."""
    n = len(frames_rgb)
    if n == 0:
        return CameraMotionReport([], [], [], [], "static_2d")

    # Standardize working size (preserve aspect ratio)
    h0, w0 = frames_rgb[0].shape[:2]
    scale = 1.0 if w0 <= work_width else float(work_width) / float(w0)
    ww = max(64, (int(round(w0 * scale)) // 2) * 2)
    wh = max(64, (int(round(h0 * scale)) // 2) * 2)
    work_frames = [
        f if (f.shape[1] == ww and f.shape[0] == wh) else cv2.resize(f, (ww, wh), interpolation=cv2.INTER_AREA)
        for f in frames_rgb
    ]
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in work_frames]

    shots_idx, cut_ts = detect_shot_boundaries(work_frames, timestamps)
    frame_energy = [0.0] * n
    shot_summaries: list[ShotMotionSummary] = []

    for sid, (s0, s1) in enumerate(shots_idx):
        sub_rgb = work_frames[s0 : s1 + 1]
        sub_gray = grays[s0 : s1 + 1]
        static_mask, static_ratio, active_bbox = compute_static_ui_mask(sub_rgb)
        has_ui = static_ratio >= 0.15 and (1.0 - static_ratio) >= 0.15
        active_u8 = ((~static_mask).astype(np.uint8) * 255) if has_ui else None

        # Per-pair metrics inside this shot
        r_hs: list[float] = []
        r_fs: list[float] = []
        f_valid_pairs: list[tuple[float, float]] = []
        txs: list[float] = []
        tys: list[float] = []
        scales: list[float] = []
        med_disps: list[float] = []
        p90_disps: list[float] = []
        mads: list[float] = []
        upper_mads: list[float] = []
        upper_p99s: list[float] = []
        scroll_hits = 0
        scroll_resps: list[float] = []
        scroll_dys: list[float] = []
        dup_pairs = 0
        energies: list[float] = []

        # Crop active viewport for windowed phase correlation scroll check
        vx0, vy0, vx1, vy1 = (
            int(active_bbox[0] * ww),
            int(active_bbox[1] * wh),
            int(active_bbox[2] * ww),
            int(active_bbox[3] * wh),
        )
        vx1 = max(vx0 + 32, min(ww, vx1))
        vy1 = max(vy0 + 32, min(wh, vy1))
        hann_win = cv2.createHanningWindow((vx1 - vx0, vy1 - vy0), cv2.CV_32F) if min(vx1 - vx0, vy1 - vy0) >= 32 else None
        upper_h = max(16, int(round(wh * 0.80)))

        for k in range(1, len(sub_rgb)):
            g_prev, g_cur = sub_gray[k - 1], sub_gray[k]
            diff = np.abs(sub_rgb[k].astype(np.int16) - sub_rgb[k - 1].astype(np.int16))
            if has_ui:
                active_diff = diff[~static_mask]
                mad = float(active_diff.mean()) if active_diff.size else 0.0
                p99 = float(np.percentile(active_diff, 99)) if active_diff.size else 0.0
            else:
                mad = float(diff.mean())
                p99 = float(np.percentile(diff, 99))

            # Upper-80% diff ignores burned-in bottom subtitle text flicker on static PPT slides
            u_diff = diff[:upper_h, :, :]
            u_mad = float(u_diff.mean())
            u_p99 = float(np.percentile(u_diff, 99))
            upper_mads.append(u_mad)
            upper_p99s.append(u_p99)

            if mad < 1.5 and p99 < 8.0:
                dup_pairs += 1
            mads.append(mad)

            p1, p2 = _match_pair_points(g_prev, g_cur, active_u8)
            geom = fit_dual_h_f(p1, p2)
            r_hs.append(geom["r_h"])
            r_fs.append(geom["r_f"])
            if geom["med_disp"] >= 1.0 and geom["n_pts"] >= 15 and geom["F"] is not None:
                f_valid_pairs.append((geom["r_h"], geom["r_f"]))
            txs.append(geom["tx"])
            tys.append(geom["ty"])
            scales.append(geom["scale_delta"])
            med_disps.append(geom["med_disp"])
            p90_disps.append(geom["p90_disp"])

            # Windowed phase correlation scroll check inside active viewport
            if hann_win is not None:
                a_crop = g_prev[vy0:vy1, vx0:vx1].astype(np.float32)
                b_crop = g_cur[vy0:vy1, vx0:vx1].astype(np.float32)
                (sx, sy), resp = cv2.phaseCorrelate(a_crop, b_crop, hann_win)
                if resp >= 0.25 and abs(sy) >= 2.5 and abs(sy) > abs(sx) * 3.0:
                    scroll_hits += 1
                    scroll_resps.append(float(resp))
                    scroll_dys.append(float(sy))

            e_val = min(1.0, (geom["p90_disp"] / 25.0) * 0.65 + (mad / 30.0) * 0.35)
            frame_energy[s0 + k] = round(e_val, 4)
            energies.append(e_val)

        m = max(1, len(sub_rgb) - 1)
        dup_ratio = dup_pairs / float(m)
        sample_idxs = list(range(0, len(sub_gray), max(1, len(sub_gray) // 6)))
        flat_ratio = float(
            np.mean([_flat_pixel_ratio(sub_gray[idx][vy0:vy1, vx0:vx1], None) for idx in sample_idxs])
        )
        top8_col = float(np.mean([_top8_color_coverage(sub_rgb[idx]) for idx in sample_idxs]))
        # Localized object jump ratio in upper 80% (ignores bottom subtitles; catches animated 2D figures!)
        upper_jump_ratio = sum(1 for up99 in upper_p99s if up99 >= 20.0) / float(m)
        upper_mad_mean = float(np.mean(upper_mads)) if upper_mads else 0.0

        # Camera-trajectory roughness (independent-axis reversals + high-frequency acceleration)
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
                x_flip = (abs(txs[j - 1]) >= 1.0 and abs(txs[j]) >= 1.0 and txs[j - 1] * txs[j] < 0)
                y_flip = (abs(tys[j - 1]) >= 1.0 and abs(tys[j]) >= 1.0 and tys[j - 1] * tys[j] < 0)
                if x_flip or y_flip:
                    jitter_hits += 1
        jitter_ratio = jitter_hits / float(max(1, active_steps))
        mean_accel = float(np.mean(accel_ratios)) if accel_ratios else 0.0

        # Use ONLY pairs where F was actually estimated so pauses never dilute r_f to 0.0!
        if f_valid_pairs:
            mov_rh = float(np.mean([a for a, _ in f_valid_pairs]))
            mov_rf = float(np.mean([b for _, b in f_valid_pairs]))
        else:
            mov_rh = float(np.mean(r_hs)) if r_hs else 0.0
            mov_rf = float(np.mean(r_fs)) if r_fs else 0.0
        mean_rh = mov_rh
        mean_rf = mov_rf

        mean_med = float(np.mean(med_disps)) if med_disps else 0.0
        mean_p90 = float(np.mean(p90_disps)) if p90_disps else 0.0
        p75_p90 = float(np.percentile(p90_disps, 75)) if p90_disps else 0.0
        max_med = float(np.max(med_disps)) if med_disps else 0.0
        mean_mad = float(np.mean(mads)) if mads else 0.0
        mean_tx = float(np.mean(txs)) if txs else 0.0
        mean_ty = float(np.mean(tys)) if tys else 0.0
        mean_scale = float(np.mean(scales)) if scales else 0.0
        scroll_ratio = scroll_hits / float(m)
        scroll_dir_consistent = (
            abs(sum(1 if d > 0 else -1 for d in scroll_dys)) / float(len(scroll_dys)) >= 0.7
            if scroll_dys
            else False
        )
        is_scroll_canvas = has_ui or (flat_ratio >= 0.60)
        # 2D animation: graphic/cel/paper palette + fixed background canvas + repeated spatial translation
        # (excludes single-frame PPT slide pops via p75_p90, and excludes Blender 3D orbits via |mean_tx/ty| < 3.0)
        has_repeated_spatial_motion = (p75_p90 >= 2.5) or (bool(f_valid_pairs) and mov_rh < 0.78)
        is_stepped_2d = (
            top8_col >= 0.72
            and upper_jump_ratio >= 0.12
            and has_repeated_spatial_motion
            and (
                (flat_ratio >= 0.72 and dup_ratio >= 0.30)
                or (
                    static_ratio >= 0.35
                    and abs(mean_tx) < 3.0
                    and abs(mean_ty) < 3.0
                    and (dup_ratio >= 0.25 or (bool(f_valid_pairs) and mov_rh < 0.75))
                )
            )
        )

        # 6-way camera_mode classification
        if len(sub_rgb) == 1:
            mode, conf = "scene_cut", 0.9
        elif scroll_ratio >= 0.35 and scroll_dir_consistent and is_scroll_canvas and (float(np.mean(scroll_resps)) >= 0.28):
            mode, conf = "scroll_1d", min(0.95, 0.6 + scroll_ratio * 0.35)
        elif is_stepped_2d:
            mode, conf = "2d_animation_stepped", min(0.92, 0.58 + 0.32 * max(dup_ratio, upper_jump_ratio))
        elif mean_p90 < 1.5 and mean_med < 0.7 and upper_mad_mean < 6.0 and not (bool(f_valid_pairs) and mov_rh < 0.80):
            mode, conf = "static_2d", 0.92
        elif (mean_med >= 1.2 or max_med >= 3.0) and jitter_ratio >= 0.38 and mean_accel >= 0.65:
            mode, conf = "handheld_shaky", min(0.92, 0.55 + 0.35 * max(jitter_ratio, min(1.0, mean_accel)))
        elif f_valid_pairs and mov_rh < 0.75 and mov_rf >= 0.72 and (mov_rf - mov_rh) >= 0.08:
            mode, conf = "3d_parallax_or_orbit", min(0.92, 0.6 + (mov_rf - mov_rh))
        elif mov_rh >= 0.75 and (mean_med >= 1.2 or mean_scale >= 0.015):
            mode, conf = "planar_pan_zoom", min(0.94, 0.6 + mov_rh * 0.35)
        elif f_valid_pairs and (mov_rf - mov_rh) >= 0.08:
            mode, conf = "3d_parallax_or_orbit", 0.72
        elif mean_med >= 1.5 or upper_mad_mean >= 8.0:
            mode, conf = "handheld_shaky", 0.65
        else:
            mode, conf = "static_2d", 0.70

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

    # Duration-weighted dominant mode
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
    )
