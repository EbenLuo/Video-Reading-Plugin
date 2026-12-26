"""Pillar 1 Tier-2: Camera-decoupled Dense Optical Flow (RAFT-Small / DIS fallback)
& Long-Range Cross-Occlusion Point Tracking (CoTracker3 Online, BF16).

Strictly serial GPU execution via ModelHost (<= 1.8 GB peak reserved VRAM on RTX 5070 sm_120):
- Dense Flow: torchvision `raft_small` (zero-compile pure PyTorch CUDA 13.0) with automatic
  OpenCV DIS CPU fallback -> separates global background camera motion (RANSAC Homography)
  from foreground dynamic object motion (`residual_flow_map` + moving object proposals).
- Long-Range Point Tracking: `CoTrackerOnlinePredictor` (`facebook/cotracker3`, `scaled_online.pth`)
  tracks dense grids or custom entity points across 16-frame sliding windows with visibility-aware
  occlusion/re-entry detection, camera-compensated trajectories, and visual trajectory overlays.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .camera_motion import _normalize_rgb_u8
from .config import apply_l3_cache_env
from .model_host import ModelHost, get_model_host

logger = logging.getLogger("video_reader.l3.flow_tracker")

_FLOW_GRID_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _get_flow_coord_grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    key = (int(h), int(w))
    cached = _FLOW_GRID_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_FLOW_GRID_CACHE) >= 8:
        _FLOW_GRID_CACHE.clear()
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    _FLOW_GRID_CACHE[key] = (gy, gx)
    return gy, gx


def _save_rgb_jpeg(rgb: np.ndarray, out_path: Path, quality: int = 90) -> Path:
    """Saves an RGB uint8 image via PIL (safe for non-ASCII / CJK paths on Windows)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(rgb)).save(out_path, format="JPEG", quality=int(quality))
    return out_path


def _align_dims(h: int, w: int, max_width: int = 512, align: int = 8) -> tuple[int, int]:
    scale = 1.0 if w <= max_width else float(max_width) / float(w)
    nw = max(align * 4, (int(round(w * scale)) // align) * align)
    nh = max(align * 4, (int(round(h * scale)) // align) * align)
    return nh, nw


def _direction_label(dx: float, dy: float, mag_thresh: float = 0.03) -> str:
    mag = math.hypot(dx, dy)
    if mag < mag_thresh:
        return "stationary"
    ang = math.degrees(math.atan2(-dy, dx))  # +y is downward in image coords; invert for compass
    if -22.5 <= ang < 22.5:
        return "right"
    if 22.5 <= ang < 67.5:
        return "up-right"
    if 67.5 <= ang < 112.5:
        return "up"
    if 112.5 <= ang < 157.5:
        return "up-left"
    if ang >= 157.5 or ang < -157.5:
        return "left"
    if -157.5 <= ang < -112.5:
        return "down-left"
    if -112.5 <= ang < -67.5:
        return "down"
    return "down-right"


def _decouple_camera_flow_with_mag(
    flow_hw2: np.ndarray,
    active_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Fits a background RANSAC Homography from dense flow and returns `(resid, cam_mag, resid_mag, rmag_hw)`."""
    h, w = flow_hw2.shape[:2]
    step = max(8, min(h, w) // 24)
    ys, xs = np.mgrid[step // 2 : h : step, step // 2 : w : step]
    xs_f = xs.ravel().astype(np.float32)
    ys_f = ys.ravel().astype(np.float32)
    if active_mask is not None:
        keep = active_mask[ys.ravel(), xs.ravel()]
        if int(keep.sum()) >= 16:
            xs_f = xs_f[keep]
            ys_f = ys_f[keep]

    u_s = flow_hw2[ys_f.astype(np.int32), xs_f.astype(np.int32), 0]
    v_s = flow_hw2[ys_f.astype(np.int32), xs_f.astype(np.int32), 1]
    p1 = np.stack([xs_f, ys_f], axis=1)
    p2 = np.stack([xs_f + u_s, ys_f + v_s], axis=1)

    H = None
    if len(p1) >= 12:
        try:
            H, _ = cv2.findHomography(p1, p2, cv2.USAC_MAGSAC, 2.0, confidence=0.99, maxIters=1000)
        except cv2.error:
            try:
                H, _ = cv2.findHomography(p1, p2, cv2.RANSAC, 2.0)
            except cv2.error:
                H = None

    cam_flow: np.ndarray | None = None
    if H is not None and np.isfinite(H).all():
        grid_y, grid_x = _get_flow_coord_grid(h, w)
        denom = H[2, 0] * grid_x + H[2, 1] * grid_y + H[2, 2]
        # Guard against projective horizon poles where denom crosses ~0
        if float(np.min(np.abs(denom))) >= 0.05:
            warped_x = (H[0, 0] * grid_x + H[0, 1] * grid_y + H[0, 2]) / denom
            warped_y = (H[1, 0] * grid_x + H[1, 1] * grid_y + H[1, 2]) / denom
            cand = np.stack([warped_x - grid_x, warped_y - grid_y], axis=-1).astype(np.float32)
            if np.isfinite(cand).all() and float(np.max(np.abs(cand))) <= max(h, w) * 1.5:
                cam_flow = cand

    if cam_flow is None:
        # Fallback: median translation decoupling
        med_u = float(np.median(u_s)) if len(u_s) else 0.0
        med_v = float(np.median(v_s)) if len(v_s) else 0.0
        cam_flow = np.empty_like(flow_hw2)
        cam_flow[..., 0] = med_u
        cam_flow[..., 1] = med_v

    # Guard huge (>50% area) foreground inversion: if RANSAC latched onto a giant moving foreground
    # while >=3 of the 4 middle-edge perimeter segments are genuinely static (<1.0 px median), treat
    # camera as static! Checking 4 separate edge segments avoids false zeroing when 2-sided pure-black
    # letterbox/pillarbox bars have 0.0 px flow while the active interior pans strongly.
    b_t = max(4, int(round(0.08 * min(h, w))))
    perim_mask = np.zeros((h, w), dtype=bool)
    perim_mask[:b_t, :] = True
    perim_mask[-b_t:, :] = True
    perim_mask[:, :b_t] = True
    perim_mask[:, -b_t:] = True
    if active_mask is not None and active_mask.any():
        perim_mask &= active_mask
        if int(perim_mask.sum()) >= 32:
            perim_mag = float(np.median(np.hypot(flow_hw2[perim_mask, 0], flow_hw2[perim_mask, 1])))
            est_cam_mag = float(np.median(np.hypot(cam_flow[perim_mask, 0], cam_flow[perim_mask, 1])))
            if perim_mag < 1.0 and est_cam_mag >= 2.5:
                cam_flow = np.zeros_like(flow_hw2)
    elif int(perim_mask.sum()) >= 32:
        y_q0, y_q1 = int(round(0.22 * h)), max(int(round(0.22 * h)) + 1, int(round(0.78 * h)))
        x_q0, x_q1 = int(round(0.22 * w)), max(int(round(0.22 * w)) + 1, int(round(0.78 * w)))
        flow_mag_hw = np.hypot(flow_hw2[..., 0], flow_hw2[..., 1])
        side_meds = [
            float(np.median(flow_mag_hw[:b_t, x_q0:x_q1])),
            float(np.median(flow_mag_hw[h - b_t :, x_q0:x_q1])),
            float(np.median(flow_mag_hw[y_q0:y_q1, :b_t])),
            float(np.median(flow_mag_hw[y_q0:y_q1, w - b_t :])),
        ]
        static_sides = sum(1 for m_val in side_meds if m_val < 1.0)
        est_cam_mag = float(np.median(np.hypot(cam_flow[perim_mask, 0], cam_flow[perim_mask, 1])))
        if static_sides >= 3 and est_cam_mag >= 2.5:
            cam_flow = np.zeros_like(flow_hw2)

    resid = flow_hw2 - cam_flow
    if active_mask is not None and active_mask.any():
        # Suppress static UI chrome so stationary panels never show up as fake -cam_flow foreground motion
        resid = resid.copy()
        resid[~active_mask] = 0.0
        rmag_full = np.hypot(resid[..., 0], resid[..., 1])
        rmag_full[~active_mask] = 0.0
        cam_mag = float(np.mean(np.hypot(cam_flow[active_mask, 0], cam_flow[active_mask, 1])))
        resid_mag = float(np.mean(rmag_full[active_mask]))
    else:
        rmag_full = np.hypot(resid[..., 0], resid[..., 1])
        cam_mag = float(np.mean(np.hypot(cam_flow[..., 0], cam_flow[..., 1])))
        resid_mag = float(np.mean(rmag_full))
    return resid, cam_mag, resid_mag, rmag_full


def _decouple_camera_flow(
    flow_hw2: np.ndarray,
    active_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """Fits a background RANSAC Homography from dense flow and returns `(residual_flow, cam_mag, resid_mag)`."""
    resid, cam_mag, resid_mag, _ = _decouple_camera_flow_with_mag(flow_hw2, active_mask=active_mask)
    return resid, cam_mag, resid_mag


def _extract_residual_proposals(
    resid_mag_hw: np.ndarray,
    *,
    min_mag_px: float = 2.5,
    max_boxes: int = 5,
    border_suppress: bool = False,
    border_suppress_px: int = 0,
    max_area_pct: float = 65.0,
) -> list[dict[str, Any]]:
    """Extracts normalized foreground moving-object bounding boxes from residual flow magnitude."""
    max_boxes_i = int(max_boxes)
    if max_boxes_i <= 0:
        return []
    h, w = resid_mag_hw.shape[:2]
    work = resid_mag_hw
    if border_suppress or border_suppress_px > 0:
        # Suppress frame-edge disocclusion strips caused by fast camera panning (scaled with camera flow!)
        margin = max(
            int(border_suppress_px),
            max(2, int(round(0.025 * min(h, w)))) if border_suppress else 0,
        )
        margin = min(margin, int(round(0.15 * min(h, w))))
        if margin > 0 and margin * 2 < min(h, w) - 8:
            work = resid_mag_hw.copy()
            work[:margin, :] = 0.0
            work[-margin:, :] = 0.0
            work[:, :margin] = 0.0
            work[:, -margin:] = 0.0
    p92 = float(np.percentile(work, 92))
    active_vals = work[work >= min_mag_px]
    core_thr = float(np.percentile(active_vals, 35)) if active_vals.size >= 36 else min_mag_px
    thresh = max(min_mag_px, p92 * 0.75, core_thr)
    mask = (work >= thresh).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    num_cc, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    proposals: list[dict[str, Any]] = []
    min_area = max(36, int(0.004 * h * w))
    for cc in range(1, num_cc):
        area = int(stats[cc, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        area_pct = 100.0 * area / float(h * w)
        if area_pct > float(max_area_pct):
            continue
        x0 = int(stats[cc, cv2.CC_STAT_LEFT])
        y0 = int(stats[cc, cv2.CC_STAT_TOP])
        bw = int(stats[cc, cv2.CC_STAT_WIDTH])
        bh = int(stats[cc, cv2.CC_STAT_HEIGHT])
        patch_mag = float(work[y0 : y0 + bh, x0 : x0 + bw].mean())
        proposals.append(
            {
                "bbox_norm": [
                    round(x0 / float(w), 4),
                    round(y0 / float(h), 4),
                    round((x0 + bw) / float(w), 4),
                    round((y0 + bh) / float(h), 4),
                ],
                "area_pct": round(area_pct, 2),
                "mean_residual_px": round(patch_mag, 2),
            }
        )
    proposals.sort(key=lambda p: -(p["mean_residual_px"] * math.sqrt(max(0.1, p["area_pct"]))))
    return proposals[:max_boxes_i]


def _render_flow_overlay(
    frame_rgb: np.ndarray,
    resid_flow: np.ndarray,
    proposals: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Renders side-by-side RGB + residual foreground optical flow heatmap with proposal boxes."""
    h, w = frame_rgb.shape[:2]
    mag = np.hypot(resid_flow[..., 0], resid_flow[..., 1])
    norm_mag = np.clip((mag / max(6.0, float(np.percentile(mag, 98)))) * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(norm_mag, cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blend = cv2.addWeighted(frame_rgb, 0.55, heat_rgb, 0.45, 0)

    annotated = frame_rgb.copy()
    for i, prop in enumerate(proposals, start=1):
        x0, y0, x1, y1 = prop["bbox_norm"]
        p0 = (int(x0 * w), int(y0 * h))
        p1 = (int(x1 * w), int(y1 * h))
        cv2.rectangle(annotated, p0, p1, (80, 255, 120), 2)
        cv2.putText(
            annotated,
            f"M{i} ({prop['mean_residual_px']:.1f}px)",
            (p0[0] + 3, max(16, p0[1] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (80, 255, 120),
            1,
            cv2.LINE_AA,
        )

    panel = np.hstack([annotated, blend])
    return _save_rgb_jpeg(panel, out_path, quality=90)


def _clear_raft_corr_pyramid(model: Any) -> None:
    """Clears transient 4D CUDA correlation-pyramid tensors (~246 MB) retained on `model.corr_block.corr_pyramid`."""
    if model is None:
        return
    corr_blk = getattr(model, "corr_block", None)
    if corr_blk is not None and hasattr(corr_blk, "corr_pyramid"):
        pyr = getattr(corr_blk, "corr_pyramid", None)
        if isinstance(pyr, list):
            pyr.clear()
        try:
            corr_blk.corr_pyramid = []
        except Exception:
            pass
    if hasattr(model, "modules"):
        for mod in model.modules():
            if mod is not corr_blk and hasattr(mod, "corr_pyramid"):
                pyr_m = getattr(mod, "corr_pyramid", None)
                if isinstance(pyr_m, list):
                    pyr_m.clear()
                try:
                    mod.corr_pyramid = []
                except Exception:
                    pass


def _park_raft_bundle_to_cpu(bundle: Any) -> Any:
    """Parks `torchvision/raft_small` on CPU with 0 MB leaked VRAM by clearing `corr_pyramid` first."""
    if isinstance(bundle, dict):
        mdl = bundle.get("model")
        _clear_raft_corr_pyramid(mdl)
        if mdl is not None and hasattr(mdl, "to"):
            bundle["model"] = mdl.to("cpu")
        bundle["device"] = "cpu"
    else:
        _clear_raft_corr_pyramid(bundle)
        if hasattr(bundle, "to"):
            bundle = bundle.to("cpu")
    return bundle


def _cleanup_raft_bundle(bundle: Any) -> None:
    """Clears `CorrBlock.corr_pyramid` (unregistered list of CUDA tensors ~246 MB!) and parks RAFT on CPU."""
    _park_raft_bundle_to_cpu(bundle)


def _load_raft_small(device: str = "cuda") -> Any:
    import torch
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

    apply_l3_cache_env()
    weights = Raft_Small_Weights.DEFAULT
    model = raft_small(weights=weights, progress=False).to(device).eval()
    transforms = weights.transforms()
    return {"model": model, "transforms": transforms, "device": device}


def compute_dense_residual_flow(
    frames_rgb: list[np.ndarray],
    timestamps: list[float],
    *,
    max_width: int = 512,
    static_mask: np.ndarray | None = None,
    cut_timestamps: list[float] | None = None,
    use_gpu: bool = True,
    host: ModelHost | None = None,
    overlay_path: str | Path | None = None,
) -> dict[str, Any]:
    """Computes camera-decoupled dense residual optical flow on a short clip window (5-15s).

    Uses GPU `torchvision.raft_small` (zero-compile, ~250 MB VRAM) via `ModelHost` when CUDA is
    available and weights are reachable, cleanly falling back to OpenCV DIS optical flow on CPU.
    """
    if len(frames_rgb) != len(timestamps):
        raise ValueError(f"frames_rgb length ({len(frames_rgb)}) != timestamps length ({len(timestamps)})")
    t0 = time.perf_counter()
    if len(frames_rgb) < 2:
        return {
            "backend": "none",
            "resolution": [0, 0],
            "pair_count": 0,
            "mean_camera_flow_px": 0.0,
            "mean_residual_flow_px": 0.0,
            "peak_residual_flow_px": 0.0,
            "peak_residual_t": float(timestamps[0]) if timestamps else 0.0,
            "moving_area_pct_mean": 0.0,
            "proposals": [],
            "frame_proposals": [],
            "overlay_path": None,
            "vram_telemetry": {},
            "elapsed_sec": 0.0,
        }

    norm_frames = [_normalize_rgb_u8(f) for f in frames_rgb]
    h0, w0 = norm_frames[0].shape[:2]
    nh, nw = _align_dims(h0, w0, max_width=max_width, align=8)
    work_frames = [
        f if (f.shape[0] == nh and f.shape[1] == nw) else cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA)
        for f in norm_frames
    ]
    act_mask = None
    if static_mask is not None:
        sm_resized = cv2.resize(static_mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
        act_mask = sm_resized == 0

    flows: list[np.ndarray] = []
    backend = "opencv_dis_cpu"
    vram_report: dict[str, Any] = {}

    if use_gpu:
        raft_err: str | None = None
        try:
            import torch

            if torch.cuda.is_available():
                mh = host or get_model_host()
                with mh.stage(
                    "p1_raft_small_flow",
                    "torchvision/raft_small",
                    lambda: _load_raft_small("cuda"),
                    on_gpu=True,
                    unload_after=True,
                    cleanup=_cleanup_raft_bundle,
                    park_cpu=_park_raft_bundle_to_cpu,
                ) as (bundle, rep):
                    model = bundle["model"]
                    tfm = bundle["transforms"]
                    amp_dtype = mh.get_default_dtype()
                    use_amp = amp_dtype in (torch.bfloat16, torch.float16)
                    b1 = b2 = t1 = t2 = pred_list = None
                    try:
                        with torch.inference_mode():
                            # Batch pairs in chunks of 8 under BF16/FP16 Tensor-Core autocast (VRAM <= 480 MB)
                            n_pairs = len(work_frames) - 1
                            for bi in range(0, n_pairs, 8):
                                b1 = torch.stack(
                                    [torch.from_numpy(work_frames[k]).permute(2, 0, 1) for k in range(bi, min(n_pairs, bi + 8))]
                                )
                                b2 = torch.stack(
                                    [torch.from_numpy(work_frames[k + 1]).permute(2, 0, 1) for k in range(bi, min(n_pairs, bi + 8))]
                                )
                                t1, t2 = tfm(b1, b2)
                                t1, t2 = t1.to("cuda", non_blocking=True), t2.to("cuda", non_blocking=True)
                                if use_amp:
                                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                                        pred_list = model(t1, t2, num_flow_updates=6)
                                else:
                                    pred_list = model(t1, t2, num_flow_updates=6)
                                pred = pred_list[-1].detach().float().cpu().permute(0, 2, 3, 1).numpy()
                                for j in range(pred.shape[0]):
                                    flows.append(pred[j])
                                del b1, b2, t1, t2, pred_list
                                b1 = b2 = t1 = t2 = pred_list = None
                    finally:
                        _clear_raft_corr_pyramid(model)
                        del b1, b2, t1, t2, pred_list, model, tfm, bundle
                backend = "torchvision_raft_small_cuda"
                vram_report = rep.to_dict()
        except Exception as exc:
            raft_err = str(exc)
            logger.debug("RAFT-Small GPU unavailable (%s); falling back to OpenCV DIS CPU flow", raft_err)
            flows.clear()
        if raft_err is not None:
            import gc

            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    if not flows:
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in work_frames]
        for k in range(len(grays) - 1):
            fl = dis.calc(grays[k], grays[k + 1], None)
            flows.append(fl.astype(np.float32))
        backend = "opencv_dis_cpu"

    cam_mags: list[float] = []
    resid_mags: list[float] = []
    resid_p95s: list[float] = []
    area_pcts: list[float] = []
    best_idx = 0
    best_p95 = -1.0
    best_resid_flow: np.ndarray | None = None
    best_proposals: list[dict[str, Any]] = []
    frame_proposals: list[dict[str, Any]] = []

    cuts = [float(c) for c in (cut_timestamps or [])]
    frame_lumas = [float(np.mean(f)) for f in work_frames]

    def _straddles_cut(t0_p: float, t1_p: float) -> bool:
        # cut_timestamps stores timestamps[s0] (first frame of the new shot):
        # strictly match ONLY pair (s0-1 -> s0), NEVER dropping post-cut pair (s0 -> s0+1)!
        return any((t0_p + 1e-3) < ct <= (t1_p + 1e-3) for ct in cuts)

    for k, fl in enumerate(flows):
        is_cut_pair = _straddles_cut(float(timestamps[k]), float(timestamps[k + 1]))
        # Skip near-black fade-in/fade-out transition pairs that cause massive dark shadow-patch flow artifacts
        is_fade_black = (
            frame_lumas[k] < 12.0
            or frame_lumas[k + 1] < 12.0
            or abs(frame_lumas[k + 1] - frame_lumas[k]) > 28.0
        )
        resid, c_mag, r_mag, rmag_hw = _decouple_camera_flow_with_mag(fl, active_mask=act_mask)
        if act_mask is not None and act_mask.any():
            vals = rmag_hw[act_mask]
        else:
            vals = rmag_hw.ravel()
        p95 = float(np.percentile(vals, 95)) if vals.size else 0.0
        area_pct = float(np.mean(vals >= 2.0) * 100.0) if vals.size else 0.0
        moving_px_cnt = int(np.count_nonzero(vals >= 2.0)) if vals.size else 0
        min_moving_px = max(36, int(0.004 * max(1, vals.size)))
        b_margin_px = int(math.ceil(c_mag * 1.15)) if c_mag >= 2.0 else 0

        props_k: list[dict[str, Any]] = []
        if not is_cut_pair:
            cam_mags.append(c_mag)
            resid_mags.append(r_mag)
            resid_p95s.append(p95)
            area_pcts.append(area_pct)
            # Tail-area gate (matching min_area=0.4%) instead of p95>=1.8 so small (<4%) objects aren't invisible!
            if (not is_fade_black) and moving_px_cnt >= min_moving_px:
                props_k = _extract_residual_proposals(
                    rmag_hw,
                    min_mag_px=2.0,
                    max_boxes=4,
                    border_suppress=(c_mag >= 2.0),
                    border_suppress_px=b_margin_px,
                )
                if props_k:
                    # Forward flow F_{k -> k+1} is defined strictly on frame `k`'s pixel grid!
                    frame_proposals.append(
                        {
                            "frame_idx": int(k),
                            "t": round(float(timestamps[k]), 3),
                            "p95_px": round(p95, 2),
                            "camera_flow_px": round(c_mag, 2),
                            "border_margin_norm": round(
                                min(0.15, float(max(b_margin_px, int(round(0.025 * min(nh, nw))) if c_mag >= 2.0 else 0)) / float(max(1, min(nh, nw)))),
                                4,
                            ),
                            "proposals": props_k,
                        }
                    )
            if p95 > best_p95 or best_resid_flow is None:
                best_p95 = p95
                best_idx = k
                best_resid_flow = resid
                best_proposals = (
                    props_k
                    if props_k
                    else (
                        []
                        if is_fade_black
                        else _extract_residual_proposals(
                            rmag_hw,
                            border_suppress=(c_mag >= 2.0),
                            border_suppress_px=b_margin_px,
                        )
                    )
                )

    saved_overlay: str | None = None
    if overlay_path is not None and best_resid_flow is not None:
        saved_overlay = str(
            _render_flow_overlay(work_frames[best_idx], best_resid_flow, best_proposals, Path(overlay_path)).resolve()
        )

    return {
        "backend": backend,
        "resolution": [nw, nh],
        "pair_count": len(flows),
        "mean_camera_flow_px": round(float(np.mean(cam_mags)) if cam_mags else 0.0, 3),
        "mean_residual_flow_px": round(float(np.mean(resid_mags)) if resid_mags else 0.0, 3),
        "peak_residual_flow_px": round(float(max(resid_p95s, default=0.0)), 3),
        "peak_residual_t": round(float(timestamps[best_idx]), 3),
        "moving_area_pct_mean": round(float(np.mean(area_pcts)) if area_pcts else 0.0, 2),
        "proposals": best_proposals,
        "frame_proposals": frame_proposals,
        "overlay_path": saved_overlay,
        "vram_telemetry": vram_report,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def _load_cotracker3_online(device: str = "cuda") -> Any:
    import torch
    from cotracker.predictor import CoTrackerOnlinePredictor  # type: ignore[import-not-found]
    from huggingface_hub import hf_hub_download

    paths = apply_l3_cache_env()
    cache_dir = str(paths.hf_cache / "hub")
    try:
        ckpt = hf_hub_download("facebook/cotracker3", "scaled_online.pth", cache_dir=cache_dir, local_files_only=True)
    except Exception:
        ckpt = hf_hub_download("facebook/cotracker3", "scaled_online.pth", cache_dir=cache_dir)
    model = CoTrackerOnlinePredictor(checkpoint=ckpt)
    return model.to(device).eval()


def _track_points_lk_cpu_fallback(
    work_frames: list[np.ndarray],
    grid_size: int = 10,
    query_points_px: list[tuple[int, float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Lightweight bidirectional PyrLK multi-frame fallback honoring each query's seed frame `fi`."""
    t_len = len(work_frames)
    h, w = work_frames[0].shape[:2]
    grid_size = max(2, int(grid_size))
    if query_points_px:
        queries = [
            (max(0, min(t_len - 1, int(fi))), float(x), float(y))
            for fi, x, y in query_points_px
        ]
    else:
        ys = np.linspace(h * 0.1, h * 0.9, grid_size)
        xs = np.linspace(w * 0.1, w * 0.9, grid_size)
        queries = [(0, float(x), float(y)) for y in ys for x in xs]

    n_pts = len(queries)
    tracks = np.zeros((t_len, n_pts, 2), dtype=np.float32)
    vis = np.zeros((t_len, n_pts), dtype=np.float32)
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in work_frames]
    lk_params = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))

    # Group queries by anchor frame `fi` and track forward & backward from `fi`
    by_anchor: dict[int, list[int]] = {}
    for idx, (fi, x, y) in enumerate(queries):
        by_anchor.setdefault(fi, []).append(idx)
        tracks[fi, idx] = [x, y]
        vis[fi, idx] = 1.0

    def _step_lk(g_src: np.ndarray, g_dst: np.ndarray, cur_xy: np.ndarray, alive_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cur = cur_xy.reshape(-1, 1, 2).astype(np.float32)
        nxt, st1, _ = cv2.calcOpticalFlowPyrLK(g_src, g_dst, cur, None, **lk_params)
        if nxt is None or st1 is None:
            return cur_xy.copy(), np.zeros_like(alive_mask)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(g_dst, g_src, nxt, None, **lk_params)
        if back is None or st2 is None:
            ok = st1.ravel() == 1
        else:
            fb = np.linalg.norm(cur.reshape(-1, 2) - back.reshape(-1, 2), axis=1)
            ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < 2.5)
        nxt_2d = nxt.reshape(-1, 2)
        in_bounds = (nxt_2d[:, 0] >= 0) & (nxt_2d[:, 0] < w) & (nxt_2d[:, 1] >= 0) & (nxt_2d[:, 1] < h)
        new_alive = alive_mask & ok & in_bounds
        out_xy = np.where(new_alive[:, None], nxt_2d, cur_xy)
        return out_xy, new_alive

    for anchor_fi, idxs in by_anchor.items():
        init_xy = np.array([[queries[i][1], queries[i][2]] for i in idxs], dtype=np.float32)
        # Forward pass: anchor_fi -> t_len - 1
        cur_xy = init_xy.copy()
        alive = np.ones((len(idxs),), dtype=bool)
        for ti in range(anchor_fi + 1, t_len):
            cur_xy, alive = _step_lk(grays[ti - 1], grays[ti], cur_xy, alive)
            for j, pi in enumerate(idxs):
                tracks[ti, pi] = cur_xy[j]
                vis[ti, pi] = 1.0 if alive[j] else 0.0
        # Backward pass: anchor_fi -> 0
        cur_xy = init_xy.copy()
        alive = np.ones((len(idxs),), dtype=bool)
        for ti in range(anchor_fi - 1, -1, -1):
            cur_xy, alive = _step_lk(grays[ti + 1], grays[ti], cur_xy, alive)
            for j, pi in enumerate(idxs):
                tracks[ti, pi] = cur_xy[j]
                vis[ti, pi] = 1.0 if alive[j] else 0.0

    return tracks, vis


def _render_tracks_overlay(
    bg_rgb: np.ndarray,
    tracks_xy: np.ndarray,
    vis_tn: np.ndarray,
    active_indices: list[int],
    out_path: Path,
) -> Path:
    """Draws color-coded temporal point trajectories (blue=start -> cyan -> yellow -> red=end)."""
    canvas = bg_rgb.copy()
    t_len = tracks_xy.shape[0]
    palette = [
        (40, 120, 255),   # start blue
        (30, 220, 220),   # cyan
        (250, 220, 40),   # yellow
        (255, 60, 40),    # end red
    ]

    def _color_at(frac: float) -> tuple[int, int, int]:
        pos = max(0.0, min(1.0, frac)) * (len(palette) - 1)
        i0 = int(pos)
        i1 = min(len(palette) - 1, i0 + 1)
        a = pos - i0
        return tuple(int(round(palette[i0][c] * (1.0 - a) + palette[i1][c] * a)) for c in range(3))

    for pi in active_indices[:48]:
        for ti in range(1, t_len):
            p0 = (int(round(tracks_xy[ti - 1, pi, 0])), int(round(tracks_xy[ti - 1, pi, 1])))
            p1 = (int(round(tracks_xy[ti, pi, 0])), int(round(tracks_xy[ti, pi, 1])))
            col = _color_at(ti / float(max(1, t_len - 1)))
            if vis_tn[ti - 1, pi] > 0.5 and vis_tn[ti, pi] > 0.5:
                cv2.line(canvas, p0, p1, col, 2, cv2.LINE_AA)
            elif vis_tn[ti, pi] > 0.5:
                # Re-emergence point after occlusion marked with a crisp white ring
                cv2.circle(canvas, p1, 4, (255, 255, 255), 1, cv2.LINE_AA)
        end_p = (int(round(tracks_xy[-1, pi, 0])), int(round(tracks_xy[-1, pi, 1])))
        if vis_tn[-1, pi] > 0.5:
            cv2.circle(canvas, end_p, 3, (255, 60, 40), -1, cv2.LINE_AA)

    return _save_rgb_jpeg(canvas, out_path, quality=90)


@dataclass
class PointTrackingResult:
    backend: str
    frame_count: int
    track_count: int
    active_track_count: int
    occlusion_reentry_tracks: int
    dominant_direction: str
    mean_compensated_disp_norm: float
    mean_straightness: float
    peak_speed_t: float
    peak_speed_px_per_sec: float
    overlay_path: str | None
    elapsed_sec: float
    sample_trajectories: list[dict[str, Any]] = field(default_factory=list)
    vram_telemetry: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "frame_count": self.frame_count,
            "track_count": self.track_count,
            "active_track_count": self.active_track_count,
            "occlusion_reentry_tracks": self.occlusion_reentry_tracks,
            "dominant_direction": self.dominant_direction,
            "mean_compensated_disp_norm": round(self.mean_compensated_disp_norm, 4),
            "mean_straightness": round(self.mean_straightness, 3),
            "peak_speed_t": round(self.peak_speed_t, 3),
            "peak_speed_px_per_sec": round(self.peak_speed_px_per_sec, 2),
            "overlay_path": self.overlay_path,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "sample_trajectories": self.sample_trajectories,
            "vram_telemetry": self.vram_telemetry,
        }


def build_hybrid_cotracker_queries(
    frames_rgb: list[np.ndarray],
    timestamps: list[float],
    *,
    static_mask: np.ndarray | None = None,
    active_viewport_bbox: list[float] | None = None,
    has_ui: bool = False,
    cut_timestamps: list[float] | None = None,
    flow_frame_proposals: list[dict[str, Any]] | None = None,
    entities: list[dict[str, Any]] | None = None,
    explicit_prompts: bool = False,
    global_grid_1shot: int = 4,
    fg_budget_1shot: int = 24,
) -> tuple[list[tuple[int, float, float]], dict[str, Any]]:
    """Builds generalized hybrid `(t_idx, x_norm, y_norm)` queries for CoTracker3 Online:
    - Coarse global grid per shot (`4x4 = 16` on 1-3 shots, `3x3 = 9` on >=4 shots) at `s0` for global coverage
      (bounded inside the active viewport when desktop UI chrome `has_ui=True` is detected).
    - Foreground-enriched 2D Shi-Tomasi corners + 1D high-gradient 3D silhouette/wireframe edges (`24` pts on 1-shot,
      scaled cleanly across multi-shot so total queries <= 135 & Peak VRAM <= 1.66 GB), allocated across `[s0, fi_p1, fi_p2]`
      proportional to intra-phase residual-flow energy (`sqrt(p95_px)`) with minimum spatial spacing inside the active
      non-UI viewport.
    """
    t_len = len(frames_rgb)
    if t_len < 2 or len(timestamps) != t_len:
        return [], {"total": 0, "global_grid": 0, "fg_enriched": 0, "shots": 0}

    norm_frames = [_normalize_rgb_u8(f) for f in frames_rgb]
    h0, w0 = norm_frames[0].shape[:2]
    nh, nw = _align_dims(h0, w0, max_width=384, align=16)
    work_frames = [
        f if (f.shape[:2] == (nh, nw)) else cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA)
        for f in norm_frames
    ]
    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in work_frames]
    diag = math.hypot(nw, nh)

    # 1. Active non-UI viewport mask: intersect dilated (~static_mask) with padded active_viewport_bbox ONLY when true
    # desktop UI chrome is detected via `has_ui == True`; natural live-action clips keep the full 100% frame!
    act_mask = np.ones((nh, nw), dtype=bool)
    if has_ui:
        if static_mask is not None and static_mask.size > 0:
            sm_res = cv2.resize(static_mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
            cand_act = ~sm_res
            if float(cand_act.mean()) >= 0.03:
                k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
                act_mask = cv2.dilate(cand_act.astype(np.uint8), k_dil) > 0
        if (
            active_viewport_bbox
            and len(active_viewport_bbox) == 4
            and all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in active_viewport_bbox)
        ):
            vx0 = max(0, int(round((float(active_viewport_bbox[0]) - 0.06) * nw)))
            vy0 = max(0, int(round((float(active_viewport_bbox[1]) - 0.06) * nh)))
            vx1 = min(nw, int(round((float(active_viewport_bbox[2]) + 0.06) * nw)))
            vy1 = min(int(round(0.89 * nh)), int(round((float(active_viewport_bbox[3]) + 0.06) * nh)))
            if (vx1 - vx0) >= 24 and (vy1 - vy0) >= 24:
                vp_box = np.zeros((nh, nw), dtype=bool)
                vp_box[vy0:vy1, vx0:vx1] = True
                if int(np.logical_and(act_mask, vp_box).sum()) >= 64:
                    act_mask = act_mask & vp_box
        else:
            act_mask[int(round(0.90 * nh)) :, :] = False

    # 2. Shot partitioning via cut_timestamps
    cuts = [float(c) for c in (cut_timestamps or []) if isinstance(c, (int, float)) and math.isfinite(float(c))]
    frame_shot_id = [0] * t_len
    if cuts:
        cur_s = 0
        for ti in range(t_len - 1):
            t0_s, t1_s = float(timestamps[ti]), float(timestamps[ti + 1])
            if any((t0_s + 1e-3) < ct <= (t1_s + 1e-3) for ct in cuts):
                cur_s += 1
            frame_shot_id[ti + 1] = cur_s

    shots_map: dict[int, list[int]] = {}
    for fi, sid in enumerate(frame_shot_id):
        shots_map.setdefault(sid, []).append(fi)
    valid_sids = [sid for sid in sorted(shots_map.keys()) if len(shots_map[sid]) >= 2] or [0]
    n_valid = len(valid_sids)

    flow_by_fi: dict[int, dict[str, Any]] = {}
    for fp in flow_frame_proposals or []:
        if not isinstance(fp, dict):
            continue
        try:
            fi_p = int(fp.get("frame_idx", -1))
        except (TypeError, ValueError):
            continue
        if 0 <= fi_p < t_len:
            flow_by_fi[fi_p] = fp

    if n_valid == 1:
        g_side = max(2, int(global_grid_1shot))  # 4x4 = 16
        total_fg_budget = max(4, int(fg_budget_1shot))  # 24 -> total 40
    elif n_valid <= 3:
        g_side = 4
        total_fg_budget = 54
    else:
        g_side = 3
        total_fg_budget = 64

    total_shot_steps = max(1, sum(max(1, len(shots_map[s]) - 1) for s in valid_sids))
    fg_budget_by_sid: dict[int, int] = {}
    assigned = 0
    for idx_s, sid in enumerate(valid_sids):
        if idx_s == len(valid_sids) - 1:
            fg_budget_by_sid[sid] = max(4, total_fg_budget - assigned)
        else:
            sh_steps = max(1, len(shots_map[sid]) - 1)
            q_s = max(4, int(round(total_fg_budget * sh_steps / float(total_shot_steps))))
            fg_budget_by_sid[sid] = q_s
            assigned += q_s

    min_dist_px = max(9.0, (0.032 if n_valid == 1 else 0.040) * diag)
    queries_norm: list[tuple[int, float, float]] = []
    meta_counts = {"global_grid": 0, "fg_enriched": 0, "shots": n_valid}

    def _too_close(fi_cand: int, x_px: float, y_px: float, pool: list[tuple[int, float, float]], sep: float) -> bool:
        for p_fi, px_n, py_n in pool:
            if frame_shot_id[p_fi] != frame_shot_id[fi_cand]:
                continue
            # Only block spatial neighbors seeded within +-2 frames so transient f00 popup menus never starve later motion phases!
            if abs(p_fi - fi_cand) > 2:
                continue
            if math.hypot(x_px - px_n * nw, y_px - py_n * nh) < sep:
                return True
        return False

    def _phase_flow_energy(fi_a: int, s0: int, s1: int) -> float:
        vals: list[float] = []
        for f_i in range(max(s0, fi_a), min(s1, fi_a + 3)):
            fp = flow_by_fi.get(f_i)
            if fp is not None:
                v_p = float(fp.get("p95_px") or 0.0)
                if math.isfinite(v_p):
                    vals.append(v_p)
        if vals:
            return max(vals)
        hi_d = min(s1 - 1, fi_a + 2)
        if hi_d >= fi_a:
            diffs = [
                float(np.percentile(np.abs(grays[k + 1].astype(np.float32) - grays[k].astype(np.float32)), 95))
                for k in range(fi_a, hi_d + 1)
            ]
            return max(diffs, default=1.0) * 0.4
        return 1.0

    def _sample_foreground_features(
        fi_anchor: int,
        s0: int,
        s1: int,
        k_target: int,
        shot_pool: list[tuple[int, float, float]],
    ) -> list[tuple[int, float, float]]:
        if k_target <= 0:
            return []
        g_img = grays[fi_anchor]

        w_map = np.full((nh, nw), 0.12, dtype=np.float32)
        lo_f = max(s0, fi_anchor)
        hi_f = min(s1 - 1, fi_anchor + 4)
        diff_acc = np.zeros((nh, nw), dtype=np.float32)
        for k in range(lo_f, hi_f + 1):
            d = np.abs(grays[k + 1].astype(np.float32) - grays[k].astype(np.float32))
            med_d = float(np.median(d[act_mask])) if act_mask.any() else float(np.median(d))
            diff_acc = np.maximum(diff_acc, np.maximum(0.0, d - med_d * 1.10))
        if hi_f >= lo_f:
            p98 = max(6.0, float(np.percentile(diff_acc[act_mask] if act_mask.any() else diff_acc, 98)))
            w_map += 1.15 * np.clip(diff_acc / p98, 0.0, 1.35)

        for fi_p in range(max(s0, fi_anchor - 1), min(s1, fi_anchor + 4)):
            fp = flow_by_fi.get(fi_p)
            if not fp:
                continue
            for prop in fp.get("proposals") or []:
                if not isinstance(prop, dict):
                    continue
                bn = prop.get("bbox_norm")
                if not (isinstance(bn, (list, tuple)) and len(bn) == 4 and all(math.isfinite(float(x)) for x in bn)):
                    continue
                if has_ui and float(bn[1]) >= 0.88 and float(prop.get("area_pct") or 0.0) < 1.5:
                    continue
                x0 = max(0, int(round(float(bn[0]) * nw)))
                y0 = max(0, int(round(float(bn[1]) * nh)))
                x1 = min(nw, max(x0 + 2, int(round(float(bn[2]) * nw))))
                y1 = min(nh, max(y0 + 2, int(round(float(bn[3]) * nh))))
                rmag_raw = float(prop.get("mean_residual_px") or 3.0)
                rmag = min(30.0, rmag_raw if math.isfinite(rmag_raw) else 3.0)
                w_map[y0:y1, x0:x1] = np.maximum(w_map[y0:y1, x0:x1], 0.65 + 1.05 * (rmag / 30.0))

        for ent in entities or []:
            if not isinstance(ent, dict):
                continue
            if frame_shot_id[fi_anchor] not in (ent.get("shot_ids_present") or [0]):
                continue
            vis_f = int(ent.get("visible_frames") or 0)
            vis_r = float(ent.get("visible_ratio") or 0.0)
            if (not explicit_prompts) and vis_f <= 5 and vis_r < 0.25 and (not ent.get("hand_touched")):
                continue
            bx = ent.get("seed_bbox_norm") or ent.get("start_bbox_norm")
            if not (isinstance(bx, (list, tuple)) and len(bx) == 4 and all(math.isfinite(float(x)) for x in bx)):
                continue
            x0 = max(0, int(round(float(bx[0]) * nw)))
            y0 = max(0, int(round(float(bx[1]) * nh)))
            x1 = min(nw, max(x0 + 2, int(round(float(bx[2]) * nw))))
            y1 = min(nh, max(y0 + 2, int(round(float(bx[3]) * nh))))
            boost_e = 1.45 if (explicit_prompts or ent.get("hand_touched")) else 1.15
            w_map[y0:y1, x0:x1] = np.maximum(w_map[y0:y1, x0:x1], boost_e)

        w_map = cv2.GaussianBlur(w_map, (9, 9), 0)
        w_map[~act_mask] = 0.0

        eig = np.maximum(0.0, cv2.cornerMinEigenVal(g_img, blockSize=5))
        gx = cv2.Sobel(g_img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g_img, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)

        eig_ref = max(1e-5, float(np.percentile(eig[act_mask] if act_mask.any() else eig, 99)))
        grad_ref = max(8.0, float(np.percentile(grad[act_mask] if act_mask.any() else grad, 98)))
        tex_score = 0.58 * np.sqrt(np.clip(eig / eig_ref, 0.0, 1.5)) + 0.42 * np.clip(grad / grad_ref, 0.0, 1.3)
        tex_score[grad < 6.0] = 0.0

        sal_hw = tex_score * w_map
        sal_hw[~act_mask] = 0.0

        dil = cv2.dilate(sal_hw, np.ones((7, 7), dtype=np.float32))
        peaks_y, peaks_x = np.where((sal_hw >= 0.035) & (sal_hw >= dil - 1e-6))
        if peaks_y.size == 0:
            return []

        vals = sal_hw[peaks_y, peaks_x]
        order = np.argsort(-vals)
        picked: list[tuple[int, float, float]] = []
        eff_sep = max(7.5, 0.68 * min_dist_px)
        for idx_o in order[: max(180, k_target * 12)]:
            if len(picked) >= k_target:
                break
            cx_f = float(peaks_x[idx_o])
            cy_f = float(peaks_y[idx_o])
            if _too_close(fi_anchor, cx_f, cy_f, shot_pool + picked, eff_sep):
                continue
            picked.append((fi_anchor, round(cx_f / nw, 4), round(cy_f / nh, 4)))
        return picked

    for sid in valid_sids:
        f_list = shots_map[sid]
        s0, s1 = f_list[0], f_list[-1]
        s_len = s1 - s0 + 1
        shot_q: list[tuple[int, float, float]] = []

        if has_ui and act_mask.any():
            ys_a, xs_a = np.where(act_mask)
            gx0, gx1 = max(0.06, float(xs_a.min()) / nw), min(0.94, float(xs_a.max()) / nw)
            gy0, gy1 = max(0.06, float(ys_a.min()) / nh), min(0.89, float(ys_a.max()) / nh)
        else:
            gx0, gx1, gy0, gy1 = 0.08, 0.92, 0.08, 0.92
        for yn in np.linspace(gy0, gy1, g_side):
            for xn in np.linspace(gx0, gx1, g_side):
                shot_q.append((s0, round(float(xn), 4), round(float(yn), 4)))
        meta_counts["global_grid"] += g_side * g_side

        rem_fg = fg_budget_by_sid[sid]
        anchors_fg: list[int] = [s0]
        if s_len >= 6:
            mid_f = s0 + (s_len // 2)
            cands_p1 = [
                fi_c
                for fi_c in range(s0 + 1, min(s1 - 2, mid_f) + 1)
                if fi_c in flow_by_fi and float(flow_by_fi[fi_c].get("p95_px") or 0.0) >= 3.0
            ]
            if cands_p1:
                fi_p1 = max(cands_p1, key=lambda f_i: float(flow_by_fi[f_i].get("p95_px") or 0.0))
                if abs(fi_p1 - s0) >= 2:
                    anchors_fg.append(fi_p1)
            if s_len >= 12:
                cands_p2 = [
                    fi_c
                    for fi_c in range(max(s0 + 3, mid_f), s1 - 3)
                    if fi_c in flow_by_fi and float(flow_by_fi[fi_c].get("p95_px") or 0.0) >= 4.0
                ]
                if cands_p2:
                    best_p2 = max(float(flow_by_fi[f_i].get("p95_px") or 0.0) for f_i in cands_p2)
                    fi_p2 = min(f_i for f_i in cands_p2 if float(flow_by_fi[f_i].get("p95_px") or 0.0) >= 0.22 * best_p2)
                    if all(abs(fi_p2 - a_prev) >= 3 for a_prev in anchors_fg):
                        anchors_fg.append(fi_p2)

        weights_fg: list[float] = []
        for idx_a, anc_fi in enumerate(anchors_fg):
            e_val = max(0.5, _phase_flow_energy(anc_fi, s0, s1))
            w_a = math.sqrt(e_val) * (0.55 if (idx_a == 0 and len(anchors_fg) > 1) else 1.0)
            weights_fg.append(w_a)
        w_sum = max(1e-6, sum(weights_fg))
        per_anc = [int(round(rem_fg * w_a / w_sum)) for w_a in weights_fg]
        diff_q = rem_fg - sum(per_anc)
        best_a_idx = int(np.argmax(weights_fg))
        per_anc[best_a_idx] = max(0, per_anc[best_a_idx] + diff_q)

        carry = 0
        for anc_fi, q_anc in zip(anchors_fg, per_anc):
            if q_anc + carry <= 0:
                continue
            got_pts = _sample_foreground_features(anc_fi, s0, s1, q_anc + carry, shot_q)
            shot_q.extend(got_pts)
            meta_counts["fg_enriched"] += len(got_pts)
            carry = max(0, (q_anc + carry) - len(got_pts))

        queries_norm.extend(shot_q)

    meta_counts["total"] = len(queries_norm)
    return queries_norm, meta_counts


def track_points_cotracker3(
    frames_rgb: list[np.ndarray],
    timestamps: list[float],
    *,
    grid_size: int = 12,
    query_points_norm: list[tuple[int, float, float]] | None = None,
    cut_timestamps: list[float] | None = None,
    max_width: int = 512,
    use_gpu: bool = True,
    host: ModelHost | None = None,
    overlay_path: str | Path | None = None,
) -> PointTrackingResult:
    """Runs CoTracker3 Online long-range visibility-aware point tracking via ModelHost (BF16).

    Handles sliding chunks (`step*2 = 16` frames), short windows (<16 frames via clean padding),
    camera-motion compensation, occlusion/re-entry counting, and trajectory overlay export.
    """
    if len(frames_rgb) != len(timestamps):
        raise ValueError(f"frames_rgb length ({len(frames_rgb)}) != timestamps length ({len(timestamps)})")
    t0 = time.perf_counter()
    t_len = len(frames_rgb)
    if t_len < 2:
        return PointTrackingResult(
            backend="none",
            frame_count=t_len,
            track_count=0,
            active_track_count=0,
            occlusion_reentry_tracks=0,
            dominant_direction="stationary",
            mean_compensated_disp_norm=0.0,
            mean_straightness=0.0,
            peak_speed_t=float(timestamps[0]) if timestamps else 0.0,
            peak_speed_px_per_sec=0.0,
            overlay_path=None,
            elapsed_sec=0.0,
        )

    grid_size = max(2, int(grid_size))
    norm_frames = [_normalize_rgb_u8(f) for f in frames_rgb]
    h0, w0 = norm_frames[0].shape[:2]
    # Clamp GPU CoTracker3 input width to 384px (matches CoTracker3's native internal scale & keeps
    # peak reserved VRAM <= 1.65 GB across 1-8 shots), while keeping full `max_width` for CPU PyrLK!
    eff_max_width = int(max_width)
    if use_gpu:
        try:
            import torch

            if torch.cuda.is_available():
                eff_max_width = min(eff_max_width, 384)
        except Exception:
            pass
    nh, nw = _align_dims(h0, w0, max_width=eff_max_width, align=16)
    work_frames = [
        f if (f.shape[0] == nh and f.shape[1] == nw) else cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA)
        for f in norm_frames
    ]
    diag = math.hypot(nw, nh)

    q_px: list[tuple[int, float, float]] | None = None
    all_q_px: list[tuple[int, float, float]] | None = None
    n_user_pts: int | None = None
    bg_shot_ids: list[int] = []
    # Partition timeline into shots via `cut_timestamps` (shared by per-shot support anchoring & cam_shift masking)
    ct_cuts_pre = [float(c) for c in (cut_timestamps or []) if math.isfinite(float(c))]
    frame_shot_id = [0] * t_len
    if ct_cuts_pre:
        cur_s = 0
        for ti in range(t_len - 1):
            t0_s, t1_s = float(timestamps[ti]), float(timestamps[ti + 1])
            if any((t0_s + 1e-3) < ct <= (t1_s + 1e-3) for ct in ct_cuts_pre):
                cur_s += 1
            frame_shot_id[ti + 1] = cur_s

    if query_points_norm:
        q_px = [
            (
                max(0, min(t_len - 1, int(fi))),
                max(0.0, min(nw - 1.0, float(xn) * nw)),
                max(0.0, min(nh - 1.0, float(yn) * nh)),
            )
            for fi, xn, yn in query_points_norm
        ]
        # Anchor a fresh background support grid in EVERY shot (>=2 frames) containing user queries (no [:3] cap!)
        shot_frame_counts: dict[int, int] = {}
        for s_f in frame_shot_id:
            shot_frame_counts[s_f] = shot_frame_counts.get(s_f, 0) + 1
        earliest_fi_by_shot: dict[int, int] = {}
        for fi, _, _ in q_px:
            sid_q = frame_shot_id[fi]
            if shot_frame_counts.get(sid_q, 0) < 2:
                continue
            if sid_q not in earliest_fi_by_shot or fi < earliest_fi_by_shot[sid_q]:
                earliest_fi_by_shot[sid_q] = fi

        shot_anchors = [earliest_fi_by_shot[s] for s in sorted(earliest_fi_by_shot.keys())]
        grid_side = (
            6 if len(shot_anchors) <= 1 else (4 if len(shot_anchors) <= 3 else (3 if len(shot_anchors) <= 6 else 2))
        )
        bg_ys = np.linspace(nh * 0.08, nh * 0.92, grid_side)
        bg_xs = np.linspace(nw * 0.08, nw * 0.92, grid_side)
        min_sep = max(16.0, 0.06 * min(nw, nh))
        bg_support: list[tuple[int, float, float]] = []
        for anchor_fi in shot_anchors:
            sid_a = frame_shot_id[anchor_fi]
            shot_q_px = [(fi, qx, qy) for fi, qx, qy in q_px if frame_shot_id[fi] == sid_a]
            bg_all = [(anchor_fi, float(x), float(y)) for y in bg_ys for x in bg_xs]
            bg_far = [
                pt for pt in bg_all
                if all(math.hypot(pt[1] - qx, pt[2] - qy) >= min_sep for _, qx, qy in shot_q_px)
            ]
            chosen_bg = bg_far if len(bg_far) >= min(6, len(bg_all)) else bg_all
            bg_support.extend(chosen_bg)
            bg_shot_ids.extend([sid_a] * len(chosen_bg))
        n_user_pts = len(q_px)
        all_q_px = q_px + bg_support
    elif ct_cuts_pre and max(frame_shot_id) > 0:
        # Uniform grid mode across multiple shots (RT2 P2-4): anchor a per-shot grid in EVERY shot (>=2 frames)
        # so Shot 0's grid never leaks across cuts and Shot 1+ tracks & camera compensation remain valid!
        shot_first_fi: dict[int, int] = {}
        shot_counts_u: dict[int, int] = {}
        for fi_u, sid_u in enumerate(frame_shot_id):
            shot_counts_u[sid_u] = shot_counts_u.get(sid_u, 0) + 1
            if sid_u not in shot_first_fi:
                shot_first_fi[sid_u] = fi_u
        valid_u_sids = [s for s in sorted(shot_first_fi.keys()) if shot_counts_u.get(s, 0) >= 2]
        if valid_u_sids:
            u_side = max(3, min(grid_size, int(round(grid_size / math.sqrt(len(valid_u_sids))))))
            u_ys = np.linspace(nh * 0.08, nh * 0.92, u_side)
            u_xs = np.linspace(nw * 0.08, nw * 0.92, u_side)
            all_q_px = [
                (shot_first_fi[sid_u], float(x), float(y))
                for sid_u in valid_u_sids
                for y in u_ys
                for x in u_xs
            ]

    tracks_xy: np.ndarray | None = None
    vis_tn: np.ndarray | None = None
    backend = "opencv_lk_cpu"
    vram_report: dict[str, Any] = {}

    if use_gpu:
        try:
            import torch

            if torch.cuda.is_available():
                mh = host or get_model_host()
                with mh.stage(
                    "p1_cotracker3_online",
                    "cotracker3_online",
                    lambda: _load_cotracker3_online("cuda"),
                    on_gpu=True,
                    unload_after=True,
                ) as (model, rep):
                    step = int(getattr(model, "step", 8))
                    win = step * 2

                    # Pad short clips to at least `win` frames (repeat last frame) and slice back after!
                    pad_frames = list(work_frames)
                    if len(pad_frames) < win:
                        pad_frames.extend([work_frames[-1]] * (win - len(pad_frames)))
                    # Ensure tail alignment with sliding window step
                    rem = (len(pad_frames) - win) % step
                    if rem != 0:
                        pad_frames.extend([pad_frames[-1]] * (step - rem))

                    vid_np = np.stack(pad_frames, axis=0)  # (T_pad, H, W, 3)
                    vid_t = torch.from_numpy(vid_np).permute(0, 3, 1, 2).unsqueeze(0).float()  # (1, T_pad, 3, H, W)
                    queries_t = first_chunk = chunk = pred_tracks = pred_vis = None
                    try:
                        if all_q_px:
                            queries_t = torch.tensor(all_q_px, dtype=torch.float32, device="cuda").unsqueeze(0)

                        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            first_chunk = vid_t[:, :win].to("cuda", non_blocking=True)
                            if queries_t is not None:
                                model(video_chunk=first_chunk, is_first_step=True, queries=queries_t)
                                pred_tracks, pred_vis = model(video_chunk=first_chunk, is_first_step=False, queries=queries_t)
                            else:
                                model(video_chunk=first_chunk, is_first_step=True, grid_size=int(grid_size))
                                pred_tracks, pred_vis = model(
                                    video_chunk=first_chunk, is_first_step=False, grid_size=int(grid_size)
                                )

                            for ind in range(step, vid_t.shape[1] - win + 1, step):
                                chunk = vid_t[:, ind : ind + win].to("cuda", non_blocking=True)
                                if queries_t is not None:
                                    pred_tracks, pred_vis = model(video_chunk=chunk, is_first_step=False, queries=queries_t)
                                else:
                                    pred_tracks, pred_vis = model(
                                        video_chunk=chunk, is_first_step=False, grid_size=int(grid_size)
                                    )

                        tracks_xy = pred_tracks[0, :t_len].detach().float().cpu().numpy()  # (T, N, 2)
                        vis_tn = pred_vis[0, :t_len].detach().float().cpu().numpy()  # (T, N)
                        if vis_tn.ndim == 3:
                            vis_tn = vis_tn[..., 0]
                        # CoTrackerOnlinePredictor returns thresholded boolean visibilities (>0.6);
                        # guard in case a variant returns raw logits outside [0, 1].
                        if float(vis_tn.min()) < -1e-3 or float(vis_tn.max()) > 1.0 + 1e-3:
                            vis_tn = 1.0 / (1.0 + np.exp(-np.clip(vis_tn, -30.0, 30.0)))
                        rep.extra.update(
                            {
                                "frames": t_len,
                                "tracks": int(n_user_pts if n_user_pts is not None else tracks_xy.shape[1]),
                                "resolution": [nw, nh],
                            }
                        )
                    finally:
                        # Release internal CoTracker3 online GPU caches BEFORE ModelHost.stage exits
                        inner = getattr(model, "model", None)
                        if inner is not None:
                            if hasattr(inner, "init_video_online_processing"):
                                try:
                                    inner.init_video_online_processing()
                                except Exception:
                                    pass
                            for attr in (
                                "online_track_feat",
                                "online_track_support",
                                "online_coords_predicted",
                                "online_vis_predicted",
                                "online_conf_predicted",
                            ):
                                if hasattr(inner, attr):
                                    try:
                                        setattr(inner, attr, None)
                                    except Exception:
                                        pass
                        if hasattr(model, "queries"):
                            try:
                                model.queries = None
                            except Exception:
                                pass
                        del vid_t, queries_t, first_chunk, chunk, pred_tracks, pred_vis, model
                backend = "cotracker3_online_bf16"
                vram_report = rep.to_dict()
        except Exception as exc:
            ct_err = str(exc)
            logger.debug("CoTracker3 GPU unavailable (%s); falling back to CPU PyrLK", ct_err)
            tracks_xy = None
            vis_tn = None
        else:
            ct_err = None
        if ct_err is not None:
            import gc

            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    if tracks_xy is None or vis_tn is None:
        tracks_xy, vis_tn = _track_points_lk_cpu_fallback(
            work_frames, grid_size=min(10, int(grid_size)), query_points_px=all_q_px
        )
        backend = "opencv_lk_cpu"

    # Enforce strict causal & intra-shot visibility masks for ALL queries (user queries + bg_support, GPU + CPU):
    # - Prevents CoTracker3 Online 16-frame window from hallucinating pre-query visibility (`ti < q_fi`).
    # - Prevents EVERY query seeded in Shot `k` from leaking visibility, displacement, or direction across
    #   shot cuts into Shots `!= k` (both forward on GPU and backward/forward on CPU PyrLK)!
    if all_q_px is not None:
        has_multi_shots = bool(ct_cuts_pre) and (max(frame_shot_id) > 0)
        f_sid_arr = np.asarray(frame_shot_id, dtype=np.int32) if has_multi_shots else None
        for pi_q, (q_fi, _, _) in enumerate(all_q_px):
            if pi_q >= vis_tn.shape[1]:
                break
            if backend == "cotracker3_online_bf16" and q_fi > 0:
                vis_tn[:q_fi, pi_q] = 0.0
            if f_sid_arr is not None:
                q_sid = frame_shot_id[max(0, min(t_len - 1, int(q_fi)))]
                vis_tn[f_sid_arr != q_sid, pi_q] = 0.0

    # Camera-compensated trajectory analytics & occlusion/re-entry counts
    full_step_vecs = np.diff(tracks_xy, axis=0)  # (T-1, N_all, 2)
    full_step_vis = (vis_tn[:-1] > 0.5) & (vis_tn[1:] > 0.5)
    # Break cross-cut transitions so hard camera cuts never create bogus speeds or occlusion re-entries
    cut_step_mask = np.zeros((t_len - 1,), dtype=bool)
    if ct_cuts_pre:
        for ti in range(t_len - 1):
            if frame_shot_id[ti] != frame_shot_id[ti + 1]:
                cut_step_mask[ti] = True
                full_step_vis[ti, :] = False
    dts = np.maximum(0.01, np.diff(np.asarray(timestamps, dtype=np.float32)))  # (T-1,)

    # Estimate per-step background camera shift strictly from IN-SHOT background support tracks
    # (prevents Shot 0/1 background tracks from contaminating Shot 1/2/3+ camera compensation!)
    if n_user_pts is not None and tracks_xy.shape[1] > n_user_pts:
        bg_vecs = full_step_vecs[:, n_user_pts:, :]
        bg_vis = full_step_vis[:, n_user_pts:].copy()
        if len(bg_shot_ids) == bg_vis.shape[1]:
            bg_sid_arr = np.asarray(bg_shot_ids, dtype=np.int32)
            for ti in range(t_len - 1):
                if frame_shot_id[ti] == frame_shot_id[ti + 1]:
                    bg_vis[ti, bg_sid_arr != frame_shot_id[ti]] = False
                else:
                    bg_vis[ti, :] = False
    else:
        bg_vecs = full_step_vecs
        bg_vis = full_step_vis

    cam_shift = np.zeros((t_len - 1, 2), dtype=np.float32)
    for ti in range(t_len - 1):
        valid = bg_vis[ti]
        if valid.any():
            cam_shift[ti, 0] = float(np.median(bg_vecs[ti, valid, 0]))
            cam_shift[ti, 1] = float(np.median(bg_vecs[ti, valid, 1]))

    # Slice back to user query tracks only (excluding appended background support grid)
    if n_user_pts is not None and tracks_xy.shape[1] > n_user_pts:
        tracks_xy = tracks_xy[:, :n_user_pts, :]
        vis_tn = vis_tn[:, :n_user_pts]
        step_vecs = full_step_vecs[:, :n_user_pts, :]
        step_vis = full_step_vis[:, :n_user_pts]
    else:
        step_vecs = full_step_vecs
        step_vis = full_step_vis

    n_pts = tracks_xy.shape[1]
    comp_vecs = step_vecs - cam_shift[:, None, :]  # camera-compensated object motion!
    comp_speeds = np.hypot(comp_vecs[..., 0], comp_vecs[..., 1]) / dts[:, None]

    # Per-track metrics
    active_indices: list[int] = []
    occ_reentry_count = 0
    comp_disps_norm: list[float] = []
    straightnesses: list[float] = []
    net_dx_list: list[float] = []
    net_dy_list: list[float] = []
    sample_trajs: list[dict[str, Any]] = []

    for pi in range(n_pts):
        v_seq = vis_tn[:, pi] > 0.5
        # Count genuine intra-shot occlusion -> re-entry transitions (reset on hard shot cuts!)
        seen_vis = False
        inv_run = 0
        reentered = False
        for ti_f, flag in enumerate(v_seq):
            if ti_f > 0 and cut_step_mask[ti_f - 1]:
                seen_vis = False
                inv_run = 0
            if flag:
                if seen_vis and inv_run >= 2:
                    reentered = True
                seen_vis = True
                inv_run = 0
            elif seen_vis:
                inv_run += 1
        if reentered:
            occ_reentry_count += 1

        valid_steps = step_vis[:, pi]
        if not valid_steps.any():
            continue
        c_dx = float(np.sum(comp_vecs[valid_steps, pi, 0]))
        c_dy = float(np.sum(comp_vecs[valid_steps, pi, 1]))
        c_disp = math.hypot(c_dx, c_dy)
        path_len = float(np.sum(np.hypot(comp_vecs[valid_steps, pi, 0], comp_vecs[valid_steps, pi, 1])))
        disp_norm = c_disp / max(1.0, diag)
        if disp_norm >= 0.03 or (path_len / max(1.0, diag)) >= 0.05:
            active_indices.append(pi)
            comp_disps_norm.append(disp_norm)
            straightnesses.append(min(1.0, c_disp / max(path_len, 1e-4)))
            net_dx_list.append(c_dx / max(1.0, float(nw)))
            net_dy_list.append(c_dy / max(1.0, float(nh)))
            vis_idxs = np.where(v_seq)[0]
            s_i, e_i = int(vis_idxs[0]), int(vis_idxs[-1])
            sample_trajs.append(
                {
                    "track_id": pi,
                    "start_norm": [round(float(tracks_xy[s_i, pi, 0]) / nw, 3), round(float(tracks_xy[s_i, pi, 1]) / nh, 3)],
                    "end_norm": [round(float(tracks_xy[e_i, pi, 0]) / nw, 3), round(float(tracks_xy[e_i, pi, 1]) / nh, 3)],
                    "comp_disp_norm": round(disp_norm, 4),
                    "direction": _direction_label(c_dx / nw, c_dy / nh),
                    "reentered_after_occlusion": reentered,
                    "visible_ratio": round(float(v_seq.mean()), 3),
                }
            )

    sample_trajs.sort(key=lambda tr: -tr["comp_disp_norm"])
    active_sorted = [t["track_id"] for t in sample_trajs]

    # Peak compensated speed across active tracks (or all tracks if static)
    frame_speeds = []
    use_cols = active_sorted if active_sorted else list(range(n_pts))
    for ti in range(t_len - 1):
        valid = step_vis[ti, use_cols]
        if valid.any():
            frame_speeds.append(float(np.percentile(comp_speeds[ti, use_cols][valid], 90)))
        else:
            frame_speeds.append(0.0)
    peak_fi = int(np.argmax(frame_speeds)) if frame_speeds else 0
    peak_speed = float(frame_speeds[peak_fi]) if frame_speeds else 0.0
    peak_t = float(timestamps[min(t_len - 1, peak_fi + 1)])

    dom_dir = _direction_label(
        float(np.mean(net_dx_list)) if net_dx_list else 0.0,
        float(np.mean(net_dy_list)) if net_dy_list else 0.0,
    )

    saved_overlay: str | None = None
    if overlay_path is not None:
        draw_ids = active_sorted[:40] if active_sorted else list(range(min(24, n_pts)))
        saved_overlay = str(
            _render_tracks_overlay(work_frames[-1], tracks_xy, vis_tn, draw_ids, Path(overlay_path)).resolve()
        )

    return PointTrackingResult(
        backend=backend,
        frame_count=t_len,
        track_count=n_pts,
        active_track_count=len(active_indices),
        occlusion_reentry_tracks=occ_reentry_count,
        dominant_direction=dom_dir,
        mean_compensated_disp_norm=float(np.mean(comp_disps_norm)) if comp_disps_norm else 0.0,
        mean_straightness=float(np.mean(straightnesses)) if straightnesses else 0.0,
        peak_speed_t=peak_t,
        peak_speed_px_per_sec=peak_speed,
        overlay_path=saved_overlay,
        elapsed_sec=time.perf_counter() - t0,
        sample_trajectories=sample_trajs[:16],
        vram_telemetry=vram_report,
    )
