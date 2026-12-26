"""Pillar 2.5D: Monocular Relative Depth & 3D Kinematic Disambiguation Engine (v2.5).

Powered by `depth-anything/Depth-Anything-V2-Small-hf` (24.8M params, BF16/FP16) under strict
`ModelHost` serial GPU scheduling:
- Pre-resizes anchor frames to 14-divisible bounds (`max_long=518, max_short=294`, <=777 ViT tokens)
  grouped by aspect-ratio target shape so ALL aspect ratios (16:9 landscape, 9:16 vertical Shorts,
  1:1, 4:1) stay <= 340 MB peak VRAM and never squash mixed-orientation batches.
- Strictly offline-safe at runtime (`local_files_only=True`): degrades cleanly to `depth_backend="none"`
  with zero network calls if weights or processor/model configs are not cached locally.
- Exception-safe GPU cleanup (0 lingered CUDA tensors even under forced mid-forward or upload crashes).
- Provides four 3D-aware primitives:
  1. `estimate_anchor_depths`: Batched IQR-normalized anchor disparity maps (larger = closer to camera).
  2. `evaluate_hoi_depth_consistency`: Asymmetric local-contact 3D depth-layer gate (`|Z_hand - Z_obj|`)
     eliminating 2D projection pass-by false positives onto background walls/cabinets/vehicles.
  3. `compute_entity_3d_kinematics`: Per-shot background-anchored affine depth alignment across shot frames,
     decoupling true 3D `approaching` / `receding` motion from 2D optical `camera_zoom_only`.
  4. `discover_depth_popout_seeds`: Scale-invariant motion-corroborated 2.5D depth-elevation foreground
     proposal rescue for camouflaged / spray-occluded objects protruding above a local support plane.
"""

from __future__ import annotations

import gc
import logging
import math
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .camera_motion import _normalize_rgb_u8 as _cm_normalize_rgb_u8
from .config import (
    DEFAULT_DEPTH_MODEL_ID,
    DEPTH_MIN_WEIGHT_BYTES,
    apply_l3_cache_env,
    is_depth_model_cached,
    resolve_hf_hub_dir,
)
from .model_host import ModelHost, get_model_host

logger = logging.getLogger("video_reader.l3.depth_estimator")

__all__ = [
    "DEFAULT_DEPTH_MODEL_ID",
    "DEPTH_MIN_WEIGHT_BYTES",
    "apply_l3_cache_env",
    "compute_entity_3d_kinematics",
    "discover_depth_popout_seeds",
    "estimate_anchor_depths",
    "evaluate_hoi_depth_consistency",
    "is_depth_model_cached",
    "is_reliable_depth_map",
    "normalize_disparity_iqr",
    "resolve_hf_hub_dir",
]


def _normalize_rgb_u8(frame: np.ndarray) -> np.ndarray:
    """Coerces 2D grayscale, 3-ch RGB, or 4-ch RGBA frames of any numeric/bool dtype to contiguous uint8 RGB."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Empty or invalid RGB frame passed to depth_estimator")
    arr = frame
    if arr.dtype == bool:
        arr = arr.astype(np.uint8) * np.uint8(255)
    elif np.issubdtype(arr.dtype, np.floating):
        finite = np.isfinite(arr)
        if not finite.any():
            arr = np.zeros(arr.shape, dtype=np.uint8)
        elif not finite.all():
            f_max = float(arr[finite].max())
            scale = 255.0 if f_max <= 1.0 + 1e-3 else 1.0
            clean = np.where(finite, arr.astype(np.float32) * scale, np.where(arr > 0, 255.0, 0.0))
            arr = np.clip(clean, 0.0, 255.0).astype(np.uint8)
    return _cm_normalize_rgb_u8(arr)


def _coerce_2d_bool_mask(mask: np.ndarray | None, h: int, w: int) -> np.ndarray | None:
    """Coerces arbitrary bool/int/float/logit 2D or singleton-3D masks into a non-empty `(h, w)` bool mask or `None`."""
    if mask is None or not isinstance(mask, np.ndarray) or mask.size == 0:
        return None
    if int(h) <= 0 or int(w) <= 0:
        return None
    arr = mask
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        elif arr.shape[0] == 1:
            arr = arr[0, :, :]
    if arr.ndim != 2:
        return None
    try:
        b = arr if arr.dtype == bool else (np.isfinite(arr) & (arr > 0))
    except TypeError:
        return None
    if not b.any():
        return None
    if b.shape != (int(h), int(w)):
        b = cv2.resize(b.astype(np.uint8), (int(w), int(h)), interpolation=cv2.INTER_NEAREST) > 0
    return b if b.any() else None


def _compute_vit14_hw(h: int, w: int, *, max_long: int = 518, max_short: int = 294) -> tuple[int, int]:
    """Computes aspect-preserving 14-divisible (nh, nw) strictly bounded for BOTH landscape & portrait."""
    h_i = max(14, int(h))
    w_i = max(14, int(w))
    long_side = max(h_i, w_i)
    short_side = min(h_i, w_i)
    scale = min(float(max_long) / float(long_side), float(max_short) / float(max(1, short_side)), 1.5)
    nh = max(28, int(round((h_i * scale) / 14.0)) * 14)
    nw = max(28, int(round((w_i * scale) / 14.0)) * 14)
    # Hard token ceiling guard (`<= 37 * 21 = 777` patches)
    if nh >= nw:
        nh = min(nh, max_long)
        nw = min(nw, max_short)
    else:
        nw = min(nw, max_long)
        nh = min(nh, max_short)
    return max(28, (nh // 14) * 14), max(28, (nw // 14) * 14)


def _load_depth_bundle(model_id: str = DEFAULT_DEPTH_MODEL_ID, *, device: str = "cuda") -> dict[str, Any]:
    hub_dir = resolve_hf_hub_dir(create_dirs=False)
    import torch
    from transformers import AutoImageProcessor, DepthAnythingForDepthEstimation

    cache_dir_s = str(hub_dir)
    is_cuda_dev = str(device).startswith("cuda")
    cuda_ok = bool(is_cuda_dev and hasattr(torch.cuda, "is_available") and torch.cuda.is_available())
    bf16_ok = False
    if cuda_ok:
        try:
            bf16_ok = bool(hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
        except Exception:
            bf16_ok = False
    dtype = torch.bfloat16 if bf16_ok else (torch.float16 if cuda_ok else torch.float32)

    proc = AutoImageProcessor.from_pretrained(
        model_id,
        cache_dir=cache_dir_s,
        local_files_only=True,
    )
    try:
        model = DepthAnythingForDepthEstimation.from_pretrained(
            model_id,
            cache_dir=cache_dir_s,
            dtype=dtype,
            local_files_only=True,
        )
    except TypeError:
        model = DepthAnythingForDepthEstimation.from_pretrained(
            model_id,
            cache_dir=cache_dir_s,
            torch_dtype=dtype,
            local_files_only=True,
        )
    try:
        model.to(device)
        model.eval()
    except BaseException:
        try:
            model.to("cpu")
        except Exception:
            pass
        del model, proc
        raise
    return {"model": model, "processor": proc, "dtype": dtype, "device": device}


def _cleanup_depth_bundle(bundle: Any) -> None:
    """Parks Depth-Anything-V2 weights on CPU without clearing `bundle` so `ModelHost._cpu_cache` can reuse it."""
    if not isinstance(bundle, dict):
        return
    m = bundle.get("model")
    if m is not None:
        try:
            m.to("cpu")
        except Exception:
            pass


def is_reliable_depth_map(depth_map: np.ndarray | None) -> bool:
    """Returns True iff a normalized (or raw) depth map contains genuine 3D multi-plane structure."""
    if depth_map is None or not isinstance(depth_map, np.ndarray):
        return False
    try:
        arr = np.asarray(depth_map, dtype=np.float32)
    except (TypeError, ValueError):
        return False
    if arr.ndim != 2 or arr.size < 64 or not np.isfinite(arr).all():
        return False
    p10, p25, p75, p90 = [float(v) for v in np.percentile(arr, [10.0, 25.0, 75.0, 90.0])]
    return bool((p90 - p10) >= 0.22 and (p75 - p25) >= 0.03)


def normalize_disparity_iqr(raw_disp: np.ndarray) -> tuple[np.ndarray, dict[str, float | bool]]:
    """Normalizes raw affine-invariant disparity into robust scene IQR units (`base -> 0.0`, `p90-p10 -> 1.0`).

    Marks synthetic/flat 2D frames or >20% corrupted maps (`is_reliable=False`) so downstream 3D gates
    safely abstain on flat slides, animations, or corrupted depth outputs, and guarantees 100% consistency
    with `is_reliable_depth_map(normed)`.
    """
    try:
        arr = np.asarray(raw_disp, dtype=np.float32)
    except (TypeError, ValueError):
        return np.zeros((0, 0), dtype=np.float32), {
            "raw_iqr": 0.0,
            "raw_span_80": 0.0,
            "raw_max": 0.0,
            "is_reliable": False,
        }
    if arr.ndim != 2 or arr.size < 64:
        return np.zeros_like(arr, dtype=np.float32), {
            "raw_iqr": 0.0,
            "raw_span_80": 0.0,
            "raw_max": 0.0,
            "is_reliable": False,
        }
    finite_mask = np.isfinite(arr)
    if not finite_mask.any() or float(finite_mask.mean()) < 0.80:
        return np.zeros_like(arr, dtype=np.float32), {
            "raw_iqr": 0.0,
            "raw_span_80": 0.0,
            "raw_max": 0.0,
            "is_reliable": False,
        }
    clean = (
        arr
        if finite_mask.all()
        else np.where(finite_mask, arr, float(np.median(arr[finite_mask]))).astype(np.float32)
    )
    p05, p10, p25, p75, p90, p95 = [
        float(v) for v in np.percentile(clean, [5.0, 10.0, 25.0, 75.0, 90.0, 95.0])
    ]
    raw_iqr = max(0.0, p75 - p25)
    span_80 = max(0.0, p90 - p10)
    span_90 = max(0.0, p95 - p05)
    raw_std = float(np.std(clean))
    # Reliable 3D scene depth requires genuine multi-plane depth variation (rejects flat 2D canvases)
    raw_reliable = bool(span_80 >= 0.22 and raw_iqr >= 0.05 and raw_std >= 0.05 and span_90 >= 0.28)
    if not raw_reliable:
        return np.zeros_like(clean, dtype=np.float32), {
            "raw_iqr": round(raw_iqr, 4),
            "raw_span_80": round(span_80, 4),
            "raw_max": round(float(clean.max()), 4),
            "is_reliable": False,
        }
    base = max(p05, p10 - 0.50 * span_80)
    denom = max(span_80, 1e-3)
    normed = np.clip((clean - base) / denom, 0.0, 4.5).astype(np.float32)
    if not is_reliable_depth_map(normed):
        return np.zeros_like(clean, dtype=np.float32), {
            "raw_iqr": round(raw_iqr, 4),
            "raw_span_80": round(span_80, 4),
            "raw_max": round(float(clean.max()), 4),
            "is_reliable": False,
        }
    return normed, {
        "raw_iqr": round(raw_iqr, 4),
        "raw_span_80": round(span_80, 4),
        "raw_max": round(float(clean.max()), 4),
        "is_reliable": True,
    }


def estimate_anchor_depths(
    frames_rgb: list[np.ndarray],
    anchor_indices: list[int] | None = None,
    *,
    batch_size: int = 4,
    use_gpu: bool = True,
    unload_after: bool = True,
    model_id: str = DEFAULT_DEPTH_MODEL_ID,
    host: ModelHost | None = None,
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Estimates IQR-normalized 2.5D disparity maps (larger = closer to camera) on anchor frames.

    Offline-safe & zero-VRAM-cliff: pre-resizes to <=294x518 (14-divisible) grouped by aspect-ratio target
    shape, runs in bounded mini-batches (`batch_size=4`), unloads via `ModelHost`, and flushes CUDA cache
    cleanly on any exception.
    """
    mh = host if host is not None else get_model_host()

    def _maybe_unload_warm() -> None:
        if unload_after and mh.active_name == model_id and getattr(mh, "_gpu_stage_depth", 0) == 0:
            try:
                mh.unload()
            except Exception:
                pass

    if not frames_rgb or not isinstance(frames_rgb, (list, tuple)):
        _maybe_unload_warm()
        return {}, {"backend": "none", "anchors": [], "reliable_anchors": 0, "vram_telemetry": {}}

    n_frames = len(frames_rgb)
    if n_frames == 0:
        _maybe_unload_warm()
        return {}, {"backend": "none", "anchors": [], "reliable_anchors": 0, "vram_telemetry": {}}

    if anchor_indices is None:
        if n_frames == 1:
            cands = [0]
        elif n_frames < 6:
            cands = [0, n_frames - 1]
        elif n_frames < 10:
            cands = [0, n_frames // 2, n_frames - 1]
        else:
            cands = [0, n_frames // 2, (2 * n_frames) // 3, n_frames - 1]
        anchors = sorted(set(cands))
    else:
        parsed_anchors: set[int] = set()
        for i in anchor_indices:
            if isinstance(i, bool):
                continue
            if isinstance(i, (int, np.integer)):
                iv = int(i)
                if 0 <= iv < n_frames:
                    parsed_anchors.add(iv)
            elif isinstance(i, str) and i.strip().isdigit():
                parsed_anchors.add(min(n_frames - 1, int(i.strip())))
        anchors = sorted(parsed_anchors)

    if not anchors:
        _maybe_unload_warm()
        return {}, {"backend": "none", "anchors": [], "reliable_anchors": 0, "vram_telemetry": {}}

    if not use_gpu:
        _maybe_unload_warm()
        return {}, {"backend": "skipped_cpu", "anchors": anchors, "reliable_anchors": 0, "vram_telemetry": {}}

    try:
        import torch
    except Exception:
        _maybe_unload_warm()
        return {}, {"backend": "torch_unavailable", "anchors": anchors, "reliable_anchors": 0, "vram_telemetry": {}}

    if not torch.cuda.is_available():
        _maybe_unload_warm()
        return {}, {"backend": "cuda_unavailable", "anchors": anchors, "reliable_anchors": 0, "vram_telemetry": {}}

    if not is_depth_model_cached(model_id):
        _maybe_unload_warm()
        return {}, {"backend": "depth_weights_missing", "anchors": anchors, "reliable_anchors": 0, "vram_telemetry": {}}

    t0 = time.perf_counter()
    depth_by_fi: dict[int, np.ndarray] = {}
    frame_stats: dict[int, dict[str, Any]] = {}
    vram_rep: dict[str, Any] = {}
    depth_err: str | None = None
    norm_inputs: list[tuple[int, np.ndarray, tuple[int, int], tuple[int, int]]] = []
    stage_rep = bundle = rep = model = proc = enc = gpu_inp = out = pred = pred_cpu = None

    try:
        b_sz = max(1, min(8, int(batch_size)))
        for fi in anchors:
            rgb = _normalize_rgb_u8(frames_rgb[fi])
            h0, w0 = rgb.shape[:2]
            if h0 < 8 or w0 < 8 or (float(max(h0, w0)) / float(max(1, min(h0, w0)))) > 16.0:
                continue
            norm_inputs.append((fi, rgb, (h0, w0), _compute_vit14_hw(h0, w0)))
        if not norm_inputs:
            _maybe_unload_warm()
            return {}, {"backend": "tiny_frame_skipped", "anchors": anchors, "reliable_anchors": 0, "vram_telemetry": {}}

        groups_by_hw: dict[tuple[int, int], list[tuple[int, np.ndarray, tuple[int, int]]]] = {}
        for fi, rgb, orig_hw, target_hw in norm_inputs:
            groups_by_hw.setdefault(target_hw, []).append((fi, rgb, orig_hw))

        with mh.stage(
            "p2_depth_anything_v2",
            model_id,
            lambda: _load_depth_bundle(model_id, device="cuda"),
            on_gpu=True,
            unload_after=unload_after,
            cleanup=_cleanup_depth_bundle,
        ) as (bundle, rep):
            stage_rep = rep
            try:
                model = bundle["model"]
                proc = bundle["processor"]
                dtype = bundle["dtype"]
                with torch.inference_mode():
                    for (th, tw), hw_items in groups_by_hw.items():
                        for ci in range(0, len(hw_items), b_sz):
                            chunk = hw_items[ci : ci + b_sz]
                            pil_batch = [
                                Image.fromarray(cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA))
                                for _, rgb, _ in chunk
                            ]
                            enc = proc(images=pil_batch, do_resize=False, return_tensors="pt")
                            gpu_inp = {
                                k: (
                                    v.to("cuda", dtype=dtype)
                                    if hasattr(v, "is_floating_point") and v.is_floating_point()
                                    else v.to("cuda")
                                )
                                for k, v in enc.items()
                            }
                            out = model(**gpu_inp)
                            pred = out.predicted_depth
                            if pred.ndim == 4 and pred.shape[1] == 1:
                                pred = pred[:, 0, :, :]
                            pred_cpu = pred.detach().float().cpu().numpy()
                            enc = gpu_inp = out = pred = None

                            for bi, (fi, _, (orig_h, orig_w)) in enumerate(chunk):
                                d_raw = pred_cpu[bi]
                                if d_raw.shape[:2] != (orig_h, orig_w):
                                    d_raw = cv2.resize(d_raw, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
                                d_norm, st = normalize_disparity_iqr(d_raw)
                                depth_by_fi[int(fi)] = d_norm
                                frame_stats[int(fi)] = st
                            pred_cpu = None
                stage_rep.extra.update(
                    {
                        "anchors": [x[0] for x in norm_inputs],
                        "reliable_anchors": sum(1 for st in frame_stats.values() if st.get("is_reliable")),
                    }
                )
            finally:
                del enc, gpu_inp, out, pred, pred_cpu, model, proc, bundle, rep
        vram_rep = stage_rep.to_dict() if stage_rep is not None else {}
        del stage_rep
        stage_rep = None
    except Exception as exc:
        depth_err = str(exc)
        logger.warning("Depth-Anything-V2 estimation failed (%s); falling back to 2D geometry", depth_err)

    if depth_err is not None:
        err_vram = stage_rep.to_dict() if stage_rep is not None else {}
        del stage_rep
        _maybe_unload_warm()
        # Flush AFTER exiting `except:` so traceback frames pinning GPU tensors are already released!
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return {}, {
            "backend": "depth_failed",
            "error": depth_err,
            "anchors": anchors,
            "reliable_anchors": 0,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "vram_telemetry": err_vram,
        }

    n_rel = sum(1 for st in frame_stats.values() if st.get("is_reliable"))
    return depth_by_fi, {
        "backend": "depth_anything_v2_small",
        "model_id": model_id,
        "anchors": [x[0] for x in norm_inputs],
        "reliable_anchors": n_rel,
        "frame_stats": frame_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "vram_telemetry": vram_rep,
    }


def evaluate_hoi_depth_consistency(
    depth_map: np.ndarray | None,
    hand_mask: np.ndarray,
    obj_mask: np.ndarray,
    *,
    contact_zone_mask: np.ndarray | None = None,
    person_mask: np.ndarray | None = None,
    hand_is_coarse_box: bool = False,
    max_bg_z_gap: float = 0.245,
    max_fg_occluder_gap: float = 0.38,
) -> dict[str, Any]:
    """Checks 3D Z-layer consistency between a hand and a touched object on an IQR-normalized depth map.

    Key 3D geometric safeguards:
    1. Abstains safely (`plausible=True, available=False`) when depth is absent or flat/unreliable.
    2. Uses upper-foreground quantile (`p68`) for coarse wrist boxes (`hand_is_coarse_box=True`) or
       `hand_mask & person_mask` when overlapping (guarded against multi-person background union bleed),
       so background wall pixels inside a rectangular hand box NEVER pull `hand_z` onto the wall!
    3. Measures `obj_contact_z` strictly inside the **local contact patch** `obj_mask & dilate(hand)`
       (or closest `<= 64` pixels of `obj_mask` to hand centroid when disjoint) so slanted/long objects
       are evaluated at the exact grip point!
    4. Asymmetric occlusion threshold with bimodal-capped `scene_scale in [0.35, 1.35]`.
    """
    if not is_reliable_depth_map(depth_map):
        return {
            "available": False,
            "plausible": True,
            "is_coplanar": False,
            "z_gap": 0.0,
            "signed_dz": 0.0,
            "hand_z": 0.0,
            "obj_contact_z": 0.0,
            "reason": "depth_unavailable_or_flat",
        }
    dm = np.asarray(depth_map, dtype=np.float32)
    h, w = dm.shape[:2]

    hm = _coerce_2d_bool_mask(hand_mask, h, w)
    if hm is None:
        return {
            "available": False,
            "plausible": True,
            "is_coplanar": False,
            "z_gap": 0.0,
            "signed_dz": 0.0,
            "hand_z": 0.0,
            "obj_contact_z": 0.0,
            "reason": "empty_hand_mask",
        }

    om = _coerce_2d_bool_mask(obj_mask, h, w)
    if om is None:
        return {
            "available": False,
            "plausible": True,
            "is_coplanar": False,
            "z_gap": 0.0,
            "signed_dz": 0.0,
            "hand_z": 0.0,
            "obj_contact_z": 0.0,
            "reason": "empty_obj_mask",
        }

    # Refine coarse rectangular hand boxes (`hand_is_coarse_box=True`) with `person_mask` so background
    # wall bleed inside a loose wrist box is ignored, while preserving exact 21-keypoint MediaPipe
    # hand hulls (`hand_is_coarse_box=False`) so fingertips extending onto a tabletop/object are never clipped!
    hm_fg = hm
    if hand_is_coarse_box:
        pm = _coerce_2d_bool_mask(person_mask, h, w)
        if pm is not None:
            hm_in_p = np.logical_and(hm, pm)
            if int(hm_in_p.sum()) >= 12:
                if float(np.median(dm[hm_in_p])) >= float(np.percentile(dm[hm], 40.0)) - 0.08:
                    hm_fg = hm_in_p

    h_vals = dm[hm_fg]
    if h_vals.size == 0:
        h_vals = dm[hm]
    hand_q = 68.0 if hand_is_coarse_box else 55.0
    hand_z = float(np.percentile(h_vals, hand_q))

    # Measure object depth at the local contact patch (handles perspective foreshortening on large objects!)
    diag = math.hypot(h, w)
    cz = _coerce_2d_bool_mask(contact_zone_mask, h, w)
    if cz is None:
        rad = max(9, int(round(0.022 * diag)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
        cz = cv2.dilate(hm.astype(np.uint8), k) > 0

    local_om = np.logical_and(om, cz)
    if int(local_om.sum()) < 6:
        rad2 = max(16, int(round(0.045 * diag)))
        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad2 + 1, 2 * rad2 + 1))
        local_om = np.logical_and(om, cv2.dilate(hm.astype(np.uint8), k2) > 0)
    if int(local_om.sum()) < 6:
        rad3 = max(28, int(round(0.085 * diag)))
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad3 + 1, 2 * rad3 + 1))
        local_om = np.logical_and(om, cv2.dilate(hm.astype(np.uint8), k3) > 0)

    if int(local_om.sum()) >= 3:
        o_vals = dm[local_om]
    else:
        hy_idx, hx_idx = np.where(hm)
        hy_c = float(hy_idx.mean())
        hx_c = float(hx_idx.mean())
        oy_idx, ox_idx = np.where(om)
        if oy_idx.size <= 64:
            o_vals = dm[oy_idx, ox_idx]
        else:
            dist2 = (oy_idx.astype(np.float32) - hy_c) ** 2 + (ox_idx.astype(np.float32) - hx_c) ** 2
            k_near = min(64, int(oy_idx.size))
            near_sel = np.argpartition(dist2, k_near - 1)[:k_near]
            o_vals = dm[oy_idx[near_sel], ox_idx[near_sel]]

    # Use upper-foreground contact quantile (p60) so curved bags / thin sticks / handlebars are measured
    # at their closest gripped surface rather than shaded backside or 1-2px background edge bleed.
    obj_contact_z = float(np.percentile(o_vals, 60.0))

    # Normalize gap by current frame's scene IQR (`p75 - p25`), capped so bimodal scenes never inflate to 2.9.
    # In overhead flat-lay / macro workbench shots where >=88% of pixels lie on one flat plane (`p90_s <= 1.35`)
    # and only <10% reaching hands protrude into the upper tail (`p99_s >= 1.80`, `p99_s / p90_s >= 1.65`,
    # `hand_z >= 1.40`), `p90 - p10` captures only the flat surface relief rather than the hand-to-table span
    # (`p99_s - p05_s`). On all normal 3D scenes (`p99_s <= 1.45`), `eff_scale == scene_scale` identically.
    p05_s, p25_s, p75_s, p90_s, p99_s = [
        float(v) for v in np.percentile(dm, [5.0, 25.0, 75.0, 90.0, 99.0])
    ]
    scene_scale = float(np.clip((p75_s - p25_s) * 1.45, 0.35, 1.35))
    if (
        p99_s >= 1.80
        and p90_s > 1e-3
        and (p99_s / p90_s) >= 1.65
        and p90_s <= 1.35
        and hand_z >= 1.40
    ):
        eff_scale = max(scene_scale, float((p99_s - p05_s) * 2.15))
    else:
        eff_scale = scene_scale
    signed_dz = (hand_z - obj_contact_z) / eff_scale
    z_gap = abs(signed_dz)

    if signed_dz > float(max_bg_z_gap):
        return {
            "available": True,
            "plausible": False,
            "is_coplanar": False,
            "z_gap": round(z_gap, 4),
            "signed_dz": round(signed_dz, 4),
            "hand_z": round(hand_z, 4),
            "obj_contact_z": round(obj_contact_z, 4),
            "reason": "background_layer_behind_hand",
        }
    if signed_dz < -float(max_fg_occluder_gap):
        return {
            "available": True,
            "plausible": False,
            "is_coplanar": False,
            "z_gap": round(z_gap, 4),
            "signed_dz": round(signed_dz, 4),
            "hand_z": round(hand_z, 4),
            "obj_contact_z": round(obj_contact_z, 4),
            "reason": "foreground_occluder_in_front_of_hand",
        }
    return {
        "available": True,
        "plausible": True,
        "is_coplanar": bool(z_gap <= 0.18),
        "z_gap": round(z_gap, 4),
        "signed_dz": round(signed_dz, 4),
        "hand_z": round(hand_z, 4),
        "obj_contact_z": round(obj_contact_z, 4),
        "reason": "ok_coplanar" if z_gap <= 0.18 else "ok_within_depth_band",
    }


def _fit_bg_affine_alignment(ref_d: np.ndarray, cur_d: np.ndarray, bg_mask: np.ndarray) -> np.ndarray:
    """Aligns `cur_d` onto `ref_d`'s affine disparity scale via robust background quantiles."""
    valid_bg = bg_mask & np.isfinite(ref_d) & np.isfinite(cur_d)
    if int(valid_bg.sum()) < 64:
        valid_bg = np.isfinite(ref_d) & np.isfinite(cur_d)
    if int(valid_bg.sum()) < 16:
        return cur_d
    r_q = np.percentile(ref_d[valid_bg], [15.0, 35.0, 50.0, 65.0, 85.0]).astype(np.float64)
    c_q = np.percentile(cur_d[valid_bg], [15.0, 35.0, 50.0, 65.0, 85.0]).astype(np.float64)
    c_var = float(np.var(c_q))
    if c_var < 1e-5:
        shift = float(r_q[2] - c_q[2])
        return np.clip(cur_d + shift, 0.0, 4.5).astype(np.float32)
    cov = float(np.mean((c_q - c_q.mean()) * (r_q - r_q.mean())))
    scale = float(np.clip(cov / c_var, 0.45, 2.25))
    offset = float(r_q[2] - scale * c_q[2])
    return np.clip(scale * cur_d + offset, 0.0, 4.5).astype(np.float32)


def _estimate_signed_bg_zoom_log(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    fg_mask_a: np.ndarray | None = None,
    fg_mask_b: np.ndarray | None = None,
) -> float | None:
    """Estimates signed optical camera zoom `ln(scale)` strictly on static background pixels (<1.5 ms CPU)."""
    try:
        rgb_a = _normalize_rgb_u8(frame_a)
        rgb_b = _normalize_rgb_u8(frame_b)
    except Exception:
        return None
    ha, wa = rgb_a.shape[:2]
    if ha < 32 or wa < 32 or rgb_b.shape[:2] != (ha, wa):
        return None
    tw = min(256, wa)
    th = max(24, int(round(ha * (tw / float(wa)))))
    ga = cv2.cvtColor(cv2.resize(rgb_a, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(cv2.resize(rgb_b, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)

    bg_mask = np.full((th, tw), 255, dtype=np.uint8)
    fa_s = _coerce_2d_bool_mask(fg_mask_a, th, tw)
    if fa_s is not None:
        if float((~fa_s).mean()) < 0.05:
            return None
        bg_mask[fa_s] = 0

    pts_a = cv2.goodFeaturesToTrack(ga, maxCorners=180, qualityLevel=0.01, minDistance=6, mask=bg_mask)
    if pts_a is None or len(pts_a) < 10:
        return None

    pts_b, st, _ = cv2.calcOpticalFlowPyrLK(ga, gb, pts_a, None, winSize=(21, 21), maxLevel=3)
    if pts_b is None or st is None:
        return None
    ok = st.ravel() == 1
    if int(ok.sum()) < 8:
        return None
    p1 = pts_a[ok].reshape(-1, 2)
    p2 = pts_b[ok].reshape(-1, 2)
    fb_s = _coerce_2d_bool_mask(fg_mask_b, th, tw)
    if fb_s is not None:
        keep_bg: list[int] = []
        for idx_p, (px, py) in enumerate(p2):
            xi, yi = int(round(float(px))), int(round(float(py)))
            if 0 <= xi < tw and 0 <= yi < th and not bool(fb_s[yi, xi]):
                keep_bg.append(idx_p)
        if len(keep_bg) < 8:
            return None
        p1 = p1[keep_bg]
        p2 = p2[keep_bg]

    M, inliers = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=2.5)
    if M is None or inliers is None or int(inliers.sum()) < 6:
        return None
    scale = math.hypot(float(M[0, 0]), float(M[1, 0]))
    if not (0.25 <= scale <= 4.0):
        return None
    return float(math.log(scale))


def compute_entity_3d_kinematics(
    depth_maps_by_fi: dict[int, np.ndarray],
    masks_by_frame: dict[int, dict[int, np.ndarray]],
    shot_ranges: list[dict[str, Any]],
    *,
    camera_shots: list[dict[str, Any]] | None = None,
    frames_rgb: list[np.ndarray] | None = None,
) -> dict[int, dict[str, Any]]:
    """Computes background-aligned 3D Z-kinematics (`approaching` / `receding` / `camera_zoom_only` / `in_plane`).

    Decouples true 3D object Z-translation from optical 2D camera zoom per shot (handling mixed-resolution
    shots safely without assuming one global `(h, w)`), and aggregates multi-shot kinematics with strict
    sign consistency between `direction_3d` and `z_disp_norm`.
    """
    if not depth_maps_by_fi or not masks_by_frame or not shot_ranges:
        return {}

    reliable_d = {
        int(fi): np.asarray(dm, dtype=np.float32)
        for fi, dm in depth_maps_by_fi.items()
        if is_reliable_depth_map(dm)
    }
    if not reliable_d:
        return {}

    cam_list: list[dict[str, Any]] = []
    cam_by_sid: dict[int, dict[str, Any]] = {}
    for idx_cs, cs in enumerate(camera_shots or []):
        if isinstance(cs, dict):
            cam_list.append(cs)
            try:
                cam_by_sid[int(cs.get("shot_id", idx_cs))] = cs
            except (TypeError, ValueError):
                pass

    def _match_cam_shot(sh_d: dict[str, Any], s0_i: int, s1_i: int, sid_i: int) -> dict[str, Any]:
        orig_ids = sh_d.get("orig_shot_ids")
        if isinstance(orig_ids, (list, tuple)) and orig_ids:
            cands: list[dict[str, Any]] = []
            for oid in orig_ids:
                try:
                    cs_c = cam_by_sid.get(int(oid))
                except (TypeError, ValueError):
                    cs_c = None
                if cs_c is not None:
                    cands.append(cs_c)
            if cands:
                best_orig = None
                best_ov = -1
                for cs_c in cands:
                    if cs_c.get("start_idx") is not None and cs_c.get("end_idx") is not None:
                        try:
                            ov = min(s1_i, int(cs_c["end_idx"])) - max(s0_i, int(cs_c["start_idx"])) + 1
                        except (TypeError, ValueError):
                            ov = 0
                        if ov > best_ov:
                            best_ov = ov
                            best_orig = cs_c
                if best_orig is not None and best_ov > 0:
                    return best_orig
                return cands[0]

        best_cs: dict[str, Any] | None = None
        best_span_ov = 0
        for cs_c in cam_list:
            if cs_c.get("start_idx") is not None and cs_c.get("end_idx") is not None:
                try:
                    ov = min(s1_i, int(cs_c["end_idx"])) - max(s0_i, int(cs_c["start_idx"])) + 1
                except (TypeError, ValueError):
                    ov = 0
                if ov > best_span_ov:
                    best_span_ov = ov
                    best_cs = cs_c
        if best_cs is not None:
            return best_cs
        return cam_by_sid.get(sid_i) or {}

    fg_union_cache: dict[tuple[int, int, int], np.ndarray] = {}
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    def _get_fg_union(fi_q: int, th_q: int, tw_q: int) -> np.ndarray:
        key = (int(fi_q), int(th_q), int(tw_q))
        cached = fg_union_cache.get(key)
        if cached is not None:
            return cached
        f_dict = masks_by_frame.get(int(fi_q)) or {}
        u_m = np.zeros((int(th_q), int(tw_q)), dtype=bool)
        for m_arr in f_dict.values():
            mm = _coerce_2d_bool_mask(m_arr, int(th_q), int(tw_q))
            if mm is not None:
                u_m |= mm
        res = (cv2.dilate(u_m.astype(np.uint8), k_dil) > 0) if u_m.any() else u_m
        fg_union_cache[key] = res
        return res

    # Per-shot resolution-safe depth maps & background affine alignment
    shot_hw_by_idx: dict[int, tuple[int, int]] = {}
    shot_local_d_by_idx: dict[int, dict[int, np.ndarray]] = {}
    shot_aligned_d_by_idx: dict[int, dict[int, np.ndarray]] = {}

    for sh_i, sh in enumerate(shot_ranges):
        s0, s1 = int(sh["start_idx"]), int(sh["end_idx"])
        sh_anchors = sorted(fi for fi in reliable_d.keys() if s0 <= fi <= s1)
        if not sh_anchors:
            continue
        ref_fi = sh_anchors[0]
        ref_dm = reliable_d[ref_fi]
        sh_h, sh_w = ref_dm.shape[:2]
        shot_hw_by_idx[sh_i] = (sh_h, sh_w)

        sh_local_d: dict[int, np.ndarray] = {}
        for fi in sh_anchors:
            dm_cur = reliable_d[fi]
            if dm_cur.shape[:2] != (sh_h, sh_w):
                dm_cur = cv2.resize(dm_cur, (sh_w, sh_h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
            sh_local_d[fi] = dm_cur
        shot_local_d_by_idx[sh_i] = sh_local_d

        sh_aligned_d: dict[int, np.ndarray] = {ref_fi: sh_local_d[ref_fi]}
        fg_ref = _get_fg_union(ref_fi, sh_h, sh_w)
        for fi in sh_anchors[1:]:
            bg_m = (~fg_ref) & (~_get_fg_union(fi, sh_h, sh_w))
            if float(bg_m.mean()) < 0.08:
                bg_m = np.ones((sh_h, sh_w), dtype=bool)
                bg_m[sh_h // 6 : (5 * sh_h) // 6, sh_w // 6 : (5 * sh_w) // 6] = False
            sh_aligned_d[fi] = _fit_bg_affine_alignment(sh_local_d[ref_fi], sh_local_d[fi], bg_m)
        shot_aligned_d_by_idx[sh_i] = sh_aligned_d

    if not shot_hw_by_idx:
        return {}

    # Pre-compute signed background optical zoom per shot when RGB frames are provided (<2.5 ms CPU/shot).
    # Chain up to 4 sub-hops (`s0 -> ... -> s1`) masking foreground entities on EVERY intermediate & end frame!
    bg_zoom_log_by_sh: dict[int, float] = {}
    if frames_rgb:
        n_rgb = len(frames_rgb)
        for sh_i, sh in enumerate(shot_ranges):
            if sh_i not in shot_hw_by_idx:
                continue
            sh_h, sh_w = shot_hw_by_idx[sh_i]
            s0_z = max(0, min(n_rgb - 1, int(sh["start_idx"])))
            s1_z = max(s0_z, min(n_rgb - 1, int(sh["end_idx"])))
            if s1_z > s0_z:
                n_hops = min(4, s1_z - s0_z)
                hop_pts = np.linspace(s0_z, s1_z, n_hops + 1).round().astype(int).tolist()
                hop_logs: list[float] = []
                hops_ok = True
                for hi_z in range(len(hop_pts) - 1):
                    fa_i, fb_i = int(hop_pts[hi_z]), int(hop_pts[hi_z + 1])
                    if fb_i <= fa_i:
                        continue
                    step_log = _estimate_signed_bg_zoom_log(
                        frames_rgb[fa_i],
                        frames_rgb[fb_i],
                        _get_fg_union(fa_i, sh_h, sh_w),
                        _get_fg_union(fb_i, sh_h, sh_w),
                    )
                    if step_log is None:
                        hops_ok = False
                        break
                    hop_logs.append(step_log)
                if hops_ok and hop_logs:
                    bg_zoom_log_by_sh[sh_i] = float(sum(hop_logs))
                elif n_hops > 1:
                    z_log = _estimate_signed_bg_zoom_log(
                        frames_rgb[s0_z],
                        frames_rgb[s1_z],
                        _get_fg_union(s0_z, sh_h, sh_w),
                        _get_fg_union(s1_z, sh_h, sh_w),
                    )
                    if z_log is not None:
                        bg_zoom_log_by_sh[sh_i] = z_log

    all_gids = sorted({int(gid) for fd in masks_by_frame.values() if isinstance(fd, dict) for gid in fd.keys()})
    out_kin: dict[int, dict[str, Any]] = {}
    k_ring_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
    k_ring_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def _touches_edge(m_b: np.ndarray) -> bool:
        mh_b, mw_b = m_b.shape[:2]
        b_px = max(2, int(0.015 * min(mh_b, mw_b)))
        return bool(m_b[:b_px, :].any() or m_b[-b_px:, :].any() or m_b[:, :b_px].any() or m_b[:, -b_px:].any())

    for gid in all_gids:
        all_rel_depths: list[float] = []
        per_shot_kin: list[tuple[float, str]] = []

        for sh_i, sh in enumerate(shot_ranges):
            if sh_i not in shot_hw_by_idx:
                continue
            sh_h, sh_w = shot_hw_by_idx[sh_i]
            sh_local_d = shot_local_d_by_idx[sh_i]
            sh_aligned_d = shot_aligned_d_by_idx[sh_i]
            sid = int(sh.get("shot_id", sh_i))
            s0, s1 = int(sh["start_idx"]), int(sh["end_idx"])

            sh_gid_masks: dict[int, np.ndarray] = {}
            for fi in range(s0, s1 + 1):
                m_raw = (masks_by_frame.get(fi) or {}).get(gid)
                if m_raw is None:
                    continue
                mm_c = _coerce_2d_bool_mask(m_raw, sh_h, sh_w)
                if mm_c is not None and int(mm_c.sum()) >= 8:
                    sh_gid_masks[fi] = mm_c
            if not sh_gid_masks:
                continue

            sh_fis = sorted(sh_gid_masks.keys())
            m_first_hw = sh_gid_masks[sh_fis[0]]
            m_last_hw = sh_gid_masks[sh_fis[-1]]
            a_first = float(m_first_hw.mean())
            a_last = float(m_last_hw.mean())
            log_area = 0.5 * math.log(max(1e-5, a_last) / max(1e-5, a_first))

            # Camera zoom compensation from direct background homography OR matched P1-Lite ShotMotionSummary
            cam_d = _match_cam_shot(sh, s0, s1, sid)
            cam_label = str(cam_d.get("camera_mode") or cam_d.get("dominant_mode") or cam_d.get("mode") or "")
            shot_span = max(1, s1 - s0)
            ent_span = max(1, sh_fis[-1] - sh_fis[0])
            span_frac = float(ent_span) / float(shot_span)

            if sh_i in bg_zoom_log_by_sh:
                cam_scale_log = float(bg_zoom_log_by_sh[sh_i]) * span_frac
            elif "mean_log_scale" in cam_d and cam_d.get("mean_log_scale") is not None:
                cam_scale_log = float(cam_d.get("mean_log_scale") or 0.0) * span_frac
            elif cam_label in ("zoom_in", "zoom_out"):
                cam_scale_log = (0.22 if cam_label == "zoom_in" else -0.22) * span_frac
            else:
                msd = abs(float(cam_d.get("mean_scale_delta") or 0.0))
                n_pairs = max(1, ent_span)
                if msd >= 0.006 and cam_label in ("planar_pan_zoom",):
                    mag_log = float(n_pairs) * math.log1p(msd)
                    cam_scale_log = math.copysign(mag_log, log_area) if abs(log_area) > 1e-4 else 0.0
                else:
                    cam_scale_log = 0.0
            log_area_comp = log_area - cam_scale_log

            anc_obs: list[tuple[int, float, float]] = []
            for fi in sorted(sh_aligned_d.keys()):
                mm = sh_gid_masks.get(fi)
                if mm is None:
                    m_g = (masks_by_frame.get(fi) or {}).get(gid)
                    mm = _coerce_2d_bool_mask(m_g, sh_h, sh_w)
                    if mm is None or int(mm.sum()) < 8:
                        continue
                dm_a = sh_aligned_d[fi]
                dm_local = sh_local_d[fi]
                z_obj = float(np.median(dm_a[mm]))
                if not math.isfinite(z_obj):
                    continue
                all_rel_depths.append(z_obj)

                p25_l, p75_l = [float(v) for v in np.percentile(dm_local, [25.0, 75.0])]
                loc_scale = max(0.30, (p75_l - p25_l) * 1.45)
                ring = (cv2.dilate(mm.astype(np.uint8), k_ring_out) > 0) & (
                    ~(cv2.dilate(mm.astype(np.uint8), k_ring_in) > 0)
                )
                ring_bg = ring & (~_get_fg_union(fi, sh_h, sh_w))
                if int(ring_bg.sum()) >= 20:
                    z_elev_local = float(np.median(dm_local[mm]) - np.median(dm_local[ring_bg])) / loc_scale
                elif int(ring.sum()) >= 20:
                    z_elev_local = float(np.median(dm_local[mm]) - np.median(dm_local[ring])) / loc_scale
                else:
                    z_elev_local = float(np.median(dm_local[mm]) - np.percentile(dm_local, 25.0)) / loc_scale
                if not math.isfinite(z_elev_local):
                    continue
                anc_obs.append((fi, z_obj, z_elev_local))

            if len(anc_obs) >= 2:
                dz_abs = anc_obs[-1][1] - anc_obs[0][1]
                dz_elev = anc_obs[-1][2] - anc_obs[0][2]
                dz_eff = 0.55 * dz_elev + 0.45 * dz_abs

                # Multi-anchor end-frame partial occlusion resilience: when >=3 anchors exist and overall
                # start->end Z-motion (`|dz_eff| >= 0.08`) agrees in sign with strong compensated perspective
                # scale change (`|log_area_comp| >= 0.25`), blend in the strongest sign-consistent late-shot
                # anchor (`fi >= s0 + 0.55*(s1 - s0)`) so a foreground occluder grazing `s1` doesn't clip Z-motion.
                if (
                    len(anc_obs) >= 3
                    and abs(dz_eff) >= 0.08
                    and abs(log_area_comp) >= 0.25
                    and (dz_eff * log_area_comp) > 0.0
                ):
                    span_anc = max(1, anc_obs[-1][0] - anc_obs[0][0])
                    late_cut_fi = anc_obs[0][0] + int(0.55 * span_anc)
                    best_late_dz = dz_eff
                    best_late_elev = dz_elev
                    for k_a in range(1, len(anc_obs) - 1):
                        if anc_obs[k_a][0] < late_cut_fi:
                            continue
                        dz_a_k = anc_obs[k_a][1] - anc_obs[0][1]
                        dz_e_k = anc_obs[k_a][2] - anc_obs[0][2]
                        dz_k = 0.55 * dz_e_k + 0.45 * dz_a_k
                        if (dz_k * dz_eff) > 0.0 and abs(dz_k) > abs(best_late_dz):
                            best_late_dz = dz_k
                            best_late_elev = dz_e_k
                    if abs(best_late_dz) > abs(dz_eff):
                        dz_eff = 0.50 * dz_eff + 0.50 * best_late_dz
                        dz_elev = 0.50 * dz_elev + 0.50 * best_late_elev

                edge_clip_changed = _touches_edge(m_first_hw) != _touches_edge(m_last_hw)
                is_cam_zooming = cam_label in ("zoom_in", "zoom_out") or abs(cam_scale_log) >= 0.10
                strong_persp_app = (not is_cam_zooming) and (not edge_clip_changed) and (log_area_comp >= 0.38)
                strong_persp_rec = (not is_cam_zooming) and (not edge_clip_changed) and (log_area_comp <= -0.38)
                z_thr_app = 0.11 if strong_persp_app else 0.13
                z_thr_rec = -0.11 if strong_persp_rec else -0.13

                if (
                    abs(log_area) >= 0.14
                    and is_cam_zooming
                    and abs(log_area_comp) < 0.14
                    and abs(dz_elev) < 0.24
                ):
                    dir_s = "camera_zoom_only"
                elif dz_eff >= z_thr_app and (
                    log_area_comp >= 0.07 or ((not is_cam_zooming) and (not edge_clip_changed) and dz_elev >= 0.20)
                ):
                    dir_s = "approaching"
                elif dz_eff <= z_thr_rec and (
                    log_area_comp <= -0.07 or ((not is_cam_zooming) and (not edge_clip_changed) and dz_elev <= -0.20)
                ):
                    dir_s = "receding"
                else:
                    dir_s = "in_plane"
                per_shot_kin.append((float(dz_eff), dir_s))

        if all_rel_depths:
            real_3d = [item for item in per_shot_kin if item[1] in ("approaching", "receding")]
            zoom_only = [item for item in per_shot_kin if item[1] == "camera_zoom_only"]
            if real_3d:
                dom_dz, dom_3d = max(real_3d, key=lambda x: abs(x[0]))
            elif zoom_only:
                dom_dz, dom_3d = max(zoom_only, key=lambda x: abs(x[0]))
            else:
                dom_dz = per_shot_kin[0][0] if per_shot_kin else 0.0
                dom_3d = "in_plane"
            out_kin[gid] = {
                "mean_rel_depth": round(float(np.mean(all_rel_depths)), 4),
                "z_disp_norm": round(float(dom_dz), 4),
                "direction_3d": dom_3d,
            }
    return out_kin


def discover_depth_popout_seeds(
    shot_frames: list[np.ndarray],
    depth_maps_by_fi: dict[int, np.ndarray],
    shot_flow_proposals: list[dict[str, Any]] | None = None,
    *,
    existing_boxes_by_fi: dict[int, list[list[float]]] | None = None,
    existing_masks_by_fi: dict[int, np.ndarray] | None = None,
    max_seeds: int = 2,
) -> list[dict[str, Any]]:
    """Rescues compact moving foreground objects that protrude sharply in 2.5D depth above their support plane.

    Operates on a scale-invariant canonical working grid (`<= 384` long side) with proportional odd
    morphological kernels so 1080p/4K objects AND tiny low-res frames are handled identically, while
    requiring BOTH local depth popout (`z_obj - z_ring >= 0.28`) AND residual flow (`rmag >= 1.8 px`).
    """
    if not shot_frames or not depth_maps_by_fi or int(max_seeds) <= 0 or not shot_flow_proposals:
        return []

    flow_by_fi: dict[int, list[dict[str, Any]]] = {}
    for fp in shot_flow_proposals:
        if not isinstance(fp, dict):
            continue
        try:
            f_i = int(fp.get("frame_idx", -1))
        except (TypeError, ValueError):
            continue
        if f_i >= 0:
            flow_by_fi[f_i] = list(fp.get("proposals") or [])
    if not flow_by_fi:
        return []

    max_work = 384
    candidates: list[dict[str, Any]] = []

    for fi, dm in sorted(depth_maps_by_fi.items()):
        try:
            fi_i = int(fi)
        except (TypeError, ValueError):
            continue
        if not (0 <= fi_i < len(shot_frames)) or not is_reliable_depth_map(dm):
            continue
        try:
            fh, fw = _normalize_rgb_u8(shot_frames[fi_i]).shape[:2]
        except Exception:
            continue
        if fh < 8 or fw < 8:
            continue

        # Gather nearby flow proposals (`|df| <= 2`)
        near_props: list[dict[str, Any]] = []
        for df in (0, -1, 1, -2, 2):
            near_props.extend(flow_by_fi.get(fi_i + df) or [])
        if not near_props:
            continue

        dm_f = np.asarray(dm, dtype=np.float32)
        dh0, dw0 = dm_f.shape[:2]
        if max(dh0, dw0) > max_work:
            sc_w = float(max_work) / float(max(dh0, dw0))
            ww = max(8, int(round(dw0 * sc_w)))
            wh = max(8, int(round(dh0 * sc_w)))
            dm_w = cv2.resize(dm_f, (ww, wh), interpolation=cv2.INTER_AREA).astype(np.float32)
        else:
            dm_w = dm_f
            wh, ww = dh0, dw0

        short_w = min(wh, ww)
        bg_k = max(7, min(35, (int(round(0.145 * short_w)) // 2) * 2 + 1))
        clean_k = max(3, min(5, (int(round(0.018 * short_w)) // 2) * 2 + 1))
        ring_k = max(5, min(19, (int(round(0.06 * short_w)) // 2) * 2 + 1))
        k_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_k, bg_k))
        k_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (clean_k, clean_k))
        k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_k, ring_k))

        # Morphological white top-hat extracts compact 2.5D depth protrusions above smooth slanted ground/water planes!
        local_base = cv2.morphologyEx(dm_w, cv2.MORPH_OPEN, k_bg)
        popout = dm_w - local_base
        pop_mask = (popout >= 0.24).astype(np.uint8)
        pop_mask = cv2.morphologyEx(pop_mask, cv2.MORPH_OPEN, k_clean)
        pop_mask = cv2.morphologyEx(pop_mask, cv2.MORPH_CLOSE, k_clean)

        e_mask = (existing_masks_by_fi or {}).get(fi_i)
        em_w = _coerce_2d_bool_mask(e_mask, wh, ww)
        if em_w is not None:
            pop_mask[em_w] = 0

        num_cc, labels_cc, stats, _ = cv2.connectedComponentsWithStats(pop_mask, connectivity=8)
        min_px = max(4, min(int(0.05 * wh * ww), max(16, int(0.002 * wh * ww))))
        max_px = max(min_px + 4, int(0.18 * wh * ww))
        min_ring_px = max(6, min(16, min_px))
        ex_boxes = (existing_boxes_by_fi or {}).get(fi_i) or []

        for cc in range(1, num_cc):
            area_px = int(stats[cc, cv2.CC_STAT_AREA])
            if area_px < min_px or area_px > max_px:
                continue
            x0 = int(stats[cc, cv2.CC_STAT_LEFT])
            y0 = int(stats[cc, cv2.CC_STAT_TOP])
            cw = int(stats[cc, cv2.CC_STAT_WIDTH])
            ch = int(stats[cc, cv2.CC_STAT_HEIGHT])
            bn = [
                round(x0 / float(ww), 4),
                round(y0 / float(wh), 4),
                round((x0 + cw) / float(ww), 4),
                round((y0 + ch) / float(wh), 4),
            ]
            bs = int(bn[0] <= 0.015) + int(bn[1] <= 0.015) + int(bn[2] >= 0.985) + int(bn[3] >= 0.985)
            if bs >= 2:
                continue

            # Skip if already covered by an existing YOLOE / motion seed
            dup_ex = False
            for eb in ex_boxes:
                if not isinstance(eb, (list, tuple)) or len(eb) != 4:
                    continue
                try:
                    eb_f = [float(v) for v in eb]
                except (TypeError, ValueError):
                    continue
                if not all(math.isfinite(v) for v in eb_f):
                    continue
                ix0, iy0 = max(bn[0], eb_f[0]), max(bn[1], eb_f[1])
                ix1, iy1 = min(bn[2], eb_f[2]), min(bn[3], eb_f[3])
                inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                a_b = max(1e-6, (bn[2] - bn[0]) * (bn[3] - bn[1]))
                a_e = max(1e-6, (eb_f[2] - eb_f[0]) * (eb_f[3] - eb_f[1]))
                if (inter / max(1e-6, a_b + a_e - inter)) >= 0.35 or (inter / a_b) >= 0.65:
                    dup_ex = True
                    break
            if dup_ex:
                continue

            # Require optical-flow residual motion corroboration
            best_rmag = 0.0
            for fp_p in near_props:
                if not isinstance(fp_p, dict):
                    continue
                p_bn = fp_p.get("bbox_norm")
                try:
                    rmag = float(fp_p.get("mean_residual_px") or 0.0)
                except (TypeError, ValueError):
                    continue
                if (
                    not math.isfinite(rmag)
                    or rmag < 1.8
                    or not isinstance(p_bn, (list, tuple))
                    or len(p_bn) != 4
                ):
                    continue
                try:
                    p_bn_f = [float(v) for v in p_bn]
                except (TypeError, ValueError):
                    continue
                if not all(math.isfinite(v) for v in p_bn_f):
                    continue
                ix0, iy0 = max(bn[0], p_bn_f[0]), max(bn[1], p_bn_f[1])
                ix1, iy1 = min(bn[2], p_bn_f[2]), min(bn[3], p_bn_f[3])
                inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                a_b = max(1e-6, (bn[2] - bn[0]) * (bn[3] - bn[1]))
                a_p = max(1e-6, (p_bn_f[2] - p_bn_f[0]) * (p_bn_f[3] - p_bn_f[1]))
                if (inter / max(1e-6, a_b + a_p - inter)) >= 0.18 or (inter / a_b) >= 0.40 or (inter / a_p) >= 0.45:
                    best_rmag = max(best_rmag, rmag)
            if best_rmag < 1.8:
                continue

            cc_m = labels_cc == cc
            ring_m = (cv2.dilate(cc_m.astype(np.uint8), k_ring) > 0) & (~cc_m)
            if em_w is not None:
                ring_no_ex = ring_m & (~em_w)
                if int(ring_no_ex.sum()) >= 12:
                    ring_m = ring_no_ex
            if int(ring_m.sum()) < min_ring_px:
                continue
            elev = float(np.median(dm_w[cc_m]) - np.median(dm_w[ring_m]))
            if not math.isfinite(elev) or elev < 0.28:
                continue

            area_frac = area_px / float(wh * ww)
            score = elev * math.sqrt(best_rmag) * math.sqrt(100.0 * area_frac)
            conf = min(0.92, 0.48 + 0.35 * min(1.0, elev) + 0.03 * min(10.0, best_rmag))
            bbox_px = [
                round(bn[0] * fw, 2),
                round(bn[1] * fh, 2),
                round(bn[2] * fw, 2),
                round(bn[3] * fh, 2),
            ]
            mask_out = (
                (cv2.resize(cc_m.astype(np.uint8), (fw, fh), interpolation=cv2.INTER_NEAREST) > 0)
                if (wh, ww) != (fh, fw)
                else cc_m
            )
            candidates.append(
                {
                    "seed_frame_idx": fi_i,
                    "label": "depth_foreground_object",
                    "conf": round(float(conf), 4),
                    "bbox_norm": bn,
                    "bbox_px": bbox_px,
                    "area_norm": round(area_frac, 4),
                    "discovery_source": "depth_popout+motion",
                    "motion_px": round(best_rmag, 2),
                    "motion_frames": 2,
                    "border_sides": bs,
                    "depth_popout": round(elev, 3),
                    "hand_touched": False,
                    "_mask": mask_out,
                    "_score": score,
                }
            )

    candidates.sort(key=lambda c: -float(c["_score"]))
    kept: list[dict[str, Any]] = []
    for c in candidates:
        if len(kept) >= int(max_seeds):
            break
        is_dup = False
        for k_c in kept:
            if abs(int(c["seed_frame_idx"]) - int(k_c["seed_frame_idx"])) > 4:
                continue
            b1, b2 = c["bbox_norm"], k_c["bbox_norm"]
            ix0, iy0 = max(b1[0], b2[0]), max(b1[1], b2[1])
            ix1, iy1 = min(b1[2], b2[2]), min(b1[3], b2[3])
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            u = (b1[2] - b1[0]) * (b1[3] - b1[1]) + (b2[2] - b2[0]) * (b2[3] - b2[1]) - inter
            if inter / max(1e-6, u) >= 0.40:
                is_dup = True
                break
        if not is_dup:
            c_clean = dict(c)
            c_clean.pop("_score", None)
            kept.append(c_clean)
    return kept
