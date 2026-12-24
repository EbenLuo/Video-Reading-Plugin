"""Tier-2 On-Demand Deep Dynamic Window Orchestrator (5-15s clip analysis).

Strictly serial GPU residency via `ModelHost` (peak VRAM <= 1.9 GB on RTX 5070 sm_120):
1. Decode 5-15s RGB window (`analysis_fps=4.0`, max 48 frames, 512px wide, window clamped <= 20s).
2. P1-Lite Camera Motion & UI Chrome Mask (CPU).
3. P1 Tier-2 Camera-Decoupled Dense Optical Flow (`raft_small` GPU -> unload -> `flow_overlay.jpg`).
4. P2 Tier-2 Open-Vocabulary Detection (`YOLOE` -> unload) + Cross-Occlusion Mask Tracking
   (`SAM 2.1-tiny` CPU-offload -> unload -> `entities_overlay.jpg`).
5. P1 Tier-2 Long-Range Point Tracking (`CoTracker3 Online` BF16 -> unload -> `tracks_overlay.jpg`).
6. P5 Native Clip Bundle (`clip.mp4`, optional `clip_slowmo_025x.mp4`, `contact_sheet.jpg`, `sidecar.json`).
"""

from __future__ import annotations

import io
import json
import math
import time
from pathlib import Path
from typing import Any

from .auto_reid import track_entities_auto_reid
from .camera_motion import analyze_camera_motion, compute_static_ui_mask
from .clip_bundle import export_clip_bundle
from .config import apply_l3_cache_env
from .entity_tracker import has_explicit_prompts
from .flow_tracker import compute_dense_residual_flow, track_points_cotracker3
from .json_utils import dumps_strict_json
from .media_io import decode_video_rgb_pts
from .model_host import ModelHost, get_model_host


def run_tier2_window_analysis(
    video_source: str | Path | io.IOBase,
    out_dir: str | Path,
    start_sec: float,
    end_sec: float,
    *,
    audio_source: str | Path | io.IOBase | None = None,
    entity_prompts: str | list[str] | None = None,
    analysis_fps: float = 4.0,
    max_analysis_frames: int = 48,
    run_flow: bool = True,
    run_entities: bool = True,
    run_cotracker: bool = True,
    export_bundle: bool = True,
    host_profile: str = "auto",
    include_slowmo: bool = False,
    slowmo_factor: float = 0.25,
    use_gpu: bool = True,
    audio_events: list[dict[str, Any]] | None = None,
    semantic_hits: list[dict[str, Any]] | None = None,
    transcript_excerpt: list[dict[str, Any]] | None = None,
    host: ModelHost | None = None,
) -> dict[str, Any]:
    """Executes the full serial Tier-2 deep dynamic vision pipeline on a 5-15s video window."""
    apply_l3_cache_env()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    mh = host or get_model_host()
    t_total = time.perf_counter()

    # Clamp analysis span safely so GPU memory & latency stay bounded
    if not (math.isfinite(float(start_sec)) and math.isfinite(float(end_sec))):
        raise ValueError(f"Non-finite Tier-2 window bounds: start_sec={start_sec}, end_sec={end_sec}")
    s_sec = max(0.0, float(start_sec))
    e_sec = float(end_sec)
    if e_sec <= s_sec:
        raise ValueError(f"Invalid Tier-2 window: start_sec={s_sec} >= end_sec={e_sec}")
    max_window_sec = 20.0
    clamped = False
    if (e_sec - s_sec) > max_window_sec:
        e_sec = s_sec + max_window_sec
        clamped = True
    dur = e_sec - s_sec
    eff_fps = min(float(analysis_fps), max(1.0, float(max_analysis_frames) / max(0.5, dur)))

    t0 = time.perf_counter()
    frames_rgb, ts_list, vmeta = decode_video_rgb_pts(
        video_source,
        target_fps=eff_fps,
        max_width=512,
        dim_align=8,
        start_sec=s_sec,
        end_sec=e_sec,
        max_frames=int(max_analysis_frames),
    )
    t_decode = time.perf_counter() - t0
    if not frames_rgb:
        raise ValueError(f"No video frames decoded in Tier-2 window [{s_sec:.2f}, {e_sec:.2f}]")

    # Stage 1: P1-Lite Camera Motion & Static UI Mask (CPU)
    cam_rep = analyze_camera_motion(frames_rgb, ts_list, work_width=512)
    static_mask, _, _, has_ui = compute_static_ui_mask(frames_rgb)

    # Stage 2: P1 Tier-2 Dense Residual Optical Flow (RAFT-Small GPU -> unload)
    flow_res: dict[str, Any] = {}
    (out_p / "flow_overlay.jpg").unlink(missing_ok=True)
    if run_flow and len(frames_rgb) >= 2:
        flow_res = compute_dense_residual_flow(
            frames_rgb,
            ts_list,
            max_width=512,
            static_mask=static_mask if has_ui else None,
            cut_timestamps=cam_rep.cut_timestamps,
            use_gpu=use_gpu,
            host=mh,
            overlay_path=out_p / "flow_overlay.jpg",
        )

    # Stage 3: P2 Tier-2 Prompt-Free Auto-Entity Discovery (or Open-Vocab) + Shot-Aware Cross-Cut Re-ID
    entity_res: dict[str, Any] = {}
    entity_query_pts: list[tuple[int, float, float]] | None = None
    if run_entities:
        # Clean stale overlay from any prior run in this directory before writing new results
        (out_p / "entities_overlay.jpg").unlink(missing_ok=True)
        entity_res = track_entities_auto_reid(
            frames_rgb,
            ts_list,
            prompts=entity_prompts,
            shots=[s.to_dict() for s in cam_rep.shots],
            cut_timestamps=cam_rep.cut_timestamps,
            flow_frame_proposals=flow_res.get("frame_proposals") or [],
            use_gpu=use_gpu,
            host=mh,
            overlay_path=out_p / "entities_overlay.jpg",
        )
        if (not run_flow) and (not has_explicit_prompts(entity_prompts)):
            det_m = entity_res.setdefault("detection_meta", {})
            if isinstance(det_m, dict):
                det_m["motion_discovery_disabled_by_run_flow_false"] = True
        # Build targeted CoTracker3 seed points from tracked entities (explicit prompts OR top dynamic auto-discovered
        # entities on single-shot clips; guard against seeding at the final 2 frames where forward tracking has 0 span!).
        use_ent_pts = has_explicit_prompts(entity_prompts) or (
            len(cam_rep.shots) <= 1
            and any(
                e.get("hand_touched") or "motion" in str(e.get("discovery_source", ""))
                for e in (entity_res.get("entities") or [])
            )
        )
        if use_ent_pts and entity_res.get("entities"):
            pts: list[tuple[int, float, float]] = []
            for ent in entity_res["entities"][:4]:
                fi_first = int(ent.get("first_visible_frame_idx", ent.get("seed_frame_idx", 0)))
                fi_seed = int(ent.get("seed_frame_idx", 0))
                if ent.get("start_bbox_norm") and fi_first <= fi_seed:
                    bx = ent["start_bbox_norm"]
                    fi = fi_first
                elif ent.get("seed_bbox_norm"):
                    bx = ent["seed_bbox_norm"]
                    fi = fi_seed
                else:
                    bx = ent.get("start_bbox_norm")
                    fi = fi_first
                if bx and fi < len(frames_rgb) - 2:
                    cx = 0.5 * (bx[0] + bx[2])
                    cy = 0.5 * (bx[1] + bx[3])
                    dx = 0.22 * (bx[2] - bx[0])
                    dy = 0.22 * (bx[3] - bx[1])
                    pts.extend(
                        [
                            (fi, cx, cy),
                            (fi, cx - dx, cy - dy),
                            (fi, cx + dx, cy - dy),
                            (fi, cx - dx, cy + dy),
                            (fi, cx + dx, cy + dy),
                        ]
                    )
            if pts:
                entity_query_pts = pts

    # Stage 4: P1 Tier-2 CoTracker3 Online Long-Range Point Tracking (BF16 -> unload)
    tracks_res: dict[str, Any] = {}
    (out_p / "tracks_overlay.jpg").unlink(missing_ok=True)
    if run_cotracker and len(frames_rgb) >= 2:
        ct = track_points_cotracker3(
            frames_rgb,
            ts_list,
            grid_size=12,
            query_points_norm=entity_query_pts,
            cut_timestamps=cam_rep.cut_timestamps,
            max_width=512,
            use_gpu=use_gpu,
            host=mh,
            overlay_path=out_p / "tracks_overlay.jpg",
        )
        tracks_res = ct.to_dict()

    # Stage 5: P5 Native VLM Clip Bundle (`clip.mp4` + optional `slowmo` + `contact_sheet.jpg` + `sidecar.json`)
    bundle_dict: dict[str, Any] | None = None
    flow_compact = {k: v for k, v in flow_res.items() if k != "frame_proposals"} if flow_res else {}
    if flow_res:
        flow_compact["frame_proposal_count"] = len(flow_res.get("frame_proposals") or [])
    if export_bundle:
        cam_summary = cam_rep.to_dict()
        if flow_compact:
            cam_summary["dense_flow"] = {
                k: v for k, v in flow_compact.items() if k != "vram_telemetry"
            }
        bundle = export_clip_bundle(
            video_source,
            out_p / "bundle",
            s_sec,
            e_sec,
            audio_source=audio_source,
            host_profile=host_profile,
            include_slowmo=include_slowmo,
            slowmo_factor=slowmo_factor,
            camera_summary=cam_summary,
            audio_events=audio_events,
            semantic_hits=semantic_hits,
            entities=entity_res.get("entities") or [],
            entities_meta={
                "discovery_mode": entity_res.get("discovery_mode"),
                "detector_backend": entity_res.get("detector_backend"),
                "hoi_backend": entity_res.get("hoi_backend"),
                "reid_backend": entity_res.get("reid_backend"),
                "hand_interacted_count": int(entity_res.get("hand_interacted_count") or 0),
                "cross_cut_reid_count": int(entity_res.get("cross_cut_reid_count") or 0),
            }
            if entity_res
            else {},
            tracks_summary={k: v for k, v in tracks_res.items() if k != "vram_telemetry"} if tracks_res else {},
            transcript_excerpt=transcript_excerpt,
        )
        bundle_dict = bundle.to_dict()

    # Collect peak VRAM across all GPU stages executed serially
    stage_peaks: list[float] = []
    for sub in (
        flow_res.get("vram_telemetry") or {},
        (entity_res.get("detection_meta") or {}).get("vram_telemetry") or {},
        entity_res.get("vram_telemetry") or {},
        entity_res.get("reid_vram_telemetry") or {},
        tracks_res.get("vram_telemetry") or {},
    ):
        for k in ("torch_peak_reserved_mb", "nvml_device_delta_mb"):
            val = float(sub.get(k) or 0.0)
            if val > 0:
                stage_peaks.append(val)

    result: dict[str, Any] = {
        "schema_version": "2.3-l3-tier2",
        "window": {
            "start_sec": round(s_sec, 3),
            "end_sec": round(e_sec, 3),
            "duration_sec": round(dur, 3),
            "clamped": clamped,
        },
        "analysis_frames": len(frames_rgb),
        "video_meta": vmeta,
        "camera_motion": cam_rep.to_dict(),
        "dense_flow": flow_compact,
        "entities_tracking": entity_res,
        "point_tracking": tracks_res,
        "clip_bundle": bundle_dict,
        "telemetry": {
            "total_elapsed_sec": round(time.perf_counter() - t_total, 3),
            "decode_sec": round(t_decode, 3),
            "max_stage_vram_mb": round(max(stage_peaks, default=0.0), 1),
        },
    }
    (out_p / "l3_tier2.json").write_text(dumps_strict_json(result, indent=2), encoding="utf-8")
    return result
