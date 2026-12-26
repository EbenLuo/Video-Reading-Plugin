"""Cross-process L3 GPU Worker (Python 3.12 + PyTorch CUDA 13.0) for Plan-1 Dual-Env Architecture.

Runs strictly in the isolated Python 3.12 `.venv-l3` environment and communicates with the
lightweight Python 3.13 MCP host over pure NDJSON lines on stdout (while redirecting all library
stdout chatter from ultralytics/tqdm/transformers to stderr so the RPC stream is never corrupted).

Usage:
  python -m l3.worker --stdio [--idle-timeout 300]
  python server/l3/worker.py --stdio [--idle-timeout 300]
  python server/l3/worker.py --oneshot health
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

_PROTO_FD: int = 1


def _redirect_stdout_to_stderr() -> None:
    """Duplicates real protocol stdout FD BEFORE redirecting fd 1 -> fd 2 (CLI entrypoint only)."""
    global _PROTO_FD
    try:
        sys.stdout.flush()
    except Exception:
        pass
    _PROTO_FD = os.dup(1)
    try:
        os.dup2(2, 1)
    except OSError:
        pass
    if sys.platform == "win32":
        try:
            import msvcrt

            msvcrt.setmode(0, os.O_BINARY)
            msvcrt.setmode(_PROTO_FD, os.O_BINARY)
        except OSError:
            pass
    sys.stdout = sys.stderr


# Ensure `server/` is on sys.path whether invoked as script or module
_SERVER_DIR = Path(__file__).resolve().parent.parent
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))

from l3.config import apply_l3_cache_env, get_l3_paths  # noqa: E402
from l3.json_utils import sanitize_json as _sanitize_json  # noqa: E402
from l3.model_host import ModelHost, get_model_host  # noqa: E402


def _write_proto(payload: dict[str, Any]) -> bool:
    try:
        raw = (json.dumps(_sanitize_json(payload), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    except Exception as exc:
        fallback = {
            "id": payload.get("id") if isinstance(payload, dict) else None,
            "ok": False,
            "error": f"Worker JSON serialization error: {exc}",
        }
        raw = (json.dumps(fallback, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    view = memoryview(raw)
    written = 0
    try:
        while written < len(raw):
            n = os.write(_PROTO_FD, view[written:])
            if n <= 0:
                return False
            written += n
        return True
    except OSError:
        return False


def _cmd_health(params: dict[str, Any], host: ModelHost) -> dict[str, Any]:
    paths = apply_l3_cache_env(create_dirs=False)
    cuda_ok = False
    device_name = ""
    cap: list[int] = []
    torch_ver = ""
    cuda_ver = ""
    try:
        import torch

        torch_ver = str(torch.__version__)
        cuda_ver = str(torch.version.cuda or "")
        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            device_name = str(torch.cuda.get_device_name(0))
            cap = list(torch.cuda.get_device_capability(0))
    except Exception:
        pass

    mp_ok = False
    try:
        from mediapipe.tasks.python.vision import HandLandmarker  # noqa: F401

        mp_ok = True
    except Exception:
        pass

    try:
        from l3.config import DEFAULT_DEPTH_MODEL_ID, is_depth_model_cached, resolve_hf_hub_dir  # noqa: F401
    except ImportError:
        from l3.depth_estimator import DEFAULT_DEPTH_MODEL_ID, is_depth_model_cached  # noqa: F401

        def resolve_hf_hub_dir(
            hf_home: str | Path | None = None,
            *,
            create_dirs: bool = False,
        ) -> Path:
            p_cfg = apply_l3_cache_env(create_dirs=create_dirs)
            if hf_home is not None:
                hub = Path(hf_home).expanduser() / "hub"
            else:
                env_hub = os.environ.get("HUGGINGFACE_HUB_CACHE", "").strip()
                if env_hub:
                    hub = Path(env_hub).expanduser()
                else:
                    env_home = os.environ.get("HF_HOME", "").strip()
                    hub = (Path(env_home).expanduser() if env_home else p_cfg.hf_cache) / "hub"
            if create_dirs:
                hub.mkdir(parents=True, exist_ok=True)
            return hub

    from l3.weights_fetch import V24_WEIGHT_MIN_BYTES

    def _weight_ok(fname: str, min_b: int) -> bool:
        p = paths.weights_dir / fname
        try:
            return p.is_file() and p.stat().st_size >= min_b
        except OSError:
            return False

    snap = host.snapshot_memory()
    hf_hub = resolve_hf_hub_dir(create_dirs=False)
    torch_home_eff = Path(os.environ.get("TORCH_HOME") or str(paths.torch_cache))
    torch_ckpts = torch_home_eff / "hub" / "checkpoints"
    cached_models = {
        "siglip2_naflex": any(hf_hub.glob("models--google--siglip2-base-patch16-naflex*")) if hf_hub.exists() else False,
        "ced_mini_onnx": any(hf_hub.glob("models--mispeech--ced-mini*")) if hf_hub.exists() else False,
        "sam2_1_tiny": any(hf_hub.glob("models--facebook--sam2.1-hiera-tiny*")) if hf_hub.exists() else False,
        "cotracker3_online": any(hf_hub.glob("models--facebook--cotracker3*")) if hf_hub.exists() else False,
        "depth_anything_v2_small": is_depth_model_cached(hf_home=None),
        "yoloe_11s_seg": _weight_ok("yoloe-11s-seg.pt", 1_000_000),
        "yoloe_26s_seg_pf": _weight_ok("yoloe-26s-seg-pf.pt", V24_WEIGHT_MIN_BYTES["yoloe-26s-seg-pf.pt"]),
        "yolo26n_pose": _weight_ok("yolo26n-pose.pt", V24_WEIGHT_MIN_BYTES["yolo26n-pose.pt"]),
        "hand_landmarker_task": _weight_ok("hand_landmarker.task", V24_WEIGHT_MIN_BYTES["hand_landmarker.task"]),
        "mediapipe": mp_ok,
        "raft_small": any(torch_ckpts.glob("raft_small*.pth")) if torch_ckpts.exists() else False,
    }
    return {
        "python": sys.version.split()[0],
        "python_exe": sys.executable,
        "torch_version": torch_ver,
        "cuda_version": cuda_ver,
        "cuda_available": cuda_ok,
        "device_name": device_name,
        "compute_capability": cap,
        "nvml_available": snap.available,
        "vram_total_mb": round(snap.total_mb, 1),
        "vram_free_mb": round(snap.device_free_mb, 1),
        "l3_data_dir": str(paths.root),
        "cached_models": cached_models,
        "pid": os.getpid(),
    }


def _cmd_tier1_index(params: dict[str, Any], host: ModelHost) -> dict[str, Any]:
    from l3.tier1_pipeline import run_tier1_index

    video_path = str(params["video_path"])
    out_dir = str(params["out_dir"])
    return run_tier1_index(
        video_path,
        out_dir,
        audio_path=params.get("audio_path") or None,
        speech_cues=params.get("speech_cues") or None,
        camera_fps=float(params.get("camera_fps", 2.0)),
        semantic_fps=float(params.get("semantic_fps", 1.0)),
        max_num_patches=int(params.get("max_num_patches", 256)),
        siglip_batch_size=int(params.get("siglip_batch_size", 32)),
        run_siglip=bool(params.get("run_siglip", True)),
        run_audio=bool(params.get("run_audio", True)),
        host=host,
        start_sec=float(params.get("start_sec", 0.0)),
        end_sec=float(params["end_sec"]) if params.get("end_sec") is not None else None,
    )


def _load_json_dict_safe(raw_path: Any) -> dict[str, Any] | None:
    if not raw_path:
        return None
    s = str(raw_path).strip()
    if not s:
        return None
    try:
        p = Path(s)
        if not p.is_file():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _cmd_semantic_search(params: dict[str, Any], host: ModelHost) -> dict[str, Any]:
    from l3.active_foveation import query_l3_action_candidates
    from l3.audio_events import AcousticEvent, AudioAnalysisResult, search_audio_events
    from l3.semantic_index import (
        SigLIP2SemanticIndex,
        TimeWindowCandidate,
        encode_siglip2_texts,
        rrf_fuse_candidates,
    )
    import numpy as np

    top_k = max(1, int(params.get("top_k", 10)))
    visual_query = str(params.get("visual_query") or "").strip()
    audio_query = str(params.get("audio_query") or "").strip()
    action_query = str(params.get("action_query") or "").strip()
    event_type = str(params.get("event_type") or "").strip()
    modality_lists: dict[str, list[TimeWindowCandidate]] = {}

    visual_hits_out: list[dict[str, Any]] = []
    sem_npz = params.get("semantic_npz_path")
    if visual_query and sem_npz and Path(str(sem_npz)).is_file():
        idx = SigLIP2SemanticIndex.load_npz(str(sem_npz))
        q_emb = encode_siglip2_texts([visual_query], host=host, unload_after=True)[0]
        v_hits = idx.search_with_text_embedding(
            q_emb,
            visual_query,
            top_k=top_k,
            nms_sec=float(params.get("nms_sec", 4.0)),
            min_floor_prob=float(params["min_floor_prob"]) if params.get("min_floor_prob") is not None else None,
        )
        modality_lists["visual_semantic"] = v_hits
        visual_hits_out = [h.to_dict() for h in v_hits]

    tier1_json = params.get("tier1_json_path")
    t1_data: dict[str, Any] | None = None
    if audio_query or action_query or event_type or visual_query:
        t1_data = _load_json_dict_safe(tier1_json)

    audio_hits_out: list[dict[str, Any]] = []
    if audio_query and t1_data is not None:
        a_sum = t1_data.get("audio_summary") or {}
        evs = [
            AcousticEvent(
                group=str(e.get("group", "")),
                label_zh=str(e.get("label_zh", "")),
                top_label=str(e.get("top_label", "")),
                start_sec=float(e.get("start_sec", 0.0)),
                end_sec=float(e.get("end_sec", 0.0)),
                peak_sec=float(e.get("peak_sec", 0.0)),
                peak_prob=float(e.get("peak_prob", 0.0)),
                source=str(e.get("source", "ced_mini_onnx")),
            )
            for e in (a_sum.get("events") or [])
            if isinstance(e, dict)
        ]
        empty = np.zeros((0,), dtype=np.float32)
        ares = AudioAnalysisResult(
            duration_sec=float(a_sum.get("duration_sec", 0.0)),
            events=evs,
            onset_peaks=a_sum.get("onset_peaks") or [],
            non_speech_active_spans=a_sum.get("non_speech_active_spans") or [],
            prosody_emphasis=a_sum.get("prosody_emphasis") or [],
            rms_times=empty,
            rms_db=empty,
            flux_times=empty,
            flux_z=empty,
            elapsed_sec=0.0,
        )
        a_hits = search_audio_events(ares, audio_query, top_k=top_k)
        modality_lists["audio_event"] = a_hits
        audio_hits_out = [h.to_dict() for h in a_hits]

    action_hits_out: list[dict[str, Any]] = []
    eff_action_q = (action_query or visual_query or audio_query or "").strip()
    if eff_action_q or event_type:
        raw_ae_path = str(params.get("action_events_json_path") or "").strip()
        if raw_ae_path:
            action_events_data = _load_json_dict_safe(raw_ae_path)
        elif tier1_json:
            sib_ae = Path(str(tier1_json)).parent / "l3_action_events.json"
            action_events_data = _load_json_dict_safe(sib_ae)
        else:
            action_events_data = None

        action_cands = query_l3_action_candidates(
            action_events_data=action_events_data,
            tier1_data=t1_data,
            query=eff_action_q,
            event_type=event_type,
            top_k=top_k,
        )
        if action_cands:
            modality_lists["l3_action"] = action_cands
            action_hits_out = [c.to_dict() for c in action_cands]

    # Optional external Route A OCR / transcript candidates for cross-modal RRF fusion
    for mod_key in ("ocr", "transcript"):
        ext_list = params.get(f"{mod_key}_candidates") or []
        if ext_list:
            cands = [
                TimeWindowCandidate(
                    start_sec=float(c.get("start_sec", 0.0)),
                    end_sec=float(c.get("end_sec", 0.0)),
                    anchor_t=float(c.get("anchor_t", 0.0)),
                    modality=mod_key,
                    rank=max(1, int(c.get("rank", i))),
                    raw_score=float(c.get("raw_score", c.get("score", 1.0))),
                    calibrated_conf=float(c.get("calibrated_conf", 0.85)),
                    evidence=str(c.get("evidence", "")),
                    bbox=c.get("bbox"),
                )
                for i, c in enumerate(ext_list, start=1)
            ]
            modality_lists[mod_key] = cands

    rrf_weights = {
        "visual_semantic": 1.0,
        "ocr": 1.30,
        "transcript": 1.0,
        "audio_event": 0.80,
        "l3_action": 1.15,
    }
    fused = (
        rrf_fuse_candidates(modality_lists, modality_weights=rrf_weights, top_k=top_k)
        if modality_lists
        else []
    )
    return {
        "visual_hits": visual_hits_out,
        "audio_hits": audio_hits_out,
        "action_hits": action_hits_out,
        "fused_hits": fused,
    }


def _cmd_tier2_analyze(params: dict[str, Any], host: ModelHost) -> dict[str, Any]:
    from l3.tier2_pipeline import run_tier2_window_analysis

    return run_tier2_window_analysis(
        str(params["video_path"]),
        str(params["out_dir"]),
        float(params["start_sec"]),
        float(params["end_sec"]),
        audio_source=params.get("audio_path") or None,
        entity_prompts=params.get("entity_prompts"),
        analysis_fps=float(params.get("analysis_fps", 4.0)),
        max_analysis_frames=int(params.get("max_analysis_frames", 48)),
        run_flow=bool(params.get("run_flow", True)),
        run_entities=bool(params.get("run_entities", True)),
        run_cotracker=bool(params.get("run_cotracker", True)),
        export_bundle=bool(params.get("export_bundle", True)),
        host_profile=str(params.get("host_profile", "auto")),
        include_slowmo=bool(params.get("include_slowmo", False)),
        slowmo_factor=float(params.get("slowmo_factor", 0.25)),
        use_gpu=bool(params.get("use_gpu", True)),
        audio_events=params.get("audio_events"),
        semantic_hits=params.get("semantic_hits"),
        transcript_excerpt=params.get("transcript_excerpt"),
        host=host,
    )


def _cmd_export_clip_bundle(params: dict[str, Any], host: ModelHost) -> dict[str, Any]:
    from l3.clip_bundle import export_clip_bundle

    res = export_clip_bundle(
        str(params["video_path"]),
        str(params["bundle_dir"]),
        float(params["start_sec"]),
        float(params["end_sec"]),
        audio_source=params.get("audio_path") or None,
        host_profile=str(params.get("host_profile", "auto")),
        include_slowmo=bool(params.get("include_slowmo", False)),
        slowmo_factor=float(params.get("slowmo_factor", 0.25)),
        camera_summary=params.get("camera_summary"),
        audio_events=params.get("audio_events"),
        semantic_hits=params.get("semantic_hits"),
        entities=params.get("entities"),
        entities_meta=params.get("entities_meta"),
        tracks_summary=params.get("tracks_summary"),
        transcript_excerpt=params.get("transcript_excerpt"),
        max_height=int(params.get("max_height", 720)),
    )
    return res.to_dict()


def _cmd_unload(params: dict[str, Any], host: ModelHost) -> dict[str, Any]:
    drop_cpu = bool(params.get("drop_cpu_cache", False))
    host.unload(drop_cpu_cache=drop_cpu)
    snap = host.snapshot_memory()
    return {
        "unloaded": True,
        "dropped_cpu_cache": drop_cpu,
        "cpu_cached_models": list(host._cpu_cache.keys()),
        "vram_free_mb": round(snap.device_free_mb, 1),
        "torch_reserved_mb": round(snap.torch_reserved_mb, 1),
    }


_DISPATCH = {
    "health": _cmd_health,
    "tier1_index": _cmd_tier1_index,
    "semantic_search": _cmd_semantic_search,
    "tier2_analyze": _cmd_tier2_analyze,
    "export_clip_bundle": _cmd_export_clip_bundle,
    "unload": _cmd_unload,
}


def dispatch_request(req: Any, host: ModelHost) -> tuple[dict[str, Any], bool]:
    if not isinstance(req, dict):
        return {"id": None, "ok": False, "error": f"Request must be a JSON object, got {type(req).__name__}"}, False
    req_id = req.get("id")
    method = str(req.get("method") or "").strip()
    raw_params = req.get("params")
    if raw_params is None:
        params: dict[str, Any] = {}
    elif isinstance(raw_params, dict):
        params = raw_params
    else:
        return {"id": req_id, "ok": False, "error": f"Request params must be a JSON object, got {type(raw_params).__name__}"}, False
    if method == "shutdown":
        host.unload(drop_cpu_cache=True)
        return {"id": req_id, "ok": True, "result": {"shutdown": True}}, True
    fn = _DISPATCH.get(method)
    if fn is None:
        return {"id": req_id, "ok": False, "error": f"Unknown L3 worker method: {method!r}"}, False
    err_resp: dict[str, Any] | None = None
    try:
        t0 = time.perf_counter()
        res = fn(params, host)
        return {
            "id": req_id,
            "ok": True,
            "result": res,
            "worker_elapsed_sec": round(time.perf_counter() - t0, 3),
        }, False
    except Exception as exc:
        tb = traceback.format_exc()
        sys.stderr.write(f"[l3-worker] error in {method}: {tb}\n")
        sys.stderr.flush()
        err_resp = {
            "id": req_id,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }

    # Flush CUDA allocator AFTER exiting `except:` so crashed traceback frames release all GPU tensors!
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return err_resp, False


def _run_stdio_loop(idle_timeout: float) -> int:
    """Main-thread blocking binary NDJSON loop (zero background os.read thread -> zero Windows CUDA DLL deadlock)."""
    host = get_model_host()
    buf = bytearray()
    idle_lock = threading.Lock()
    idle_armed = False

    try:
        while True:
            # Optional idle watchdog timer ONLY active while waiting between requests,
            # synchronized via idle_lock so it can never race with an arriving request.
            idle_timer: threading.Timer | None = None
            if idle_timeout > 0 and b"\n" not in buf:
                with idle_lock:
                    idle_armed = True

                def _on_idle() -> None:
                    with idle_lock:
                        if not idle_armed:
                            return
                        try:
                            host.unload(drop_cpu_cache=True)
                        finally:
                            os._exit(0)

                idle_timer = threading.Timer(float(idle_timeout), _on_idle)
                idle_timer.daemon = True
                idle_timer.start()

            read_err = False
            try:
                while b"\n" not in buf:
                    try:
                        chunk = os.read(0, 4096)
                    except OSError:
                        read_err = True
                        break
                    if not chunk:
                        break
                    buf.extend(chunk)
            finally:
                with idle_lock:
                    idle_armed = False
                if idle_timer is not None:
                    idle_timer.cancel()

            if read_err or not buf:
                return 0

            nl = buf.find(b"\n")
            if nl >= 0:
                raw_b = bytes(buf[: nl + 1])
                del buf[: nl + 1]
            else:
                raw_b = bytes(buf)
                buf.clear()

            raw = raw_b.lstrip(b"\xef\xbb\xbf").decode("utf-8", errors="replace").strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
            except json.JSONDecodeError as exc:
                if not _write_proto({"id": None, "ok": False, "error": f"Invalid JSON request: {exc}"}):
                    return 0
                continue
            resp, should_stop = dispatch_request(req, host)
            if not _write_proto(resp):
                return 0
            if should_stop:
                return 0
    finally:
        try:
            from l3.hoi_detector import close_mediapipe_landmarkers

            close_mediapipe_landmarkers()
        except Exception:
            pass
        try:
            host.unload(drop_cpu_cache=True)
        except Exception:
            pass


def main() -> int:
    _redirect_stdout_to_stderr()
    ap = argparse.ArgumentParser(description="Video-Reading-Plugin L3 GPU Worker (Python 3.12)")
    ap.add_argument("--stdio", action="store_true", help="Run persistent NDJSON RPC worker over stdin/stdout")
    ap.add_argument("--idle-timeout", type=float, default=300.0, help="Idle auto-exit seconds in --stdio mode")
    ap.add_argument("--oneshot", default="", help="Execute a single RPC method and exit")
    ap.add_argument("--params-json", default="{}", help="JSON object string or path to JSON file for --oneshot")
    args = ap.parse_args()

    if args.stdio:
        return _run_stdio_loop(args.idle_timeout)

    if args.oneshot:
        raw_p = args.params_json.strip()
        if raw_p and Path(raw_p).is_file():
            params = json.loads(Path(raw_p).read_text(encoding="utf-8"))
        else:
            params = json.loads(raw_p or "{}")
        host = get_model_host()
        try:
            resp, _ = dispatch_request({"id": "oneshot", "method": args.oneshot, "params": params}, host)
            _write_proto(resp)
            return 0 if resp.get("ok") else 1
        finally:
            try:
                from l3.hoi_detector import close_mediapipe_landmarkers

                close_mediapipe_landmarkers()
            except Exception:
                pass
            try:
                host.unload(drop_cpu_cache=True)
            except Exception:
                pass

    ap.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
