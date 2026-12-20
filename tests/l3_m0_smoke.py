"""Milestone 0 (M0) 6-Gate Blackwell GPU & Zero-Compile Smoke Test.

Verifies every single runtime assumption of Route B v2 before Milestone 1 coding:
  Gate 1: PyTorch cu130 + Blackwell sm_120 real BF16 matmul & conv2d + NVML telemetry
  Gate 2: CPU onnxruntime + mispeech/ced-mini/model.onnx (0 VRAM, zero torchaudio)
  Gate 3: google/siglip2-base-patch16-naflex (BF16 + SDPA, 256 & 512 patches, CN/EN text)
  Gate 4: HF transformers Sam2VideoModel (facebook/sam2.1-hiera-tiny, BF16, CPU offload)
  Gate 5: CoTracker3 Online (cotracker3_online, 16-frame 288x512 chunk, BF16)
  Gate 6: YOLOE (yoloe-11s-seg.pt) get_text_pe + CUDA forward (no TorchScript/auto-pip crash)
          + SEA-RAFT-S HuggingFace checkpoint reachability check.

Run inside `.venv-l3`:
  python tests/l3_m0_smoke.py [--gates 1,2,3,4,5,6]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from l3.config import apply_l3_cache_env  # noqa: E402
from l3.model_host import ModelHost  # noqa: E402


def _gate_1_blackwell_cuda(host: ModelHost) -> dict[str, Any]:
    import torch

    cap = torch.cuda.get_device_capability(0)
    arches = torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else []
    assert torch.cuda.is_available(), "CUDA not available"
    assert cap == (12, 0), f"Expected Blackwell (12, 0), got {cap}"
    assert any("120" in a for a in arches), f"sm_120 missing from arch_list: {arches}"

    host.ensure_cuda_guard()
    t0 = time.perf_counter()
    with torch.inference_mode():
        a = torch.randn((1024, 1024), device="cuda", dtype=torch.bfloat16)
        b = torch.randn((1024, 1024), device="cuda", dtype=torch.bfloat16)
        c = a @ b
        x = torch.randn((2, 32, 128, 128), device="cuda", dtype=torch.bfloat16)
        conv = torch.nn.Conv2d(32, 64, kernel_size=3, padding=1).to("cuda", dtype=torch.bfloat16)
        y = conv(x)
        # Verify torchvision CUDA NMS op directly (guards against accidental CPU-only torchvision wheel)
        import torchvision

        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]], device="cuda", dtype=torch.float32)
        scores = torch.tensor([0.9, 0.7], device="cuda", dtype=torch.float32)
        keep = torchvision.ops.nms(boxes, scores, 0.5)
        assert keep.is_cuda and len(keep) == 1, f"Unexpected CUDA NMS output: {keep}"
        torch.cuda.synchronize()
        assert torch.isfinite(c).all() and torch.isfinite(y).all(), "Non-finite BF16 output"
        del a, b, c, x, conv, y, boxes, scores, keep
    elapsed = time.perf_counter() - t0
    snap = host.snapshot_memory()
    host.unload()
    assert snap.available, "NVML (pynvml) unavailable"
    return {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0),
        "compute_capability": list(cap),
        "has_sm_120": True,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "nvml_total_mb": round(snap.total_mb, 1),
        "nvml_free_mb": round(snap.device_free_mb, 1),
        "nvml_proc_mb": round(snap.process_used_mb, 1),
        "elapsed_sec": round(elapsed, 3),
    }


def _gate_2_ced_mini_onnx(host: ModelHost) -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    t0 = time.perf_counter()
    model_path = hf_hub_download("mispeech/ced-mini", "model.onnx")
    cfg_path = hf_hub_download("mispeech/ced-mini", "config.json")
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))

    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    in_meta = [(i.name, i.shape, i.type) for i in sess.get_inputs()]
    out_meta = [(o.name, o.shape, o.type) for o in sess.get_outputs()]
    in_name = sess.get_inputs()[0].name
    in_shape = sess.get_inputs()[0].shape

    # Handle either raw waveform [B, T] or mel [B, 64, T]
    if len(in_shape) == 2:
        wav = np.zeros((1, 32000), dtype=np.float32)  # 2.0s @ 16kHz
        out = sess.run(None, {in_name: wav})[0]
    else:
        mel = np.zeros((1, 64, 200), dtype=np.float32)
        out = sess.run(None, {in_name: mel})[0]

    out_min, out_max = float(np.min(out)), float(np.max(out))
    is_prob = (out_min >= -1e-4) and (out_max <= 1.0 + 1e-4)
    elapsed = time.perf_counter() - t0
    return {
        "ort_providers": sess.get_providers(),
        "inputs": in_meta,
        "outputs": out_meta,
        "output_shape": list(out.shape),
        "output_range": [round(out_min, 4), round(out_max, 4)],
        "appears_already_sigmoid": is_prob,
        "num_labels": len(cfg.get("id2label") or {}),
        "elapsed_sec": round(elapsed, 3),
    }


def _gate_3_siglip2_naflex(host: ModelHost) -> dict[str, Any]:
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    model_id = "google/siglip2-base-patch16-naflex"

    def _load() -> dict[str, Any]:
        proc = AutoProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to("cuda").eval()
        return {"model": model, "processor": proc}

    img = Image.fromarray(np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8))
    texts = ["red error dialog box", "红色报错弹窗", "person waving hand"]

    with host.stage("m0_siglip2_naflex", model_id, _load, on_gpu=True, unload_after=True) as (bundle, rep):
        model = bundle["model"]
        proc = bundle["processor"]
        with torch.inference_mode():
            # Tier-1 256 patches (native 16:9 ~ 336x192)
            v256 = proc(images=[img, img], return_tensors="pt", max_num_patches=256)
            v256 = {k: v.to("cuda") for k, v in v256.items()}
            if "pixel_values" in v256:
                v256["pixel_values"] = v256["pixel_values"].to(torch.bfloat16)
            f256 = model.get_image_features(**v256)
            if not isinstance(f256, torch.Tensor):
                f256 = getattr(f256, "pooler_output", f256[0])

            # Tier-2 512 patches (native 16:9 ~ 480x272)
            v512 = proc(images=[img], return_tensors="pt", max_num_patches=512)
            v512 = {k: v.to("cuda") for k, v in v512.items()}
            if "pixel_values" in v512:
                v512["pixel_values"] = v512["pixel_values"].to(torch.bfloat16)
            f512 = model.get_image_features(**v512)
            if not isinstance(f512, torch.Tensor):
                f512 = getattr(f512, "pooler_output", f512[0])

            t_in = proc(
                text=[t.lower() for t in texts],
                padding="max_length",
                max_length=64,
                truncation=True,
                return_tensors="pt",
            )
            t_in = {k: v.to("cuda") for k, v in t_in.items()}
            tf = model.get_text_features(**t_in)
            if not isinstance(tf, torch.Tensor):
                tf = getattr(tf, "pooler_output", tf[0])

            assert torch.isfinite(f256).all() and torch.isfinite(f512).all() and torch.isfinite(tf).all()
            logit_scale = float(model.logit_scale.detach().float().cpu().item())
            logit_bias = float(model.logit_bias.detach().float().cpu().item())
            spatial_256 = v256["spatial_shapes"].detach().cpu().tolist() if "spatial_shapes" in v256 else None
            spatial_512 = v512["spatial_shapes"].detach().cpu().tolist() if "spatial_shapes" in v512 else None

            rep.extra.update(
                {
                    "emb_dim": int(f256.shape[-1]),
                    "spatial_shapes_256": spatial_256,
                    "spatial_shapes_512": spatial_512,
                    "logit_scale": round(logit_scale, 4),
                    "logit_bias": round(logit_bias, 4),
                }
            )
    return rep.to_dict()


def _gate_4_sam2_video(host: ModelHost) -> dict[str, Any]:
    import numpy as np
    import torch
    from PIL import Image
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    model_id = "facebook/sam2.1-hiera-tiny"

    def _load() -> dict[str, Any]:
        proc = Sam2VideoProcessor.from_pretrained(model_id)
        model = Sam2VideoModel.from_pretrained(model_id, dtype=torch.bfloat16).to("cuda").eval()
        return {"model": model, "processor": proc}

    frames = []
    for i in range(4):
        arr = np.full((360, 640, 3), 30, dtype=np.uint8)
        x0 = 100 + i * 35
        arr[120:220, x0 : x0 + 90] = (220, 80, 40)
        frames.append(Image.fromarray(arr))

    with host.stage("m0_sam2_video", model_id, _load, on_gpu=True, unload_after=True) as (bundle, rep):
        model = bundle["model"]
        proc = bundle["processor"]
        with torch.inference_mode():
            session = proc.init_video_session(
                video=frames,
                inference_device="cuda",
                processing_device="cpu",
                video_storage_device="cpu",
                inference_state_device="cpu",
                max_vision_features_cache_size=1,
                dtype=torch.bfloat16,
            )
            proc.add_inputs_to_inference_session(
                inference_session=session,
                frame_idx=0,
                obj_ids=1,
                input_boxes=[[[100.0, 120.0, 190.0, 220.0]]],
            )
            _ = model(inference_session=session, frame_idx=0)
            propagated = 0
            mask_areas: list[int] = []
            for out in model.propagate_in_video_iterator(session):
                masks = proc.post_process_masks(
                    [out.pred_masks],
                    original_sizes=[[session.video_height, session.video_width]],
                    binarize=True,
                )[0]
                mask_areas.append(int(masks.sum().item()))
                propagated += 1
            assert propagated == 4, f"Expected 4 frames propagated, got {propagated}"
            rep.extra.update({"frames_propagated": propagated, "mask_areas": mask_areas})
    return rep.to_dict()


def _gate_5_cotracker3_online(host: ModelHost) -> dict[str, Any]:
    import torch

    def _load() -> Any:
        # Prefer direct package import (avoids repeated git hub fetch), fallback to torch.hub
        try:
            from cotracker.predictor import CoTrackerOnlinePredictor  # type: ignore[import-not-found]
            from huggingface_hub import hf_hub_download

            ckpt = hf_hub_download("facebook/cotracker3", "scaled_online.pth")
            model = CoTrackerOnlinePredictor(checkpoint=ckpt)
        except Exception:
            model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_online")
        return model.to("cuda").eval()

    with host.stage("m0_cotracker3_online", "cotracker3_online", _load, on_gpu=True, unload_after=True) as (model, rep):
        step = int(getattr(model, "step", 8))
        win = step * 2
        video = torch.randint(0, 255, (1, win, 3, 288, 512), dtype=torch.uint8).float()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            chunk = video.to("cuda")
            model(video_chunk=chunk, is_first_step=True, grid_size=12)
            pred_tracks, pred_vis = model(video_chunk=chunk, is_first_step=False, grid_size=12)
            assert pred_tracks is not None and pred_vis is not None
            assert torch.isfinite(pred_tracks).all(), "Non-finite tracks"
            rep.extra.update(
                {
                    "step": step,
                    "tracks_shape": list(pred_tracks.shape),
                    "vis_shape": list(pred_vis.shape),
                }
            )
    return rep.to_dict()


def _gate_6_yoloe_and_searaft(host: ModelHost) -> dict[str, Any]:
    import numpy as np
    import torch
    from huggingface_hub import HfApi
    from ultralytics import YOLOE  # type: ignore[import-not-found]

    paths = apply_l3_cache_env()
    weights_path = paths.weights_dir / "yoloe-11s-seg.pt"

    def _load() -> Any:
        # Ensure ultralytics downloads weights under D:\video-l3-data\weights
        import os

        old_cwd = os.getcwd()
        os.chdir(str(paths.weights_dir))
        try:
            m = YOLOE(str(weights_path))
            return m
        finally:
            os.chdir(old_cwd)

    with host.stage("m0_yoloe", "yoloe-11s-seg.pt", _load, on_gpu=True, unload_after=True) as (model, rep):
        import os

        old_cwd = os.getcwd()
        os.chdir(str(paths.weights_dir))
        try:
            names = ["person", "cup", "monitor"]
            pe = model.get_text_pe(names)
            model.set_classes(names, pe)
            img = np.random.randint(0, 255, (384, 640, 3), dtype=np.uint8)
            preds = model.predict(img, device=0, half=True, verbose=False)
            assert len(preds) == 1
        finally:
            os.chdir(old_cwd)

        # Also check SEA-RAFT-S HF repo metadata reachability (no large clone needed yet)
        api = HfApi()
        searaft_files = api.list_repo_files("MemorySlices/Tartan-C-T-TSKH-spring540x960-S")
        rep.extra.update(
            {
                "text_pe_shape": list(pe.shape) if hasattr(pe, "shape") else str(type(pe)),
                "mobileclip_cached": (paths.weights_dir / "mobileclip_blt.ts").exists(),
                "searaft_hf_files": searaft_files[:6],
            }
        )
    return rep.to_dict()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    paths = apply_l3_cache_env()

    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", default="1,2,3,4,5,6")
    ap.add_argument("--out", default=str(paths.root / "m0_smoke_report.json"))
    args = ap.parse_args()
    selected = {int(x.strip()) for x in args.gates.split(",") if x.strip()}

    gate_fns = {
        1: ("blackwell_sm120_cuda", _gate_1_blackwell_cuda),
        2: ("ced_mini_cpu_onnx", _gate_2_ced_mini_onnx),
        3: ("siglip2_naflex_bf16", _gate_3_siglip2_naflex),
        4: ("sam2_1_tiny_cpu_offload", _gate_4_sam2_video),
        5: ("cotracker3_online_bf16", _gate_5_cotracker3_online),
        6: ("yoloe_and_searaft_check", _gate_6_yoloe_and_searaft),
    }

    host = ModelHost(memory_fraction=0.55, keep_cpu_cache=False)
    results: dict[str, Any] = {"python": sys.version, "l3_data_dir": str(paths.root), "gates": {}}
    all_ok = True

    for gid, (gname, fn) in gate_fns.items():
        if gid not in selected:
            continue
        print(f"\n=== [Gate {gid}] {gname} ===", flush=True)
        try:
            info = fn(host)
            results["gates"][str(gid)] = {"name": gname, "status": "PASS", "details": info}
            print(f"PASS: {json.dumps(info, ensure_ascii=False)}", flush=True)
        except Exception as exc:
            all_ok = False
            tb = traceback.format_exc()
            results["gates"][str(gid)] = {"name": gname, "status": "FAIL", "error": str(exc), "traceback": tb}
            print(f"FAIL: {exc}\n{tb}", flush=True)
            host.unload(drop_cpu_cache=True)

    results["all_passed"] = all_ok
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nM0 Summary: all_passed={all_ok} -> {out_path}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
