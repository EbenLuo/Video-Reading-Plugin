"""Pillar 3: Native-aspect-ratio SigLIP 2 Base-NaFlex visual semantic indexing & RRF fusion.

Key design guarantees (from Route B feasibility audit):
- Single checkpoint `google/siglip2-base-patch16-naflex` in Blackwell-native `bfloat16` + SDPA:
  Tier-1 uses `max_num_patches=256` (~336x192 for 16:9, 1.6% aspect error, ~1.2-1.8 GB VRAM),
  Tier-2 re-encoding uses `max_num_patches=512` (~480x272, <=2.2 GB VRAM).
- Mandatory SigLIP 2 text normalization: `text.lower()`, `padding="max_length"`, `max_length=64`.
- Persists `logit_scale` & `logit_bias` in `l3_semantic.npz` for calibrated sigmoid gating +
  within-video z-score + temporal NMS before RRF (preventing absent queries from injecting noise).
- Computes image-image semantic novelty via per-video robust MAD z-score (handling anisotropy).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config import apply_l3_cache_env
from .model_host import ModelHost, get_model_host

DEFAULT_SIGLIP2_MODEL_ID = "google/siglip2-base-patch16-naflex"


@dataclass
class TimeWindowCandidate:
    start_sec: float
    end_sec: float
    anchor_t: float
    modality: str
    rank: int
    raw_score: float
    calibrated_conf: float
    evidence: str
    bbox: list[float] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_sec": round(self.start_sec, 3),
            "end_sec": round(self.end_sec, 3),
            "anchor_t": round(self.anchor_t, 3),
            "modality": self.modality,
            "rank": self.rank,
            "raw_score": round(self.raw_score, 4),
            "calibrated_conf": round(self.calibrated_conf, 4),
            "evidence": self.evidence,
            "bbox": [round(x, 4) for x in self.bbox] if self.bbox else None,
            **self.extra,
        }


def _extract_feature_tensor(out: Any) -> Any:
    import torch

    if isinstance(out, torch.Tensor):
        return out
    for attr in ("pooler_output", "image_embeds", "text_embeds", "last_hidden_state"):
        val = getattr(out, attr, None)
        if isinstance(val, torch.Tensor):
            return val[:, 0] if val.ndim == 3 else val
    return out[0]


def _l2_normalize_np(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.maximum(norms, 1e-8)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def compute_semantic_novelty(frame_embs: np.ndarray) -> dict[str, np.ndarray]:
    """Computes robust per-video semantic novelty handling ViT conical anisotropy."""
    n = len(frame_embs)
    if n == 0:
        empty = np.zeros((0,), dtype=np.float32)
        return {"adj_dist": empty, "centered_adj_dist": empty, "novelty_z": empty, "novelty_norm": empty}
    if n == 1:
        z = np.zeros((1,), dtype=np.float32)
        return {"adj_dist": z, "centered_adj_dist": z, "novelty_z": z, "novelty_norm": z}

    embs = _l2_normalize_np(frame_embs.astype(np.float32))
    adj_cos = np.sum(embs[1:] * embs[:-1], axis=1)
    adj_dist = np.concatenate([[0.0], np.clip(1.0 - adj_cos, 0.0, 2.0)]).astype(np.float32)

    # Mean-center and renormalize to remove global video-theme cone
    mean_v = embs.mean(axis=0, keepdims=True)
    centered = _l2_normalize_np(embs - mean_v)
    c_cos = np.sum(centered[1:] * centered[:-1], axis=1)
    c_dist = np.concatenate([[0.0], np.clip(1.0 - c_cos, 0.0, 2.0)]).astype(np.float32)

    # Robust MAD z-score on non-first samples
    vals = c_dist[1:]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sigma = max(1.4826 * mad, float(np.std(vals)) * 0.25, 1e-4)
    novelty_z = ((c_dist - med) / sigma).astype(np.float32)
    novelty_z[0] = 0.0
    novelty_norm = np.clip((novelty_z + 1.0) / 5.0, 0.0, 1.0).astype(np.float32)
    return {
        "adj_dist": adj_dist,
        "centered_adj_dist": c_dist,
        "novelty_z": novelty_z,
        "novelty_norm": novelty_norm,
    }


class SigLIP2SemanticIndex:
    """In-memory / NPZ-persisted visual semantic index backed by SigLIP 2 Base-NaFlex."""

    def __init__(
        self,
        *,
        timestamps: np.ndarray,
        frame_embs: np.ndarray,
        logit_scale: float,
        logit_bias: float,
        model_id: str = DEFAULT_SIGLIP2_MODEL_ID,
        max_num_patches: int = 256,
        shot_ids: np.ndarray | None = None,
        region_timestamps: np.ndarray | None = None,
        region_embs: np.ndarray | None = None,
        region_boxes: np.ndarray | None = None,
    ) -> None:
        self.timestamps = np.asarray(timestamps, dtype=np.float32)
        self.frame_embs = np.asarray(frame_embs, dtype=np.float16)
        self.logit_scale = float(logit_scale)
        self.logit_bias = float(logit_bias)
        self.model_id = str(model_id)
        self.max_num_patches = int(max_num_patches)
        self.shot_ids = (
            np.asarray(shot_ids, dtype=np.int32)
            if shot_ids is not None
            else np.zeros((len(self.timestamps),), dtype=np.int32)
        )
        self.region_timestamps = (
            np.asarray(region_timestamps, dtype=np.float32)
            if region_timestamps is not None
            else np.zeros((0,), dtype=np.float32)
        )
        emb_dim = self.frame_embs.shape[1] if self.frame_embs.ndim == 2 else 768
        self.region_embs = (
            np.asarray(region_embs, dtype=np.float16)
            if region_embs is not None
            else np.zeros((0, emb_dim), dtype=np.float16)
        )
        self.region_boxes = (
            np.asarray(region_boxes, dtype=np.float32)
            if region_boxes is not None
            else np.zeros((0, 4), dtype=np.float32)
        )
        self.novelty = compute_semantic_novelty(self.frame_embs)

    def save_npz(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(p),
            timestamps=self.timestamps,
            frame_embs=self.frame_embs,
            logit_scale=np.array([self.logit_scale], dtype=np.float32),
            logit_bias=np.array([self.logit_bias], dtype=np.float32),
            model_id=np.array([self.model_id]),
            max_num_patches=np.array([self.max_num_patches], dtype=np.int32),
            shot_ids=self.shot_ids,
            region_timestamps=self.region_timestamps,
            region_embs=self.region_embs,
            region_boxes=self.region_boxes,
        )
        return p

    @classmethod
    def load_npz(cls, path: str | Path) -> SigLIP2SemanticIndex:
        d = np.load(str(path), allow_pickle=False)
        return cls(
            timestamps=d["timestamps"],
            frame_embs=d["frame_embs"],
            logit_scale=float(d["logit_scale"][0]),
            logit_bias=float(d["logit_bias"][0]),
            model_id=str(d["model_id"][0]),
            max_num_patches=int(d["max_num_patches"][0]),
            shot_ids=d["shot_ids"] if "shot_ids" in d else None,
            region_timestamps=d["region_timestamps"] if "region_timestamps" in d else None,
            region_embs=d["region_embs"] if "region_embs" in d else None,
            region_boxes=d["region_boxes"] if "region_boxes" in d else None,
        )

    def score_text_embedding(self, text_emb: np.ndarray) -> dict[str, np.ndarray]:
        """Returns calibrated sigmoid probabilities and within-video z-scores for all frames."""
        t_vec = _l2_normalize_np(np.asarray(text_emb, dtype=np.float32).reshape(1, -1))[0]
        f_mat = _l2_normalize_np(self.frame_embs.astype(np.float32))
        cos_sim = f_mat @ t_vec
        scale = math.exp(self.logit_scale)
        logits = scale * cos_sim + self.logit_bias
        probs = _sigmoid_np(logits)
        mu = float(np.mean(cos_sim)) if len(cos_sim) else 0.0
        sigma = float(np.std(cos_sim)) if len(cos_sim) else 1.0
        z_scores = (cos_sim - mu) / max(sigma, 1e-5)
        return {
            "cos_sim": cos_sim.astype(np.float32),
            "sigmoid_prob": probs.astype(np.float32),
            "z_score": z_scores.astype(np.float32),
        }

    def search_with_text_embedding(
        self,
        text_emb: np.ndarray,
        query_label: str,
        *,
        top_k: int = 10,
        nms_sec: float = 4.0,
        min_floor_prob: float = 0.003,
        min_sigmoid_prob: float = 0.015,
        min_z_score: float = 1.6,
        window_pad_sec: float = 2.0,
    ) -> list[TimeWindowCandidate]:
        """Performs gated, temporal-NMS visual search ready for RRF fusion."""
        if len(self.timestamps) == 0:
            return []
        scores = self.score_text_embedding(text_emb)
        cos_sim = scores["cos_sim"]
        probs = scores["sigmoid_prob"]
        z_scores = scores["z_score"]

        # Optional region boost: map best region score within +-1s onto frame index
        reg_best_box: dict[int, list[float]] = {}
        if len(self.region_embs) > 0:
            t_vec = _l2_normalize_np(np.asarray(text_emb, dtype=np.float32).reshape(1, -1))[0]
            r_mat = _l2_normalize_np(self.region_embs.astype(np.float32))
            r_cos = r_mat @ t_vec
            r_probs = _sigmoid_np(math.exp(self.logit_scale) * r_cos + self.logit_bias)
            for ri, rt in enumerate(self.region_timestamps):
                fi = int(np.argmin(np.abs(self.timestamps - rt)))
                if abs(float(self.timestamps[fi]) - float(rt)) <= 1.5 and r_probs[ri] > probs[fi]:
                    probs[fi] = r_probs[ri]
                    cos_sim[fi] = max(cos_sim[fi], r_cos[ri])
                    reg_best_box[fi] = [float(x) for x in self.region_boxes[ri]]

        order = np.argsort(-probs)
        selected_ts: list[float] = []
        selected_shots: set[int] = set()
        hits: list[TimeWindowCandidate] = []

        for idx in order:
            fi = int(idx)
            p = float(probs[fi])
            z = float(z_scores[fi])
            # Hard floor rejects absent concepts (p ~ 0.000) even when Gaussian tail has z > 2
            if p < min_floor_prob:
                continue
            if p < min_sigmoid_prob and z < min_z_score:
                continue
            t = float(self.timestamps[fi])
            if any(abs(t - st) < nms_sec for st in selected_ts):
                continue
            sid = int(self.shot_ids[fi]) if fi < len(self.shot_ids) else -1
            if sid >= 0 and sid in selected_shots and len(selected_ts) >= 2:
                # Allow at most 1 hit per shot once we have >=2 hits (prevents shot monopoly)
                continue
            selected_ts.append(t)
            if sid >= 0:
                selected_shots.add(sid)
            rank = len(hits) + 1
            conf = float(min(1.0, max(p, min(0.85, max(0.0, (z - 1.2) / 4.0)))))
            hits.append(
                TimeWindowCandidate(
                    start_sec=max(0.0, t - window_pad_sec),
                    end_sec=t + window_pad_sec,
                    anchor_t=t,
                    modality="visual_semantic",
                    rank=rank,
                    raw_score=float(cos_sim[fi]),
                    calibrated_conf=conf,
                    evidence=f"SigLIP2 '{query_label}' p={p:.3f} z={z:.2f} cos={cos_sim[fi]:.3f}",
                    bbox=reg_best_box.get(fi),
                    extra={"sigmoid_prob": round(p, 4), "z_score": round(z, 3), "shot_id": sid},
                )
            )
            if len(hits) >= top_k:
                break
        return hits


def _load_siglip2_bundle(model_id: str = DEFAULT_SIGLIP2_MODEL_ID, device: str = "cuda") -> dict[str, Any]:
    import torch
    from transformers import AutoModel, AutoProcessor

    paths = apply_l3_cache_env()
    cache_dir = str(paths.hf_cache / "hub")
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else (
        torch.float16 if (device == "cuda" and torch.cuda.is_available()) else torch.float32
    )
    attn_impl = "sdpa" if device == "cuda" else "eager"
    try:
        processor = AutoProcessor.from_pretrained(model_id, cache_dir=cache_dir, local_files_only=True)
        model = AutoModel.from_pretrained(
            model_id,
            cache_dir=cache_dir,
            local_files_only=True,
            dtype=dtype,
            attn_implementation=attn_impl,
        ).to(device).eval()
    except Exception:
        processor = AutoProcessor.from_pretrained(model_id, cache_dir=cache_dir)
        model = AutoModel.from_pretrained(
            model_id,
            cache_dir=cache_dir,
            dtype=dtype,
            attn_implementation=attn_impl,
        ).to(device).eval()
    return {"model": model, "processor": processor, "dtype": dtype, "device": device}


def build_siglip2_index(
    frames_rgb: list[np.ndarray],
    timestamps: list[float],
    *,
    shot_ids: list[int] | None = None,
    regions: list[tuple[float, np.ndarray, list[float]]] | None = None,
    model_id: str = DEFAULT_SIGLIP2_MODEL_ID,
    max_num_patches: int = 256,
    batch_size: int = 16,
    host: ModelHost | None = None,
    unload_after: bool = True,
) -> tuple[SigLIP2SemanticIndex, dict[str, Any]]:
    """Encodes video RGB frames (+ optional region crops) using SigLIP 2 Base-NaFlex via ModelHost."""
    import torch

    mh = host or get_model_host()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pil_frames = [Image.fromarray(f) for f in frames_rgb]

    with mh.stage(
        "p3_siglip2_index",
        model_id,
        lambda: _load_siglip2_bundle(model_id, device=device),
        on_gpu=(device == "cuda"),
        unload_after=unload_after,
    ) as (bundle, report):
        model = bundle["model"]
        proc = bundle["processor"]
        dtype = bundle["dtype"]

        emb_chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(pil_frames), batch_size):
                batch_imgs = pil_frames[i : i + batch_size]
                inputs = proc(images=batch_imgs, return_tensors="pt", max_num_patches=max_num_patches)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                if "pixel_values" in inputs and device == "cuda":
                    inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
                feats = _extract_feature_tensor(model.get_image_features(**inputs))
                arr = _l2_normalize_np(feats.detach().float().cpu().numpy()).astype(np.float16)
                emb_chunks.append(arr)

            reg_ts_list: list[float] = []
            reg_box_list: list[list[float]] = []
            reg_chunks: list[np.ndarray] = []
            if regions:
                reg_pils = [Image.fromarray(crop) for _, crop, _ in regions]
                reg_ts_list = [float(t) for t, _, _ in regions]
                reg_box_list = [list(b) for _, _, b in regions]
                for i in range(0, len(reg_pils), batch_size):
                    batch_imgs = reg_pils[i : i + batch_size]
                    inputs = proc(images=batch_imgs, return_tensors="pt", max_num_patches=max_num_patches)
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    if "pixel_values" in inputs and device == "cuda":
                        inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
                    feats = _extract_feature_tensor(model.get_image_features(**inputs))
                    arr = _l2_normalize_np(feats.detach().float().cpu().numpy()).astype(np.float16)
                    reg_chunks.append(arr)

        logit_scale = float(model.logit_scale.detach().float().cpu().item())
        logit_bias = float(model.logit_bias.detach().float().cpu().item())

        frame_embs = np.concatenate(emb_chunks, axis=0) if emb_chunks else np.zeros((0, 768), dtype=np.float16)
        region_embs = np.concatenate(reg_chunks, axis=0) if reg_chunks else None
        report.extra.update({"num_frames": len(frames_rgb), "num_regions": len(regions or []), "max_num_patches": max_num_patches})

    index = SigLIP2SemanticIndex(
        timestamps=np.asarray(timestamps, dtype=np.float32),
        frame_embs=frame_embs,
        logit_scale=logit_scale,
        logit_bias=logit_bias,
        model_id=model_id,
        max_num_patches=max_num_patches,
        shot_ids=np.asarray(shot_ids, dtype=np.int32) if shot_ids is not None else None,
        region_timestamps=np.asarray(reg_ts_list, dtype=np.float32) if reg_ts_list else None,
        region_embs=region_embs,
        region_boxes=np.asarray(reg_box_list, dtype=np.float32) if reg_box_list else None,
    )
    return index, report.to_dict()


def encode_siglip2_texts(
    queries: list[str],
    *,
    model_id: str = DEFAULT_SIGLIP2_MODEL_ID,
    host: ModelHost | None = None,
    unload_after: bool = True,
) -> np.ndarray:
    """Encodes text queries with mandatory SigLIP 2 normalization (`lower`, `padding='max_length'`, `max_length=64`)."""
    import torch

    if not queries:
        return np.zeros((0, 768), dtype=np.float32)
    mh = host or get_model_host()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    norm_queries = [q.strip().lower() for q in queries]

    with mh.stage(
        "p3_siglip2_text",
        model_id,
        lambda: _load_siglip2_bundle(model_id, device=device),
        on_gpu=(device == "cuda"),
        unload_after=unload_after,
    ) as (bundle, _):
        model = bundle["model"]
        proc = bundle["processor"]
        with torch.inference_mode():
            inputs = proc(
                text=norm_queries,
                padding="max_length",
                max_length=64,
                truncation=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            feats = _extract_feature_tensor(model.get_text_features(**inputs))
            arr = _l2_normalize_np(feats.detach().float().cpu().numpy()).astype(np.float32)
    return arr


def rrf_fuse_candidates(
    modality_lists: dict[str, list[TimeWindowCandidate]],
    *,
    k: float = 60.0,
    merge_gap_sec: float = 1.5,
    modality_weights: dict[str, float] | None = None,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Fuses multi-modal ranked candidates by temporal overlap / +-merge_gap_sec bucketing."""
    weights = modality_weights or {
        "visual_semantic": 1.0,
        "ocr": 1.25,
        "transcript": 1.0,
        "audio_event": 0.85,
    }
    clusters: list[dict[str, Any]] = []

    all_items: list[tuple[str, TimeWindowCandidate]] = []
    for mod, items in modality_lists.items():
        for it in items:
            all_items.append((mod, it))
    all_items.sort(key=lambda pair: pair[1].anchor_t)

    for mod, cand in all_items:
        w = float(weights.get(mod, 1.0))
        contrib = w / (k + float(cand.rank))
        placed = None
        for cl in clusters:
            if (cand.start_sec <= cl["end_sec"] + merge_gap_sec) and (cand.end_sec >= cl["start_sec"] - merge_gap_sec):
                placed = cl
                break
        if placed is None:
            clusters.append(
                {
                    "start_sec": cand.start_sec,
                    "end_sec": cand.end_sec,
                    "anchor_t": cand.anchor_t,
                    "best_contrib": contrib,
                    "rrf_score": contrib,
                    "modalities": {mod: cand.rank},
                    "evidences": [cand.evidence],
                    "bbox": cand.bbox,
                }
            )
        else:
            placed["start_sec"] = min(placed["start_sec"], cand.start_sec)
            placed["end_sec"] = max(placed["end_sec"], cand.end_sec)
            if contrib > placed["best_contrib"]:
                placed["best_contrib"] = contrib
                placed["anchor_t"] = cand.anchor_t
            # Only add top-1 rank contribution per modality inside a single temporal cluster
            if mod not in placed["modalities"]:
                placed["rrf_score"] += contrib
                placed["modalities"][mod] = cand.rank
                placed["evidences"].append(cand.evidence)
                if placed["bbox"] is None and cand.bbox is not None:
                    placed["bbox"] = cand.bbox

    clusters.sort(key=lambda c: (-c["rrf_score"], c["anchor_t"]))
    out: list[dict[str, Any]] = []
    for cl in clusters[:top_k]:
        out.append(
            {
                "start_sec": round(cl["start_sec"], 3),
                "end_sec": round(cl["end_sec"], 3),
                "anchor_t": round(cl["anchor_t"], 3),
                "rrf_score": round(cl["rrf_score"], 5),
                "modalities": cl["modalities"],
                "evidences": cl["evidences"],
                "bbox": cl["bbox"],
            }
        )
    return out
