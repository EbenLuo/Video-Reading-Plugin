"""Pillar 3: Native-aspect-ratio SigLIP 2 Base-NaFlex visual semantic indexing & RRF fusion.

Key design guarantees (hardened after 4-agent red-team audit):
- Single checkpoint `google/siglip2-base-patch16-naflex` in Blackwell-native `bfloat16` + SDPA:
  Tier-1 uses `max_num_patches=256` (~336x192 for 16:9), Tier-2 uses `max_num_patches=512`.
- Mandatory SigLIP 2 text normalization: `text.lower()`, `padding="max_length"`, `max_length=64`.
- Script-aware calibrated sigmoid + z-score gating (compensates for SigLIP 2's CJK logit offset)
  + solid/black-frame blank suppression (`frame_is_blank`) to keep hard-negative FPR ~0%.
- Region-boost updates `z_scores[fi]` consistently; shot-diversity cap never truncates single-shot videos.
- Anti-chaining, rank-priority, confidence-weighted multi-modal RRF fusion.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .camera_motion import _normalize_rgb_u8
from .config import apply_l3_cache_env
from .model_host import ModelHost, get_model_host

DEFAULT_SIGLIP2_MODEL_ID = "google/siglip2-base-patch16-naflex"

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")
_BLANK_QUERY_RE = re.compile(r"(?:\b(?:black|blank|white|solid)\s+(?:screen|frame|background)\b|黑屏|白屏|纯色|空白画面)", re.IGNORECASE)


def _has_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text or ""))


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
    """Computes robust per-video semantic novelty handling ViT conical anisotropy & static scenes."""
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

    # Guard degenerate identical / near-identical frame sequences so floating-point residuals
    # (embs - mean_v ≈ 0) NEVER get blown up 1e6x into fake novelty_z=+9.6 or centered_adj_dist=1.0!
    if float(adj_dist.max()) < 1e-3:
        zeros = np.zeros((n,), dtype=np.float32)
        return {
            "adj_dist": adj_dist,
            "centered_adj_dist": zeros,
            "novelty_z": zeros,
            "novelty_norm": zeros,
        }

    # Mean-center with shrinkage floor (prevents dividing tiny residuals by 1e-8)
    mean_v = embs.mean(axis=0, keepdims=True)
    res = embs - mean_v
    res_norm = np.linalg.norm(res, axis=-1, keepdims=True)
    centered = res / np.maximum(res_norm, 0.05)
    # Use Euclidean-consistent distance damped smoothly when raw adj_dist is tiny (< 0.02)
    c_cos = np.sum(centered[1:] * centered[:-1], axis=1)
    raw_c_dist = np.clip(1.0 - c_cos, 0.0, 2.0)
    damp = np.clip(adj_dist[1:] / 0.02, 0.0, 1.0)
    c_dist = np.concatenate([[0.0], raw_c_dist * damp]).astype(np.float32)

    # Robust MAD z-score on non-first samples (with realistic floor sigma >= 0.015)
    vals = c_dist[1:]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sigma = max(1.4826 * mad, float(np.std(vals)) * 0.25, 0.015)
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
        frame_is_blank: np.ndarray | None = None,
        region_timestamps: np.ndarray | None = None,
        region_embs: np.ndarray | None = None,
        region_boxes: np.ndarray | None = None,
    ) -> None:
        self.timestamps = np.asarray(timestamps, dtype=np.float32)
        self.frame_embs = np.asarray(frame_embs, dtype=np.float16)
        if self.timestamps.ndim != 1:
            raise ValueError(f"timestamps must be 1D, got shape {self.timestamps.shape}")
        if self.frame_embs.ndim != 2:
            raise ValueError(f"frame_embs must be 2D (N, D), got shape {self.frame_embs.shape}")
        if len(self.timestamps) != len(self.frame_embs):
            raise ValueError(
                f"timestamps length ({len(self.timestamps)}) != frame_embs length ({len(self.frame_embs)})"
            )

        self.logit_scale = float(logit_scale)
        self.logit_bias = float(logit_bias)
        self.model_id = str(model_id)
        self.max_num_patches = int(max_num_patches)

        # Default to -1 (unknown shot) so shot-diversity caps NEVER truncate shot_ids=None indices!
        if shot_ids is not None:
            s_arr = np.asarray(shot_ids, dtype=np.int32)
            if len(s_arr) != len(self.timestamps):
                raise ValueError(f"shot_ids length ({len(s_arr)}) != timestamps length ({len(self.timestamps)})")
            self.shot_ids = s_arr
        else:
            self.shot_ids = np.full((len(self.timestamps),), -1, dtype=np.int32)

        if frame_is_blank is not None:
            b_arr = np.asarray(frame_is_blank, dtype=bool)
            if len(b_arr) != len(self.timestamps):
                raise ValueError(
                    f"frame_is_blank length ({len(b_arr)}) != timestamps length ({len(self.timestamps)})"
                )
            self.frame_is_blank = b_arr
        else:
            self.frame_is_blank = np.zeros((len(self.timestamps),), dtype=bool)

        emb_dim = self.frame_embs.shape[1] if self.frame_embs.ndim == 2 else 768
        self.region_timestamps = (
            np.asarray(region_timestamps, dtype=np.float32)
            if region_timestamps is not None
            else np.zeros((0,), dtype=np.float32)
        )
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
        if not (len(self.region_timestamps) == len(self.region_embs) == len(self.region_boxes)):
            raise ValueError(
                f"Region arrays length mismatch: ts={len(self.region_timestamps)}, "
                f"embs={len(self.region_embs)}, boxes={len(self.region_boxes)}"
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
            frame_is_blank=self.frame_is_blank,
            region_timestamps=self.region_timestamps,
            region_embs=self.region_embs,
            region_boxes=self.region_boxes,
        )
        return p

    @classmethod
    def load_npz(cls, path: str | Path) -> SigLIP2SemanticIndex:
        with np.load(str(path), allow_pickle=False) as d:
            return cls(
                timestamps=d["timestamps"].copy(),
                frame_embs=d["frame_embs"].copy(),
                logit_scale=float(d["logit_scale"][0]),
                logit_bias=float(d["logit_bias"][0]),
                model_id=str(d["model_id"][0]),
                max_num_patches=int(d["max_num_patches"][0]),
                shot_ids=d["shot_ids"].copy() if "shot_ids" in d else None,
                frame_is_blank=d["frame_is_blank"].copy() if "frame_is_blank" in d else None,
                region_timestamps=d["region_timestamps"].copy() if "region_timestamps" in d else None,
                region_embs=d["region_embs"].copy() if "region_embs" in d else None,
                region_boxes=d["region_boxes"].copy() if "region_boxes" in d else None,
            )

    def score_text_embedding(
        self,
        text_emb: np.ndarray,
        *,
        suppress_blank_frames: bool = True,
    ) -> dict[str, np.ndarray]:
        """Returns calibrated sigmoid probabilities and within-video z-scores for all frames."""
        t_vec = _l2_normalize_np(np.asarray(text_emb, dtype=np.float32).reshape(1, -1))[0]
        f_mat = _l2_normalize_np(self.frame_embs.astype(np.float32))
        cos_sim = f_mat @ t_vec
        scale = math.exp(self.logit_scale)
        logits = scale * cos_sim + self.logit_bias
        probs = _sigmoid_np(logits)

        # Compute baseline mean/std on non-blank content frames so pure-black fade frames
        # don't distort within-video z-scores or attract spurious CJK null-frame hits
        valid_mask = (~self.frame_is_blank) if (suppress_blank_frames and self.frame_is_blank.any()) else None
        if valid_mask is not None and valid_mask.any():
            stats_cos = cos_sim[valid_mask]
        else:
            stats_cos = cos_sim
        mu = float(np.mean(stats_cos)) if len(stats_cos) else 0.0
        sigma = float(np.std(stats_cos)) if len(stats_cos) else 1.0
        z_scores = (cos_sim - mu) / max(sigma, 1e-5)
        return {
            "cos_sim": cos_sim.astype(np.float32),
            "sigmoid_prob": probs.astype(np.float32),
            "z_score": z_scores.astype(np.float32),
            "mu": np.array([mu], dtype=np.float32),
            "sigma": np.array([sigma], dtype=np.float32),
        }

    def search_with_text_embedding(
        self,
        text_emb: np.ndarray,
        query_label: str,
        *,
        top_k: int = 10,
        nms_sec: float = 4.0,
        min_floor_prob: float | None = None,
        min_sigmoid_prob: float = 0.015,
        min_z_score: float = 1.6,
        window_pad_sec: float = 2.0,
        suppress_blank_frames: bool = True,
    ) -> list[TimeWindowCandidate]:
        """Performs script-aware gated, region-boosted, temporal-NMS visual search ready for RRF fusion."""
        q_clean = (query_label or "").strip()
        if not q_clean or len(self.timestamps) == 0 or top_k <= 0:
            return []

        allow_blank = (not suppress_blank_frames) or bool(_BLANK_QUERY_RE.search(q_clean))
        scores = self.score_text_embedding(text_emb, suppress_blank_frames=not allow_blank)
        cos_sim = scores["cos_sim"].copy()
        probs = scores["sigmoid_prob"].copy()
        z_scores = scores["z_score"].copy()
        mu = float(scores["mu"][0])
        sigma = float(scores["sigma"][0])

        # Optional region boost: map best region score within +-1.5s onto frame index AND update z_scores[fi]!
        reg_best_box: dict[int, list[float]] = {}
        if len(self.region_embs) > 0:
            t_vec = _l2_normalize_np(np.asarray(text_emb, dtype=np.float32).reshape(1, -1))[0]
            r_mat = _l2_normalize_np(self.region_embs.astype(np.float32))
            r_cos = r_mat @ t_vec
            r_probs = _sigmoid_np(math.exp(self.logit_scale) * r_cos + self.logit_bias)
            for ri, rt in enumerate(self.region_timestamps):
                fi = int(np.argmin(np.abs(self.timestamps - rt)))
                if abs(float(self.timestamps[fi]) - float(rt)) <= 1.5 and r_probs[ri] > probs[fi]:
                    probs[fi] = float(r_probs[ri])
                    cos_sim[fi] = max(float(cos_sim[fi]), float(r_cos[ri]))
                    z_scores[fi] = (float(cos_sim[fi]) - mu) / max(sigma, 1e-5)
                    reg_best_box[fi] = [float(x) for x in self.region_boxes[ri]]

        # Script-aware calibrated gating:
        # SigLIP 2 exhibits a systematic -0.022 cosine offset on CJK prompts (~12x lower sigmoid_prob).
        # When `min_floor_prob is None` (default), apply CJK-calibrated floor + stricter z-score gate
        # so CN positive bullseyes aren't dropped while absent queries stay near 0% FPR.
        is_cjk = _has_cjk(q_clean)
        explicit_floor = min_floor_prob is not None
        if explicit_floor:
            eff_floor = float(min_floor_prob)  # type: ignore[arg-type]
        else:
            eff_floor = 0.00015 if is_cjk else 0.0025

        single_frame = len(self.timestamps) == 1
        order = np.argsort(-probs)
        passing_indices: list[int] = []
        for idx in order:
            fi = int(idx)
            if (not allow_blank) and bool(self.frame_is_blank[fi]):
                continue
            p = float(probs[fi])
            z = float(z_scores[fi])
            if explicit_floor:
                if p < eff_floor:
                    continue
                if (not single_frame) and (p < min_sigmoid_prob and z < min_z_score):
                    continue
            elif is_cjk:
                # 3-tier CJK gate (empirically calibrated against Tears of Steel + real tutorials):
                # 1) Strong probability: p >= 0.002 with standard z >= min_z_score (or p >= min_sigmoid_prob)
                # 2) Moderate CJK probability: 0.00015 <= p < 0.002 requires clear outlier z >= 2.5
                # 3) Extreme sparse outlier: 0.00003 <= p < 0.00015 requires very sharp spike z >= 4.2
                ok = (
                    (p >= min_sigmoid_prob)
                    or (p >= 0.002 and (single_frame or z >= min_z_score))
                    or (p >= eff_floor and (single_frame or z >= 2.5))
                    or (p >= 0.00003 and z >= 4.2)
                )
                if not ok:
                    continue
            else:
                # Non-CJK (EN/Latin) gate with high-salience sparse-concept escape valve (z >= 4.0)
                ok = (
                    (p >= min_sigmoid_prob)
                    or (p >= eff_floor and (single_frame or z >= min_z_score))
                    or (p >= 0.0012 and z >= 4.0)
                )
                if not ok:
                    continue
            passing_indices.append(fi)

        # Shot-diversity selection that NEVER truncates single-shot / 2-shot / shot_ids=None videos:
        # Pass 1 prefers diverse shots (<=2 hits per shot) ONLY when >=3 distinct shots exist;
        # Pass 2 backfills remaining NMS-separated passing frames up to `top_k`.
        distinct_shots = {int(s) for s in self.shot_ids if int(s) >= 0}
        use_shot_diversity = len(distinct_shots) >= 3

        selected_indices: list[int] = []
        selected_ts: list[float] = []
        shot_counts: dict[int, int] = {}

        def _try_select(fi: int, *, enforce_shot_cap: bool) -> bool:
            t = float(self.timestamps[fi])
            if any(abs(t - st) < nms_sec for st in selected_ts):
                return False
            sid = int(self.shot_ids[fi]) if fi < len(self.shot_ids) else -1
            if enforce_shot_cap and sid >= 0:
                cap = 1 if len(selected_ts) >= 2 else 2
                if shot_counts.get(sid, 0) >= cap:
                    return False
            selected_indices.append(fi)
            selected_ts.append(t)
            if sid >= 0:
                shot_counts[sid] = shot_counts.get(sid, 0) + 1
            return True

        for fi in passing_indices:
            _try_select(fi, enforce_shot_cap=use_shot_diversity)
            if len(selected_indices) >= top_k:
                break

        if use_shot_diversity and len(selected_indices) < top_k:
            for fi in passing_indices:
                if fi in selected_indices:
                    continue
                _try_select(fi, enforce_shot_cap=False)
                if len(selected_indices) >= top_k:
                    break

        hits: list[TimeWindowCandidate] = []
        for rank, fi in enumerate(selected_indices, start=1):
            p = float(probs[fi])
            z = float(z_scores[fi])
            t = float(self.timestamps[fi])
            sid = int(self.shot_ids[fi]) if fi < len(self.shot_ids) else -1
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
                    evidence=f"SigLIP2 '{q_clean}' p={p:.4f} z={z:.2f} cos={cos_sim[fi]:.3f}",
                    bbox=reg_best_box.get(fi),
                    extra={"sigmoid_prob": round(p, 5), "z_score": round(z, 3), "shot_id": sid},
                )
            )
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

    if len(frames_rgb) != len(timestamps):
        raise ValueError(f"frames_rgb length ({len(frames_rgb)}) != timestamps length ({len(timestamps)})")

    mh = host or get_model_host()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    frame_is_blank = np.array(
        [(float(np.std(f)) < 6.0) or (float(np.percentile(f, 95)) < 14.0) for f in frames_rgb],
        dtype=bool,
    )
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
        inputs = feats = None
        try:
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
                    del inputs, feats
                    inputs = feats = None

                reg_ts_list: list[float] = []
                reg_box_list: list[list[float]] = []
                reg_chunks: list[np.ndarray] = []
                if regions:
                    reg_pils = [Image.fromarray(_normalize_rgb_u8(crop)) for _, crop, _ in regions]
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
                        del inputs, feats
                        inputs = feats = None

            logit_scale = float(model.logit_scale.detach().float().cpu().item())
            logit_bias = float(model.logit_bias.detach().float().cpu().item())

            frame_embs = np.concatenate(emb_chunks, axis=0) if emb_chunks else np.zeros((0, 768), dtype=np.float16)
            region_embs = np.concatenate(reg_chunks, axis=0) if reg_chunks else None
            report.extra.update(
                {
                    "num_frames": len(frames_rgb),
                    "num_blank_frames": int(frame_is_blank.sum()),
                    "num_regions": len(regions or []),
                    "max_num_patches": max_num_patches,
                }
            )
        finally:
            del inputs, feats, model, proc, bundle

    index = SigLIP2SemanticIndex(
        timestamps=np.asarray(timestamps, dtype=np.float32),
        frame_embs=frame_embs,
        logit_scale=logit_scale,
        logit_bias=logit_bias,
        model_id=model_id,
        max_num_patches=max_num_patches,
        shot_ids=np.asarray(shot_ids, dtype=np.int32) if shot_ids is not None else None,
        frame_is_blank=frame_is_blank,
        region_timestamps=np.asarray(reg_ts_list, dtype=np.float32) if reg_ts_list else None,
        region_embs=region_embs,
        region_boxes=np.asarray(reg_box_list, dtype=np.float32) if reg_box_list else None,
    )
    return index, report.to_dict()


def encode_siglip2_crops_with_masks(
    images_rgb: list[np.ndarray],
    masks_bool: list[np.ndarray | None] | None = None,
    *,
    model_id: str = DEFAULT_SIGLIP2_MODEL_ID,
    max_num_patches: int = 128,
    batch_size: int = 16,
    use_gpu: bool = True,
    host: ModelHost | None = None,
    unload_after: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], dict[str, Any]]:
    """Encodes image crops into BOTH pooled embeddings AND mask-aligned foreground patch tokens
    in a single `vision_model` forward pass (+0 MB extra VRAM, 0 new weights).

    Returns `(pooled_embs (N,D), fg_mean_embs (N,D), fg_patch_tokens_list [(K_i,D), ...], vram_report)`.
    """
    import cv2
    import torch

    if not images_rgb:
        z = np.zeros((0, 768), dtype=np.float32)
        return z, z.copy(), [], {"backend": "none", "num_crops": 0}
    mh = host or get_model_host()
    on_gpu = bool(use_gpu and torch.cuda.is_available())
    device = "cuda" if on_gpu else "cpu"
    norm_rgbs = [_normalize_rgb_u8(img) for img in images_rgb]
    pil_imgs = [Image.fromarray(arr) for arr in norm_rgbs]
    bs = max(1, int(batch_size))

    pooled_chunks: list[np.ndarray] = []
    fg_mean_list: list[np.ndarray] = []
    fg_tokens_list: list[np.ndarray] = []

    siglip_err: tuple[type[BaseException], str] | None = None
    try:
        with mh.stage(
            "p2_siglip2_reid_crops",
            model_id,
            lambda: _load_siglip2_bundle(model_id, device=device),
            on_gpu=on_gpu,
            unload_after=unload_after,
        ) as (bundle, report):
            model = bundle["model"]
            proc = bundle["processor"]
            dtype = bundle["dtype"]
            vis_model = getattr(model, "vision_model", None)
            inputs = inputs_dev = vis_out = feats = None
            try:
                with torch.inference_mode():
                    for i in range(0, len(pil_imgs), bs):
                        batch = pil_imgs[i : i + bs]
                        inputs = proc(images=batch, return_tensors="pt", max_num_patches=int(max_num_patches))
                        sp_shapes = inputs.get("spatial_shapes")
                        sp_np = sp_shapes.detach().cpu().numpy() if sp_shapes is not None else None
                        inputs_dev = {k: v.to(device) for k, v in inputs.items()}
                        if "pixel_values" in inputs_dev and on_gpu:
                            inputs_dev["pixel_values"] = inputs_dev["pixel_values"].to(dtype)

                        if vis_model is not None and "pixel_values" in inputs_dev:
                            vis_out = vis_model(
                                pixel_values=inputs_dev["pixel_values"],
                                pixel_attention_mask=inputs_dev.get("pixel_attention_mask"),
                                spatial_shapes=inputs_dev.get("spatial_shapes"),
                                return_dict=True,
                            )
                            p_np = _l2_normalize_np(vis_out.pooler_output.detach().float().cpu().numpy()).astype(np.float32)
                            t_np = vis_out.last_hidden_state.detach().float().cpu().numpy()
                            pooled_chunks.append(p_np)
                            for bi in range(len(batch)):
                                ci = i + bi
                                if sp_np is not None and bi < len(sp_np):
                                    hp, wp = max(1, int(sp_np[bi, 0])), max(1, int(sp_np[bi, 1]))
                                else:
                                    n_tok = t_np.shape[1]
                                    hp = max(1, int(round(math.sqrt(n_tok))))
                                    wp = max(1, n_tok // hp)
                                n_valid = min(hp * wp, t_np.shape[1])
                                toks = _l2_normalize_np(t_np[bi, :n_valid]).astype(np.float32)
                                cm = masks_bool[ci] if (masks_bool is not None and ci < len(masks_bool)) else None
                                if cm is not None and cm.size > 0 and sp_np is not None:
                                    m_grid = cv2.resize(cm.astype(np.float32), (wp, hp), interpolation=cv2.INTER_AREA).ravel()[:n_valid]
                                    fg_idx = np.where(m_grid >= 0.35)[0]
                                    if len(fg_idx) < 3:
                                        fg_idx = np.argsort(-m_grid)[: max(3, min(n_valid, 8))]
                                    fg_toks = toks[fg_idx]
                                else:
                                    fg_toks = toks
                                fg_mu = _l2_normalize_np(fg_toks.mean(axis=0, keepdims=True))[0].astype(np.float32)
                                fg_tokens_list.append(fg_toks)
                                fg_mean_list.append(fg_mu)
                            del vis_out
                            vis_out = None
                        else:
                            feats = _extract_feature_tensor(model.get_image_features(**inputs_dev))
                            p_np = _l2_normalize_np(feats.detach().float().cpu().numpy()).astype(np.float32)
                            pooled_chunks.append(p_np)
                            for bi in range(len(batch)):
                                fg_mean_list.append(p_np[bi])
                                fg_tokens_list.append(p_np[bi : bi + 1])
                            del feats
                            feats = None
                        del inputs, inputs_dev
                        inputs = inputs_dev = None
                report.extra.update({"num_crops": len(pil_imgs), "max_num_patches": int(max_num_patches), "patch_tokens": True})
            finally:
                del inputs, inputs_dev, vis_out, feats, vis_model, model, proc, bundle
    except Exception as exc:
        siglip_err = (type(exc), str(exc))

    if siglip_err is not None:
        import gc

        gc.collect()
        if on_gpu:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        err_cls, err_msg = siglip_err
        try:
            raise err_cls(err_msg)
        except TypeError:
            raise RuntimeError(err_msg)

    pooled_embs = np.concatenate(pooled_chunks, axis=0) if pooled_chunks else np.zeros((0, 768), dtype=np.float32)
    fg_mean_embs = np.stack(fg_mean_list, axis=0) if fg_mean_list else np.zeros((0, 768), dtype=np.float32)
    return pooled_embs, fg_mean_embs, fg_tokens_list, report.to_dict()


def encode_siglip2_images(
    images_rgb: list[np.ndarray],
    *,
    model_id: str = DEFAULT_SIGLIP2_MODEL_ID,
    max_num_patches: int = 128,
    batch_size: int = 16,
    use_gpu: bool = True,
    host: ModelHost | None = None,
    unload_after: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Encodes arbitrary RGB/RGBA/grayscale/float image crops into L2-normalized SigLIP 2 embeddings."""
    import torch

    if not images_rgb:
        return np.zeros((0, 768), dtype=np.float32), {"backend": "none", "num_crops": 0}
    mh = host or get_model_host()
    on_gpu = bool(use_gpu and torch.cuda.is_available())
    device = "cuda" if on_gpu else "cpu"
    pil_imgs = [Image.fromarray(_normalize_rgb_u8(img)) for img in images_rgb]
    bs = max(1, int(batch_size))

    chunks: list[np.ndarray] = []
    with mh.stage(
        "p2_siglip2_reid_crops",
        model_id,
        lambda: _load_siglip2_bundle(model_id, device=device),
        on_gpu=on_gpu,
        unload_after=unload_after,
    ) as (bundle, report):
        model = bundle["model"]
        proc = bundle["processor"]
        dtype = bundle["dtype"]
        inputs = feats = None
        try:
            with torch.inference_mode():
                for i in range(0, len(pil_imgs), bs):
                    batch = pil_imgs[i : i + bs]
                    inputs = proc(images=batch, return_tensors="pt", max_num_patches=int(max_num_patches))
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    if "pixel_values" in inputs and on_gpu:
                        inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
                    feats = _extract_feature_tensor(model.get_image_features(**inputs))
                    arr = _l2_normalize_np(feats.detach().float().cpu().numpy()).astype(np.float32)
                    chunks.append(arr)
                    del inputs, feats
                    inputs = feats = None
            report.extra.update({"num_crops": len(pil_imgs), "max_num_patches": int(max_num_patches)})
        finally:
            del inputs, feats, model, proc, bundle
    embs = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 768), dtype=np.float32)
    return embs, report.to_dict()


def encode_siglip2_texts(
    queries: list[str],
    *,
    model_id: str = DEFAULT_SIGLIP2_MODEL_ID,
    batch_size: int = 32,
    host: ModelHost | None = None,
    unload_after: bool = True,
) -> np.ndarray:
    """Encodes text queries in batches with mandatory SigLIP 2 normalization."""
    import torch

    if not queries:
        return np.zeros((0, 768), dtype=np.float32)
    mh = host or get_model_host()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    norm_queries = [q.strip().lower() for q in queries]
    bs = max(1, int(batch_size))

    chunks: list[np.ndarray] = []
    with mh.stage(
        "p3_siglip2_text",
        model_id,
        lambda: _load_siglip2_bundle(model_id, device=device),
        on_gpu=(device == "cuda"),
        unload_after=unload_after,
    ) as (bundle, _):
        model = bundle["model"]
        proc = bundle["processor"]
        inputs = feats = None
        try:
            with torch.inference_mode():
                for i in range(0, len(norm_queries), bs):
                    batch_q = norm_queries[i : i + bs]
                    inputs = proc(
                        text=batch_q,
                        padding="max_length",
                        max_length=64,
                        truncation=True,
                        return_tensors="pt",
                    )
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    feats = _extract_feature_tensor(model.get_text_features(**inputs))
                    arr = _l2_normalize_np(feats.detach().float().cpu().numpy()).astype(np.float32)
                    chunks.append(arr)
                    del inputs, feats
                    inputs = feats = None
        finally:
            del inputs, feats, model, proc, bundle
    return np.concatenate(chunks, axis=0)


def rrf_fuse_candidates(
    modality_lists: dict[str, list[TimeWindowCandidate]],
    *,
    k: float = 20.0,
    merge_gap_sec: float = 1.5,
    max_cluster_span_sec: float = 10.0,
    max_anchor_gap_sec: float = 5.0,
    modality_weights: dict[str, float] | None = None,
    use_confidence_weighting: bool = True,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Rank-priority, anti-chaining, confidence-weighted multi-modal RRF temporal fusion.

    Key invariants:
    - Processes highest-contribution candidates FIRST (so Rank-1 always seeds its cluster and
      duplicate-modality hits in the same cluster keep the TRUE best rank, evidence & bbox).
    - Prevents single-linkage chaining via immutable cluster core windows + `max_anchor_gap_sec`
      and `max_cluster_span_sec` bounds.
    - Assigns each candidate to the CLOSEST eligible cluster (not first-match), and allows wide
      transcript spans to attach without stretching the cluster to absorb unrelated cues.
    - Clamps invalid ranks (`rank >= 1`) and `k >= 1.0`.
    """
    k_eff = max(1.0, float(k))
    weights = modality_weights or {
        "visual_semantic": 1.0,
        "ocr": 1.30,
        "transcript": 1.0,
        "audio_event": 0.80,
    }

    scored_items: list[tuple[float, int, float, str, TimeWindowCandidate, float, float]] = []
    for mod, items in modality_lists.items():
        w = float(weights.get(mod, 1.0))
        for cand in items:
            rank = max(1, int(cand.rank))
            conf = float(min(1.0, max(0.0, cand.calibrated_conf)))
            conf_mult = (0.45 + 0.55 * conf) if use_confidence_weighting else 1.0
            contrib = (w * conf_mult) / (k_eff + float(rank))
            s_t = float(min(cand.start_sec, cand.end_sec))
            e_t = float(max(cand.start_sec, cand.end_sec))
            scored_items.append((contrib, rank, float(cand.anchor_t), mod, cand, s_t, e_t))

    # Highest contribution (best rank & confidence) FIRST!
    scored_items.sort(key=lambda item: (-item[0], item[1], item[2]))

    clusters: list[dict[str, Any]] = []
    for contrib, rank, anchor_t, mod, cand, s_t, e_t in scored_items:
        cand_span = e_t - s_t
        is_wide = cand_span > max_cluster_span_sec

        # Find the CLOSEST eligible cluster (not first overlap) respecting anti-chaining bounds
        best_cl: dict[str, Any] | None = None
        best_dist = float("inf")
        for cl in clusters:
            dist = abs(anchor_t - cl["anchor_t"])
            if is_wide:
                # Wide cues (e.g. 20s transcript cue) may attach to the closest cluster inside their span
                overlaps = (s_t - merge_gap_sec <= cl["anchor_t"] <= e_t + merge_gap_sec)
                if overlaps and dist < best_dist:
                    best_dist = dist
                    best_cl = cl
            else:
                overlaps_core = (s_t <= cl["core_end"] + merge_gap_sec) and (e_t >= cl["core_start"] - merge_gap_sec)
                new_span = max(cl["core_end"], e_t) - min(cl["core_start"], s_t)
                if overlaps_core and dist <= max_anchor_gap_sec and new_span <= max_cluster_span_sec:
                    if dist < best_dist:
                        best_dist = dist
                        best_cl = cl

        if best_cl is None:
            core_s = max(s_t, anchor_t - max_cluster_span_sec * 0.5) if is_wide else s_t
            core_e = min(e_t, anchor_t + max_cluster_span_sec * 0.5) if is_wide else e_t
            clusters.append(
                {
                    "start_sec": s_t,
                    "end_sec": e_t,
                    "core_start": core_s,
                    "core_end": core_e,
                    "anchor_t": anchor_t,
                    "best_contrib": contrib,
                    "rrf_score": contrib,
                    "modalities": {mod: rank},
                    "mod_contribs": {mod: contrib},
                    "mod_evidences": {mod: cand.evidence},
                    "bbox": cand.bbox,
                }
            )
        else:
            if not is_wide:
                best_cl["start_sec"] = min(best_cl["start_sec"], s_t)
                best_cl["end_sec"] = max(best_cl["end_sec"], e_t)
            if contrib > best_cl["best_contrib"]:
                best_cl["best_contrib"] = contrib
                best_cl["anchor_t"] = anchor_t

            # Keep ONLY the best-contributing (lowest-rank) hit per modality in a cluster
            prev_c = best_cl["mod_contribs"].get(mod)
            if prev_c is None:
                best_cl["rrf_score"] += contrib
                best_cl["modalities"][mod] = rank
                best_cl["mod_contribs"][mod] = contrib
                best_cl["mod_evidences"][mod] = cand.evidence
                if best_cl["bbox"] is None and cand.bbox is not None:
                    best_cl["bbox"] = cand.bbox
            elif contrib > prev_c:
                best_cl["rrf_score"] += contrib - prev_c
                best_cl["modalities"][mod] = rank
                best_cl["mod_contribs"][mod] = contrib
                best_cl["mod_evidences"][mod] = cand.evidence
                if cand.bbox is not None:
                    best_cl["bbox"] = cand.bbox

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
                "evidences": list(cl["mod_evidences"].values()),
                "bbox": cl["bbox"],
            }
        )
    return out
