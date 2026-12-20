"""Local Multilingual Visual Semantic Search via Quantized ONNX SigLIP 2 (v2.0 A2).

Indexes all keyframes of a video into compact float16 768-dim L2-normalized embeddings
(`visuals/siglip_embeddings.npz`, ~46 KB for 30 frames) lazily on first semantic query,
enabling zero-shot Chinese + English visual concept retrieval ("红色报错框", "棋盘格贴图",
"3D wireframe mesh", "architecture flowchart", "bar chart") with zero PyTorch dependency.

Runtime requirements (already bundled in the plugin environment):
- `onnxruntime`
- `tokenizers`
- `huggingface_hub` (offline cache lookup first; optional one-time download of ~393 MB int8 ONNX weights)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ocr_index import _load_image_without_badge
from utils import ResolvedVideoTarget, build_timestamp_url, format_timestamp

logger = logging.getLogger("video-reader-mcp")

DEFAULT_SIGLIP_REPO = "onnx-community/siglip2-base-patch16-224-ONNX"
VISION_ONNX_REL = "onnx/vision_model_int8.onnx"
TEXT_ONNX_REL = "onnx/text_model_int8.onnx"
TOKENIZER_REL = "tokenizer.json"

_SIGLIP_ENGINE_SINGLETON: "_Siglip2Engine | None" = None
_SIGLIP_ENGINE_ERROR: str = ""
_SIGLIP_LOADED_KEY: tuple[str, str] = ("", "")


def _current_siglip_config_key() -> tuple[str, str]:
    env_dir = (os.environ.get("VIDEO_READER_SIGLIP_DIR") or "").strip()
    repo_id = (os.environ.get("VIDEO_READER_SIGLIP_REPO") or DEFAULT_SIGLIP_REPO).strip()
    return env_dir, repo_id


def _current_siglip_model_id() -> str:
    env_dir, repo_id = _current_siglip_config_key()
    return f"local:{Path(env_dir).expanduser()}" if env_dir else repo_id


def _resolve_siglip_paths(
    *,
    allow_download: bool = True,
) -> tuple[dict[str, Path] | None, str]:
    """Resolves local paths for SigLIP 2 ONNX vision/text towers and tokenizer.json.

    Checks in order:
    1. Explicit `VIDEO_READER_SIGLIP_DIR` environment directory;
    2. Local HuggingFace cache (`local_files_only=True`, zero network);
    3. Optional one-time HuggingFace download when `allow_download=True`.
    """
    env_dir = (os.environ.get("VIDEO_READER_SIGLIP_DIR") or "").strip()
    if env_dir:
        base = Path(env_dir).expanduser()
        cand = {
            "vision": base / VISION_ONNX_REL if (base / VISION_ONNX_REL).is_file() else base / "vision_model_int8.onnx",
            "text": base / TEXT_ONNX_REL if (base / TEXT_ONNX_REL).is_file() else base / "text_model_int8.onnx",
            "tokenizer": base / TOKENIZER_REL,
        }
        if all(p.is_file() for p in cand.values()):
            return cand, ""
        return None, f"VIDEO_READER_SIGLIP_DIR 缺少必要 ONNX/tokenizer 文件: {base}"

    repo_id = (os.environ.get("VIDEO_READER_SIGLIP_REPO") or DEFAULT_SIGLIP_REPO).strip()
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        return None, f"未安装 huggingface_hub（{exc}）"

    # Pass 1: strictly offline cache lookup (instant, works inside air-gapped sandboxes)
    try:
        paths = {
            "tokenizer": Path(hf_hub_download(repo_id=repo_id, filename=TOKENIZER_REL, local_files_only=True)),
            "vision": Path(hf_hub_download(repo_id=repo_id, filename=VISION_ONNX_REL, local_files_only=True)),
            "text": Path(hf_hub_download(repo_id=repo_id, filename=TEXT_ONNX_REL, local_files_only=True)),
        }
        return paths, ""
    except Exception:
        if not allow_download:
            return None, f"本地尚未缓存 SigLIP2 权重（{repo_id}）"

    # Pass 2: download once when permitted & online
    try:
        paths = {
            "tokenizer": Path(hf_hub_download(repo_id=repo_id, filename=TOKENIZER_REL)),
            "vision": Path(hf_hub_download(repo_id=repo_id, filename=VISION_ONNX_REL)),
            "text": Path(hf_hub_download(repo_id=repo_id, filename=TEXT_ONNX_REL)),
        }
        return paths, ""
    except Exception as exc:
        return None, f"SigLIP2 权重下载/加载失败（{exc}）"


class _Siglip2Engine:
    """Pure ONNXRuntime + HuggingFace `tokenizers` SigLIP 2 inference engine (zero PyTorch)."""

    def __init__(self, vision_path: Path, text_path: Path, tokenizer_path: Path, model_id: str) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        cpu_n = os.cpu_count() or 4
        intra = min(8, max(2, cpu_n // 4))
        so = ort.SessionOptions()
        so.log_severity_level = 4
        so.enable_cpu_mem_arena = True
        so.intra_op_num_threads = intra
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.model_id = model_id
        self.vis_sess = ort.InferenceSession(str(vision_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.txt_sess = ort.InferenceSession(str(text_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.vis_input_name = self.vis_sess.get_inputs()[0].name
        self.txt_input_name = self.txt_sess.get_inputs()[0].name
        self.embed_dim = 768
        for out_meta in self.vis_sess.get_outputs():
            shp = getattr(out_meta, "shape", None)
            if isinstance(shp, (list, tuple)) and len(shp) == 2 and isinstance(shp[1], int) and shp[1] > 0:
                self.embed_dim = int(shp[1])
                break
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.eos_id = self.tokenizer.token_to_id("<eos>")
        if self.eos_id is None:
            self.eos_id = 1
        self.pad_id = self.tokenizer.token_to_id("<pad>")
        if self.pad_id is None:
            self.pad_id = 0

    @staticmethod
    def _preprocess_bgr(img_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_im = Image.fromarray(rgb).resize((224, 224), Image.Resampling.BILINEAR)
        arr = np.asarray(pil_im, dtype=np.float32) * (1.0 / 255.0)
        arr = (arr - 0.5) * 2.0  # mean=0.5, std=0.5 -> [-1, 1]
        return arr.transpose(2, 0, 1)

    def encode_images(self, image_paths: list[str], batch_size: int = 8) -> tuple[np.ndarray, list[int]]:
        """Encodes valid image paths into L2-normalized `(K, D)` float32 embeddings + kept original indices."""
        tensors: list[np.ndarray] = []
        kept_idx: list[int] = []
        for idx, p in enumerate(image_paths):
            bgr = _load_image_without_badge(p)
            if bgr is None:
                continue
            tensors.append(self._preprocess_bgr(bgr))
            kept_idx.append(idx)
        if not tensors:
            return np.zeros((0, self.embed_dim), dtype=np.float32), []

        chunks: list[np.ndarray] = []
        for st in range(0, len(tensors), max(1, int(batch_size))):
            batch = np.stack(tensors[st : st + batch_size], axis=0).astype(np.float32, copy=False)
            outs = self.vis_sess.run(None, {self.vis_input_name: batch})
            emb = next((o for o in outs if o.ndim == 2), outs[-1]).astype(np.float32, copy=False)
            norms = np.maximum(1e-8, np.linalg.norm(emb, axis=-1, keepdims=True))
            chunks.append(emb / norms)
        return np.concatenate(chunks, axis=0), kept_idx

    def _tokenize_batch(self, texts: list[str], max_len: int = 64) -> np.ndarray:
        rows: list[list[int]] = []
        for t in texts:
            enc = self.tokenizer.encode((t or "").strip().lower(), add_special_tokens=True)
            ids = list(enc.ids)[:max_len]
            if not ids or ids[-1] != self.eos_id:
                if len(ids) >= max_len:
                    ids[-1] = self.eos_id
                else:
                    ids.append(self.eos_id)
            if len(ids) < max_len:
                ids.extend([self.pad_id] * (max_len - len(ids)))
            rows.append(ids[:max_len])
        return np.asarray(rows, dtype=np.int64)

    def encode_query(self, query: str) -> np.ndarray:
        """Encodes a Chinese or English visual concept query directly -> `(D,)` unit vector."""
        q = (query or "").strip()
        if not q:
            return np.zeros((self.embed_dim,), dtype=np.float32)
        inp = self._tokenize_batch([q])
        outs = self.txt_sess.run(None, {self.txt_input_name: inp})
        emb = next((o for o in outs if o.ndim == 2), outs[-1]).astype(np.float32, copy=False)[0]
        norm = float(np.linalg.norm(emb))
        return (emb / max(1e-8, norm)).astype(np.float32)


def get_siglip_engine(*, allow_download: bool = True) -> tuple[_Siglip2Engine | None, str]:
    """Lazily initializes and caches the local ONNX SigLIP 2 engine."""
    global _SIGLIP_ENGINE_SINGLETON, _SIGLIP_ENGINE_ERROR, _SIGLIP_LOADED_KEY
    cfg_key = _current_siglip_config_key()
    if _SIGLIP_ENGINE_SINGLETON is not None and _SIGLIP_LOADED_KEY == cfg_key:
        return _SIGLIP_ENGINE_SINGLETON, ""
    if _SIGLIP_LOADED_KEY != cfg_key:
        _SIGLIP_ENGINE_SINGLETON = None
        _SIGLIP_ENGINE_ERROR = ""

    paths, err = _resolve_siglip_paths(allow_download=allow_download)
    if paths is None:
        _SIGLIP_ENGINE_ERROR = err
        return None, err

    try:
        model_id = _current_siglip_model_id()
        _SIGLIP_ENGINE_SINGLETON = _Siglip2Engine(
            vision_path=paths["vision"],
            text_path=paths["text"],
            tokenizer_path=paths["tokenizer"],
            model_id=model_id,
        )
        _SIGLIP_LOADED_KEY = cfg_key
        _SIGLIP_ENGINE_ERROR = ""
        return _SIGLIP_ENGINE_SINGLETON, ""
    except Exception as exc:
        _SIGLIP_ENGINE_ERROR = f"SigLIP2 ONNX 初始化失败: {exc}"
        logger.warning(_SIGLIP_ENGINE_ERROR)
        return None, _SIGLIP_ENGINE_ERROR


def _keyframes_fingerprint(keyframes: list[dict[str, Any]], model_id: str = "") -> str:
    h = hashlib.sha1()
    h.update(f"model={model_id or _current_siglip_model_id()}\n".encode("utf-8", errors="ignore"))
    for kf in keyframes:
        p = str(kf.get("path") or "")
        ts = float(kf.get("timestamp") or 0.0)
        mtime_ns = 0
        fsize = 0
        try:
            st = Path(p).stat()
            mtime_ns = int(st.st_mtime_ns)
            fsize = int(st.st_size)
        except OSError:
            pass
        h.update(f"{kf.get('index', 0)}|{ts:.2f}|{p}|{mtime_ns}|{fsize}\n".encode("utf-8", errors="ignore"))
    return h.hexdigest()[:16]


def _refresh_cached_items(
    cached_items: list[dict[str, Any]],
    live_keyframes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Refreshes mutable display metadata (`state_id`, `change_summary`, `timestamp_label`) from live session."""
    by_path = {str(kf.get("path") or ""): kf for kf in live_keyframes}
    by_idx = {int(kf.get("index") or 0): kf for kf in live_keyframes}
    refreshed: list[dict[str, Any]] = []
    for it in cached_items:
        cur = dict(it)
        live = by_path.get(str(it.get("path") or "")) or by_idx.get(int(it.get("index") or 0))
        if live is not None:
            cur["state_id"] = str(live.get("state_id") or "")
            cur["change_summary"] = str(live.get("change_summary") or "")
            if live.get("timestamp_label"):
                cur["timestamp_label"] = str(live["timestamp_label"])
        refreshed.append(cur)
    return refreshed


def build_or_load_visual_embeddings(
    session: dict[str, Any],
    visual_dir: Path,
    *,
    allow_download: bool = True,
    max_frames: int = 90,
    expected_dim: int = 0,
    force_rebuild: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Lazily computes (or loads cached) float16 SigLIP 2 embeddings for all keyframes of a video.

    Persists compactly to `visual_dir / "siglip_embeddings.npz"` (~46 KB for 30 frames) so repeat
    visual semantic queries execute in <30ms without bloating `session.json`.
    """
    keyframes: list[dict[str, Any]] = [
        kf
        for kf in (session.get("keyframes") or [])[: max(1, int(max_frames))]
        if kf.get("path") and Path(str(kf["path"])).is_file()
    ]
    if not keyframes:
        return None, "该视频暂无可用的关键帧图片。"

    cur_model_id = _current_siglip_model_id()
    fp = _keyframes_fingerprint(keyframes, model_id=cur_model_id)
    cache_file = visual_dir / "siglip_embeddings.npz"
    if (not force_rebuild) and cache_file.is_file():
        try:
            with np.load(cache_file, allow_pickle=False) as data:
                meta = json.loads(str(data["meta_json"]))
                embs = np.asarray(data["embeddings"], dtype=np.float32)
                cached_items = meta.get("items") or []
                dim_ok = (expected_dim <= 0) or (embs.ndim == 2 and embs.shape[1] == expected_dim)
                if (
                    meta.get("fingerprint") == fp
                    and meta.get("engine") == cur_model_id
                    and embs.ndim == 2
                    and embs.shape[0] > 0
                    and embs.shape[1] >= 64
                    and dim_ok
                    and embs.shape[0] == len(cached_items)
                    and bool(np.all(np.isfinite(embs)))
                ):
                    return {
                        "engine": cur_model_id,
                        "frame_count": int(embs.shape[0]),
                        "elapsed_sec": 0.0,
                        "cached": True,
                        "embeddings": embs,
                        "items": _refresh_cached_items(cached_items, keyframes),
                    }, ""
        except Exception as exc:
            logger.debug("Ignoring stale/corrupt SigLIP cache %s: %s", cache_file, exc)

    engine, err = get_siglip_engine(allow_download=allow_download)
    if engine is None:
        return None, err

    t0 = time.perf_counter()
    paths = [str(kf["path"]) for kf in keyframes]
    embs, kept = engine.encode_images(paths)
    if embs.ndim != 2 or embs.shape[0] == 0 or not bool(np.all(np.isfinite(embs))):
        return None, "关键帧图像编码失败。"

    items = [
        {
            "index": int(keyframes[i].get("index") or 0),
            "timestamp": float(keyframes[i].get("timestamp") or 0.0),
            "timestamp_label": str(
                keyframes[i].get("timestamp_label") or format_timestamp(float(keyframes[i].get("timestamp") or 0.0))
            ),
            "state_id": str(keyframes[i].get("state_id") or ""),
            "path": str(keyframes[i].get("path") or ""),
            "change_summary": str(keyframes[i].get("change_summary") or ""),
        }
        for i in kept
    ]
    elapsed = round(time.perf_counter() - t0, 2)

    tmp_file = visual_dir / f"siglip_embeddings.{os.getpid()}.tmp.npz"
    try:
        visual_dir.mkdir(parents=True, exist_ok=True)
        meta_json = json.dumps({"fingerprint": fp, "engine": engine.model_id, "items": items}, ensure_ascii=False)
        np.savez_compressed(
            tmp_file,
            embeddings=embs.astype(np.float16),
            meta_json=np.array(meta_json),
        )
        os.replace(tmp_file, cache_file)
    except OSError as exc:
        logger.debug("Could not persist SigLIP embeddings to %s: %s", cache_file, exc)
        tmp_file.unlink(missing_ok=True)

    return {
        "engine": engine.model_id,
        "frame_count": len(items),
        "elapsed_sec": elapsed,
        "cached": False,
        "embeddings": embs,
        "items": items,
    }, ""


def search_visual_semantic(
    session: dict[str, Any],
    visual_dir: Path,
    query: str,
    target: ResolvedVideoTarget,
    *,
    top_k: int = 6,
    min_sim: float = 0.068,
    min_z: float | None = None,
    allow_download: bool = True,
) -> tuple[list[str], str, dict[str, Any]]:
    """Performs zero-shot Chinese/English visual concept search over all keyframes using local SigLIP 2 ONNX.

    Returns `(formatted_markdown_hits, status_note, telemetry_dict)`.
    """
    raw_q = (query or "").strip()
    if not raw_q:
        return [], "", {}

    engine, err2 = get_siglip_engine(allow_download=allow_download)
    if engine is None:
        return [], err2, {}

    exp_dim = int(getattr(engine, "embed_dim", 768) or 768)
    index, err = build_or_load_visual_embeddings(
        session, visual_dir, allow_download=allow_download, expected_dim=exp_dim
    )
    if index is None:
        return [], err, {}

    t0 = time.perf_counter()
    q_vec = engine.encode_query(raw_q)
    embs: np.ndarray = index["embeddings"]
    if embs.ndim != 2 or embs.shape[0] == 0 or embs.shape[1] != q_vec.shape[0] or not bool(np.all(np.isfinite(embs))):
        index, err = build_or_load_visual_embeddings(
            session, visual_dir, allow_download=allow_download, expected_dim=int(q_vec.shape[0]), force_rebuild=True
        )
        if index is None:
            return [], err, {}
        embs = index["embeddings"]
    sims = (embs @ q_vec).astype(np.float32)
    q_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    if sims.size == 0 or not bool(np.all(np.isfinite(sims))):
        return [], "", {"query_ms": q_ms}

    mean_s = float(np.mean(sims))
    std_s = float(np.std(sims))
    degenerate_dist = sims.size <= 2 or std_s < 1e-3
    order = np.argsort(-sims, kind="stable")
    items: list[dict[str, Any]] = index["items"]

    hits: list[str] = []
    limit = max(1, int(top_k))
    top_sim = float(sims[order[0]])
    for rank_i in order:
        if len(hits) >= limit:
            break
        sim = float(sims[rank_i])
        if sim < min_sim:
            break
        if degenerate_dist:
            conf_lbl = "高相关" if sim >= 0.115 else ("相关" if sim >= 0.088 else "候选")
            conf_detail = conf_lbl
        else:
            z = (sim - mean_s) / std_s
            if min_z is not None and z < float(min_z):
                continue
            if sim >= 0.115 and z >= 1.25:
                conf_lbl = "高相关"
            elif sim >= 0.088 and z >= 0.75:
                conf_lbl = "相关"
            else:
                conf_lbl = "候选"
            conf_detail = f"{conf_lbl}，z={z:+.1f}"
        it = items[int(rank_i)]
        ts = float(it.get("timestamp") or 0.0)
        ts_lbl = str(it.get("timestamp_label") or format_timestamp(ts))
        link = build_timestamp_url(target, ts)
        sid = f" `{it['state_id']}`" if it.get("state_id") else ""
        kf_num = int(it.get("index") or 0)
        chg = f" | {it['change_summary']}" if it.get("change_summary") else ""
        hits.append(
            f"- [`{ts_lbl}`]({link}) **#{kf_num:02d}**{sid} 语义匹配 `{sim:.3f}`（{conf_detail}）{chg}\n"
            f"  - 关键帧: `{it.get('path', '')}`"
        )

    low_conf_tip = "；当前最高相似度偏低，仅作视觉候选，请看图核验该概念是否实际出现" if (hits and top_sim < 0.095) else ""
    if index.get("cached"):
        note = f"（复用已缓存 SigLIP2 帧向量 {index['frame_count']} 帧，检索耗时 {q_ms}ms{low_conf_tip}）"
    else:
        note = f"（已为 {index['frame_count']} 张关键帧建立本地 SigLIP2 语义向量，编码耗时 {index['elapsed_sec']}s + 检索 {q_ms}ms，后续检索 <30ms{low_conf_tip}）"

    telemetry = {
        "frame_count": index["frame_count"],
        "cached": bool(index.get("cached")),
        "encode_sec": index.get("elapsed_sec", 0.0),
        "query_ms": q_ms,
        "top_sim": round(top_sim, 4),
    }
    return hits, note, telemetry
