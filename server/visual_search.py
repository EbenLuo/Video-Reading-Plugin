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
_SIGLIP_CHECKED = False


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

    def encode_images(self, image_paths: list[str], batch_size: int = 16) -> tuple[np.ndarray, list[int]]:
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
            return np.zeros((0, 768), dtype=np.float32), []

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
            if self.eos_id not in ids:
                if len(ids) >= max_len:
                    ids[-1] = self.eos_id
                else:
                    ids.append(self.eos_id)
            if len(ids) < max_len:
                ids.extend([self.pad_id] * (max_len - len(ids)))
            rows.append(ids[:max_len])
        return np.asarray(rows, dtype=np.int64)

    def encode_query(self, query: str) -> np.ndarray:
        """Encodes a Chinese or English visual concept query with lightweight prompt ensembling -> `(D,)` unit vector."""
        q = (query or "").strip()
        if not q:
            return np.zeros((768,), dtype=np.float32)
        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", q))
        if has_cjk:
            prompts = [q, f"一张包含{q}的画面"]
        else:
            prompts = [q, f"a screenshot of {q}"]
        inp = self._tokenize_batch(prompts)
        outs = self.txt_sess.run(None, {self.txt_input_name: inp})
        emb = next((o for o in outs if o.ndim == 2), outs[-1]).astype(np.float32, copy=False)
        emb = emb / np.maximum(1e-8, np.linalg.norm(emb, axis=-1, keepdims=True))
        # Weighted average favoring the direct query slightly over the template
        merged = 0.65 * emb[0] + 0.35 * emb[1]
        norm = float(np.linalg.norm(merged))
        return (merged / max(1e-8, norm)).astype(np.float32)


def get_siglip_engine(*, allow_download: bool = True) -> tuple[_Siglip2Engine | None, str]:
    """Lazily initializes and caches the local ONNX SigLIP 2 engine."""
    global _SIGLIP_ENGINE_SINGLETON, _SIGLIP_ENGINE_ERROR, _SIGLIP_CHECKED
    if _SIGLIP_ENGINE_SINGLETON is not None:
        return _SIGLIP_ENGINE_SINGLETON, ""
    if _SIGLIP_CHECKED and not allow_download:
        return None, _SIGLIP_ENGINE_ERROR

    paths, err = _resolve_siglip_paths(allow_download=allow_download)
    if paths is None:
        _SIGLIP_CHECKED = True
        _SIGLIP_ENGINE_ERROR = err
        return None, err

    try:
        repo_id = (os.environ.get("VIDEO_READER_SIGLIP_REPO") or DEFAULT_SIGLIP_REPO).strip()
        _SIGLIP_ENGINE_SINGLETON = _Siglip2Engine(
            vision_path=paths["vision"],
            text_path=paths["text"],
            tokenizer_path=paths["tokenizer"],
            model_id=repo_id,
        )
        _SIGLIP_CHECKED = True
        _SIGLIP_ENGINE_ERROR = ""
        return _SIGLIP_ENGINE_SINGLETON, ""
    except Exception as exc:
        _SIGLIP_CHECKED = True
        _SIGLIP_ENGINE_ERROR = f"SigLIP2 ONNX 初始化失败: {exc}"
        logger.warning(_SIGLIP_ENGINE_ERROR)
        return None, _SIGLIP_ENGINE_ERROR


def _keyframes_fingerprint(keyframes: list[dict[str, Any]]) -> str:
    h = hashlib.sha1()
    for kf in keyframes:
        p = str(kf.get("path") or "")
        ts = float(kf.get("timestamp") or 0.0)
        h.update(f"{kf.get('index', 0)}|{ts:.2f}|{p}\n".encode("utf-8", errors="ignore"))
    return h.hexdigest()[:16]


def build_or_load_visual_embeddings(
    session: dict[str, Any],
    visual_dir: Path,
    *,
    allow_download: bool = True,
    max_frames: int = 90,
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

    fp = _keyframes_fingerprint(keyframes)
    cache_file = visual_dir / "siglip_embeddings.npz"
    if cache_file.is_file():
        try:
            with np.load(cache_file, allow_pickle=False) as data:
                meta = json.loads(str(data["meta_json"]))
                if meta.get("fingerprint") == fp and data["embeddings"].shape[0] == len(meta.get("items") or []):
                    return {
                        "engine": meta.get("engine", DEFAULT_SIGLIP_REPO),
                        "frame_count": int(data["embeddings"].shape[0]),
                        "elapsed_sec": 0.0,
                        "cached": True,
                        "embeddings": data["embeddings"].astype(np.float32),
                        "items": meta["items"],
                    }, ""
        except Exception as exc:
            logger.debug("Ignoring stale/corrupt SigLIP cache %s: %s", cache_file, exc)

    engine, err = get_siglip_engine(allow_download=allow_download)
    if engine is None:
        return None, err

    t0 = time.perf_counter()
    paths = [str(kf["path"]) for kf in keyframes]
    embs, kept = engine.encode_images(paths)
    if embs.shape[0] == 0:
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

    try:
        visual_dir.mkdir(parents=True, exist_ok=True)
        meta_json = json.dumps({"fingerprint": fp, "engine": engine.model_id, "items": items}, ensure_ascii=False)
        np.savez_compressed(
            cache_file,
            embeddings=embs.astype(np.float16),
            meta_json=np.array(meta_json),
        )
    except OSError as exc:
        logger.debug("Could not persist SigLIP embeddings to %s: %s", cache_file, exc)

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
    min_sim: float = 0.035,
    allow_download: bool = True,
) -> tuple[list[str], str, dict[str, Any]]:
    """Performs zero-shot Chinese/English visual concept search over all keyframes using local SigLIP 2 ONNX.

    Returns `(formatted_markdown_hits, status_note, telemetry_dict)`.
    """
    raw_q = (query or "").strip()
    if not raw_q:
        return [], "", {}

    index, err = build_or_load_visual_embeddings(session, visual_dir, allow_download=allow_download)
    if index is None:
        return [], err, {}

    engine, err2 = get_siglip_engine(allow_download=allow_download)
    if engine is None:
        return [], err2, {}

    t0 = time.perf_counter()
    q_vec = engine.encode_query(raw_q)
    embs: np.ndarray = index["embeddings"]
    sims = (embs @ q_vec).astype(np.float32)
    q_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    if sims.size == 0:
        return [], "", {"query_ms": q_ms}

    mean_s = float(np.mean(sims))
    std_s = float(np.std(sims))
    order = np.argsort(-sims)
    items: list[dict[str, Any]] = index["items"]

    hits: list[str] = []
    limit = max(1, int(top_k))
    top_sim = float(sims[order[0]])
    for rank_i in order[:limit]:
        sim = float(sims[rank_i])
        if sim < min_sim and len(hits) >= 1:
            break
        if sim < min_sim * 0.5:
            break
        z = (sim - mean_s) / max(1e-4, std_s)
        conf_lbl = "高相关" if z >= 1.25 else ("相关" if z >= 0.45 else "候选")
        it = items[int(rank_i)]
        ts = float(it.get("timestamp") or 0.0)
        ts_lbl = str(it.get("timestamp_label") or format_timestamp(ts))
        link = build_timestamp_url(target, ts)
        sid = f" `{it['state_id']}`" if it.get("state_id") else ""
        kf_num = int(it.get("index") or 0)
        chg = f" | {it['change_summary']}" if it.get("change_summary") else ""
        hits.append(
            f"- [`{ts_lbl}`]({link}) **#{kf_num:02d}**{sid} 语义匹配 `{sim:.3f}`（{conf_lbl}，z={z:+.1f}）{chg}\n"
            f"  - 关键帧: `{it.get('path', '')}`"
        )

    if index.get("cached"):
        note = f"（复用已缓存 SigLIP2 帧向量 {index['frame_count']} 帧，检索耗时 {q_ms}ms）"
    else:
        note = f"（已为 {index['frame_count']} 张关键帧建立本地 SigLIP2 语义向量，编码耗时 {index['elapsed_sec']}s + 检索 {q_ms}ms，后续检索 <30ms）"

    telemetry = {
        "frame_count": index["frame_count"],
        "cached": bool(index.get("cached")),
        "encode_sec": index.get("elapsed_sec", 0.0),
        "query_ms": q_ms,
        "top_sim": round(top_sim, 4),
    }
    return hits, note, telemetry
