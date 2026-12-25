"""Pillar 2 Tier-2: Open-Vocabulary Entity Detection (YOLOE) + Cross-Occlusion Object Permanence (SAM 2.1-tiny).

Audit-hardened Blackwell sm_120 zero-compile design:
- Detector: Ultralytics `YOLOE` (`yoloe-11s-seg.pt` + `mobileclip_blt.ts`, ~128 MB VRAM) via `ModelHost`.
  Supports arbitrary open-vocabulary prompts (`"person, bicycle, wrench, red cup"`).
- Tracker: HF `transformers` `Sam2VideoModel` (`facebook/sam2.1-hiera-tiny`, BF16, CPU state offload,
  ~416 MB VRAM) via `ModelHost` — propagates identity-locked masks across occlusions & re-entries.
- Outputs structured per-entity trajectories, `visible_spans`, `occlusion_events` (disappear/reappear
  timestamps & locations), and a visual mask-overlay verification grid (`entities_overlay.jpg`).
"""

from __future__ import annotations

import gc
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .camera_motion import _normalize_rgb_u8
from .clip_bundle import _load_ui_font
from .config import apply_l3_cache_env
from .model_host import ModelHost, get_model_host

logger = logging.getLogger("video_reader.l3.entity_tracker")

DEFAULT_SAM2_MODEL_ID = "facebook/sam2.1-hiera-tiny"
DEFAULT_OPEN_VOCAB_PROMPTS = [
    "person",
    "hand",
    "vehicle",
    "bicycle",
    "animal",
    "ball",
    "tool",
    "cup",
    "screen",
    "robot",
]

_CWD_LOCK = threading.Lock()

_ENTITY_COLORS_RGB = [
    (255, 80, 80),
    (70, 220, 120),
    (80, 160, 255),
    (255, 200, 60),
    (220, 100, 255),
    (60, 230, 230),
]


def _box_iou(a: list[float], b: list[float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def _direction_label(dx: float, dy: float, thresh: float = 0.03) -> str:
    if math.hypot(dx, dy) < thresh:
        return "stationary"
    ang = math.degrees(math.atan2(-dy, dx))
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


_AUTO_PROMPT_TOKENS = {"auto", "auto_discover", "prompt_free"}


def has_auto_prompt_token(prompts: str | list[str] | None) -> bool:
    """Returns True when prompts explicitly include an auto-discovery token (e.g. `auto`)."""
    if prompts is None:
        return True
    if isinstance(prompts, str):
        items = [p.strip().lower() for p in prompts.replace(";", ",").replace("，", ",").split(",") if p.strip()]
    else:
        items = [str(p).strip().lower() for p in prompts if str(p).strip()]
    return (not items) or any(x in _AUTO_PROMPT_TOKENS for x in items)


def has_explicit_prompts(prompts: str | list[str] | None) -> bool:
    """Returns True only when the caller supplied at least one explicit non-auto prompt token."""
    if prompts is None:
        return False
    if isinstance(prompts, str):
        items = [p.strip() for p in prompts.replace(";", ",").replace("，", ",").split(",")]
    else:
        items = [str(p).strip() for p in prompts]
    cleaned = [x for x in items if x and x.lower() not in _AUTO_PROMPT_TOKENS]
    return bool(cleaned)


def parse_entity_prompts(prompts: str | list[str] | None) -> list[str]:
    """Parses comma/semicolon-separated or list prompts into clean deduplicated tokens (stripping auto tokens)."""
    if prompts is None:
        return list(DEFAULT_OPEN_VOCAB_PROMPTS)
    if isinstance(prompts, str):
        raw_items = [p.strip() for p in prompts.replace(";", ",").replace("，", ",").split(",")]
    else:
        raw_items = [str(p).strip() for p in prompts]
    seen: set[str] = set()
    out: list[str] = []
    for item in raw_items:
        low = item.lower()
        if item and low not in _AUTO_PROMPT_TOKENS and low not in seen:
            seen.add(low)
            out.append(item)
    return out or list(DEFAULT_OPEN_VOCAB_PROMPTS)


def _cleanup_ultralytics_model(model: Any) -> None:
    """Releases Ultralytics YOLO/YOLOE/Pose GPU tensors cleanly (moves weights to CPU & drops predictor/PE)."""
    if model is None:
        return
    try:
        inner = getattr(model, "model", None)
        if inner is not None and hasattr(inner, "pe"):
            inner.pe = None
        if hasattr(model, "predictor"):
            pred = getattr(model, "predictor", None)
            pm = getattr(pred, "model", None) if pred is not None else None
            if pm is not None and hasattr(pm, "to"):
                pm.to("cpu")
            model.predictor = None
        if hasattr(model, "to"):
            model.to("cpu")
        elif inner is not None and hasattr(inner, "to"):
            inner.to("cpu")
    except Exception:
        pass


def _park_ultralytics_model_to_cpu(model: Any) -> Any:
    """Non-destructively parks fixed-vocab Ultralytics YOLO/YOLOE-PF/Pose on CPU (0 MB VRAM, preserves `pe`)."""
    if model is None:
        return None
    pred = getattr(model, "predictor", None)
    if pred is not None:
        pm = getattr(pred, "model", None)
        if pm is not None and hasattr(pm, "to"):
            try:
                pm.to("cpu")
            except Exception:
                pass
        try:
            model.predictor = None
        except Exception:
            pass
    inner = getattr(model, "model", None)
    if hasattr(model, "to"):
        model.to("cpu")
    elif inner is not None and hasattr(inner, "to"):
        inner.to("cpu")
    # Move any non-buffer CUDA tensor attributes on `inner` and its submodules (e.g. `pe`) without deleting them!
    if inner is not None:
        try:
            import torch

            for k, v in list(vars(inner).items()):
                if isinstance(v, torch.Tensor) and v.is_cuda:
                    setattr(inner, k, v.to("cpu"))
            if hasattr(inner, "modules"):
                for mod in inner.modules():
                    for k, v in list(vars(mod).items()):
                        if isinstance(v, torch.Tensor) and v.is_cuda:
                            setattr(mod, k, v.to("cpu"))
        except Exception:
            pass
    return model


def _unpark_ultralytics_model_for_gpu(model: Any, _device: str) -> Any:
    """Leaves Ultralytics wrapper in exact freshly-loaded CPU state so `.predict(device=0)` fuses/transfers bit-identically."""
    return model


def _find_yoloe_pf_weights() -> Path | None:
    paths = apply_l3_cache_env()
    for name in ("yoloe-26s-seg-pf.pt", "yoloe-11s-seg-pf.pt"):
        p = paths.weights_dir / name
        if p.is_file() and p.stat().st_size >= 10_000_000:
            return p
    return None


def _load_yoloe_pf_model(weights_path: Path) -> Any:
    from ultralytics import YOLOE  # type: ignore[import-not-found]

    with _CWD_LOCK:
        old_cwd = os.getcwd()
        os.chdir(str(weights_path.parent))
        try:
            return YOLOE(str(weights_path))
        finally:
            os.chdir(old_cwd)


# Universal RAM++ background-scene / terrain / weather / abstract-verb tags that are NEVER trackable foreground objects.
# Deliberately excludes ambiguous nouns (`bank`, `water`, `house`, `tree`, `door`, `station`, `plant`, `frame`, `picture`,
# `sign`, `poster`, `banner`, `light`, `rock`, `stone`, `track`, `ski`, `skate`, `surf`, `blind`) to avoid deleting real objects.
_PF_SCENE_AND_VERB_STOPWORDS = {
    "sky",
    "cloud",
    "clouds",
    "sun",
    "moon",
    "rainbow",
    "fog",
    "mist",
    "rain",
    "snow",
    "sea",
    "ocean",
    "water",
    "submarine water",
    "bay",
    "rapid",
    "river",
    "lake",
    "pond",
    "pool",
    "wave",
    "waves",
    "beach",
    "sand",
    "desert",
    "ground",
    "earth",
    "dirt",
    "mud",
    "soil",
    "grass",
    "grassland",
    "hardwood",
    "lawn",
    "meadow",
    "field",
    "pasture",
    "turf",
    "road",
    "street",
    "highway",
    "pavement",
    "sidewalk",
    "path",
    "trail",
    "dirt track",
    "runway",
    "airport",
    "parking lot",
    "parking garage",
    "courtyard",
    "plaza",
    "city square",
    "park",
    "garden",
    "forest",
    "woods",
    "jungle",
    "nature",
    "paradise",
    "landscape",
    "scenery",
    "mountain",
    "hill",
    "hill station",
    "caribbean",
    "cliff",
    "boulder",
    "wall",
    "floor",
    "ceiling",
    "roof",
    "building",
    "structure",
    "bridge",
    "fence",
    "railing",
    "gate",
    "window",
    "room",
    "playroom",
    "hallway",
    "studio",
    "stage",
    "concert",
    "rock concert",
    "museum",
    "natural history museum",
    "activity",
    "supermarket",
    "store",
    "shop",
    "market",
    "court",
    "stadium",
    "arena",
    "neighborhood",
    "city",
    "town",
    "village",
    "bush",
    "shrub",
    "foliage",
    "sunlight",
    "reflection",
    "background",
    "blur",
    "wide",
    "close-up",
    "remove",
    "assemble",
    "leak",
    "call",
    "carry",
    "squeeze",
    "massage",
    "run",
    "walk",
    "jump",
    "sit",
    "stand",
    "fly",
    "swim",
    "ride",
    "drive",
    "play",
    "hold",
    "throw",
    "catch",
    "kick",
    "hit",
    "push",
    "pull",
    "cut",
    "open",
    "close",
    "compete",
    "race",
    "fight",
    "practice",
    "perform",
    "exercise",
    "stretch",
    "aim",
    "shoot",
    "climb",
    "dive",
    "dance",
    "spin",
    "twirl",
    "laugh",
    "smile",
}

# Unambiguous English environment/terrain/architecture head nouns (final token of multi-word scene phrases
# like "desert road", "mountain landscape", "city street", "pine forest") — excludes ambiguous object head nouns!
_PF_SCENE_HEAD_NOUNS = {
    "sky",
    "cloud",
    "clouds",
    "fog",
    "mist",
    "sea",
    "ocean",
    "river",
    "lake",
    "pond",
    "beach",
    "coast",
    "shore",
    "sand",
    "desert",
    "ground",
    "dirt",
    "mud",
    "soil",
    "grass",
    "lawn",
    "meadow",
    "field",
    "pasture",
    "turf",
    "road",
    "street",
    "highway",
    "pavement",
    "sidewalk",
    "avenue",
    "boulevard",
    "lane",
    "alley",
    "trail",
    "runway",
    "airport",
    "courtyard",
    "plaza",
    "park",
    "garden",
    "yard",
    "forest",
    "woods",
    "jungle",
    "grove",
    "orchard",
    "farm",
    "ranch",
    "plantation",
    "vineyard",
    "embankment",
    "riverbank",
    "canal",
    "stream",
    "creek",
    "waterfall",
    "marsh",
    "swamp",
    "wetland",
    "prairie",
    "savanna",
    "terrain",
    "countryside",
    "wilderness",
    "skyline",
    "shoreline",
    "waterfront",
    "pathway",
    "walkway",
    "driveway",
    "roadway",
    "freeway",
    "staircase",
    "stairs",
    "terrace",
    "patio",
    "balcony",
    "nature",
    "landscape",
    "scenery",
    "horizon",
    "mountain",
    "mountains",
    "hill",
    "hills",
    "slope",
    "cliff",
    "valley",
    "canyon",
    "ridge",
    "wall",
    "floor",
    "ceiling",
    "roof",
    "building",
    "bridge",
    "aqueduct",
    "viaduct",
    "overpass",
    "underpass",
    "parapet",
    "atrium",
    "window",
    "close-up",
    "fence",
    "railing",
    "room",
    "hallway",
    "lobby",
    "aisle",
    "corridor",
    "warehouse",
    "foyer",
    "interior",
    "exterior",
    "facade",
    "chamber",
    "shaft",
    "balustrade",
    "colonnade",
    "archway",
    "obelisk",
    "riverbed",
    "crypt",
    "cathedral",
    "mausoleum",
    "studio",
    "arena",
    "stadium",
    "court",
    "neighborhood",
    "city",
    "town",
    "village",
    "foliage",
    "background",
}


def _is_pf_scene_or_verb_label(lbl: str) -> bool:
    low = lbl.strip().lower()
    if not low:
        return True
    if low in _PF_SCENE_AND_VERB_STOPWORDS:
        return True
    head = low.split()[-1]
    return head in _PF_SCENE_HEAD_NOUNS


def detect_entities_yoloe_pf(
    frames_rgb: list[np.ndarray],
    *,
    anchor_indices: list[int] | None = None,
    conf_thresh: float = 0.20,
    max_entities: int = 12,
    use_gpu: bool = True,
    host: ModelHost | None = None,
    unload_after: bool = True,
    return_masks: bool = True,
    aux_masks_out: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Runs native 4,585-class Prompt-Free YOLOE (`yoloe-26s-seg-pf.pt`, zero MobileCLIP) with pixel masks.

    Applies general geometric scene-slab rejection and universal scene/verb stopword filtering so
    RAM++ full-frame place tags never crowd out real foreground objects. Returns `[]` cleanly with
    `backend="yoloe_pf_unavailable"` if no `-pf.pt` weights are cached locally so callers can fall back.
    """
    t0 = time.perf_counter()
    if not frames_rgb or int(max_entities) <= 0:
        return [], {"backend": "none", "detections": 0, "elapsed_sec": 0.0, "vram_telemetry": {}}

    pf_weights = _find_yoloe_pf_weights()
    if pf_weights is None:
        return [], {
            "backend": "yoloe_pf_unavailable",
            "detections": 0,
            "elapsed_sec": 0.0,
            "vram_telemetry": {},
        }

    norm_frames = [_normalize_rgb_u8(f) for f in frames_rgb]
    n_frames = len(norm_frames)
    if anchor_indices is None:
        cand_idxs = [0]
        if n_frames >= 9:
            cand_idxs.append(n_frames // 3)
        if n_frames >= 15:
            cand_idxs.append((2 * n_frames) // 3)
        anchor_idxs = sorted(set(cand_idxs))
    else:
        anchor_idxs = sorted({max(0, min(n_frames - 1, int(i))) for i in anchor_indices})

    raw_dets: list[dict[str, Any]] = []
    vram_report: dict[str, Any] = {}
    backend_tag = pf_weights.stem.replace("-", "_")

    pf_err: str | None = None
    try:
        import torch

        dev_str = 0 if (use_gpu and torch.cuda.is_available()) else "cpu"
        on_gpu = dev_str == 0
        mh = host or get_model_host()

        with mh.stage(
            "p2_yoloe_pf_detect",
            pf_weights.name,
            lambda: _load_yoloe_pf_model(pf_weights),
            on_gpu=on_gpu,
            unload_after=unload_after,
            cleanup=_cleanup_ultralytics_model,
            park_cpu=_park_ultralytics_model_to_cpu,
            unpark_gpu=_unpark_ultralytics_model_for_gpu,
        ) as (model, rep):
            names = getattr(model, "names", {}) or {}
            preds = r0 = boxes = masks_obj = None
            try:
                for fi in anchor_idxs:
                    rgb = norm_frames[fi]
                    h, w = rgb.shape[:2]
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    # `retina_masks=True` un-letterboxes segmentation masks directly to exact `(h, w)` pixel coordinates!
                    preds = model.predict(
                        bgr, device=dev_str, conf=float(conf_thresh), imgsz=640, retina_masks=True, verbose=False
                    )
                    if not preds:
                        continue
                    r0 = preds[0]
                    boxes = getattr(r0, "boxes", None)
                    if boxes is None or len(boxes) == 0:
                        del preds, r0, boxes
                        preds = r0 = boxes = None
                        continue
                    xyxy_all = boxes.xyxy.detach().float().cpu().numpy()
                    confs = boxes.conf.detach().float().cpu().numpy()
                    clss = boxes.cls.detach().int().cpu().numpy()
                    masks_obj = getattr(r0, "masks", None)
                    masks_np = masks_obj.data.detach().float().cpu().numpy() if (masks_obj is not None and masks_obj.data is not None) else None
                    del preds, r0, boxes, masks_obj
                    preds = r0 = boxes = masks_obj = None

                    for bi in range(len(xyxy_all)):
                        cid = int(clss[bi])
                        lbl = str(names.get(cid, f"obj_{cid}")).strip()
                        cf = float(confs[bi])
                        is_scene_lbl = _is_pf_scene_or_verb_label(lbl)

                        x0, y0, x1, y1 = [float(v) for v in xyxy_all[bi]]
                        x0 = max(0.0, min(float(max(0, w - 2)), x0))
                        y0 = max(0.0, min(float(max(0, h - 2)), y0))
                        x1 = min(float(w), max(x0 + 2.0, x1))
                        y1 = min(float(h), max(y0 + 2.0, y1))
                        bn = [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)]
                        box_area = ((x1 - x0) * (y1 - y0)) / max(1.0, float(w * h))

                        b_sides = int(bn[0] <= 0.02) + int(bn[1] <= 0.02) + int(bn[2] >= 0.98) + int(bn[3] >= 0.98)
                        pm_bool: np.ndarray | None = None
                        mask_area = box_area
                        if masks_np is not None and bi < len(masks_np):
                            raw_m = masks_np[bi]
                            if raw_m.shape != (h, w):
                                pm_bool = cv2.resize(raw_m, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
                            else:
                                pm_bool = raw_m > 0.5
                            if not pm_bool.any():
                                continue
                            mask_area = float(pm_bool.mean())

                        bw_n = bn[2] - bn[0]
                        bh_n = bn[3] - bn[1]
                        is_bg_slab = (
                            mask_area >= 0.62
                            or (b_sides == 4 and mask_area >= 0.35)
                            or (b_sides >= 3 and mask_area >= 0.45)
                            or (b_sides >= 3 and (bw_n >= 0.92 or bh_n >= 0.92) and box_area >= 0.50)
                            or (pm_bool is None and box_area >= 0.72)
                        )
                        if is_scene_lbl or is_bg_slab:
                            # Preserve high-conf architectural/terrain pixel masks so downstream optical-flow
                            # parallax blobs & SAM 2.1 rescue never re-invent a filtered wall/road/floor slab!
                            if aux_masks_out is not None and pm_bool is not None and cf >= 0.45 and mask_area >= 0.02:
                                sm_map = aux_masks_out.setdefault("scene_masks_by_frame", {})
                                prev_sm = sm_map.get(int(fi))
                                sm_map[int(fi)] = pm_bool.copy() if prev_sm is None else np.logical_or(prev_sm, pm_bool)
                            continue

                        # Allow tiny objects (>=0.03% area) like drones/rackets/pucks when conf >= 0.38!
                        if box_area < 0.0003 or (box_area < 0.002 and cf < 0.38):
                            continue
                        if pm_bool is not None and mask_area < 0.00025:
                            continue

                        det_d: dict[str, Any] = {
                            "seed_frame_idx": int(fi),
                            "label": lbl,
                            "conf": round(cf, 4),
                            "bbox_px": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                            "bbox_norm": bn,
                            "area_norm": round(mask_area, 4),
                            "box_area_norm": round(box_area, 4),
                            "border_sides": b_sides,
                            "open_vocab_pf": True,
                        }
                        if return_masks and pm_bool is not None:
                            det_d["_mask"] = pm_bool
                        raw_dets.append(det_d)
                        # Preserve per-anchor raw foreground masks BEFORE cross-anchor `dt <= 6` dedup so
                        # downstream HOI / SAM 2.1 rescue has complete person & existing masks on EVERY anchor!
                        if aux_masks_out is not None and pm_bool is not None and lbl.lower() != "hand":
                            aux_masks_out.setdefault("raw_fg_by_frame", {}).setdefault(int(fi), []).append(
                                {"label": lbl, "bbox_norm": bn, "_mask": pm_bool, "conf": cf}
                            )
                rep.extra.update({"anchors": anchor_idxs, "raw_detections": len(raw_dets), "num_classes": len(names)})
            finally:
                del preds, r0, boxes, masks_obj, model
        vram_report = rep.to_dict()
    except Exception as exc:
        pf_err = str(exc)
        logger.warning("YOLOE prompt-free detection failed (%s); falling back", pf_err)

    if pf_err is not None:
        # Flush AFTER exiting `except:` so `exc.__traceback__` frames holding GPU tensors are already released!
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return [], {
            "backend": "yoloe_pf_failed",
            "detections": 0,
            "error": pf_err,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "vram_telemetry": {},
        }

    # Round-robin across anchor frames with cross-class box/mask deduplication (higher conf beats duplicate RAM++ synonym)
    by_fi: dict[int, list[dict[str, Any]]] = {}
    for d in raw_dets:
        by_fi.setdefault(int(d["seed_frame_idx"]), []).append(d)
    for fi_k in by_fi:
        by_fi[fi_k].sort(key=lambda d: -(float(d["conf"]) * math.sqrt(max(0.015, min(0.30, float(d["area_norm"]))))))

    ordered: list[dict[str, Any]] = []
    keys = sorted(by_fi.keys())
    pos = 0
    while True:
        added = False
        for k_fi in keys:
            if pos < len(by_fi[k_fi]):
                ordered.append(by_fi[k_fi][pos])
                added = True
        if not added:
            break
        pos += 1

    picked: list[dict[str, Any]] = []
    cap = int(max_entities)
    for det in ordered:
        if len(picked) >= cap:
            break
        dup = False
        for s in picked:
            dt = abs(int(s["seed_frame_idx"]) - int(det["seed_frame_idx"]))
            iou = _box_iou(s["bbox_norm"], det["bbox_norm"])
            if dt <= 6 and iou >= 0.58:
                dup = True
                break
            if dt == 0 and "_mask" in s and "_mask" in det:
                ms, md = s["_mask"], det["_mask"]
                inter = float(np.logical_and(ms, md).sum())
                union = float(np.logical_or(ms, md).sum())
                if inter / max(1.0, union) >= 0.58:
                    dup = True
                    break
        if not dup:
            picked.append(det)

    return picked, {
        "backend": backend_tag,
        "weights": pf_weights.name,
        "detections": len(picked),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "vram_telemetry": vram_report,
    }


def _load_yoloe_model() -> Any:
    from ultralytics import YOLOE  # type: ignore[import-not-found]

    paths = apply_l3_cache_env()
    paths.weights_dir.mkdir(parents=True, exist_ok=True)
    weights_path = paths.weights_dir / "yoloe-11s-seg.pt"
    with _CWD_LOCK:
        old_cwd = os.getcwd()
        os.chdir(str(paths.weights_dir))
        try:
            return YOLOE(str(weights_path))
        finally:
            os.chdir(old_cwd)


def detect_entities_yoloe(
    frames_rgb: list[np.ndarray],
    prompts: str | list[str] | None = None,
    *,
    anchor_indices: list[int] | None = None,
    conf_thresh: float = 0.22,
    max_entities: int = 5,
    use_gpu: bool = True,
    host: ModelHost | None = None,
    unload_after: bool = True,
    reserve_hands: bool = False,
    return_masks: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Runs open-vocabulary YOLOE detection on anchor frames and returns deduplicated seed boxes."""
    t0 = time.perf_counter()
    if not frames_rgb or int(max_entities) <= 0:
        return [], {"backend": "none", "detections": 0, "elapsed_sec": 0.0, "vram_telemetry": {}}

    norm_frames = [_normalize_rgb_u8(f) for f in frames_rgb]
    prompt_list = parse_entity_prompts(prompts)
    n_frames = len(norm_frames)
    if anchor_indices is None:
        # Probe frame 0 first (+ 1/3 and 2/3 if long enough, preferring frame 0 seeds for SAM2 propagation)
        cand_idxs = [0]
        if n_frames >= 9:
            cand_idxs.append(n_frames // 3)
        if n_frames >= 15:
            cand_idxs.append((2 * n_frames) // 3)
        anchor_idxs = sorted(set(cand_idxs))
    else:
        anchor_idxs = sorted({max(0, min(n_frames - 1, int(i))) for i in anchor_indices})

    raw_dets: list[dict[str, Any]] = []
    vram_report: dict[str, Any] = {}
    try:
        import torch

        dev_str = 0 if (use_gpu and torch.cuda.is_available()) else "cpu"
        on_gpu = dev_str == 0
        mh = host or get_model_host()
        paths = apply_l3_cache_env()
        paths.weights_dir.mkdir(parents=True, exist_ok=True)

        with mh.stage(
            "p2_yoloe_detect",
            "yoloe-11s-seg.pt",
            _load_yoloe_model,
            on_gpu=on_gpu,
            unload_after=unload_after,
            cleanup=_cleanup_ultralytics_model,
        ) as (model, rep):
            pe = preds = r0 = boxes = masks_obj = None
            try:
                # Scope process-global os.chdir strictly to MobileCLIP text-embedding lookup
                with _CWD_LOCK:
                    old_cwd = os.getcwd()
                    os.chdir(str(paths.weights_dir))
                    try:
                        pe = model.get_text_pe(prompt_list)
                        model.set_classes(prompt_list, pe)
                    finally:
                        os.chdir(old_cwd)

                for fi in anchor_idxs:
                    rgb = norm_frames[fi]
                    h, w = rgb.shape[:2]
                    # Ultralytics expects BGR numpy arrays; use retina_masks when pixel masks are requested
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    preds = model.predict(
                        bgr, device=dev_str, conf=float(conf_thresh), retina_masks=bool(return_masks), verbose=False
                    )
                    if not preds:
                        continue
                    r0 = preds[0]
                    boxes = getattr(r0, "boxes", None)
                    if boxes is None or len(boxes) == 0:
                        del preds, r0, boxes
                        preds = r0 = boxes = None
                        continue
                    xyxy_all = boxes.xyxy.detach().float().cpu().numpy()
                    confs = boxes.conf.detach().float().cpu().numpy()
                    clss = boxes.cls.detach().int().cpu().numpy()
                    masks_obj = getattr(r0, "masks", None) if return_masks else None
                    masks_np = (
                        masks_obj.data.detach().float().cpu().numpy()
                        if (masks_obj is not None and masks_obj.data is not None)
                        else None
                    )
                    del preds, r0, boxes, masks_obj
                    preds = r0 = boxes = masks_obj = None
                    for bi in range(len(xyxy_all)):
                        x0, y0, x1, y1 = [float(v) for v in xyxy_all[bi]]
                        x0 = max(0.0, min(float(max(0, w - 2)), x0))
                        y0 = max(0.0, min(float(max(0, h - 2)), y0))
                        x1 = min(float(w), max(x0 + 2.0, x1))
                        y1 = min(float(h), max(y0 + 2.0, y1))
                        area_norm = ((x1 - x0) * (y1 - y0)) / max(1.0, float(w * h))
                        if area_norm < 0.002:
                            continue
                        cid = int(clss[bi])
                        lbl = prompt_list[cid] if 0 <= cid < len(prompt_list) else f"obj_{cid}"
                        bn_y = [
                            round(x0 / w, 4),
                            round(y0 / h, 4),
                            round(x1 / w, 4),
                            round(y1 / h, 4),
                        ]
                        bs_y = int(bn_y[0] <= 0.02) + int(bn_y[1] <= 0.02) + int(bn_y[2] >= 0.98) + int(bn_y[3] >= 0.98)
                        det_row: dict[str, Any] = {
                            "seed_frame_idx": int(fi),
                            "label": lbl,
                            "conf": round(float(confs[bi]), 4),
                            "bbox_px": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                            "bbox_norm": bn_y,
                            "area_norm": round(area_norm, 4),
                            "border_sides": bs_y,
                        }
                        if return_masks and masks_np is not None and bi < len(masks_np):
                            rm = masks_np[bi]
                            pm = (cv2.resize(rm, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5) if rm.shape != (h, w) else (rm > 0.5)
                            if pm.any():
                                det_row["_mask"] = pm
                                det_row["area_norm"] = round(float(pm.mean()), 4)
                        raw_dets.append(det_row)
                rep.extra.update({"prompts": prompt_list, "anchors": anchor_idxs, "raw_detections": len(raw_dets)})
            finally:
                # Release GPU prompt embeddings and mask tensors BEFORE ModelHost.stage exits
                inner = getattr(model, "model", None)
                if inner is not None and hasattr(inner, "pe"):
                    try:
                        inner.pe = None
                    except Exception:
                        pass
                del pe, preds, r0, boxes, masks_obj, model
        vram_report = rep.to_dict()
    except Exception as exc:
        yoloe_err = str(exc)
        logger.warning("YOLOE open-vocab detection unavailable (%s); returning empty seeds", yoloe_err)
    else:
        yoloe_err = None

    if yoloe_err is not None:
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return [], {
            "backend": "yoloe_unavailable",
            "prompts": prompt_list,
            "detections": 0,
            "error": yoloe_err,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "vram_telemetry": {},
        }

    # Preserve hand detections separately when requested so large frame-0 crowd objects never starve small hands,
    # and round-robin across anchor frames so crowded frame 0 cannot wipe out late-anchor / peak-motion frames.
    hand_raw = [d for d in raw_dets if reserve_hands and str(d.get("label", "")).lower() == "hand"]
    obj_raw = [d for d in raw_dets if not (reserve_hands and str(d.get("label", "")).lower() == "hand")]

    def _dedup_and_cap(dets: list[dict[str, Any]], cap: int, *, round_robin_anchors: bool = True) -> list[dict[str, Any]]:
        if cap <= 0 or not dets:
            return []
        if round_robin_anchors:
            by_fi: dict[int, list[dict[str, Any]]] = {}
            for d in dets:
                by_fi.setdefault(int(d["seed_frame_idx"]), []).append(d)
            for fi_k in by_fi:
                by_fi[fi_k].sort(key=lambda d: -(d["conf"] * math.sqrt(max(0.01, d["area_norm"]))))
            ordered: list[dict[str, Any]] = []
            keys = sorted(by_fi.keys())
            pos = 0
            while True:
                added_any = False
                for k_fi in keys:
                    if pos < len(by_fi[k_fi]):
                        ordered.append(by_fi[k_fi][pos])
                        added_any = True
                if not added_any:
                    break
                pos += 1
        else:
            ordered = sorted(dets, key=lambda d: (d["seed_frame_idx"], -(d["conf"] * math.sqrt(max(0.01, d["area_norm"])))))

        picked: list[dict[str, Any]] = []
        for det in ordered:
            if len(picked) >= cap:
                break
            dup = False
            for s in picked:
                iou = _box_iou(s["bbox_norm"], det["bbox_norm"])
                dt = abs(int(s["seed_frame_idx"]) - int(det["seed_frame_idx"]))
                if s["label"] == det["label"] and dt <= 6 and iou >= 0.45:
                    dup = True
                    break
                # Suppress cross-class multi-label duplicates on the same object across nearby anchors!
                if dt <= 6 and iou >= 0.62:
                    dup = True
                    break
            if not dup:
                picked.append(det)
        return picked

    selected = _dedup_and_cap(obj_raw, int(max_entities), round_robin_anchors=True)
    if hand_raw:
        # Append up to 4 deduplicated hand detections without consuming object slots
        kept_hands = _dedup_and_cap(hand_raw, 4, round_robin_anchors=True)
        selected.extend(kept_hands)

    return selected, {
        "backend": "yoloe_11s_seg",
        "prompts": prompt_list,
        "detections": len(selected),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "vram_telemetry": vram_report,
    }


def _load_sam2_video_bundle(model_id: str = DEFAULT_SAM2_MODEL_ID, device: str = "cuda") -> dict[str, Any]:
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    paths = apply_l3_cache_env()
    cache_dir = str(paths.hf_cache / "hub")
    dtype = (
        torch.bfloat16
        if (device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else (torch.float16 if (device == "cuda" and torch.cuda.is_available()) else torch.float32)
    )
    try:
        proc = Sam2VideoProcessor.from_pretrained(model_id, cache_dir=cache_dir, local_files_only=True)
        model = Sam2VideoModel.from_pretrained(model_id, cache_dir=cache_dir, local_files_only=True, dtype=dtype).to(device).eval()
    except Exception:
        proc = Sam2VideoProcessor.from_pretrained(model_id, cache_dir=cache_dir)
        model = Sam2VideoModel.from_pretrained(model_id, cache_dir=cache_dir, dtype=dtype).to(device).eval()
    return {"model": model, "processor": proc, "dtype": dtype, "device": device}


def _clear_method_lru_cache(fn: Any) -> None:
    """Clears both direct `@lru_cache` functions and HF `@compile_compatible_method_lru_cache` closures."""
    if fn is None:
        return
    if hasattr(fn, "cache_clear"):
        try:
            fn.cache_clear()
        except Exception:
            pass
        return
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            inner = cell.cell_contents
        except ValueError:
            continue
        if hasattr(inner, "cache_clear"):
            try:
                inner.cache_clear()
            except Exception:
                pass


def _clear_sam2_cuda_lru_caches() -> None:
    """Clears HF SAM 2.1 module-level `@compile_compatible_method_lru_cache` CUDA sine/preprocess tables (~32.5 MB alloc)."""
    try:
        from transformers.models.sam2.modeling_sam2 import Sam2SinePositionEmbedding

        _clear_method_lru_cache(getattr(Sam2SinePositionEmbedding, "build_sine_position_embedding", None))
    except Exception:
        pass
    try:
        from transformers.models.sam2_video.modeling_sam2_video import Sam2VideoPositionEmbeddingSine

        _clear_method_lru_cache(getattr(Sam2VideoPositionEmbeddingSine, "build_sine_position_embedding", None))
    except Exception:
        pass
    try:
        from transformers.image_processing_backends import TorchvisionBackend

        _clear_method_lru_cache(getattr(TorchvisionBackend, "_fuse_mean_std_and_rescale_factor", None))
    except Exception:
        pass


def _park_sam2_bundle_to_cpu(bundle: Any) -> Any:
    """Moves SAM 2.1 model weights to CPU and clears HF CUDA sine caches WITHOUT destroying `bundle` dict."""
    if isinstance(bundle, dict):
        mdl = bundle.get("model")
        if mdl is not None and hasattr(mdl, "to"):
            mdl.to("cpu")
    _clear_sam2_cuda_lru_caches()
    return bundle


def _cleanup_sam2_bundle(bundle: Any) -> None:
    """Releases SAM 2.1 GPU model weights, clears HF CUDA lru_cache position embeddings, and destroys `bundle`."""
    try:
        _park_sam2_bundle_to_cpu(bundle)
    except Exception:
        pass
    if isinstance(bundle, dict):
        bundle.clear()


def _load_sam2_image_bundle(model_id: str = DEFAULT_SAM2_MODEL_ID, device: str = "cuda") -> dict[str, Any]:
    import torch
    from transformers import Sam2Model, Sam2Processor

    paths = apply_l3_cache_env()
    cache_dir = str(paths.hf_cache / "hub")
    dtype = (
        torch.bfloat16
        if (device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else (torch.float16 if (device == "cuda" and torch.cuda.is_available()) else torch.float32)
    )
    try:
        proc = Sam2Processor.from_pretrained(model_id, cache_dir=cache_dir, local_files_only=True)
        model = Sam2Model.from_pretrained(model_id, cache_dir=cache_dir, local_files_only=True, dtype=dtype).to(device).eval()
    except Exception:
        proc = Sam2Processor.from_pretrained(model_id, cache_dir=cache_dir)
        model = Sam2Model.from_pretrained(model_id, cache_dir=cache_dir, dtype=dtype).to(device).eval()
    return {"model": model, "processor": proc, "dtype": dtype, "device": device}


def discover_sam2_grid_seeds(
    frame_rgb: np.ndarray,
    *,
    seed_frame_idx: int = 0,
    grid_n: int = 6,
    extra_points_px: list[tuple[float, float]] | None = None,
    max_seeds: int = 3,
    unload_after: bool = True,
    model_id: str = DEFAULT_SAM2_MODEL_ID,
    host: ModelHost | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Zero-new-weights SAM 2.1 point-grid objectness fallback when YOLOE + optical flow yield 0 seeds."""
    import torch

    if int(max_seeds) <= 0 or frame_rgb is None or frame_rgb.size == 0 or not torch.cuda.is_available():
        return [], {"backend": "none", "candidates": 0}
    t0 = time.perf_counter()
    norm_rgb = _normalize_rgb_u8(frame_rgb)
    h, w = norm_rgb.shape[:2]
    mh = host or get_model_host()

    gn = max(3, min(8, int(grid_n)))
    xs = np.linspace(w * 0.08, w * 0.92, gn)
    ys = np.linspace(h * 0.08, h * 0.92, gn)
    pts: list[tuple[float, float]] = [(float(x), float(y)) for y in ys for x in xs]
    if extra_points_px:
        for px, py in extra_points_px[:6]:
            if math.isfinite(px) and math.isfinite(py):
                pts.append((max(0.0, min(w - 1.0, float(px))), max(0.0, min(h - 1.0, float(py)))))

    pil_img = Image.fromarray(norm_rgb)
    raw_cands: list[dict[str, Any]] = []
    vram_rep: dict[str, Any] = {}
    chunk_size = 16

    try:
        with mh.stage(
            f"p2_sam2_grid_fallback_{gn}x{gn}",
            f"{model_id}_img",
            lambda: _load_sam2_image_bundle(model_id, device="cuda"),
            on_gpu=True,
            unload_after=unload_after,
            cleanup=_cleanup_sam2_bundle,
            park_cpu=_park_sam2_bundle_to_cpu,
        ) as (bundle, rep):
            model = bundle["model"]
            proc = bundle["processor"]
            dtype = bundle["dtype"]
            enc_in = pv = img_embs = p_enc = out = None
            try:
                with torch.inference_mode():
                    enc_in = proc(images=pil_img, return_tensors="pt")
                    orig_sizes = enc_in["original_sizes"]
                    pv = enc_in["pixel_values"].to("cuda", dtype=dtype)
                    img_embs = model.get_image_embeddings(pv)

                    for ci in range(0, len(pts), chunk_size):
                        chunk = pts[ci : ci + chunk_size]
                        in_pts = [[[[px, py]] for px, py in chunk]]
                        in_lbls = [[[1] for _ in chunk]]
                        p_enc = proc(
                            original_sizes=orig_sizes,
                            input_points=in_pts,
                            input_labels=in_lbls,
                            return_tensors="pt",
                        )
                        out = model(
                            image_embeddings=img_embs,
                            input_points=p_enc["input_points"].to("cuda", dtype=dtype),
                            input_labels=p_enc["input_labels"].to("cuda"),
                            multimask_output=True,
                        )
                        iou_np = out.iou_scores[0].detach().float().cpu().numpy()
                        logits_low = out.pred_masks[0].detach().float().cpu()
                        hi_cnt = (logits_low > 1.0).sum(dim=(-2, -1)).float()
                        lo_cnt = (logits_low > -1.0).sum(dim=(-2, -1)).float()
                        stab_np = (hi_cnt / torch.clamp(lo_cnt, min=1.0)).numpy()
                        for pi in range(len(chunk)):
                            for mi in range(3):
                                pred_iou = float(iou_np[pi, mi])
                                stab = float(stab_np[pi, mi])
                                if pred_iou < 0.74 or stab < 0.82:
                                    continue
                                low_m = (logits_low[pi, mi].numpy() > 0.0).astype(np.uint8)
                                area_approx = 100.0 * float(low_m.mean())
                                if area_approx < 0.25 or area_approx > 50.0:
                                    continue
                                m_hw = cv2.resize(low_m, (w, h), interpolation=cv2.INTER_NEAREST) > 0
                                area_pct = 100.0 * float(m_hw.mean())
                                if area_pct < 0.25 or area_pct > 50.0:
                                    continue
                                ys_m, xs_m = np.where(m_hw)
                                if ys_m.size < 16:
                                    continue
                                x0, y0 = int(xs_m.min()), int(ys_m.min())
                                x1, y1 = int(xs_m.max()) + 1, int(ys_m.max()) + 1
                                bn = [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)]
                                cx, cy = 0.5 * (bn[0] + bn[2]), 0.5 * (bn[1] + bn[3])
                                center_w = max(0.35, 1.0 - 0.65 * math.hypot(cx - 0.5, cy - 0.5))
                                b_touch = int(bn[0] <= 0.015) + int(bn[1] <= 0.015) + int(bn[2] >= 0.985) + int(bn[3] >= 0.985)
                                if b_touch >= 3:
                                    continue
                                border_pen = 0.68 if b_touch == 2 else 1.0
                                dil = cv2.dilate(m_hw.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                                ring = dil & (~m_hw)
                                if int(ring.sum()) >= 16:
                                    c_fg = norm_rgb[m_hw].astype(np.float32).mean(axis=0)
                                    c_bg = norm_rgb[ring].astype(np.float32).mean(axis=0)
                                    contrast = float(np.linalg.norm(c_fg - c_bg)) / 120.0
                                else:
                                    contrast = 0.3
                                size_w = 1.0 if 0.5 <= area_pct <= 28.0 else 0.75
                                sal = (0.45 * pred_iou + 0.25 * stab + 0.30 * min(1.2, contrast)) * center_w * border_pen * size_w
                                raw_cands.append(
                                    {
                                        "_mask": m_hw,
                                        "_salience": sal,
                                        "seed_frame_idx": int(seed_frame_idx),
                                        "label": "sam2_auto_object",
                                        "conf": round(pred_iou, 4),
                                        "bbox_norm": bn,
                                        "bbox_px": [float(x0), float(y0), float(x1), float(y1)],
                                        "area_norm": round(area_pct / 100.0, 4),
                                        "discovery_source": "sam2_grid_fallback",
                                        "motion_px": 0.0,
                                        "motion_frames": 0,
                                        "hand_touched": False,
                                    }
                                )
                        del p_enc, out
                        p_enc = out = None
                rep.extra.update({"grid_points": len(pts), "raw_masks": len(raw_cands)})
            finally:
                del enc_in, pv, img_embs, p_enc, out, model, proc, bundle
        vram_rep = rep.to_dict()
    except Exception as exc:
        grid_err = str(exc)
        logger.warning("SAM 2.1 grid zero-seed fallback skipped (%s)", grid_err)
    else:
        grid_err = None

    if grid_err is not None:
        import gc

        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return [], {"backend": "failed", "error": grid_err}

    raw_cands.sort(key=lambda c: -float(c["_salience"]))
    kept: list[dict[str, Any]] = []
    for c in raw_cands:
        if len(kept) >= int(max_seeds):
            break
        is_dup = False
        for k in kept:
            if _box_iou(c["bbox_norm"], k["bbox_norm"]) >= 0.48:
                inter = float(np.logical_and(c["_mask"], k["_mask"]).sum())
                union = float(np.logical_or(c["_mask"], k["_mask"]).sum())
                if inter / max(1.0, union) >= 0.50:
                    is_dup = True
                    break
        if not is_dup:
            kept.append(c)

    out_seeds = [{k: v for k, v in c.items() if not k.startswith("_")} for c in kept]
    return out_seeds, {
        "backend": "sam2_grid_6x6_bf16",
        "candidates": len(raw_cands),
        "selected": len(out_seeds),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "vram_telemetry": vram_rep,
    }


def _render_entities_overlay(
    frames_rgb: list[np.ndarray],
    timestamps: list[float],
    masks_by_frame: dict[int, dict[int, np.ndarray]],
    id_to_label: dict[int, str],
    out_path: Path,
    *,
    max_tiles: int = 6,
    shot_ids_by_frame: list[int] | None = None,
) -> Path:
    """Renders a 2x3 / 1xN keyframe contact sheet overlaid with identity-locked entity masks & labels."""
    n = len(frames_rgb)
    if n == 0:
        raise ValueError("Cannot render entities overlay with empty frames_rgb")
    max_tiles = max(1, int(max_tiles))
    clamped_shots = list(shot_ids_by_frame[:n]) if shot_ids_by_frame is not None else None
    if clamped_shots and len(set(clamped_shots)) >= 2 and n > max_tiles:
        # Guarantee broad cross-shot coverage (evenly subsampling shots when n_shots > max_tiles)
        by_shot: dict[int, list[int]] = {}
        for fi, sid in enumerate(clamped_shots):
            by_shot.setdefault(int(sid), []).append(fi)
        shots_ordered = sorted(by_shot.keys())
        if len(shots_ordered) > max_tiles:
            sel_s_pos = np.linspace(0, len(shots_ordered) - 1, max_tiles).round().astype(int).tolist()
            shots_ordered = [shots_ordered[i] for i in sel_s_pos]
        picked: list[int] = []
        per_shot = max(1, max_tiles // len(shots_ordered))
        for sid in shots_ordered:
            f_list = by_shot[sid]
            k_pick = min(len(f_list), per_shot)
            if k_pick == 1:
                picked.append(f_list[len(f_list) // 2])
            else:
                idxs = np.linspace(0, len(f_list) - 1, k_pick).round().astype(int).tolist()
                picked.extend(f_list[i] for i in idxs)
        if len(picked) < min(n, max_tiles):
            for fi in np.linspace(0, n - 1, min(n, max_tiles)).round().astype(int).tolist():
                if fi not in picked:
                    picked.append(fi)
                if len(picked) >= min(n, max_tiles):
                    break
        tile_idxs = sorted(set(picked))[:max_tiles]
    else:
        tile_idxs = np.linspace(0, n - 1, min(n, max_tiles)).round().astype(int).tolist()
    tile_w = 384
    h0, w0 = frames_rgb[0].shape[:2]
    tile_h = max(120, int(round(tile_w * h0 / float(max(1, w0)))))
    cols = min(3, max(1, len(tile_idxs)))
    rows = (len(tile_idxs) + cols - 1) // cols
    pad = 6
    canvas = np.full((rows * tile_h + (rows + 1) * pad, cols * tile_w + (cols + 1) * pad, 3), 20, dtype=np.uint8)

    font_lbl = _load_ui_font(13)
    font_ts = _load_ui_font(14)

    for k, fi in enumerate(tile_idxs):
        frame = frames_rgb[fi].copy()
        fh, fw = frame.shape[:2]
        f_masks = masks_by_frame.get(fi) or {}
        labels_to_draw: list[tuple[int, int, str, tuple[int, int, int]]] = []
        for oid, m_bool in sorted(f_masks.items()):
            if m_bool is None or not m_bool.any():
                continue
            col = _ENTITY_COLORS_RGB[(oid - 1) % len(_ENTITY_COLORS_RGB)]
            if m_bool.shape != (fh, fw):
                m_bool = cv2.resize(m_bool.astype(np.uint8), (fw, fh), interpolation=cv2.INTER_NEAREST).astype(bool)
            overlay_pix = (frame[m_bool].astype(np.float32) * 0.55 + np.array(col, dtype=np.float32) * 0.45).astype(np.uint8)
            frame[m_bool] = overlay_pix
            ys, xs = np.where(m_bool)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            cv2.rectangle(frame, (x0, y0), (x1, y1), col, 2)
            tag = f"#{oid} {id_to_label.get(oid, 'obj')}"
            labels_to_draw.append((x0, y0, tag, col))

        # Render CJK-safe labels via PIL before resizing tile
        pil_f = Image.fromarray(frame)
        draw = ImageDraw.Draw(pil_f)
        for x0, y0, tag, col in labels_to_draw:
            tb = draw.textbbox((0, 0), tag, font=font_lbl)
            tw, th = max(12, tb[2] - tb[0]), max(14, tb[3] - tb[1])
            ty = max(0, y0 - th - 4)
            draw.rectangle([x0, ty, min(fw - 1, x0 + tw + 8), min(fh - 1, ty + th + 4)], fill=(0, 0, 0))
            draw.text((x0 + 4, ty + 1), tag, fill=col, font=font_lbl)

        shot_prefix = (
            f"S{shot_ids_by_frame[fi]} "
            if (shot_ids_by_frame is not None and fi < len(shot_ids_by_frame))
            else ""
        )
        ts_tag = f"{shot_prefix}f{fi:02d} [{timestamps[fi]:.2f}s]"
        ts_b = draw.textbbox((0, 0), ts_tag, font=font_ts)
        draw.rectangle([4, 4, min(fw - 1, 14 + (ts_b[2] - ts_b[0])), min(fh - 1, 10 + (ts_b[3] - ts_b[1]))], fill=(0, 0, 0))
        draw.text((8, 6), ts_tag, fill=(255, 235, 130), font=font_ts)

        tile = cv2.resize(np.asarray(pil_f), (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        r, c = divmod(k, cols)
        y = pad + r * (tile_h + pad)
        x = pad + c * (tile_w + pad)
        canvas[y : y + tile_h, x : x + tile_w] = tile

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(canvas)).save(out_path, format="JPEG", quality=90)
    return out_path


@dataclass
class TrackedEntitySummary:
    obj_id: int
    label: str
    seed_frame_idx: int
    seed_conf: float
    visible_frames: int
    total_frames: int
    visible_ratio: float
    visible_spans: list[list[float]]
    occlusion_events: list[dict[str, Any]]
    start_bbox_norm: list[float] | None
    end_bbox_norm: list[float] | None
    centroid_disp_norm: list[float]
    direction: str
    mean_area_pct: float
    seed_bbox_norm: list[float] | None = None
    first_visible_frame_idx: int = 0
    trajectory_samples: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "obj_id": self.obj_id,
            "label": self.label,
            "seed_frame_idx": self.seed_frame_idx,
            "first_visible_frame_idx": self.first_visible_frame_idx,
            "seed_conf": round(self.seed_conf, 4),
            "visible_frames": self.visible_frames,
            "total_frames": self.total_frames,
            "visible_ratio": round(self.visible_ratio, 3),
            "visible_spans": self.visible_spans,
            "occlusion_events": self.occlusion_events,
            "seed_bbox_norm": self.seed_bbox_norm,
            "start_bbox_norm": self.start_bbox_norm,
            "end_bbox_norm": self.end_bbox_norm,
            "centroid_disp_norm": [round(x, 4) for x in self.centroid_disp_norm],
            "direction": self.direction,
            "mean_area_pct": round(self.mean_area_pct, 2),
            "trajectory_samples": self.trajectory_samples,
        }


def propagate_entities_sam2(
    frames_rgb: list[np.ndarray],
    timestamps: list[float],
    seeds: list[dict[str, Any]],
    *,
    model_id: str = DEFAULT_SAM2_MODEL_ID,
    use_gpu: bool = True,
    host: ModelHost | None = None,
    overlay_path: str | Path | None = None,
    return_masks: bool = False,
    unload_after: bool = True,
) -> dict[str, Any]:
    """Propagates seed boxes through a video clip using HF `Sam2VideoModel` (CPU state offload, BF16).

    Computes cross-occlusion `visible_spans`, `occlusion_events` (re-emergence with identical `obj_id`),
    per-entity kinematics, and optional `entities_overlay.jpg` + raw boolean masks (for DAVIS J&F eval).
    """
    if len(frames_rgb) != len(timestamps):
        raise ValueError(f"frames_rgb length ({len(frames_rgb)}) != timestamps length ({len(timestamps)})")
    t0 = time.perf_counter()
    t_len = len(frames_rgb)
    if t_len == 0 or not seeds:
        empty_ret: dict[str, Any] = {
            "backend": "none",
            "entity_count": 0,
            "entities": [],
            "total_occlusion_reentries": 0,
            "overlay_path": None,
            "elapsed_sec": 0.0,
            "vram_telemetry": {},
        }
        if return_masks:
            empty_ret["masks_by_frame"] = {}
        return empty_ret

    norm_frames = [_normalize_rgb_u8(f) for f in frames_rgb]
    h, w = norm_frames[0].shape[:2]

    def _sanitize_seed_boxes(seed_d: dict[str, Any]) -> tuple[list[float], list[float]] | None:
        raw_px = seed_d.get("bbox_px")
        raw_nm = seed_d.get("bbox_norm")
        px_ok: list[float] | None = None
        nm_ok: list[float] | None = None
        if isinstance(raw_px, (list, tuple)) and len(raw_px) == 4:
            try:
                vp = [float(v) for v in raw_px]
                if all(math.isfinite(v) for v in vp):
                    x0 = max(0.0, min(float(w - 1), vp[0]))
                    y0 = max(0.0, min(float(h - 1), vp[1]))
                    x1 = max(0.0, min(float(w), vp[2]))
                    y1 = max(0.0, min(float(h), vp[3]))
                    if (x1 - x0) >= 1.0 and (y1 - y0) >= 1.0:
                        px_ok = [x0, y0, x1, y1]
            except (TypeError, ValueError):
                px_ok = None
        if isinstance(raw_nm, (list, tuple)) and len(raw_nm) == 4:
            try:
                vn = [float(v) for v in raw_nm]
                if all(math.isfinite(v) for v in vn):
                    nx0 = max(0.0, min(1.0, vn[0]))
                    ny0 = max(0.0, min(1.0, vn[1]))
                    nx1 = max(0.0, min(1.0, vn[2]))
                    ny1 = max(0.0, min(1.0, vn[3]))
                    if (nx1 - nx0) >= 1e-3 and (ny1 - ny0) >= 1e-3:
                        nm_ok = [round(nx0, 4), round(ny0, 4), round(nx1, 4), round(ny1, 4)]
            except (TypeError, ValueError):
                nm_ok = None
        if px_ok is None and nm_ok is not None:
            px_ok = [nm_ok[0] * w, nm_ok[1] * h, nm_ok[2] * w, nm_ok[3] * h]
        elif nm_ok is None and px_ok is not None:
            nm_ok = [
                round(px_ok[0] / w, 4),
                round(px_ok[1] / h, 4),
                round(px_ok[2] / w, 4),
                round(px_ok[3] / h, 4),
            ]
        if px_ok is None or nm_ok is None:
            return None
        return px_ok, nm_ok

    id_to_seed: dict[int, dict[str, Any]] = {}
    id_to_label: dict[int, str] = {}
    used_ids: set[int] = set()
    by_fi: dict[int, list[tuple[int, list[float]]]] = {}
    seed_fi_by_oid: dict[int, int] = {}
    for idx, s in enumerate(seeds, start=1):
        if not isinstance(s, dict):
            continue
        clean_boxes = _sanitize_seed_boxes(s)
        if clean_boxes is None:
            continue
        px_ok, nm_ok = clean_boxes
        raw_oid = s.get("obj_id")
        try:
            cand_oid = int(raw_oid) if raw_oid is not None else None
        except (TypeError, ValueError):
            cand_oid = None
        if cand_oid is not None and cand_oid not in used_ids:
            oid = cand_oid
        else:
            oid = idx
            while oid in used_ids:
                oid += 1
        used_ids.add(oid)
        s_clean = dict(s)
        s_clean["bbox_px"] = px_ok
        s_clean["bbox_norm"] = nm_ok
        id_to_seed[oid] = s_clean
        id_to_label[oid] = str(s_clean.get("label", f"obj_{oid}"))
        fi = max(0, min(t_len - 1, int(s_clean.get("seed_frame_idx", 0))))
        by_fi.setdefault(fi, []).append((oid, px_ok))
        seed_fi_by_oid[oid] = fi

    if not id_to_seed:
        empty_ret = {
            "backend": "none",
            "entity_count": 0,
            "entities": [],
            "total_occlusion_reentries": 0,
            "overlay_path": None,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "vram_telemetry": {},
        }
        if return_masks:
            empty_ret["masks_by_frame"] = {fi: {} for fi in range(t_len)}
        return empty_ret

    masks_by_frame: dict[int, dict[int, np.ndarray]] = {fi: {} for fi in range(t_len)}
    backend = "cpu_bbox_fallback"
    vram_report: dict[str, Any] = {}

    if use_gpu and by_fi:
        try:
            import torch

            if torch.cuda.is_available():
                mh = host or get_model_host()
                pil_frames = [Image.fromarray(f) for f in norm_frames]
                with mh.stage(
                    "p2_sam2_video_propagate",
                    model_id,
                    lambda: _load_sam2_video_bundle(model_id, device="cuda"),
                    on_gpu=True,
                    unload_after=unload_after,
                    cleanup=_cleanup_sam2_bundle,
                    park_cpu=_park_sam2_bundle_to_cpu,
                ) as (bundle, rep):
                    model = bundle["model"]
                    proc = bundle["processor"]
                    dtype = bundle["dtype"]
                    earliest_fi = min(by_fi.keys()) if by_fi else 0
                    latest_fi = max(by_fi.keys()) if by_fi else 0

                    def _run_sam2_session(state_dev: str, cache_sz: int) -> None:
                        session_loc = out_loc = None
                        fwd_buf: list[tuple[int, Any]] = []
                        rev_buf: list[tuple[int, Any]] = []
                        use_cuda_vid = state_dev == "cuda" and t_len <= 28
                        try:
                            session_loc = proc.init_video_session(
                                video=pil_frames,
                                inference_device="cuda",
                                processing_device="cuda" if use_cuda_vid else "cpu",
                                video_storage_device="cuda" if use_cuda_vid else "cpu",
                                inference_state_device=state_dev,
                                max_vision_features_cache_size=cache_sz,
                                dtype=dtype,
                            )

                            for fi, pairs in sorted(by_fi.items()):
                                # Batch all objects seeded on the same frame_idx in a single call!
                                # Calling add_inputs_to_inference_session repeatedly on the same frame
                                # raises `maskmem_features in conditioning outputs cannot be empty` in HF SAM 2.1.
                                batch_oids = [oid for oid, _ in pairs]
                                batch_boxes = [[bx for _, bx in pairs]]
                                proc.add_inputs_to_inference_session(
                                    inference_session=session_loc,
                                    frame_idx=fi,
                                    obj_ids=batch_oids,
                                    input_boxes=batch_boxes,
                                )
                                model(inference_session=session_loc, frame_idx=fi)

                            # Forward propagation from earliest seed frame + reverse propagation from latest seed frame
                            # so late-seeded objects (e.g. frame n//3 when obj #1 was at frame 0) also get full history!
                            # Chunk-16 GPU-batched `post_process_masks` (`IoU == 1.000000`, 0 differing pixels)
                            # eliminates per-frame `.cpu()` CUDA stream syncs while capping transient buffer VRAM.
                            ordered_oids = [int(x) for x in session_loc.obj_ids]
                            num_oids = len(ordered_oids)

                            def _flush_sam2_mask_chunk(
                                chunk_items: list[tuple[int, Any]],
                                *,
                                is_reverse: bool,
                            ) -> None:
                                if not chunk_items or num_oids == 0:
                                    chunk_items.clear()
                                    return
                                cat_in = torch.cat([m for _, m in chunk_items], dim=0)
                                pm_bool = proc.post_process_masks(
                                    [cat_in],
                                    original_sizes=[[h, w]],
                                    binarize=True,
                                )[0]
                                pm_np = (
                                    pm_bool.reshape(len(chunk_items), num_oids, h, w)
                                    .detach()
                                    .cpu()
                                    .numpy()
                                    .astype(bool, copy=False)
                                )
                                del cat_in, pm_bool
                                for bi, (fi_c, _) in enumerate(chunk_items):
                                    frame_masks = pm_np[bi]
                                    for oi, oid_i in enumerate(ordered_oids):
                                        seed_fi = seed_fi_by_oid.get(oid_i, 0)
                                        if (not is_reverse and fi_c >= seed_fi) or (
                                            is_reverse and (fi_c < seed_fi or oid_i not in masks_by_frame[fi_c])
                                        ):
                                            masks_by_frame[fi_c][oid_i] = frame_masks[oi]
                                chunk_items.clear()

                            for out_loc in model.propagate_in_video_iterator(session_loc, start_frame_idx=earliest_fi):
                                fwd_buf.append((int(out_loc.frame_idx), out_loc.pred_masks.detach()))
                                if len(fwd_buf) >= 16:
                                    _flush_sam2_mask_chunk(fwd_buf, is_reverse=False)
                            _flush_sam2_mask_chunk(fwd_buf, is_reverse=False)

                            if latest_fi > 0:
                                for out_loc in model.propagate_in_video_iterator(
                                    session_loc, start_frame_idx=latest_fi, reverse=True
                                ):
                                    rev_buf.append((int(out_loc.frame_idx), out_loc.pred_masks.detach()))
                                    if len(rev_buf) >= 16:
                                        _flush_sam2_mask_chunk(rev_buf, is_reverse=True)
                                _flush_sam2_mask_chunk(rev_buf, is_reverse=True)
                        finally:
                            fwd_buf.clear()
                            rev_buf.clear()
                            if session_loc is not None:
                                if hasattr(session_loc, "reset_inference_session"):
                                    try:
                                        session_loc.reset_inference_session()
                                    except Exception:
                                        pass
                                pf = getattr(session_loc, "processed_frames", None)
                                if isinstance(pf, dict):
                                    pf.clear()
                                try:
                                    session_loc.processed_frames = None
                                except Exception:
                                    pass
                            del session_loc, out_loc

                    used_state_dev = "cuda" if t_len <= 48 else "cpu"
                    used_cache_sz = (min(t_len, 28) if latest_fi > 0 else 2) if t_len <= 48 else 1
                    try:
                        with torch.inference_mode():
                            retry_cpu_state = False
                            try:
                                _run_sam2_session(used_state_dev, used_cache_sz)
                            except torch.cuda.OutOfMemoryError:
                                if used_state_dev == "cpu":
                                    raise
                                retry_cpu_state = True
                            if retry_cpu_state:
                                logger.warning(
                                    "SAM 2.1 CUDA inference_state OOM on %d frames; retrying with CPU state offload",
                                    t_len,
                                )
                                masks_by_frame = {fi: {} for fi in range(t_len)}
                                gc.collect()
                                torch.cuda.empty_cache()
                                used_state_dev = "cpu"
                                used_cache_sz = 1
                                _run_sam2_session("cpu", 1)
                        rep.extra.update(
                            {
                                "frames": t_len,
                                "entities": len(id_to_seed),
                                "resolution": [w, h],
                                "inference_state_device": used_state_dev,
                                "vision_cache_size": used_cache_sz,
                            }
                        )
                    finally:
                        del model, proc, bundle
                backend = "sam2.1_hiera_tiny_bf16"
                vram_report = rep.to_dict()
        except Exception as exc:
            sam_vid_err = str(exc)
            logger.warning("SAM 2.1 GPU unavailable/failed (%s); falling back to CPU template tracking", sam_vid_err)
            masks_by_frame = {fi: {} for fi in range(t_len)}
        else:
            sam_vid_err = None
        if sam_vid_err is not None:
            import gc

            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    # Lightweight CPU fallback when CUDA/SAM2 isn't available: template-matching bbox propagation
    if backend == "cpu_bbox_fallback":
        grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in norm_frames]
        for oid, s in id_to_seed.items():
            fi0 = max(0, min(t_len - 1, int(s.get("seed_frame_idx", 0))))
            bx = s.get("bbox_px")
            if bx is None and s.get("bbox_norm") is not None:
                bn = s["bbox_norm"]
                bx = [bn[0] * w, bn[1] * h, bn[2] * w, bn[3] * h]
            if bx is None:
                continue
            x0, y0, x1, y1 = [int(round(v)) for v in bx]
            x0, y0 = max(0, min(w - 4, x0)), max(0, min(h - 4, y0))
            x1, y1 = max(x0 + 4, min(w, x1)), max(y0 + 4, min(h, y1))
            tpl = grays[fi0][y0:y1, x0:x1]
            bw, bh = x1 - x0, y1 - y0
            for fi in range(t_len):
                m = np.zeros((h, w), dtype=bool)
                if fi == fi0 or tpl.size == 0 or bw >= w or bh >= h:
                    m[y0:y1, x0:x1] = True
                else:
                    res_m = cv2.matchTemplate(grays[fi], tpl, cv2.TM_CCOEFF_NORMED)
                    _, max_v, _, max_loc = cv2.minMaxLoc(res_m)
                    if max_v >= 0.65:
                        mx, my = max_loc
                        cand_patch = grays[fi][my : my + bh, mx : mx + bw]
                        if float(cand_patch.std()) >= 0.35 * max(1.0, float(tpl.std())):
                            m[my : my + bh, mx : mx + bw] = True
                masks_by_frame[fi][oid] = m

    # Summarize per-entity visibility spans, occlusion/re-entry events, and trajectories
    min_vis_pixels = max(16, int(0.0005 * h * w))
    summaries: list[TrackedEntitySummary] = []
    total_reentries = 0

    for oid, s in sorted(id_to_seed.items()):
        vis_flags: list[bool] = []
        centroids: list[tuple[float, float] | None] = []
        bboxes_norm: list[list[float] | None] = []
        areas_pct: list[float] = []

        for fi in range(t_len):
            m = masks_by_frame[fi].get(oid)
            if m is not None and int(m.sum()) >= min_vis_pixels:
                ys, xs = np.where(m)
                cx = float(xs.mean()) / w
                cy = float(ys.mean()) / h
                bn = [
                    round(float(xs.min()) / w, 4),
                    round(float(ys.min()) / h, 4),
                    round(float(xs.max() + 1) / w, 4),
                    round(float(ys.max() + 1) / h, 4),
                ]
                vis_flags.append(True)
                centroids.append((cx, cy))
                bboxes_norm.append(bn)
                areas_pct.append(100.0 * float(m.sum()) / float(h * w))
            else:
                vis_flags.append(False)
                centroids.append(None)
                bboxes_norm.append(None)
                areas_pct.append(0.0)

        # Build contiguous visible spans + occlusion/re-entry events
        visible_spans: list[list[float]] = []
        occlusion_events: list[dict[str, Any]] = []
        span_start: int | None = None
        last_vis_idx: int | None = None

        for fi, v in enumerate(vis_flags):
            if v:
                if span_start is None:
                    # Require >= 2 consecutive invisible frames (fi - last_vis_idx >= 3) to ignore 1-frame flicker
                    if last_vis_idx is not None and (fi - last_vis_idx) >= 3:
                        total_reentries += 1
                        occlusion_events.append(
                            {
                                "disappeared_t": round(float(timestamps[last_vis_idx]), 3),
                                "reappeared_t": round(float(timestamps[fi]), 3),
                                "occluded_duration_sec": round(float(timestamps[fi] - timestamps[last_vis_idx]), 3),
                                "disappeared_pos": [round(centroids[last_vis_idx][0], 3), round(centroids[last_vis_idx][1], 3)]
                                if centroids[last_vis_idx]
                                else None,
                                "reappeared_pos": [round(centroids[fi][0], 3), round(centroids[fi][1], 3)]
                                if centroids[fi]
                                else None,
                            }
                        )
                    span_start = fi
                last_vis_idx = fi
            else:
                if span_start is not None:
                    visible_spans.append([round(float(timestamps[span_start]), 3), round(float(timestamps[fi - 1]), 3)])
                    span_start = None
        if span_start is not None:
            visible_spans.append([round(float(timestamps[span_start]), 3), round(float(timestamps[t_len - 1]), 3)])

        vis_idxs = [fi for fi, v in enumerate(vis_flags) if v]
        seed_fi = max(0, min(t_len - 1, int(s.get("seed_frame_idx", 0))))
        if vis_idxs:
            f_first, f_last = vis_idxs[0], vis_idxs[-1]
            c0 = centroids[f_first]
            c1 = centroids[f_last]
            dx = (c1[0] - c0[0]) if (c0 and c1) else 0.0
            dy = (c1[1] - c0[1]) if (c0 and c1) else 0.0
            start_b = bboxes_norm[f_first]
            end_b = bboxes_norm[f_last]
            mean_area = float(np.mean([areas_pct[i] for i in vis_idxs]))
        else:
            f_first = seed_fi
            dx = dy = 0.0
            start_b = end_b = None
            mean_area = 0.0

        seed_b = bboxes_norm[seed_fi]
        if seed_b is None:
            if s.get("bbox_norm") is not None:
                seed_b = [round(float(v), 4) for v in s["bbox_norm"]]
            elif s.get("bbox_px") is not None:
                bx_p = s["bbox_px"]
                seed_b = [
                    round(float(bx_p[0]) / w, 4),
                    round(float(bx_p[1]) / h, 4),
                    round(float(bx_p[2]) / w, 4),
                    round(float(bx_p[3]) / h, 4),
                ]
            else:
                seed_b = start_b

        # Compact trajectory samples (up to 8 evenly spaced points covering start..end)
        traj_samples: list[dict[str, Any]] = []
        if vis_idxs:
            sample_pos = np.linspace(0, len(vis_idxs) - 1, min(8, len(vis_idxs))).round().astype(int).tolist()
            for sp in sample_pos:
                fi = vis_idxs[sp]
                c = centroids[fi]
                traj_samples.append(
                    {
                        "t": round(float(timestamps[fi]), 3),
                        "pos": [round(c[0], 3), round(c[1], 3)] if c else None,
                        "area_pct": round(areas_pct[fi], 2),
                    }
                )

        summaries.append(
            TrackedEntitySummary(
                obj_id=oid,
                label=id_to_label[oid],
                seed_frame_idx=seed_fi,
                first_visible_frame_idx=int(f_first),
                seed_conf=float(s.get("conf", 1.0)),
                visible_frames=len(vis_idxs),
                total_frames=t_len,
                visible_ratio=len(vis_idxs) / float(max(1, t_len)),
                visible_spans=visible_spans,
                occlusion_events=occlusion_events,
                seed_bbox_norm=seed_b,
                start_bbox_norm=start_b,
                end_bbox_norm=end_b,
                centroid_disp_norm=[dx, dy],
                direction=_direction_label(dx, dy),
                mean_area_pct=mean_area,
                trajectory_samples=traj_samples,
            )
        )

    saved_overlay: str | None = None
    if overlay_path is not None and summaries:
        saved_overlay = str(
            _render_entities_overlay(norm_frames, timestamps, masks_by_frame, id_to_label, Path(overlay_path)).resolve()
        )

    out_dict: dict[str, Any] = {
        "backend": backend,
        "entity_count": len(summaries),
        "entities": [s.to_dict() for s in summaries],
        "total_occlusion_reentries": total_reentries,
        "overlay_path": saved_overlay,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "vram_telemetry": vram_report,
    }
    if return_masks:
        out_dict["masks_by_frame"] = masks_by_frame
    return out_dict


def track_entities_open_vocab(
    frames_rgb: list[np.ndarray],
    timestamps: list[float],
    prompts: str | list[str] | None = None,
    *,
    conf_thresh: float = 0.22,
    max_entities: int = 5,
    use_gpu: bool = True,
    host: ModelHost | None = None,
    overlay_path: str | Path | None = None,
) -> dict[str, Any]:
    """End-to-end Pillar 2 pipeline: YOLOE open-vocab detection -> unload -> SAM 2.1 video propagation."""
    mh = host or get_model_host()
    seeds, det_meta = detect_entities_yoloe(
        frames_rgb,
        prompts=prompts,
        conf_thresh=conf_thresh,
        max_entities=max_entities,
        use_gpu=use_gpu,
        host=mh,
    )
    if not seeds:
        return {
            "backend": "yoloe_no_detections",
            "entity_count": 0,
            "entities": [],
            "total_occlusion_reentries": 0,
            "overlay_path": None,
            "detection_meta": det_meta,
        }
    prop = propagate_entities_sam2(
        frames_rgb,
        timestamps,
        seeds,
        use_gpu=use_gpu,
        host=mh,
        overlay_path=overlay_path,
    )
    prop["detection_meta"] = det_meta
    return prop
