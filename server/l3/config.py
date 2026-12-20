"""Centralized path & environment configuration for Route B (L3) assets.

Keeps large model caches, weights, evaluation media, and isolated L3 plugin data
on `D:\\video-l3-data` (configurable via `L3_DATA_DIR`) so C: and Route A caches
remain untouched.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_L3_DATA_DIR = Path(r"D:\video-l3-data")


@dataclass(frozen=True)
class L3Paths:
    root: Path
    hf_cache: Path
    torch_cache: Path
    ultralytics_dir: Path
    weights_dir: Path
    eval_media_dir: Path
    plugin_data_dir: Path

    def ensure_dirs(self) -> None:
        for p in (
            self.root,
            self.hf_cache,
            self.torch_cache,
            self.ultralytics_dir,
            self.weights_dir,
            self.eval_media_dir,
            self.plugin_data_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)


def get_l3_paths(root_override: str | Path | None = None) -> L3Paths:
    raw = str(root_override) if root_override else os.environ.get("L3_DATA_DIR", "").strip()
    root = Path(raw).expanduser() if raw else DEFAULT_L3_DATA_DIR
    eval_raw = os.environ.get("L3_EVAL_MEDIA_DIR", "").strip()
    eval_dir = Path(eval_raw).expanduser() if eval_raw else root / "eval_media"
    return L3Paths(
        root=root,
        hf_cache=root / "hf_cache",
        torch_cache=root / "torch_cache",
        ultralytics_dir=root / "ultralytics",
        weights_dir=root / "weights",
        eval_media_dir=eval_dir,
        plugin_data_dir=root / "plugin_data",
    )


def apply_l3_cache_env(paths: L3Paths | None = None, *, create_dirs: bool = True) -> L3Paths:
    """Sets Hugging Face, PyTorch Hub, and Ultralytics cache env vars before model imports."""
    resolved = paths or get_l3_paths()
    if create_dirs:
        try:
            resolved.ensure_dirs()
        except OSError:
            pass
    os.environ.setdefault("L3_DATA_DIR", str(resolved.root))
    os.environ.setdefault("HF_HOME", str(resolved.hf_cache))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(resolved.hf_cache / "hub"))
    os.environ.setdefault("TORCH_HOME", str(resolved.torch_cache))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(resolved.ultralytics_dir))
    os.environ.setdefault("ULTRALYTICS_SETTINGS_DIR", str(resolved.ultralytics_dir))
    os.environ.setdefault("L3_EVAL_MEDIA_DIR", str(resolved.eval_media_dir))
    return resolved
