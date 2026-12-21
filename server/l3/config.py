"""Centralized path & environment configuration for Route B (L3) assets.

Keeps large model caches, weights, evaluation media, and isolated L3 plugin data
on `D:\\video-l3-data` (configurable via `L3_DATA_DIR`, with safe home-dir
fallback if `D:\\` does not exist) so C: and Route A caches remain untouched.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_L3_DATA_DIR = Path(r"D:\video-l3-data")


def _default_l3_root() -> Path:
    if os.name == "nt" and Path("D:\\").exists():
        return DEFAULT_L3_DATA_DIR
    return Path.home() / ".cache" / "video-l3-data"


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
    override_str = str(root_override).strip() if root_override is not None else ""
    if override_str:
        root = Path(override_str).expanduser()
        # Explicit root_override MUST isolate eval_media_dir under the overridden root
        # rather than leaking back to an earlier import-time L3_EVAL_MEDIA_DIR.
        eval_dir = root / "eval_media"
    else:
        env_root = os.environ.get("L3_DATA_DIR", "").strip()
        root = Path(env_root).expanduser() if env_root else _default_l3_root()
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


def apply_l3_cache_env(
    paths: L3Paths | None = None,
    *,
    create_dirs: bool = True,
    override: bool | None = None,
) -> L3Paths:
    """Sets Hugging Face, PyTorch Hub, and Ultralytics cache env vars before model imports.

    When an explicit `paths` object is passed, `override` defaults to `True` so callers
    actually switch cache env vars instead of hitting a silent `setdefault` no-op.
    When `paths is None` (e.g. package import time), `override` defaults to `False`.
    """
    resolved = paths or get_l3_paths()
    should_override = (paths is not None) if override is None else bool(override)
    if create_dirs:
        try:
            resolved.ensure_dirs()
        except OSError:
            pass

    env_map = {
        "L3_DATA_DIR": str(resolved.root),
        "HF_HOME": str(resolved.hf_cache),
        "HUGGINGFACE_HUB_CACHE": str(resolved.hf_cache / "hub"),
        "TORCH_HOME": str(resolved.torch_cache),
        "YOLO_CONFIG_DIR": str(resolved.ultralytics_dir),
        "ULTRALYTICS_SETTINGS_DIR": str(resolved.ultralytics_dir),
        "L3_EVAL_MEDIA_DIR": str(resolved.eval_media_dir),
    }
    for key, val in env_map.items():
        if should_override:
            os.environ[key] = val
        else:
            os.environ.setdefault(key, val)
    return resolved
