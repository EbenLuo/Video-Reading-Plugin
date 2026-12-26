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
DEFAULT_DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
DEPTH_MIN_WEIGHT_BYTES = 20_000_000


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

    eff_hf_cache = (
        resolved.hf_cache
        if should_override
        else Path(os.environ.get("HF_HOME", "").strip() or str(resolved.hf_cache))
    )
    env_map = {
        "L3_DATA_DIR": str(resolved.root),
        "HF_HOME": str(resolved.hf_cache),
        "HUGGINGFACE_HUB_CACHE": str(eff_hf_cache / "hub"),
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


def resolve_hf_hub_dir(hf_home: str | Path | None = None, *, create_dirs: bool = False) -> Path:
    """Resolves the Hugging Face Hub cache directory using pure stdlib."""
    paths = apply_l3_cache_env(create_dirs=create_dirs)
    if hf_home is not None:
        return Path(hf_home) / "hub"
    hub_env = os.environ.get("HUGGINGFACE_HUB_CACHE", "").strip()
    if hub_env:
        return Path(hub_env)
    hf_env = os.environ.get("HF_HOME", "").strip()
    if hf_env:
        return Path(hf_env) / "hub"
    return paths.hf_cache / "hub"


def _is_valid_depth_snapshot_dir(snap_dir: Path) -> bool:
    """Validates a complete local Depth-Anything-V2 snapshot (configs + >=20MB weights)."""
    try:
        if not snap_dir.is_dir():
            return False
        cfg = snap_dir / "config.json"
        if not (cfg.is_file() and cfg.stat().st_size >= 16):
            return False
        has_proc_cfg = any(
            (snap_dir / name).is_file() and (snap_dir / name).stat().st_size >= 16
            for name in ("preprocessor_config.json", "image_processor_config.json")
        )
        if not has_proc_cfg:
            return False
        return any(
            f.suffix.lower() in (".safetensors", ".bin")
            and f.is_file()
            and f.stat().st_size >= DEPTH_MIN_WEIGHT_BYTES
            for f in snap_dir.iterdir()
        )
    except OSError:
        return False


def is_depth_model_cached(
    model_id: str = DEFAULT_DEPTH_MODEL_ID,
    *,
    hf_home: str | Path | None = None,
) -> bool:
    """Checks offline availability of Depth-Anything-V2 weights & configs using pure stdlib."""
    raw_id = str(model_id or "").strip()
    if not raw_id:
        return False
    try:
        local_dir = Path(raw_id)
        if local_dir.is_dir():
            return _is_valid_depth_snapshot_dir(local_dir)
    except OSError:
        pass

    hub_dir = resolve_hf_hub_dir(hf_home=hf_home, create_dirs=False)
    repo_dir = hub_dir / ("models--" + raw_id.replace("/", "--"))
    try:
        if not repo_dir.is_dir():
            return False
        ref_main = repo_dir / "refs" / "main"
        if ref_main.is_file():
            rev = ref_main.read_text(encoding="utf-8", errors="ignore").strip()
            if rev:
                if "/" in rev or "\\" in rev or rev in (".", ".."):
                    return False
                return _is_valid_depth_snapshot_dir(repo_dir / "snapshots" / rev)
        snaps_dir = repo_dir / "snapshots"
        if not snaps_dir.is_dir():
            return False
        return any(_is_valid_depth_snapshot_dir(sd) for sd in snaps_dir.iterdir() if sd.is_dir())
    except OSError:
        return False
