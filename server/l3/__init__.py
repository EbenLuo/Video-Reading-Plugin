"""L3 General Dynamic Vision neural perception & clip protocol package."""

from .config import L3Paths, apply_l3_cache_env, get_l3_paths
from .model_host import ModelHost, NvmlSnapshot, StageMemoryReport, get_model_host

# Enforce D:\video-l3-data cache env vars BEFORE huggingface_hub / transformers are imported!
apply_l3_cache_env(create_dirs=False)

__all__ = [
    "L3Paths",
    "ModelHost",
    "NvmlSnapshot",
    "StageMemoryReport",
    "apply_l3_cache_env",
    "get_l3_paths",
    "get_model_host",
]
