"""Shared RFC-8259 strict JSON sanitization helpers for L3 GPU worker, Tier-2 pipeline & ClipBundle."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def sanitize_json(obj: Any) -> Any:
    """Recursively converts Path, NumPy scalars/arrays, and non-finite floats into strict RFC-8259 JSON values."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item) and getattr(obj, "ndim", 0) == 0:
        try:
            return sanitize_json(obj.item())
        except Exception:
            pass
    if hasattr(obj, "tolist") and callable(obj.tolist):
        try:
            return sanitize_json(obj.tolist())
        except Exception:
            pass
    return str(obj)


def dumps_strict_json(obj: Any, *, indent: int | None = None) -> str:
    """Serializes `obj` to strict RFC-8259 JSON (`allow_nan=False`)."""
    return json.dumps(sanitize_json(obj), ensure_ascii=False, indent=indent, allow_nan=False)
