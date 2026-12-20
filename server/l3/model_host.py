"""Serial GPU ModelHost with Windows WDDM VRAM cap and NVML telemetry.

Enforces strict single-model GPU residency on 8 GB GPUs (RTX 5070 Laptop, sm_120)
so heavy models (SigLIP 2, SEA-RAFT, CoTracker3, YOLOE, SAM 2.1) never collide
in VRAM or trigger Windows WDDM shared-RAM thrashing.
"""

from __future__ import annotations

import gc
import logging
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

logger = logging.getLogger("video_reader.l3.model_host")


@dataclass(frozen=True)
class NvmlSnapshot:
    available: bool
    device_name: str = ""
    total_mb: float = 0.0
    device_used_mb: float = 0.0
    device_free_mb: float = 0.0
    process_used_mb: float = 0.0
    torch_allocated_mb: float = 0.0
    torch_reserved_mb: float = 0.0


@dataclass
class StageMemoryReport:
    stage: str
    model_name: str
    elapsed_sec: float
    nvml_proc_before_mb: float
    nvml_proc_peak_mb: float
    nvml_device_before_mb: float
    nvml_device_peak_mb: float
    torch_peak_alloc_mb: float
    torch_peak_reserved_mb: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "model_name": self.model_name,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "nvml_proc_before_mb": round(self.nvml_proc_before_mb, 1),
            "nvml_proc_peak_mb": round(self.nvml_proc_peak_mb, 1),
            "nvml_device_before_mb": round(self.nvml_device_before_mb, 1),
            "nvml_device_peak_mb": round(self.nvml_device_peak_mb, 1),
            "nvml_device_delta_mb": round(max(0.0, self.nvml_device_peak_mb - self.nvml_device_before_mb), 1),
            "torch_peak_alloc_mb": round(self.torch_peak_alloc_mb, 1),
            "torch_peak_reserved_mb": round(self.torch_peak_reserved_mb, 1),
            **self.extra,
        }


def _try_import_torch() -> Any | None:
    try:
        import torch  # type: ignore[import-not-found]

        return torch
    except Exception:
        return None


def _try_import_pynvml() -> Any | None:
    try:
        import pynvml  # type: ignore[import-not-found]

        return pynvml
    except Exception:
        return None


class ModelHost:
    """Strictly serial GPU model manager with explicit unload & NVML telemetry.

    Design invariants:
    - At most ONE heavy model occupies GPU memory at any time.
    - Enforces `torch.cuda.set_per_process_memory_fraction` (default 0.55 -> ~4.5 GB
      on 8151 MiB VRAM) on first CUDA touch to prevent WDDM sysmem fallback cliffs.
    - Optional CPU RAM cache (`keep_cpu_cache`) lets warm-switching between models
      avoid slow SSD re-deserialization on 32 GB RAM hosts while keeping VRAM clean.
    """

    def __init__(
        self,
        device_index: int = 0,
        memory_fraction: float | None = None,
        keep_cpu_cache: bool = False,
    ) -> None:
        self.device_index = device_index
        env_frac = os.environ.get("L3_CUDA_MEM_FRACTION", "").strip()
        if memory_fraction is not None:
            self.memory_fraction = float(memory_fraction)
        elif env_frac:
            self.memory_fraction = float(env_frac)
        else:
            self.memory_fraction = 0.55

        self.keep_cpu_cache = keep_cpu_cache
        self._cuda_initialized = False
        self._nvml_initialized = False
        self._nvml_handle: Any | None = None

        self._active_name: str | None = None
        self._active_model: Any | None = None
        self._active_cleanup: Callable[[Any], None] | None = None
        self._cpu_cache: dict[str, Any] = {}
        self.history: list[StageMemoryReport] = []

    @property
    def active_name(self) -> str | None:
        return self._active_name

    def _ensure_nvml(self) -> None:
        if self._nvml_initialized:
            return
        pynvml = _try_import_pynvml()
        if pynvml is None:
            return
        try:
            pynvml.nvmlInit()
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._nvml_initialized = True
        except Exception as exc:
            logger.debug("NVML init skipped: %s", exc)
            self._nvml_handle = None

    def ensure_cuda_guard(self) -> bool:
        """Applies per-process VRAM fraction cap once before heavy allocations."""
        torch = _try_import_torch()
        if torch is None or not torch.cuda.is_available():
            return False
        if not self._cuda_initialized:
            try:
                torch.cuda.set_device(self.device_index)
                if 0.1 <= self.memory_fraction <= 0.95:
                    torch.cuda.set_per_process_memory_fraction(
                        self.memory_fraction, self.device_index
                    )
            except Exception as exc:
                logger.warning("Failed to set CUDA memory fraction %.2f: %s", self.memory_fraction, exc)
            self._cuda_initialized = True
        return True

    def get_default_dtype(self) -> Any:
        """Returns Blackwell-safe `torch.bfloat16` when supported, else `float16`/`float32`."""
        torch = _try_import_torch()
        if torch is None:
            return None
        if torch.cuda.is_available():
            if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
                return torch.bfloat16
            return torch.float16
        return torch.float32

    def snapshot_memory(self) -> NvmlSnapshot:
        """Captures real NVML process dedicated VRAM + PyTorch allocator stats."""
        self._ensure_nvml()
        torch = _try_import_torch()
        t_alloc = 0.0
        t_res = 0.0
        if torch is not None and torch.cuda.is_available():
            try:
                t_alloc = float(torch.cuda.memory_allocated(self.device_index)) / (1024.0 * 1024.0)
                t_res = float(torch.cuda.memory_reserved(self.device_index)) / (1024.0 * 1024.0)
            except Exception:
                pass

        pynvml = _try_import_pynvml()
        if pynvml is None or self._nvml_handle is None:
            return NvmlSnapshot(
                available=False,
                torch_allocated_mb=t_alloc,
                torch_reserved_mb=t_res,
            )

        try:
            name = pynvml.nvmlDeviceGetName(self._nvml_handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="ignore")
            mem = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
            pid = os.getpid()
            proc_mb = 0.0
            for getter_name in (
                "nvmlDeviceGetComputeRunningProcesses",
                "nvmlDeviceGetGraphicsRunningProcesses",
            ):
                getter = getattr(pynvml, getter_name, None)
                if getter is None:
                    continue
                try:
                    for p in getter(self._nvml_handle):
                        if getattr(p, "pid", None) == pid:
                            used = getattr(p, "usedGpuMemory", 0) or 0
                            # NVML returns NVML_VALUE_NOT_AVAILABLE (0xFFFFFFFFFFFFFFFF) on some WDDM paths
                            if 0 < used < (1 << 50):
                                proc_mb = max(proc_mb, float(used) / (1024.0 * 1024.0))
                except Exception:
                    continue
            return NvmlSnapshot(
                available=True,
                device_name=str(name),
                total_mb=float(mem.total) / (1024.0 * 1024.0),
                device_used_mb=float(mem.used) / (1024.0 * 1024.0),
                device_free_mb=float(mem.free) / (1024.0 * 1024.0),
                process_used_mb=proc_mb,
                torch_allocated_mb=t_alloc,
                torch_reserved_mb=t_res,
            )
        except Exception as exc:
            logger.debug("NVML snapshot failed: %s", exc)
            return NvmlSnapshot(
                available=False,
                torch_allocated_mb=t_alloc,
                torch_reserved_mb=t_res,
            )

    def _move_to_device(self, obj: Any, device: str) -> None:
        if hasattr(obj, "to") and callable(obj.to):
            try:
                obj.to(device)
                return
            except Exception:
                pass
        if isinstance(obj, dict):
            for v in obj.values():
                if hasattr(v, "to") and callable(v.to):
                    try:
                        v.to(device)
                    except Exception:
                        pass

    def unload(self, *, drop_cpu_cache: bool = False) -> None:
        """Explicitly releases the currently active GPU model and flushes CUDA cache."""
        if self._active_model is not None:
            name = self._active_name or "<unnamed>"
            model = self._active_model
            cleanup = self._active_cleanup
            self._active_model = None
            self._active_name = None
            self._active_cleanup = None

            if cleanup is not None:
                try:
                    cleanup(model)
                except Exception as exc:
                    logger.debug("ModelHost cleanup callback for %s failed: %s", name, exc)
            elif self.keep_cpu_cache and not drop_cpu_cache:
                self._move_to_device(model, "cpu")
                self._cpu_cache[name] = model
            else:
                self._move_to_device(model, "cpu")
            del model

        if drop_cpu_cache:
            self._cpu_cache.clear()

        gc.collect()
        torch = _try_import_torch()
        if torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.synchronize(self.device_index)
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
            except Exception:
                pass

    def acquire(
        self,
        name: str,
        loader: Callable[[], Any],
        *,
        on_gpu: bool = True,
        cleanup: Callable[[Any], None] | None = None,
    ) -> Any:
        """Loads `name`, strictly unloading any other resident GPU model first."""
        if self._active_name == name and self._active_model is not None:
            return self._active_model

        if on_gpu:
            self.unload()
            self.ensure_cuda_guard()

        if on_gpu and name in self._cpu_cache:
            cached = self._cpu_cache.pop(name)
            self._move_to_device(cached, f"cuda:{self.device_index}")
            self._active_name = name
            self._active_model = cached
            self._active_cleanup = cleanup
            return cached

        model = loader()
        if on_gpu:
            self._active_name = name
            self._active_model = model
            self._active_cleanup = cleanup
        return model

    @contextmanager
    def stage(
        self,
        stage_name: str,
        model_name: str,
        loader: Callable[[], Any],
        *,
        on_gpu: bool = True,
        unload_after: bool = True,
        cleanup: Callable[[Any], None] | None = None,
    ) -> Iterator[tuple[Any, StageMemoryReport]]:
        """Context manager enforcing serial residency + NVML peak tracking."""
        if on_gpu:
            self.unload()
            self.ensure_cuda_guard()

        torch = _try_import_torch()
        if on_gpu and torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.reset_peak_memory_stats(self.device_index)
            except Exception:
                pass

        before = self.snapshot_memory()
        t0 = time.perf_counter()
        report = StageMemoryReport(
            stage=stage_name,
            model_name=model_name,
            elapsed_sec=0.0,
            nvml_proc_before_mb=before.process_used_mb,
            nvml_proc_peak_mb=before.process_used_mb,
            nvml_device_before_mb=before.device_used_mb,
            nvml_device_peak_mb=before.device_used_mb,
            torch_peak_alloc_mb=before.torch_allocated_mb,
            torch_peak_reserved_mb=before.torch_reserved_mb,
        )

        model = self.acquire(model_name, loader, on_gpu=on_gpu, cleanup=cleanup)
        try:
            yield model, report
        finally:
            if on_gpu and torch is not None and torch.cuda.is_available():
                try:
                    torch.cuda.synchronize(self.device_index)
                except Exception:
                    pass
            after = self.snapshot_memory()
            t_peak_alloc = after.torch_allocated_mb
            t_peak_res = after.torch_reserved_mb
            if on_gpu and torch is not None and torch.cuda.is_available():
                try:
                    t_peak_alloc = float(torch.cuda.max_memory_allocated(self.device_index)) / (1024.0 * 1024.0)
                    t_peak_res = float(torch.cuda.max_memory_reserved(self.device_index)) / (1024.0 * 1024.0)
                except Exception:
                    pass

            report.elapsed_sec = time.perf_counter() - t0
            report.nvml_proc_peak_mb = max(report.nvml_proc_peak_mb, after.process_used_mb)
            report.nvml_device_peak_mb = max(report.nvml_device_peak_mb, after.device_used_mb)
            report.torch_peak_alloc_mb = max(report.torch_peak_alloc_mb, t_peak_alloc)
            report.torch_peak_reserved_mb = max(report.torch_peak_reserved_mb, t_peak_res)
            self.history.append(report)

            if on_gpu and unload_after:
                self.unload()


_GLOBAL_HOST: ModelHost | None = None


def get_model_host() -> ModelHost:
    global _GLOBAL_HOST
    if _GLOBAL_HOST is None:
        _GLOBAL_HOST = ModelHost()
    return _GLOBAL_HOST
