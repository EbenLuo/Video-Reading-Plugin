"""Serial GPU ModelHost with Windows WDDM VRAM cap, thread safety, and NVML peak polling.

Enforces strict single-model GPU residency on 8 GB GPUs (RTX 5070 Laptop, sm_120)
so heavy models (SigLIP 2, SEA-RAFT, Depth-Anything-V2, CoTracker3, YOLOE, SAM 2.1) never collide
in VRAM or trigger Windows WDDM shared-RAM thrashing.
"""

from __future__ import annotations

import gc
import logging
import math
import os
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

logger = logging.getLogger("video_reader.l3.model_host")

MAX_HISTORY_ENTRIES = 200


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


def _validate_memory_fraction(value: float) -> float:
    val = float(value)
    if not math.isfinite(val) or not (0.1 <= val <= 0.95):
        raise ValueError(f"memory_fraction must be a finite float in [0.1, 0.95], got {value!r}")
    return val


class ModelHost:
    """Strictly serial, thread-safe GPU model manager with explicit unload & NVML peak tracking.

    Design invariants:
    - At most ONE heavy model occupies GPU memory at any time across all threads.
    - Nested `stage()` with a *different* GPU model raises `RuntimeError` rather than
      silently unloading the active outer model.
    - Enforces `torch.cuda.set_per_process_memory_fraction` (default 0.55 -> ~4.5 GB
      on 8151 MiB VRAM) on first CUDA touch to prevent WDDM sysmem fallback cliffs.
    - Supports `unload_after=False` warm reuse across consecutive `stage()` calls for
      the same `model_name`, bounded LRU CPU RAM caching (`max_cpu_cache_models=8` for all
      7-8 L3 models including Depth-Anything-V2), and polls NVML in-stage for transient peaks.
    """

    def __init__(
        self,
        device_index: int = 0,
        memory_fraction: float | None = None,
        keep_cpu_cache: bool = False,
        max_cpu_cache_models: int = 4,
        max_history: int = MAX_HISTORY_ENTRIES,
        nvml_poll_interval_sec: float = 0.05,
    ) -> None:
        self.device_index = int(device_index)
        env_frac = os.environ.get("L3_CUDA_MEM_FRACTION", "").strip()
        if memory_fraction is not None:
            self.memory_fraction = _validate_memory_fraction(memory_fraction)
        elif env_frac:
            try:
                self.memory_fraction = _validate_memory_fraction(float(env_frac))
            except ValueError:
                logger.warning("Ignoring invalid L3_CUDA_MEM_FRACTION=%r; defaulting to 0.55", env_frac)
                self.memory_fraction = 0.55
        else:
            self.memory_fraction = 0.55

        self.keep_cpu_cache = bool(keep_cpu_cache)
        self.max_cpu_cache_models = max(1, int(max_cpu_cache_models))
        self.max_history = max(1, int(max_history))
        self.nvml_poll_interval_sec = max(0.01, float(nvml_poll_interval_sec))

        self._lock = threading.RLock()
        self._cuda_initialized = False
        self._nvml_attempted: bool = False
        self._nvml_available: bool = False
        self._nvml_initialized = False
        self._nvml_handle: Any | None = None

        self._active_name: str | None = None
        self._active_model: Any | None = None
        self._active_cleanup: Callable[[Any], None] | None = None
        self._active_park_cpu: Callable[[Any], Any] | None = None
        self._active_unpark_gpu: Callable[[Any, str], Any] | None = None
        self._cpu_cache: OrderedDict[str, Any] = OrderedDict()
        self._cpu_cache_cleanups: dict[str, Callable[[Any], None]] = {}
        self._cpu_cache_parks: dict[str, Callable[[Any], Any]] = {}
        self._cpu_cache_unparks: dict[str, Callable[[Any, str], Any]] = {}
        self._gpu_stage_depth: int = 0
        self._gpu_stage_model: str | None = None
        self._pending_cuda_flush: bool = False
        self.history: list[StageMemoryReport] = []

    @property
    def active_name(self) -> str | None:
        return self._active_name

    def _ensure_nvml(self) -> bool:
        if self._nvml_attempted:
            return self._nvml_available
        if self._nvml_initialized:
            self._nvml_attempted = True
            self._nvml_available = self._nvml_handle is not None
            return self._nvml_available
        self._nvml_attempted = True
        pynvml = _try_import_pynvml()
        if pynvml is None:
            self._nvml_available = False
            return False
        try:
            pynvml.nvmlInit()
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._nvml_initialized = True
            self._nvml_available = True
        except Exception as exc:
            logger.debug("NVML init skipped: %s", exc)
            self._nvml_handle = None
            self._nvml_initialized = False
            self._nvml_available = False
        return self._nvml_available

    def ensure_cuda_guard(self) -> bool:
        """Applies per-process VRAM fraction cap once before heavy allocations."""
        with self._lock:
            torch = _try_import_torch()
            if torch is None or not torch.cuda.is_available():
                return False
            if not self._cuda_initialized:
                try:
                    torch.cuda.set_device(self.device_index)
                    torch.cuda.set_per_process_memory_fraction(
                        self.memory_fraction, self.device_index
                    )
                    self._cuda_initialized = True
                except Exception as exc:
                    logger.warning("Failed to set CUDA memory fraction %.2f: %s", self.memory_fraction, exc)
                    return False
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
        """Captures real NVML process/device VRAM + PyTorch allocator stats."""
        nvml_ok = self._ensure_nvml()
        torch = _try_import_torch()
        t_alloc = 0.0
        t_res = 0.0
        if torch is not None and torch.cuda.is_available():
            try:
                t_alloc = float(torch.cuda.memory_allocated(self.device_index)) / (1024.0 * 1024.0)
                t_res = float(torch.cuda.memory_reserved(self.device_index)) / (1024.0 * 1024.0)
            except Exception:
                pass

        if not nvml_ok or self._nvml_handle is None:
            return NvmlSnapshot(
                available=False,
                torch_allocated_mb=t_alloc,
                torch_reserved_mb=t_res,
            )

        pynvml = _try_import_pynvml()
        if pynvml is None:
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

    def _move_to_device(self, obj: Any, device: str, *, strict: bool = False) -> Any:
        """Moves modules, tensors, dicts, lists, and Ultralytics predictors to `device`.

        Returns the moved object so out-of-place `.to()` calls (e.g. `torch.Tensor`)
        never leak GPU tensors in `_cpu_cache`. When `strict=True` (moving to CUDA),
        OOM / RuntimeError exceptions propagate instead of silently returning a CPU model.
        """
        if obj is None:
            return None

        # Ultralytics YOLO/YOLOE wrapper: calling `obj.to(device)` directly destroys `obj.predictor`
        # and forces a ~500-700 ms Conv+BN re-fusion on the next `.predict()`! Instead, migrate `obj.model`,
        # `obj.model.pe`, and `obj.predictor.model` in-place while preserving the fused `predictor`!
        is_ultralytics_wrapper = (
            hasattr(obj, "predictor")
            and hasattr(obj, "overrides")
            and getattr(obj, "model", None) is not None
            and hasattr(getattr(obj, "model", None), "parameters")
        )
        if is_ultralytics_wrapper:
            torch_u = _try_import_torch()
            inner_m = getattr(obj, "model", None)
            try:
                if inner_m is not None and hasattr(inner_m, "to") and callable(inner_m.to):
                    inner_m.to(device)
                if inner_m is not None and hasattr(inner_m, "pe"):
                    pe_v = getattr(inner_m, "pe", None)
                    if pe_v is not None and hasattr(pe_v, "to") and callable(pe_v.to):
                        inner_m.pe = pe_v.to(device)
                if inner_m is not None and device == "cpu" and torch_u is not None:
                    for k, v in list(vars(inner_m).items()):
                        if isinstance(v, torch_u.Tensor) and v.is_cuda:
                            setattr(inner_m, k, v.to("cpu"))
                predictor = getattr(obj, "predictor", None)
                if predictor is not None:
                    pred_model = getattr(predictor, "model", None)
                    if pred_model is not None and hasattr(pred_model, "to") and callable(pred_model.to):
                        pred_model.to(device)
                    if torch_u is not None and hasattr(predictor, "device"):
                        predictor.device = torch_u.device(device)
                    if device == "cpu":
                        for transient_attr in ("dataset", "results", "batch"):
                            if hasattr(predictor, transient_attr):
                                setattr(predictor, transient_attr, None)
                return obj
            except Exception:
                try:
                    setattr(obj, "predictor", None)
                except Exception:
                    pass
                if strict:
                    raise
                return obj

        if hasattr(obj, "to") and callable(obj.to):
            try:
                moved = obj.to(device)
                return moved if moved is not None else obj
            except Exception:
                if strict:
                    raise
                return obj

        if isinstance(obj, dict):
            for k in list(obj.keys()):
                obj[k] = self._move_to_device(obj[k], device, strict=strict)
            return obj

        if isinstance(obj, list):
            for i in range(len(obj)):
                obj[i] = self._move_to_device(obj[i], device, strict=strict)
            return obj

        if isinstance(obj, tuple):
            return tuple(self._move_to_device(x, device, strict=strict) for x in obj)

        return obj

    def _flush_cuda_cache(self, *, full_gc: bool = True) -> None:
        torch = _try_import_torch()
        if full_gc:
            gc.collect()
        else:
            # Fast gen-0 sweep (<0.5 ms); escalate to full gc.collect() ONLY if a cyclic Python
            # object (e.g. Sam2VideoInferenceSession) stranded CUDA tensors above the 32 MB cuBLAS base!
            gc.collect(0)
            if torch is not None and torch.cuda.is_available():
                try:
                    if torch.cuda.memory_allocated(self.device_index) > 34 * 1024 * 1024:
                        gc.collect()
                except Exception:
                    pass
        if torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.synchronize(self.device_index)
                torch.cuda.empty_cache()
                if full_gc and hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
            except Exception:
                pass

    def _evict_cpu_cache_entry(self, name: str) -> None:
        ev_model = self._cpu_cache.pop(name, None)
        ev_cleanup = self._cpu_cache_cleanups.pop(name, None)
        self._cpu_cache_parks.pop(name, None)
        self._cpu_cache_unparks.pop(name, None)
        if ev_model is None:
            return
        if ev_cleanup is not None:
            try:
                ev_cleanup(ev_model)
            except Exception as exc:
                logger.debug("ModelHost CPU-cache eviction cleanup for %s failed: %s", name, exc)
        self._move_to_device(ev_model, "cpu", strict=False)
        if isinstance(ev_model, dict):
            ev_model.clear()
        del ev_model

    def _enforce_cpu_cache_limit(self) -> None:
        while len(self._cpu_cache) > self.max_cpu_cache_models:
            oldest_name = next(iter(self._cpu_cache))
            self._evict_cpu_cache_entry(oldest_name)

    def unload(
        self,
        *,
        drop_cpu_cache: bool = False,
        allow_cache: bool = True,
        _had_error: bool = False,
    ) -> None:
        """Explicitly releases the currently active GPU model and flushes CUDA cache."""
        with self._lock:
            can_cache = bool(
                self.keep_cpu_cache
                and (not drop_cpu_cache)
                and allow_cache
                and (not _had_error)
            )
            if self._active_model is not None:
                name = self._active_name or "<unnamed>"
                model = self._active_model
                cleanup = self._active_cleanup
                park_cpu = self._active_park_cpu
                unpark_gpu = self._active_unpark_gpu
                self._active_model = None
                self._active_name = None
                self._active_cleanup = None
                self._active_park_cpu = None
                self._active_unpark_gpu = None

                moved: Any = None
                park_ok = False
                if can_cache and park_cpu is not None:
                    try:
                        moved = park_cpu(model)
                        park_ok = True
                    except Exception as exc:
                        logger.debug("ModelHost park_cpu callback for %s failed (%s); falling back to cleanup", name, exc)
                        can_cache = False

                if not park_ok:
                    dict_backup = dict(model) if (can_cache and isinstance(model, dict)) else None
                    if cleanup is not None:
                        try:
                            cleanup(model)
                        except Exception as exc:
                            logger.debug("ModelHost cleanup callback for %s failed: %s", name, exc)
                            can_cache = False
                    if can_cache and dict_backup and isinstance(model, dict) and len(model) == 0:
                        model.update(dict_backup)
                    moved = self._move_to_device(model, "cpu", strict=False)

                if can_cache and moved is not None and (not isinstance(moved, dict) or len(moved) > 0):
                    self._cpu_cache.pop(name, None)
                    self._cpu_cache[name] = moved
                    self._cpu_cache.move_to_end(name)
                    if cleanup is not None:
                        self._cpu_cache_cleanups[name] = cleanup
                    else:
                        self._cpu_cache_cleanups.pop(name, None)
                    if park_cpu is not None:
                        self._cpu_cache_parks[name] = park_cpu
                    else:
                        self._cpu_cache_parks.pop(name, None)
                    if unpark_gpu is not None:
                        self._cpu_cache_unparks[name] = unpark_gpu
                    else:
                        self._cpu_cache_unparks.pop(name, None)
                    self._enforce_cpu_cache_limit()
                else:
                    if isinstance(moved, dict):
                        moved.clear()
                del model, moved

            if drop_cpu_cache:
                for cached_name in list(self._cpu_cache.keys()):
                    self._evict_cpu_cache_entry(cached_name)
                self._cpu_cache.clear()
                self._cpu_cache_cleanups.clear()
                self._cpu_cache_parks.clear()
                self._cpu_cache_unparks.clear()

            self._flush_cuda_cache(full_gc=(not can_cache))

    def acquire(
        self,
        name: str,
        loader: Callable[[], Any],
        *,
        on_gpu: bool = True,
        cleanup: Callable[[Any], None] | None = None,
        park_cpu: Callable[[Any], Any] | None = None,
        unpark_gpu: Callable[[Any, str], Any] | None = None,
    ) -> Any:
        """Loads `name`, strictly unloading any other resident GPU model first."""
        with self._lock:
            if on_gpu and self._active_name == name and self._active_model is not None:
                if cleanup is not None:
                    self._active_cleanup = cleanup
                if park_cpu is not None:
                    self._active_park_cpu = park_cpu
                if unpark_gpu is not None:
                    self._active_unpark_gpu = unpark_gpu
                return self._active_model

            if on_gpu:
                if self._active_model is not None and self._active_name != name:
                    self.unload()
                self.ensure_cuda_guard()

            if on_gpu and name in self._cpu_cache:
                cached = self._cpu_cache.pop(name)
                saved_cleanup = self._cpu_cache_cleanups.pop(name, None)
                saved_park = self._cpu_cache_parks.pop(name, None)
                saved_unpark = self._cpu_cache_unparks.pop(name, None)
                eff_cleanup = cleanup if cleanup is not None else saved_cleanup
                eff_park = park_cpu if park_cpu is not None else saved_park
                eff_unpark = unpark_gpu if unpark_gpu is not None else saved_unpark
                target_dev = f"cuda:{self.device_index}"
                try:
                    moved = (
                        eff_unpark(cached, target_dev)
                        if eff_unpark is not None
                        else self._move_to_device(cached, target_dev, strict=True)
                    )
                except Exception:
                    # Put back safely on CPU and flush partial CUDA allocations before re-raising
                    try:
                        restored = eff_park(cached) if eff_park is not None else self._move_to_device(cached, "cpu", strict=False)
                    except Exception:
                        restored = self._move_to_device(cached, "cpu", strict=False)
                    self._cpu_cache[name] = restored
                    if eff_cleanup is not None:
                        self._cpu_cache_cleanups[name] = eff_cleanup
                    if eff_park is not None:
                        self._cpu_cache_parks[name] = eff_park
                    if eff_unpark is not None:
                        self._cpu_cache_unparks[name] = eff_unpark
                    self._enforce_cpu_cache_limit()
                    self._flush_cuda_cache()
                    raise
                self._active_name = name
                self._active_model = moved
                self._active_cleanup = eff_cleanup
                self._active_park_cpu = eff_park
                self._active_unpark_gpu = eff_unpark
                return moved

            try:
                model = loader()
            except Exception:
                if on_gpu:
                    self._flush_cuda_cache()
                raise

            if on_gpu:
                self._active_name = name
                self._active_model = model
                self._active_cleanup = cleanup
                self._active_park_cpu = park_cpu
                self._active_unpark_gpu = unpark_gpu
            return model

    def _append_history(self, report: StageMemoryReport) -> None:
        self.history.append(report)
        if len(self.history) > self.max_history:
            del self.history[: len(self.history) - self.max_history]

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
        park_cpu: Callable[[Any], Any] | None = None,
        unpark_gpu: Callable[[Any, str], Any] | None = None,
    ) -> Iterator[tuple[Any, StageMemoryReport]]:
        """Thread-safe context manager enforcing serial GPU residency & live NVML peak tracking."""
        with self._lock:
            if on_gpu and self._gpu_stage_depth > 0:
                if self._gpu_stage_model != model_name:
                    raise RuntimeError(
                        f"Nested GPU ModelHost.stage({stage_name!r}, {model_name!r}) violates single-GPU "
                        f"residency while {self._gpu_stage_model!r} is active."
                    )

            is_nested_same = on_gpu and self._gpu_stage_depth > 0

            if on_gpu and not is_nested_same:
                # Preserve warm reuse when the exact same model is already resident (`unload_after=False`).
                if self._active_model is not None and self._active_name != model_name:
                    self.unload()
                elif self._pending_cuda_flush:
                    # Flush any caching-allocator blocks stranded while a prior exception traceback unwound
                    gc.collect()
                    torch_f = _try_import_torch()
                    if torch_f is not None and torch_f.cuda.is_available():
                        try:
                            torch_f.cuda.empty_cache()
                        except Exception:
                            pass
                    self._pending_cuda_flush = False
                self.ensure_cuda_guard()

            torch = _try_import_torch()
            if on_gpu and not is_nested_same and torch is not None and torch.cuda.is_available():
                try:
                    # Release any fragmented unallocated segments (<0.3 ms) before resetting peak stats
                    # so prior stages' free-pool fragmentation never inflates downstream max_memory_reserved!
                    if self._active_model is None:
                        if torch.cuda.memory_allocated(self.device_index) > 34 * 1024 * 1024:
                            gc.collect()
                        if torch.cuda.memory_reserved(self.device_index) > 40 * 1024 * 1024:
                            torch.cuda.empty_cache()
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

            # Lightweight background NVML peak poller captures mid-stage transient VRAM spikes
            stop_poll = threading.Event()
            peak_state = {
                "proc_mb": before.process_used_mb,
                "dev_mb": before.device_used_mb,
            }
            poll_thread: threading.Thread | None = None
            if on_gpu and before.available:
                def _poll_nvml() -> None:
                    while not stop_poll.wait(self.nvml_poll_interval_sec):
                        snap = self.snapshot_memory()
                        if snap.available:
                            if snap.process_used_mb > peak_state["proc_mb"]:
                                peak_state["proc_mb"] = snap.process_used_mb
                            if snap.device_used_mb > peak_state["dev_mb"]:
                                peak_state["dev_mb"] = snap.device_used_mb

                poll_thread = threading.Thread(target=_poll_nvml, daemon=True, name="l3-nvml-poller")
                poll_thread.start()

            if on_gpu:
                self._gpu_stage_depth += 1
                self._gpu_stage_model = model_name

            model: Any = None
            had_error = False
            try:
                model = self.acquire(
                    model_name,
                    loader,
                    on_gpu=on_gpu,
                    cleanup=cleanup,
                    park_cpu=park_cpu,
                    unpark_gpu=unpark_gpu,
                )
                yield model, report
            except BaseException as exc:
                had_error = True
                report.extra["status"] = "error"
                report.extra["error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                stop_poll.set()
                if poll_thread is not None:
                    poll_thread.join(timeout=0.25)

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
                report.nvml_proc_peak_mb = max(
                    report.nvml_proc_peak_mb, peak_state["proc_mb"], after.process_used_mb
                )
                report.nvml_device_peak_mb = max(
                    report.nvml_device_peak_mb, peak_state["dev_mb"], after.device_used_mb
                )
                report.torch_peak_alloc_mb = max(report.torch_peak_alloc_mb, t_peak_alloc)
                report.torch_peak_reserved_mb = max(report.torch_peak_reserved_mb, t_peak_res)
                if not had_error:
                    report.extra.setdefault("status", "ok")
                self._append_history(report)

                if on_gpu:
                    self._gpu_stage_depth = max(0, self._gpu_stage_depth - 1)
                    if self._gpu_stage_depth == 0:
                        self._gpu_stage_model = None

                # Release local `model` reference BEFORE unload so GC can reclaim immediately!
                cpu_model_to_clean = model if (not on_gpu and cleanup is not None) else None
                model = None

                if not on_gpu:
                    if cpu_model_to_clean is not None and (unload_after or had_error):
                        try:
                            cleanup(cpu_model_to_clean)  # type: ignore[misc]
                        except Exception as exc:
                            logger.debug("CPU ModelHost cleanup for %s failed: %s", model_name, exc)
                elif not is_nested_same and (unload_after or had_error):
                    self.unload(allow_cache=not had_error, _had_error=had_error)
                    if had_error:
                        self._pending_cuda_flush = True


_GLOBAL_HOST_LOCK = threading.Lock()
_GLOBAL_HOST: ModelHost | None = None


def get_model_host() -> ModelHost:
    global _GLOBAL_HOST
    if _GLOBAL_HOST is None:
        with _GLOBAL_HOST_LOCK:
            if _GLOBAL_HOST is None:
                raw_keep = os.environ.get("L3_KEEP_CPU_CACHE", "1").strip().lower()
                keep_cpu = raw_keep not in ("0", "false", "no", "off", "disabled")
                raw_max = os.environ.get("L3_MAX_CPU_CACHE_MODELS", "8").strip()
                try:
                    max_models = max(1, int(raw_max))
                except ValueError:
                    max_models = 8
                _GLOBAL_HOST = ModelHost(keep_cpu_cache=keep_cpu, max_cpu_cache_models=max_models)
    return _GLOBAL_HOST


def reset_model_host(*, unload: bool = True) -> None:
    """Resets the global ModelHost singleton (primarily for test isolation)."""
    global _GLOBAL_HOST
    with _GLOBAL_HOST_LOCK:
        if _GLOBAL_HOST is not None and unload:
            _GLOBAL_HOST.unload(drop_cpu_cache=True)
        _GLOBAL_HOST = None
