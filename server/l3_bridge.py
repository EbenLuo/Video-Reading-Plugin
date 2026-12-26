"""Pure-stdlib Python 3.13 -> Python 3.12 L3 GPU Worker Bridge & Smart Video Domain Router.

Architectural Guarantee (Plan 1: Dual-Environment Decoupling):
- Imports ZERO GPU/torch/PyAV/OpenCV libraries so the Python 3.13 main MCP server stays
  ultra-lightweight, zero-VRAM, and 100% functional on CPU-only machines.
- Auto-discovers the isolated Python 3.12 L3 interpreter (`L3_PYTHON_EXE`, `<data_dir>/l3_config.json`,
  `<repo>/.venv-l3/Scripts/python.exe`) and lazily spawns `server/l3/worker.py --stdio` ONLY when
  dynamic L3 perception is actually needed.
- Gracefully degrades to Route A if Python 3.12 / CUDA is missing, disabled, or times out.
"""

from __future__ import annotations

import atexit
import collections
import json
import logging
import os
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

logger = logging.getLogger("video_reader.l3_bridge")

_SERVER_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SERVER_DIR.parent
_WORKER_SCRIPT = _SERVER_DIR / "l3" / "worker.py"

_DYNAMIC_TITLE_RE = re.compile(
    r"(?:\b(?:blender|3d|orbit|cinema|vlog|sport|parkour|dance|cooking|unboxing|drone|gopro|gameplay|trailer|bmx|skate|teardown)\b|"
    r"实拍|运镜|航拍|跟拍|动作示范|舞蹈|体育|做菜|烹饪|开箱|电影|短片|预告片|3D建模|雕刻|视口|拆解)",
    re.IGNORECASE,
)

_SCREEN_TITLE_RE = re.compile(
    r"(?:\b(?:tutorial|lecture|course|python|sql|javascript|react|rust|git|docker|kubernetes|leetcode|algorithm|slides|ppt|code|terminal|vscode)\b|"
    r"源码|代码|编程|算法|教程|公开课|精讲|PPT|课件|论文精读|八股|面试|命令行|终端)",
    re.IGNORECASE,
)


def _is_disabled_flag(val: str) -> bool:
    return val.strip().lower() in ("0", "false", "off", "none", "disabled", "no")


def resolve_l3_python(data_dir: Path | None = None) -> Path | None:
    """Auto-discovers the Python 3.12 L3 worker executable without touching Python 3.13 host env."""
    env_raw = os.environ.get("L3_PYTHON_EXE", "").strip()
    if env_raw:
        if _is_disabled_flag(env_raw):
            return None
        p = Path(env_raw).expanduser()
        return p.resolve() if p.is_file() else None

    home_dir = Path.home()
    cfg_dirs: list[Path] = []
    if data_dir is not None:
        cfg_dirs.append(Path(data_dir))
    for default_cfg_dir in (
        home_dir / ".gemini" / "antigravity" / "plugin_data" / "video-reading-plugin",
        home_dir / ".video-reading-plugin" / "data",
    ):
        if default_cfg_dir not in cfg_dirs:
            cfg_dirs.append(default_cfg_dir)

    candidates: list[Path] = []
    for cdir in cfg_dirs:
        for cfg_name in ("l3_config.json", "config.json"):
            cfg_p = cdir / cfg_name
            if cfg_p.is_file():
                try:
                    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                    if cfg_name == "l3_config.json" and cfg.get("enabled") is False:
                        return None
                    py_val = str(cfg.get("python_exe") or cfg.get("l3_python_exe") or "").strip()
                    if py_val:
                        if _is_disabled_flag(py_val):
                            return None
                        candidates.append(Path(py_val).expanduser())
                except Exception:
                    pass

    # Local repo, installed global plugin dir, and sibling L3 repo `.venv-l3` (Windows & POSIX)
    installed_plugin_dir = home_dir / ".gemini" / "config" / "plugins" / "video-reading-plugin"
    candidates.extend(
        [
            _REPO_ROOT / ".venv-l3" / "Scripts" / "python.exe",
            _REPO_ROOT / ".venv-l3" / "bin" / "python",
            installed_plugin_dir / ".venv-l3" / "Scripts" / "python.exe",
            installed_plugin_dir / ".venv-l3" / "bin" / "python",
            _REPO_ROOT.parent / "Video-Reading-Plugin-L3" / ".venv-l3" / "Scripts" / "python.exe",
            _REPO_ROOT.parent / "Video-Reading-Plugin-L3" / ".venv-l3" / "bin" / "python",
        ]
    )

    for cand in candidates:
        try:
            if cand.is_file():
                return cand.resolve()
        except OSError:
            continue
    return None


def classify_video_routing(
    session: dict[str, Any],
    *,
    requested_mode: str = "auto",
    has_audio_query: bool = False,
    has_entity_tracking: bool = False,
) -> dict[str, Any]:
    """Smart Route A vs Route B domain router operating on lightweight Route A session telemetry.

    Returns `{"route": "route_a_screen" | "route_b_l3", "reason": str, "signals": {...}}`.
    """
    req = (requested_mode or "auto").strip().lower()
    if req in ("off", "route_a", "a", "false", "0"):
        return {"route": "route_a_screen", "reason": "explicit_route_a", "signals": {}}
    if req in ("on", "l3", "route_b", "b", "true", "1"):
        return {"route": "route_b_l3", "reason": "explicit_l3_requested", "signals": {}}
    if has_entity_tracking:
        return {"route": "route_b_l3", "reason": "entity_or_motion_tracking_requested", "signals": {}}
    if has_audio_query:
        return {"route": "route_b_l3", "reason": "non_speech_audio_query_requested", "signals": {}}

    meta = session.get("metadata") or {}
    title = str(meta.get("title") or "")
    dur = max(1.0, float(meta.get("duration_sec") or 0.0))

    wm = session.get("screen_world_model") or {}
    states = wm.get("states") or []
    static_share_pct = sum(float(s.get("time_share_pct") or 0.0) for s in states)
    persistent_states = [s for s in states if float(s.get("time_share_pct") or 0.0) >= 8.0]

    events = session.get("visual_events") or []
    cont_motion_sec = sum(
        max(0.0, float(ev.get("end", ev.get("t", 0.0))) - float(ev.get("start", ev.get("t", 0.0))))
        for ev in events
        if str(ev.get("type") or "") == "continuous_motion"
    )
    cont_motion_pct = min(100.0, 100.0 * cont_motion_sec / dur)
    scroll_count = sum(1 for ev in events if str(ev.get("type") or "") == "scroll")

    title_is_dynamic = bool(_DYNAMIC_TITLE_RE.search(title))
    title_is_screen = bool(_SCREEN_TITLE_RE.search(title))

    signals = {
        "static_share_pct": round(static_share_pct, 1),
        "persistent_state_count": len(persistent_states),
        "continuous_motion_pct": round(cont_motion_pct, 1),
        "scroll_count": scroll_count,
        "title_is_dynamic": title_is_dynamic,
        "title_is_screen": title_is_screen,
    }

    # Strong screen/tutorial signals -> keep 100% lightweight Route A (0 VRAM, zero worker spin-up!)
    if scroll_count >= 2 and cont_motion_pct < 25.0:
        return {"route": "route_a_screen", "reason": "persistent_screen_tutorial", "signals": signals}
    if static_share_pct >= 45.0 and cont_motion_pct < 20.0 and not title_is_dynamic:
        return {"route": "route_a_screen", "reason": "persistent_screen_tutorial", "signals": signals}
    if title_is_screen and cont_motion_pct < 25.0 and not title_is_dynamic:
        return {"route": "route_a_screen", "reason": "technical_tutorial_title", "signals": signals}

    # Strong live-action / continuous-motion / 3D-camera signals -> escalate to Route B L3
    if cont_motion_pct >= 25.0:
        return {"route": "route_b_l3", "reason": "high_continuous_motion", "signals": signals}
    if title_is_dynamic and static_share_pct < 60.0:
        return {"route": "route_b_l3", "reason": "dynamic_or_3d_video_domain", "signals": signals}
    if wm and static_share_pct < 25.0 and dur >= 15.0 and not title_is_screen:
        return {"route": "route_b_l3", "reason": "low_static_screen_persistence", "signals": signals}

    return {"route": "route_a_screen", "reason": "default_lightweight_route_a", "signals": signals}


class L3WorkerClient:
    """Thread-safe persistent subprocess client managing the Python 3.12 L3 GPU worker."""

    def __init__(
        self,
        *,
        python_exe: str | Path | None = None,
        data_dir: Path | None = None,
        idle_timeout: float = 300.0,
    ) -> None:
        self._explicit_python = Path(python_exe) if python_exe else None
        self._data_dir = Path(data_dir) if data_dir else None
        self._idle_timeout = float(idle_timeout)

        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=80)
        self._stderr_thread: threading.Thread | None = None
        self._cached_health: dict[str, Any] | None = None
        self._cached_health_at: float = 0.0
        self._atexit_registered = True
        atexit.register(self.close)

    @staticmethod
    def _close_pipes(proc: subprocess.Popen[bytes] | None) -> None:
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

    def _get_python_exe(self) -> Path | None:
        if self._explicit_python is not None:
            return self._explicit_python if self._explicit_python.is_file() else None
        return resolve_l3_python(self._data_dir)

    def _drain_stderr(self, pipe: Any) -> None:
        try:
            for raw_line in iter(pipe.readline, b""):
                self._stderr_tail.append(raw_line.decode("utf-8", errors="replace").rstrip())
        except Exception:
            pass

    def _ensure_started(self) -> tuple[bool, str]:
        if self._proc is not None and self._proc.poll() is None:
            return True, ""

        if self._proc is not None:
            self._close_pipes(self._proc)
            self._proc = None

        py_exe = self._get_python_exe()
        if py_exe is None:
            return False, "L3 Python 3.12 runtime not configured (set L3_PYTHON_EXE or install .venv-l3)"
        if not _WORKER_SCRIPT.is_file():
            return False, f"L3 worker script missing: {_WORKER_SCRIPT}"

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        try:
            self._stderr_tail.clear()
            idle_arg = f"{max(0.0, float(self._idle_timeout)):g}"
            self._proc = subprocess.Popen(
                [str(py_exe), "-u", str(_WORKER_SCRIPT), "--stdio", "--idle-timeout", idle_arg],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                env=env,
                creationflags=creationflags,
            )
            self._cached_health = None
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr, args=(self._proc.stderr,), daemon=True, name="l3-bridge-stderr"
            )
            self._stderr_thread.start()
            return True, ""
        except Exception as exc:
            self._proc = None
            return False, f"Failed to spawn L3 worker ({py_exe}): {exc}"

    def _kill_proc(self) -> None:
        proc = self._proc
        self._proc = None
        self._cached_health = None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
            self._close_pipes(proc)

    def call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_sec: float = 180.0,
    ) -> dict[str, Any]:
        """Sends one binary NDJSON RPC request to the Python 3.12 worker and waits with timeout protection."""
        t_start = time.monotonic()
        lock_wait = min(max(float(timeout_sec), 45.0), 60.0)
        if not self._lock.acquire(timeout=lock_wait):
            return {
                "ok": False,
                "available": True,
                "error": f"L3 worker busy (lock wait exceeded {lock_wait:.0f}s) for `{method}`",
            }
        try:
            payload_params = params or {}
            try:
                json.dumps(payload_params, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError) as exc:
                return {"ok": False, "available": True, "error": f"Invalid RPC payload for `{method}`: {exc}"}

            for attempt in range(2):
                was_warm = self._proc is not None and self._proc.poll() is None
                ok, err = self._ensure_started()
                proc = self._proc
                if not ok or proc is None or proc.stdin is None or proc.stdout is None:
                    return {"ok": False, "available": False, "error": err}

                req_id = uuid.uuid4().hex[:10]
                payload = {"id": req_id, "method": method, "params": payload_params}
                raw_req = (json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                try:
                    proc.stdin.write(raw_req)
                    proc.stdin.flush()
                except Exception as exc:
                    self._kill_proc()
                    if attempt == 0 and was_warm:
                        logger.debug("Warm L3 worker pipe closed on write (%s); restarting once", exc)
                        continue
                    return {"ok": False, "available": False, "error": f"Worker write failed: {exc}"}

                # Capture local stdout handle so a timed-out reader thread can NEVER read from a respawned worker
                stdout_pipe = proc.stdout
                res_holder: dict[str, Any] = {}

                def _read_resp(
                    pipe: Any = stdout_pipe,
                    holder: dict[str, Any] = res_holder,
                    expected_id: str = req_id,
                ) -> None:
                    try:
                        while True:
                            raw_line = pipe.readline()
                            if not raw_line:
                                holder["eof"] = True
                                return
                            line = raw_line.lstrip(b"\xef\xbb\xbf").decode("utf-8", errors="replace").strip()
                            if not line:
                                continue
                            try:
                                obj = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(obj, dict) and (obj.get("id") == expected_id or obj.get("id") is None):
                                holder["obj"] = obj
                                return
                    except Exception as exc:
                        holder["exc"] = str(exc)

                remaining = max(0.5, float(timeout_sec) - (time.monotonic() - t_start))
                reader = threading.Thread(target=_read_resp, daemon=True)
                reader.start()
                reader.join(timeout=remaining)

                if reader.is_alive():
                    self._kill_proc()
                    tail = " | ".join(list(self._stderr_tail)[-4:])
                    return {
                        "ok": False,
                        "available": True,
                        "timed_out": True,
                        "error": f"L3 worker timed out after {timeout_sec:.0f}s in `{method}` ({tail})",
                    }

                if "obj" in res_holder:
                    resp = dict(res_holder["obj"])
                    resp.setdefault("available", True)
                    # Refresh cached health TTL on any successful warm RPC so active sessions avoid spurious health pings
                    if resp.get("ok") and self._cached_health is not None and self._cached_health.get("ok"):
                        self._cached_health_at = time.monotonic()
                    return resp

                if attempt == 0 and was_warm and res_holder.get("eof") and "exc" not in res_holder:
                    logger.debug("Warm L3 worker returned immediate EOF on `%s`; restarting once", method)
                    self._kill_proc()
                    continue

                rc = proc.poll()
                tail = " | ".join(list(self._stderr_tail)[-5:])
                self._kill_proc()
                return {
                    "ok": False,
                    "available": False,
                    "error": f"L3 worker exited unexpectedly (rc={rc}): {res_holder.get('exc') or tail or 'EOF'}",
                }
            return {"ok": False, "available": False, "error": f"L3 worker retry exhausted for `{method}`"}
        finally:
            self._lock.release()

    def health(self, *, force_refresh: bool = False, timeout_sec: float = 45.0) -> dict[str, Any]:
        """Checks whether the decoupled Python 3.12 L3 GPU worker is available & healthy."""
        with self._lock:
            now = time.monotonic()
            if (not force_refresh) and self._cached_health is not None:
                ttl = 60.0 if self._cached_health.get("ok") else 5.0
                if (now - self._cached_health_at) < ttl:
                    return self._cached_health

            if self._get_python_exe() is None:
                res = {
                    "ok": False,
                    "available": False,
                    "error": "L3 Python 3.12 interpreter not configured",
                }
                self._cached_health = res
                self._cached_health_at = now
                return res

            resp = self.call("health", {}, timeout_sec=timeout_sec)
            # Do not pin transient cold-start timeouts in the health cache
            if not resp.get("timed_out"):
                self._cached_health = resp
                self._cached_health_at = now
            return resp

    def is_available(self, *, require_cuda: bool = False) -> bool:
        h = self.health()
        if not h.get("ok"):
            return False
        if require_cuda:
            return bool((h.get("result") or {}).get("cuda_available"))
        return True

    def semantic_search(
        self,
        *,
        semantic_npz_path: str | Path | None = None,
        tier1_json_path: str | Path | None = None,
        visual_query: str = "",
        audio_query: str = "",
        ocr_candidates: list[dict[str, Any]] | None = None,
        transcript_candidates: list[dict[str, Any]] | None = None,
        action_events_json_path: str = "",
        action_query: str = "",
        event_type: str = "",
        top_k: int = 10,
        timeout_sec: float = 60.0,
    ) -> dict[str, Any]:
        """Typed RPC helper for L3 cross-modal semantic, acoustic, and action/HOI RRF search."""
        params: dict[str, Any] = {
            "semantic_npz_path": str(semantic_npz_path) if semantic_npz_path else None,
            "tier1_json_path": str(tier1_json_path) if tier1_json_path else None,
            "visual_query": visual_query,
            "audio_query": audio_query,
            "ocr_candidates": ocr_candidates or [],
            "transcript_candidates": transcript_candidates or [],
            "action_events_json_path": str(action_events_json_path) if action_events_json_path else "",
            "action_query": action_query,
            "event_type": event_type,
            "top_k": int(top_k),
        }
        return self.call("semantic_search", params, timeout_sec=timeout_sec)

    def close(self) -> None:
        if self._atexit_registered:
            self._atexit_registered = False
            try:
                atexit.unregister(self.close)
            except Exception:
                pass
        with self._lock:
            proc = self._proc
            self._proc = None
            self._cached_health = None
            if proc is not None:
                if proc.poll() is None:
                    try:
                        if proc.stdin is not None:
                            proc.stdin.write(
                                (json.dumps({"id": "bye", "method": "shutdown", "params": {}}) + "\n").encode("utf-8")
                            )
                            proc.stdin.flush()
                        proc.wait(timeout=3.0)
                    except Exception:
                        try:
                            proc.kill()
                            proc.wait(timeout=2.0)
                        except Exception:
                            pass
                self._close_pipes(proc)


_BRIDGE_LOCK = threading.Lock()
_DEFAULT_CLIENT: L3WorkerClient | None = None


def get_l3_client(data_dir: Path | None = None) -> L3WorkerClient:
    global _DEFAULT_CLIENT
    with _BRIDGE_LOCK:
        if _DEFAULT_CLIENT is None:
            _DEFAULT_CLIENT = L3WorkerClient(data_dir=data_dir)
        elif data_dir is not None:
            new_dir = Path(data_dir)
            if _DEFAULT_CLIENT._data_dir != new_dir:
                _DEFAULT_CLIENT._data_dir = new_dir
                _DEFAULT_CLIENT._cached_health = None
        return _DEFAULT_CLIENT


def reset_l3_client() -> None:
    """Closes and clears the cached L3 worker client singleton (for tests / env changes)."""
    global _DEFAULT_CLIENT
    with _BRIDGE_LOCK:
        if _DEFAULT_CLIENT is not None:
            _DEFAULT_CLIENT.close()
            _DEFAULT_CLIENT = None
