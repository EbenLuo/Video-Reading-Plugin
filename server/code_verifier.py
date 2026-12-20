"""Grounded Code Execution & Output Verification Engine for coding/algorithm videos (v1.9).

Supports:
- Python (AST static audit + isolated subprocess sandbox + REPL prompt stripping + auto expression echo)
- SQL (built-in SQLite in-memory `:memory:` execution + tabular result formatting)
- JavaScript (isolated Node.js subprocess when `node` is installed on PATH)
- Honest external-SDK detection (e.g., Blender `bpy`, Unreal, CUDA) -> `UNAVAILABLE_RUNTIME` with AST check,
  plus optional `mock_setup` clearly tagged as `PASS_MOCK_STUB` / `OFFLINE_DRAFT` (never masquerades as native SDK).
- Numeric-tolerance & line-diff reconciliation against video on-screen `expected_output`.
"""

from __future__ import annotations

import ast
import difflib
import importlib.util
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Safety Policies (Defense-in-Depth)
# ---------------------------------------------------------------------------

_PY_BLOCKED_MODULES = frozenset(
    {
        "subprocess",
        "socket",
        "http",
        "urllib",
        "requests",
        "httpx",
        "aiohttp",
        "ftplib",
        "smtplib",
        "poplib",
        "imaplib",
        "telnetlib",
        "paramiko",
        "shutil",
        "ctypes",
        "cffi",
        "multiprocessing",
        "signal",
        "pty",
        "fcntl",
        "termios",
        "webbrowser",
        "winreg",
        "msvcrt",
        "ssl",
        "xmlrpc",
        "pickle",
        "shelve",
        "marshal",
        "importlib",
        "runpy",
        "code",
        "codeop",
        "pdb",
        "bdb",
        "pathlib",
        "glob",
        "tempfile",
        "linecache",
        "fileinput",
        "codecs",
        "zipfile",
        "tarfile",
        "gzip",
        "bz2",
        "lzma",
        "gc",
        "inspect",
        "threading",
        "concurrent",
    }
)

_PY_BLOCKED_OS_ATTRS = frozenset(
    {
        "system",
        "popen",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "execv",
        "execve",
        "execl",
        "execle",
        "execlp",
        "execvp",
        "remove",
        "unlink",
        "rmdir",
        "removedirs",
        "rename",
        "replace",
        "chmod",
        "chown",
        "kill",
        "killpg",
        "fork",
        "startfile",
        "putenv",
        "unsetenv",
        "environ",
        "listdir",
        "scandir",
        "walk",
        "getenv",
        "getcwd",
        "chdir",
        "open",
        "read",
        "write",
    }
)

_PY_BLOCKED_CALLS = frozenset({"eval", "exec", "compile", "__import__", "breakpoint", "input"})
_PY_BLOCKED_DUNDERS = frozenset(
    {"__subclasses__", "__globals__", "__builtins__", "__code__", "__closure__", "__loader__", "__spec__"}
)
_PY_WRITE_MODES = ("w", "a", "x", "+")

_JS_BLOCKED_PATTERNS = [
    (re.compile(r"\brequire\s*\("), "require() module loading is blocked in pure JS sandbox"),
    (re.compile(r"\bimport\s*\("), "dynamic import() is blocked in pure JS sandbox"),
    (re.compile(r"\bimport\b[^;\n]*['\"](?:node:)?(?:fs|child_process|net|http|https|dgram|tls|dns|cluster|worker_threads|vm|os)['\"]"), "blocked ES import module"),
    (re.compile(r"\b(?:globalThis\.|global\.)?process\b|\[['\"]process['\"]\]"), "blocked process access"),
    (re.compile(r"\bfetch\s*\("), "blocked network fetch()"),
    (re.compile(r"\bXMLHttpRequest\b|\bWebSocket\b"), "blocked network client"),
]

_NODE_HAS_PERMISSION: bool | None = None


def _node_supports_permission(node_bin: str) -> bool:
    global _NODE_HAS_PERMISSION
    if _NODE_HAS_PERMISSION is None:
        try:
            proc = subprocess.run([node_bin, "-v"], capture_output=True, text=True, timeout=5)
            m = re.match(r"v(\d+)", (proc.stdout or "").strip())
            _NODE_HAS_PERMISSION = bool(m and int(m.group(1)) >= 22)
        except Exception:
            _NODE_HAS_PERMISSION = False
    return _NODE_HAS_PERMISSION

_SQL_BLOCKED_PATTERNS = [
    (re.compile(r"\bATTACH\s+DATABASE\b", re.I), "ATTACH DATABASE is blocked in in-memory sandbox"),
    (re.compile(r"\bLOAD_EXTENSION\b", re.I), "LOAD_EXTENSION is blocked in sandbox"),
    (re.compile(r"\bPRAGMA\s+(?:writable_schema|journal_mode|temp_store_directory)\b", re.I), "unsafe PRAGMA is blocked"),
]

_FULLWIDTH_MAP = {
    "（": "(",
    "）": ")",
    "，": ",",
    "：": ":",
    "；": ";",
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    "\u00a0": " ",
}

_NUMBER_RE = re.compile(r"(?<![A-Za-z_])-?(?:\d+\.\d+|\d+)(?:[eE][+-]?\d+)?(?![A-Za-z_])")


def normalize_language(language: str) -> str:
    raw = (language or "python").strip().lower()
    if raw in ("py", "python", "python3", "py3"):
        return "python"
    if raw in ("sql", "sqlite", "sqlite3"):
        return "sql"
    if raw in ("js", "javascript", "node", "nodejs", "mjs"):
        return "javascript"
    return raw


def _strip_repl_prompts(code: str) -> tuple[str, bool]:
    """Strips leading Python REPL prompts (`>>> ` / `... `) and interleaved console output lines."""
    lines = (code or "").splitlines()
    if not any(ln.lstrip().startswith((">>> ", ">>>", "... ")) for ln in lines):
        return textwrap.dedent(code or "").strip("\n"), False
    cleaned: list[str] = []
    seen_prompt = False
    for ln in lines:
        s = ln.lstrip()
        if s.startswith(">>> "):
            seen_prompt = True
            cleaned.append(s[4:])
        elif s == ">>>":
            seen_prompt = True
        elif s.startswith("... "):
            seen_prompt = True
            cleaned.append(s[4:])
        elif s == "...":
            seen_prompt = True
            cleaned.append("")
        elif not seen_prompt:
            # Keep normal code lines appearing before the first `>>>` prompt
            cleaned.append(ln)
        # Non-prompt lines AFTER `>>>` are interleaved REPL output (e.g. `<bpy_struct...>`, `'Cube'`) -> drop cleanly
    return "\n".join(cleaned).strip("\n"), True


def _detect_ocr_punctuation_artifacts(code: str) -> list[str]:
    """Flags common full-width CJK punctuation copied accidentally from video slides/OCR."""
    found = sorted({ch for ch in code if ch in _FULLWIDTH_MAP})
    if not found:
        return []
    pretty = " ".join(f"`{c}`" for c in found)
    return [f"检测到疑似视频抄录/OCR 全角标点或非常规空格：{pretty}（若在代码语法位置会导致语法报错）"]


def _scrubbed_env() -> dict[str, str]:
    """Builds a minimal subprocess environment stripping API keys, tokens, cookies, and proxy secrets."""
    keep = ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TMP", "TEMP", "PATH", "HOME", "LANG")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


# ---------------------------------------------------------------------------
# Python Static AST Audit & Missing-SDK Detection
# ---------------------------------------------------------------------------


def _audit_python_ast(tree: ast.AST, *, allow_sys_modules: bool = False) -> list[str]:
    """Audits a parsed Python AST for unsafe OS/network/filesystem/escape operations."""
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _PY_BLOCKED_MODULES or root == "os":
                    violations.append(f"禁止导入受限模块 `{alias.name}`")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            if root in _PY_BLOCKED_MODULES or root == "os":
                violations.append(f"禁止从受限模块导入 `{mod}`")
            if root == "sys" and not allow_sys_modules:
                for alias in node.names:
                    if alias.name in ("modules", "exit", "settrace", "setprofile"):
                        violations.append(f"禁止直接操作 `sys.{alias.name}`")
        elif isinstance(node, ast.Attribute):
            if node.attr in _PY_BLOCKED_DUNDERS:
                violations.append(f"禁止访问内部反射属性 `{node.attr}`")
            if isinstance(node.value, ast.Name) and node.value.id == "os" and node.attr in _PY_BLOCKED_OS_ATTRS:
                violations.append(f"禁止调用受限系统操作 `os.{node.attr}`")
            if isinstance(node.value, ast.Name) and node.value.id == "sys":
                blocked_sys = ("exit", "settrace", "setprofile", "addaudithook") + (() if allow_sys_modules else ("modules",))
                if node.attr in blocked_sys:
                    violations.append(f"禁止直接操作 `sys.{node.attr}`")
            if node.attr in (
                "unlink",
                "rmdir",
                "write_text",
                "write_bytes",
                "read_text",
                "read_bytes",
                "iterdir",
                "glob",
                "rglob",
                "mkdir",
            ) and not (isinstance(node.value, ast.Name) and node.value.id in ("io", "buf", "buffer", "stream")):
                violations.append(f"禁止文件系统访问/修改方法 `.{node.attr}()`")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fname = node.func.id
                if fname in _PY_BLOCKED_CALLS:
                    violations.append(f"禁止调用受限内置函数 `{fname}()`")
                elif fname == "open":
                    # Block all file writes / arbitrary host file reads inside sandbox
                    mode_val = "r"
                    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                        mode_val = node.args[1].value
                    for kw in node.keywords:
                        if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            mode_val = kw.value.value
                    if any(m in mode_val for m in _PY_WRITE_MODES):
                        violations.append(f"禁止写入宿主机文件 `open(..., mode='{mode_val}')`")
                    else:
                        violations.append("沙箱禁止直接 `open()` 访问宿主机文件（请使用内存数据或 `io.StringIO`）")
    # Deduplicate preserving order
    seen: set[str] = set()
    return [v for v in violations if not (v in seen or seen.add(v))]


def _collect_imported_roots(tree: ast.AST) -> list[str]:
    roots: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.append(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.append(node.module.split(".")[0])
    seen: set[str] = set()
    return [r for r in roots if r and not (r in seen or seen.add(r))]


def _collect_mocked_module_names(mock_setup: str) -> set[str]:
    """Detects module names explicitly injected into `sys.modules['foo']` or defined in `mock_setup`."""
    mocked: set[str] = set()
    for m in re.finditer(r"sys\.modules\s*\[\s*['\"]([A-Za-z_][A-Za-z0-9_.]*)['\"]\s*\]", mock_setup or ""):
        mocked.add(m.group(1).split(".")[0])
    return mocked


def _detect_missing_python_modules(tree: ast.AST, mocked_modules: set[str]) -> list[str]:
    missing: list[str] = []
    for root in _collect_imported_roots(tree):
        if root in mocked_modules or root in _PY_BLOCKED_MODULES:
            continue
        try:
            if importlib.util.find_spec(root) is None:
                missing.append(root)
        except (ImportError, ValueError, AttributeError):
            missing.append(root)
    return missing


def _find_undefined_names(tree: ast.Module, mock_tree: ast.Module | None = None) -> list[str]:
    """Lightweight static check for obviously undefined top-level names (e.g. `bpy` used without `import bpy`)."""
    import builtins

    defined: set[str] = set(dir(builtins)) | {"__name__", "__file__", "__doc__"}

    def _harvest_defs(t: ast.AST) -> None:
        for node in ast.walk(t):
            if isinstance(node, ast.Import):
                for a in node.names:
                    defined.add((a.asname or a.name).split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    if a.name != "*":
                        defined.add(a.asname or a.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined.add(node.name)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for arg in (
                        list(node.args.posonlyargs)
                        + list(node.args.args)
                        + list(node.args.kwonlyargs)
                        + ([node.args.vararg] if node.args.vararg else [])
                        + ([node.args.kwarg] if node.args.kwarg else [])
                    ):
                        defined.add(arg.arg)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                defined.add(node.id)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                defined.add(node.name)
            elif isinstance(node, ast.arg):
                defined.add(node.arg)

    if mock_tree is not None:
        _harvest_defs(mock_tree)
    _harvest_defs(tree)

    # Also skip if `from ... import *` is present
    has_star = any(
        isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)
        for n in ast.walk(tree)
    )
    if has_star:
        return []

    undef: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in defined and node.id not in undef:
                undef.append(node.id)
    return undef


# ---------------------------------------------------------------------------
# Output Reconciliation (Exact + Numeric Rounding Tolerance + Diff)
# ---------------------------------------------------------------------------


def _extract_numbers_with_decimals(text: str) -> list[tuple[float, int, str]]:
    out: list[tuple[float, int, str]] = []
    for m in _NUMBER_RE.finditer(text or ""):
        raw = m.group(0)
        try:
            val = float(raw)
        except ValueError:
            continue
        if "." in raw and "e" not in raw.lower():
            dec = len(raw.split(".", 1)[1])
        else:
            dec = 0
        out.append((val, dec, raw))
    return out


def compare_output(actual_stdout: str, expected_output: str) -> dict[str, Any]:
    """Compares actual execution stdout against video's expected output (exact or rounding-tolerant numeric match)."""
    exp = (expected_output or "").strip()
    act = (actual_stdout or "").strip()
    if not exp:
        return {"checked": False, "match": True, "mode": "no_expected", "detail": ""}

    # 1. Exact or whitespace-normalized match
    norm_exp = "\n".join(ln.strip() for ln in exp.splitlines() if ln.strip())
    norm_act = "\n".join(ln.strip() for ln in act.splitlines() if ln.strip())
    if norm_act == norm_exp or re.sub(r"\s+", " ", norm_act) == re.sub(r"\s+", " ", norm_exp):
        return {"checked": True, "match": True, "mode": "exact", "detail": "实际输出与视频预期输出完全一致。"}

    # Check if expected appears cleanly as a verbatim line/block inside actual stdout
    if norm_exp in norm_act:
        return {"checked": True, "match": True, "mode": "substring", "detail": "视频预期输出已在实际标准输出中完整出现。"}

    # 2. Numeric rounding tolerance match (e.g. slide shows `0.0164`, Python prints `0.01639344262295082`),
    #    guarded by non-numeric text-skeleton agreement so contradictory labels (`PASS: 100` vs `FAIL: 100`,
    #    `Doc A = 0.0164` vs `Doc B = 0.0164`) NEVER falsely pass!
    exp_nums = _extract_numbers_with_decimals(norm_exp)
    act_nums = _extract_numbers_with_decimals(norm_act)
    exp_words = re.findall(r"[a-z]+|[\u4e00-\u9fff]+", _NUMBER_RE.sub(" ", norm_exp).lower())
    act_words = re.findall(r"[a-z]+|[\u4e00-\u9fff]+", _NUMBER_RE.sub(" ", norm_act).lower())
    labels_compatible = (not exp_words) or (exp_words == act_words)
    if exp_nums and len(exp_nums) == len(act_nums) and labels_compatible:
        all_close = True
        comparisons: list[str] = []
        for (ev, edec, eraw), (av, _adec, araw) in zip(exp_nums, act_nums):
            tol = max(1e-6, 0.55 * (10.0 ** (-edec))) if edec > 0 else max(1e-6, abs(ev) * 1e-6)
            if not math.isfinite(av) or abs(av - ev) > tol:
                all_close = False
                break
            comparisons.append(f"{araw} ≈ {eraw}")
        if all_close:
            return {
                "checked": True,
                "match": True,
                "mode": "numeric_tolerance",
                "detail": "数值在视频四舍五入精度范围内吻合：" + ", ".join(comparisons[:8]),
            }

    # 3. Mismatch -> unified diff
    diff_lines = list(
        difflib.unified_diff(
            norm_exp.splitlines(),
            norm_act.splitlines(),
            fromfile="video_expected",
            tofile="actual_stdout",
            lineterm="",
            n=2,
        )
    )
    diff_txt = "\n".join(diff_lines[:30])
    return {
        "checked": True,
        "match": False,
        "mode": "mismatch",
        "detail": diff_txt or f"预期: {norm_exp[:200]} | 实际: {norm_act[:200]}",
    }


# ---------------------------------------------------------------------------
# Language Runners
# ---------------------------------------------------------------------------


def _run_python_sandbox(
    code: str,
    mock_setup: str,
    timeout_sec: float,
) -> dict[str, Any]:
    ocr_warnings = _detect_ocr_punctuation_artifacts(code)
    mock_tree: ast.Module | None = None
    has_mock = bool((mock_setup or "").strip())

    if has_mock:
        try:
            mock_tree = ast.parse(mock_setup, filename="<mock_setup>")
        except SyntaxError as exc:
            return {
                "status": "SYNTAX_ERROR",
                "syntax_ok": False,
                "stdout": "",
                "stderr": f"mock_setup 语法错误 (第 {exc.lineno} 行): {exc.msg}",
                "ocr_warnings": ocr_warnings,
                "missing_modules": [],
                "elapsed_sec": 0.0,
            }
        mock_violations = _audit_python_ast(mock_tree, allow_sys_modules=True)
        if mock_violations:
            return {
                "status": "BLOCKED_UNSAFE",
                "syntax_ok": True,
                "stdout": "",
                "stderr": "mock_setup 触发沙箱安全策略：" + "；".join(mock_violations),
                "ocr_warnings": ocr_warnings,
                "missing_modules": [],
                "elapsed_sec": 0.0,
            }

    try:
        tree = ast.parse(code, filename="<video_code>")
    except SyntaxError as exc:
        line_hint = f" → `{exc.text.strip()}`" if exc.text else ""
        return {
            "status": "SYNTAX_ERROR",
            "syntax_ok": False,
            "stdout": "",
            "stderr": f"SyntaxError (第 {exc.lineno} 行第 {exc.offset} 列): {exc.msg}{line_hint}",
            "ocr_warnings": ocr_warnings,
            "missing_modules": [],
            "elapsed_sec": 0.0,
        }

    violations = _audit_python_ast(tree, allow_sys_modules=False)
    if violations:
        return {
            "status": "BLOCKED_UNSAFE",
            "syntax_ok": True,
            "stdout": "",
            "stderr": "代码触发沙箱安全策略：" + "；".join(violations),
            "ocr_warnings": ocr_warnings,
            "missing_modules": [],
            "elapsed_sec": 0.0,
        }

    mocked_mods = _collect_mocked_module_names(mock_setup)
    missing_mods = _detect_missing_python_modules(tree, mocked_mods)
    undef_names = _find_undefined_names(tree, mock_tree)

    # Detect bare host-app SDK globals used without explicit `import` (e.g. `bpy.context...` copied from Blender console!)
    known_host_globals = {"bpy", "bmesh", "mathutils", "unreal", "cmds", "hou", "nuke", "c4d"}
    missing_host_globals = [u for u in undef_names if u in known_host_globals]
    all_missing = list(dict.fromkeys(missing_mods + missing_host_globals))

    if all_missing:
        return {
            "status": "UNAVAILABLE_RUNTIME",
            "syntax_ok": True,
            "stdout": "",
            "stderr": (
                f"本机缺少外部宿主/第三方运行时依赖：{', '.join(f'`{m}`' for m in all_missing)}。"
                "已完成离线 AST 静态语法检查（通过），未在真实宿主引擎执行；如需验证逻辑/数值等价性，请传入 `mock_setup` 进行离线桩草案验证。"
            ),
            "ocr_warnings": ocr_warnings,
            "missing_modules": all_missing,
            "undefined_names": undef_names,
            "elapsed_sec": 0.0,
        }

    # Build isolated runner script with CPython kernel-level `sys.addaudithook` defense-in-depth
    # + auto-echo of trailing bare expressions (matching Python REPL / Jupyter / Blender console).
    runner_src = """
import ast, io, os, sys, contextlib

mock_code = {mock_code!r}
user_code = {user_code!r}

allowed_roots = tuple(
    os.path.normcase(os.path.abspath(p))
    for p in set([sys.prefix, sys.base_prefix, sys.exec_prefix, *sys.path])
    if p and os.path.isdir(p)
)
blocked_prefixes = (
    "subprocess.", "os.system", "os.popen", "os.spawn", "os.exec",
    "os.remove", "os.unlink", "os.rmdir", "os.rename", "os.chmod",
    "os.chown", "os.mkdir", "os.kill",
    "shutil.", "socket.", "urllib.", "http.", "ftplib.", "smtplib.",
    "ssl.", "winreg.", "webbrowser.",
)

def _in_allowed_roots(path_val):
    try:
        p_str = os.fsdecode(path_val)
        ap = os.path.normcase(os.path.abspath(p_str))
    except Exception:
        return False
    return any(ap == r or ap.startswith(r + os.sep) for r in allowed_roots)

def _in_import_bootstrap():
    f = sys._getframe(2)
    while f is not None:
        if "importlib" in (f.f_code.co_filename or ""):
            return True
        f = f.f_back
    return False

def _sandbox_audit(event, args):
    if event.startswith(blocked_prefixes):
        raise PermissionError(f"[SANDBOX_AUDIT_BLOCKED] {{event}}")
    if event.startswith("ctypes.") and not _in_import_bootstrap():
        raise PermissionError(f"[SANDBOX_AUDIT_BLOCKED] {{event}}")
    if event in ("os.listdir", "os.scandir"):
        target = args[0] if args else "."
        if not (isinstance(target, (str, bytes)) and _in_allowed_roots(target)):
            raise PermissionError(f"[SANDBOX_AUDIT_BLOCKED] {{event}} {{target}}")
    if event == "open":
        path_arg = args[0] if len(args) > 0 else None
        mode_arg = str(args[1] if len(args) > 1 else "r")
        if any(ch in mode_arg for ch in ("w", "a", "x", "+")):
            raise PermissionError(f"[SANDBOX_AUDIT_BLOCKED] open write mode={{mode_arg}}")
        if isinstance(path_arg, (str, bytes)) and not _in_allowed_roots(path_arg):
            raise PermissionError(f"[SANDBOX_AUDIT_BLOCKED] open host path {{path_arg}}")

mock_compiled = compile(mock_code, "<mock_setup>", "exec") if mock_code.strip() else None
tree = ast.parse(user_code, filename="<video_code>")
last_expr = None
if tree.body and isinstance(tree.body[-1], ast.Expr):
    last_expr = ast.Expression(tree.body.pop().value)
body_compiled = compile(tree, "<video_code>", "exec") if tree.body else None
expr_compiled = compile(last_expr, "<video_code>", "eval") if last_expr is not None else None

ns = {{"__name__": "__main__"}}
buf = io.StringIO()
sys.addaudithook(_sandbox_audit)
with contextlib.redirect_stdout(buf):
    if mock_compiled is not None:
        exec(mock_compiled, ns)
    if body_compiled is not None:
        exec(body_compiled, ns)
    if expr_compiled is not None:
        val = eval(expr_compiled, ns)
        if val is not None:
            print(repr(val))
sys.stdout.write(buf.getvalue())
""".format(mock_code=mock_setup or "", user_code=code)

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        script_path = Path(tmp) / "verify_runner.py"
        script_path.write_text(runner_src, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmp,
                env=_scrubbed_env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return {
                "status": "TIMEOUT",
                "syntax_ok": True,
                "stdout": "",
                "stderr": f"沙箱执行超过 {timeout_sec:.1f}s 超时上限已终止（可能存在死循环或过重计算）。",
                "ocr_warnings": ocr_warnings,
                "missing_modules": [],
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }

    elapsed = round(time.perf_counter() - t0, 3)
    stdout = (proc.stdout or "")[:16000]
    stderr = (proc.stderr or "")[:8000]

    if proc.returncode != 0:
        if "[SANDBOX_AUDIT_BLOCKED]" in stderr:
            return {
                "status": "BLOCKED_UNSAFE",
                "syntax_ok": True,
                "stdout": stdout,
                "stderr": stderr.strip(),
                "ocr_warnings": ocr_warnings,
                "missing_modules": [],
                "elapsed_sec": elapsed,
            }
        # Check if a dynamic ModuleNotFoundError occurred at runtime
        m_mod = re.search(r"ModuleNotFoundError:\s*No module named ['\"]([^'\"]+)['\"]", stderr)
        if m_mod:
            mod_name = m_mod.group(1)
            return {
                "status": "UNAVAILABLE_RUNTIME",
                "syntax_ok": True,
                "stdout": stdout,
                "stderr": f"运行时缺少模块 `{mod_name}`（离线 AST 语法已通过，本机无该运行时）。",
                "ocr_warnings": ocr_warnings,
                "missing_modules": [mod_name],
                "elapsed_sec": elapsed,
            }
        return {
            "status": "RUNTIME_ERROR",
            "syntax_ok": True,
            "stdout": stdout,
            "stderr": stderr.strip(),
            "ocr_warnings": ocr_warnings,
            "missing_modules": [],
            "undefined_names": undef_names,
            "elapsed_sec": elapsed,
        }

    return {
        "status": "EXECUTED",
        "syntax_ok": True,
        "stdout": stdout.strip("\r\n"),
        "stderr": stderr.strip(),
        "ocr_warnings": ocr_warnings,
        "missing_modules": [],
        "undefined_names": undef_names,
        "elapsed_sec": elapsed,
    }


def _split_sql_statements(sql_text: str) -> list[str]:
    stmts: list[str] = []
    buf = ""
    for ln in (sql_text or "").splitlines():
        buf += ln + "\n"
        if sqlite3.complete_statement(buf):
            s = buf.strip()
            if s:
                stmts.append(s)
            buf = ""
    if buf.strip():
        stmts.append(buf.strip())
    return stmts


def _run_sql_sandbox(code: str, mock_setup: str, timeout_sec: float) -> dict[str, Any]:
    full_sql = ((mock_setup or "").strip() + "\n" + (code or "").strip()).strip()
    ocr_warnings = _detect_ocr_punctuation_artifacts(code)
    for pat, reason in _SQL_BLOCKED_PATTERNS:
        if pat.search(full_sql):
            return {
                "status": "BLOCKED_UNSAFE",
                "syntax_ok": True,
                "stdout": "",
                "stderr": f"SQL 触发沙箱安全策略：{reason}",
                "ocr_warnings": ocr_warnings,
                "missing_modules": [],
                "elapsed_sec": 0.0,
            }

    t0 = time.perf_counter()
    conn = sqlite3.connect(":memory:")
    # Guard against runaway cross-joins/recursive CTEs via progress handler
    deadline = time.perf_counter() + timeout_sec
    conn.set_progress_handler(lambda: 1 if time.perf_counter() > deadline else 0, 5000)
    try:
        cur = conn.cursor()
        last_cols: list[str] = []
        last_rows: list[tuple[Any, ...]] = []
        for stmt in _split_sql_statements(full_sql):
            cur.execute(stmt)
            if cur.description:
                last_cols = [d[0] for d in cur.description]
                last_rows = cur.fetchmany(200)
        conn.commit()
    except sqlite3.OperationalError as exc:
        msg = str(exc)
        status = "TIMEOUT" if "interrupted" in msg.lower() else "SYNTAX_ERROR" if "syntax" in msg.lower() else "RUNTIME_ERROR"
        return {
            "status": status,
            "syntax_ok": status != "SYNTAX_ERROR",
            "stdout": "",
            "stderr": f"SQLite OperationalError: {msg}",
            "ocr_warnings": ocr_warnings,
            "missing_modules": [],
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
    except Exception as exc:
        return {
            "status": "RUNTIME_ERROR",
            "syntax_ok": True,
            "stdout": "",
            "stderr": f"SQLite Error: {exc}",
            "ocr_warnings": ocr_warnings,
            "missing_modules": [],
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
    finally:
        conn.close()

    elapsed = round(time.perf_counter() - t0, 3)
    if last_cols:
        header = " | ".join(str(c) for c in last_cols)
        body = [" | ".join("NULL" if v is None else str(v) for v in row) for row in last_rows]
        stdout = "\n".join([header, *body])
    else:
        stdout = "(SQL executed successfully; no result rows returned)"
    return {
        "status": "EXECUTED",
        "syntax_ok": True,
        "stdout": stdout,
        "stderr": "",
        "ocr_warnings": ocr_warnings,
        "missing_modules": [],
        "elapsed_sec": elapsed,
    }


def _run_js_sandbox(code: str, mock_setup: str, timeout_sec: float) -> dict[str, Any]:
    ocr_warnings = _detect_ocr_punctuation_artifacts(code)
    node_bin = shutil.which("node")
    if not node_bin:
        return {
            "status": "UNAVAILABLE_RUNTIME",
            "syntax_ok": True,
            "stdout": "",
            "stderr": "本机 PATH 未检测到 Node.js (`node`)，无法本地执行 JavaScript 代码。",
            "ocr_warnings": ocr_warnings,
            "missing_modules": ["node"],
            "elapsed_sec": 0.0,
        }

    combined = ((mock_setup or "").strip() + "\n" + (code or "").strip()).strip()
    for pat, reason in _JS_BLOCKED_PATTERNS:
        if pat.search(combined):
            return {
                "status": "BLOCKED_UNSAFE",
                "syntax_ok": True,
                "stdout": "",
                "stderr": f"JavaScript 触发沙箱安全策略：{reason}",
                "ocr_warnings": ocr_warnings,
                "missing_modules": [],
                "elapsed_sec": 0.0,
            }

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        js_file = Path(tmp) / "verify.js"
        js_file.write_text(combined, encoding="utf-8")
        node_cmd = [node_bin, "--disallow-code-generation-from-strings"]
        if _node_supports_permission(node_bin):
            node_cmd.extend(["--permission", f"--allow-fs-read={js_file}"])
        node_cmd.append(str(js_file))
        try:
            proc = subprocess.run(
                node_cmd,
                cwd=tmp,
                env=_scrubbed_env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return {
                "status": "TIMEOUT",
                "syntax_ok": True,
                "stdout": "",
                "stderr": f"Node.js 执行超过 {timeout_sec:.1f}s 超时上限已终止。",
                "ocr_warnings": ocr_warnings,
                "missing_modules": [],
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }

    elapsed = round(time.perf_counter() - t0, 3)
    stdout = (proc.stdout or "")[:16000].strip("\r\n")
    stderr = (proc.stderr or "")[:8000].strip()
    if proc.returncode != 0:
        if "ERR_ACCESS_DENIED" in stderr:
            return {
                "status": "BLOCKED_UNSAFE",
                "syntax_ok": True,
                "stdout": stdout,
                "stderr": stderr,
                "ocr_warnings": ocr_warnings,
                "missing_modules": [],
                "elapsed_sec": elapsed,
            }
        is_syntax = "SyntaxError" in stderr
        return {
            "status": "SYNTAX_ERROR" if is_syntax else "RUNTIME_ERROR",
            "syntax_ok": not is_syntax,
            "stdout": stdout,
            "stderr": stderr,
            "ocr_warnings": ocr_warnings,
            "missing_modules": [],
            "elapsed_sec": elapsed,
        }
    return {
        "status": "EXECUTED",
        "syntax_ok": True,
        "stdout": stdout,
        "stderr": stderr,
        "ocr_warnings": ocr_warnings,
        "missing_modules": [],
        "elapsed_sec": elapsed,
    }


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def verify_code_snippet(
    code: str,
    *,
    language: str = "python",
    expected_output: str = "",
    mock_setup: str = "",
    timeout_sec: float = 8.0,
    strip_repl_prompts: bool = True,
) -> dict[str, Any]:
    """Verifies a code snippet extracted from a video in a restricted local sandbox and compares expected output."""
    lang = normalize_language(language)
    t_lim = max(1.0, min(15.0, float(timeout_sec or 8.0)))
    raw_code = code or ""
    if not raw_code.strip():
        return {
            "language": lang,
            "status": "SYNTAX_ERROR",
            "syntax_ok": False,
            "used_mock_stub": False,
            "repl_stripped": False,
            "stdout": "",
            "stderr": "代码内容为空。",
            "comparison": {"checked": False, "match": False, "mode": "empty", "detail": ""},
            "ocr_warnings": [],
            "missing_modules": [],
            "elapsed_sec": 0.0,
        }

    repl_stripped = False
    if lang == "python" and strip_repl_prompts:
        work_code, repl_stripped = _strip_repl_prompts(raw_code)
    else:
        work_code = textwrap.dedent(raw_code).strip("\n")

    has_mock = bool((mock_setup or "").strip())

    if lang == "python":
        run = _run_python_sandbox(work_code, mock_setup=mock_setup, timeout_sec=t_lim)
    elif lang == "sql":
        run = _run_sql_sandbox(work_code, mock_setup=mock_setup, timeout_sec=t_lim)
    elif lang == "javascript":
        run = _run_js_sandbox(work_code, mock_setup=mock_setup, timeout_sec=t_lim)
    else:
        return {
            "language": lang,
            "status": "UNAVAILABLE_RUNTIME",
            "syntax_ok": False,
            "used_mock_stub": has_mock,
            "repl_stripped": False,
            "stdout": "",
            "stderr": f"暂不支持语言 `{language}`（当前内置支持：`python`、`sql`、`javascript`）。",
            "comparison": {"checked": False, "match": False, "mode": "unsupported", "detail": ""},
            "ocr_warnings": [],
            "missing_modules": [lang],
            "elapsed_sec": 0.0,
        }

    comp = {"checked": False, "match": True, "mode": "no_expected", "detail": ""}
    final_status = run["status"]
    if run["status"] == "EXECUTED":
        comp = compare_output(run["stdout"], expected_output)
        if not comp["checked"]:
            final_status = "PASS_MOCK_STUB" if has_mock else "PASS"
        elif comp["match"]:
            if comp["mode"] == "numeric_tolerance":
                final_status = "PASS_NUMERIC_MOCK_STUB" if has_mock else "PASS_NUMERIC"
            else:
                final_status = "PASS_MOCK_STUB" if has_mock else "PASS"
        else:
            final_status = "MISMATCH_MOCK_STUB" if has_mock else "MISMATCH"

    return {
        "language": lang,
        "status": final_status,
        "syntax_ok": bool(run.get("syntax_ok", False)),
        "used_mock_stub": has_mock,
        "repl_stripped": repl_stripped,
        "cleaned_code": work_code,
        "stdout": run.get("stdout", ""),
        "stderr": run.get("stderr", ""),
        "comparison": comp,
        "ocr_warnings": run.get("ocr_warnings") or [],
        "missing_modules": run.get("missing_modules") or [],
        "undefined_names": run.get("undefined_names") or [],
        "elapsed_sec": float(run.get("elapsed_sec") or 0.0),
    }


_STATUS_LABEL = {
    "PASS": "✅ PASS（本地沙箱执行通过，输出与视频一致）",
    "PASS_NUMERIC": "✅ PASS_NUMERIC（本地沙箱执行通过，数值在视频四舍五入精度内一致）",
    "PASS_MOCK_STUB": "🧪 PASS_MOCK_STUB（离线桩草案验证通过 — 使用了 mock_setup，非真实宿主引擎运行）",
    "PASS_NUMERIC_MOCK_STUB": "🧪 PASS_NUMERIC_MOCK_STUB（离线桩草案数值验证通过 — 使用了 mock_setup，非真实宿主引擎运行）",
    "MISMATCH": "❌ MISMATCH（代码可运行，但实际输出与视频预期输出不一致）",
    "MISMATCH_MOCK_STUB": "❌ MISMATCH_MOCK_STUB（离线桩运行结果与视频预期输出不一致）",
    "SYNTAX_ERROR": "❌ SYNTAX_ERROR（语法错误，请核对视频帧字符/缩进/标点）",
    "RUNTIME_ERROR": "❌ RUNTIME_ERROR（运行时异常）",
    "UNAVAILABLE_RUNTIME": "⚠️ UNAVAILABLE_RUNTIME（本机缺少外部宿主/SDK 运行时；已完成静态语法检查，绝不假装跑通）",
    "BLOCKED_UNSAFE": "🛑 BLOCKED_UNSAFE（触发沙箱安全策略，已拦截执行）",
    "TIMEOUT": "⏱️ TIMEOUT（超过安全执行超时限制已终止）",
}


def format_verification_markdown(
    result: dict[str, Any],
    *,
    title: str = "",
    video_key: str = "",
    timestamp_label: str = "",
    deep_link: str = "",
    state_id: str = "",
    keyframe_path: str = "",
    nearby_ocr_text: str = "",
) -> str:
    """Renders a structured, honest Markdown verification report ready to cite in study notes."""
    status = result["status"]
    badge = _STATUS_LABEL.get(status, status)
    hdr_title = f"：{title}" if title else ""
    lines = [
        f"# 代码执行验证报告{hdr_title}",
        f"- **验证结论**: {badge}",
        f"- **语言 / 耗时**: `{result['language']}` | `{result['elapsed_sec']:.3f}s`"
        + (" | 已自动剥离 `>>>` REPL 提示符" if result.get("repl_stripped") else ""),
    ]
    if video_key:
        ts_part = f" · [`{timestamp_label}`]({deep_link})" if (timestamp_label and deep_link) else ""
        st_part = f" · 屏幕状态 `{state_id}`" if state_id else ""
        lines.append(f"- **视频溯源**: `{video_key}`{ts_part}{st_part}")
        if keyframe_path:
            lines.append(f"- **邻近关键帧**: `{keyframe_path}`")
    if result.get("missing_modules"):
        lines.append(f"- **缺失运行时模块**: {', '.join(f'`{m}`' for m in result['missing_modules'])}")
    if result.get("ocr_warnings"):
        for w in result["ocr_warnings"]:
            lines.append(f"- **抄录/OCR 警示**: {w}")

    comp = result.get("comparison") or {}
    if comp.get("checked"):
        if comp.get("mode") == "mismatch":
            lines.append("- **输出对拍 (`mismatch`)**: 实际输出与视频预期输出不一致，差异如下：")
            lines.append(f"\n```diff\n{comp.get('detail', '')}\n```")
        else:
            lines.append(f"- **输出对拍 (`{comp.get('mode')}`)**: {comp.get('detail', '')}")

    if result.get("stdout"):
        lines.append(f"\n## 实际输出 (`stdout`)\n```text\n{result['stdout'][:4000]}\n```")
    if result.get("stderr"):
        lines.append(f"\n## 诊断 / 错误信息\n```text\n{result['stderr'][:2500]}\n```")
    if nearby_ocr_text and not comp.get("checked"):
        lines.append(
            f"\n## 邻近画面 OCR 参考（供对照核验）\n> {nearby_ocr_text[:600]}"
        )

    return "\n".join(lines)
