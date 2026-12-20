"""Deterministic, non-circular verification & security test suite for v1.9.0 `code_verifier` & `verify_video_code`.

Covers:
1. Python exact match + numeric rounding tolerance (RRF 0.0164 / 0.0320 vs full IEEE float!) + real mismatch detection
2. REPL prompt stripping (`>>> ` / `... `) + bare trailing expression auto-echo
3. Video OCR full-width punctuation syntax diagnostics
4. Honest external-SDK handling (`bpy` -> `UNAVAILABLE_RUNTIME` with AST ok; `mock_setup` -> `PASS_NUMERIC_MOCK_STUB`)
5. SQLite `:memory:` multi-statement SQL execution & tabular output verification
6. JavaScript (Node.js) sandbox execution + security blocklist
7. Adversarial Python/SQL/JS sandbox security attacks (subprocess, os.system, open write, dunder escape, infinite loop timeout)
8. End-to-end MCP `verify_video_code` video-anchored persistence + `save_study_note` advisory integration.

Run:  python tests/test_code_verifier.py
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "server"))

from code_verifier import verify_code_snippet  # noqa: E402
from knowledge_store import lint_study_note_advisories  # noqa: E402
import video_reader_mcp  # noqa: E402


def test_python_rrf_numeric_tolerance_and_mismatch() -> None:
    """Real algorithm from BV1HhaA6hEsn (03:07): Doc A=0.0164, Doc B=0.0320 must reconcile via numeric tolerance."""
    code = """
def rrf_score(ranks, k=60):
    return sum(1.0 / (k + r) for r in ranks if r is not None)

doc_a = rrf_score([1, None])
doc_b = rrf_score([2, 3])
print(f"Doc A = {doc_a}")
print(f"Doc B = {doc_b}")
"""
    # Slide shows rounded 4-decimal numbers (0.0164 and 0.0320) while Python prints 17 digits!
    r_ok = verify_code_snippet(code, language="python", expected_output="Doc A = 0.0164\nDoc B = 0.0320")
    assert r_ok["status"] == "PASS_NUMERIC", r_ok
    assert r_ok["comparison"]["match"] is True and r_ok["comparison"]["mode"] == "numeric_tolerance"

    # Wrong slide number (e.g. off-by-one rank bug or hallucinated 0.0500) MUST trigger MISMATCH!
    r_bad = verify_code_snippet(code, language="python", expected_output="Doc A = 0.0164\nDoc B = 0.0500")
    assert r_bad["status"] == "MISMATCH", r_bad
    assert r_bad["comparison"]["match"] is False

    # Contradictory text labels with identical numbers MUST NOT falsely pass numeric tolerance!
    r_label_bad = verify_code_snippet("print('FAIL: 100')", language="python", expected_output="PASS: 100")
    assert r_label_bad["status"] == "MISMATCH", f"Contradictory label falsely passed: {r_label_bad}"
    r_swap = verify_code_snippet("print('Doc B = 0.0164')", language="python", expected_output="Doc A = 0.0164")
    assert r_swap["status"] == "MISMATCH", f"Swapped label falsely passed: {r_swap}"

    # Safe scientific library (`numpy`) still imports cleanly under CPython sys.addaudithook!
    r_np = verify_code_snippet("import numpy as np\nprint(float(np.mean([1, 2, 3])))", language="python", expected_output="2.0")
    assert r_np["status"] in ("PASS", "PASS_NUMERIC"), f"numpy blocked by audit hook: {r_np}"


def test_repl_prompt_stripping_and_ocr_punctuation() -> None:
    """REPL prompts copied from terminal/Blender console must strip cleanly and auto-echo trailing expressions."""
    repl_code = """
>>> nums = [1, 2, 3, 4]
>>> nums[0]
1
>>> [x * x for x in nums]
[1, 4, 9, 16]
"""
    r = verify_code_snippet(repl_code, language="python", expected_output="[1, 4, 9, 16]")
    assert r["status"] == "PASS" and r["repl_stripped"] is True, r

    # Real Blender-like interleaved REPL output (e.g. `<bpy_struct...>`, `'Cube'`) must NOT cause SyntaxError!
    interleaved_repl = """
>>> x = 10
>>> x
<some_object at 0x00001234>
>>> x + 5
'old_output'
"""
    r_inter = verify_code_snippet(interleaved_repl, language="python", expected_output="15")
    assert r_inter["status"] == "PASS" and r_inter["repl_stripped"] is True, r_inter

    # OCR full-width Chinese parenthesis/colon causes syntax error AND explicit OCR punctuation warning!
    garbled = "def foo（x）：\n    return x + 1\n"
    r_err = verify_code_snippet(garbled, language="python")
    assert r_err["status"] == "SYNTAX_ERROR" and r_err["syntax_ok"] is False, r_err
    assert r_err["ocr_warnings"], f"Expected OCR full-width punctuation warning, got {r_err}"


def test_external_sdk_honesty_and_mock_stub_blender_bpy() -> None:
    """Real Blender code from BV1KT41117Q7 (06:22): missing `bpy` MUST return UNAVAILABLE_RUNTIME, never fake PASS."""
    bpy_code = """
>>> box = bpy.context.evaluated_depsgraph_get()
>>> ob = bpy.context.object.evaluated_get(box)
>>> [i.value for i in ob.data.attributes['a'].data]
"""
    # 1. Without mock_setup -> honest UNAVAILABLE_RUNTIME (with AST syntax_ok=True!)
    r_unavail = verify_code_snippet(bpy_code, language="python")
    assert r_unavail["status"] == "UNAVAILABLE_RUNTIME", r_unavail
    assert r_unavail["syntax_ok"] is True
    assert "bpy" in r_unavail["missing_modules"], r_unavail

    # 2. With mock_setup -> executes stub and explicitly marks PASS_NUMERIC_MOCK_STUB (NEVER plain PASS!)
    mock_setup = """
class _Val:
    def __init__(self, v): self.value = v

class _Attr:
    def __init__(self, vals): self.data = [_Val(v) for v in vals]

class _Obj:
    def __init__(self):
        self.data = type("Mesh", (), {"attributes": {"a": _Attr([0.8603127598762512, 0.10012])}})()
    def evaluated_get(self, deps):
        assert deps == "DEPSGRAPH_OK"
        return self

class _Ctx:
    object = _Obj()
    def evaluated_depsgraph_get(self):
        return "DEPSGRAPH_OK"

bpy = type("bpy", (), {"context": _Ctx()})()
"""
    # Spreadsheet displays 3-decimal rounded `[0.860, 0.100]`, Python returns full precision `[0.8603127598762512, 0.10012]`
    r_stub = verify_code_snippet(
        bpy_code,
        language="python",
        mock_setup=mock_setup,
        expected_output="[0.860, 0.100]",
    )
    assert r_stub["status"] == "PASS_NUMERIC_MOCK_STUB", r_stub
    assert r_stub["used_mock_stub"] is True
    assert "0.8603127598762512" in r_stub["stdout"]


def test_sql_and_javascript_sandboxes() -> None:
    """Built-in SQLite `:memory:` and Node.js sandboxes execute accurately and reconcile outputs."""
    sql = """
CREATE TABLE docs (id TEXT, vec_rank INT, bm25_rank INT);
INSERT INTO docs VALUES ('A', 1, NULL), ('B', 2, 3);
SELECT id, ROUND((CASE WHEN vec_rank IS NOT NULL THEN 1.0/(60+vec_rank) ELSE 0 END)
               + (CASE WHEN bm25_rank IS NOT NULL THEN 1.0/(60+bm25_rank) ELSE 0 END), 4) AS rrf
FROM docs ORDER BY rrf DESC;
"""
    r_sql = verify_code_snippet(sql, language="sql", expected_output="id | rrf\nB | 0.032\nA | 0.0164")
    assert r_sql["status"] in ("PASS", "PASS_NUMERIC"), r_sql

    if shutil.which("node"):
        js = "const rrf = (ranks, k = 60) => ranks.filter(Boolean).reduce((s, r) => s + 1 / (k + r), 0);\nconsole.log(rrf([2, 3]).toFixed(4));"
        r_js = verify_code_snippet(js, language="javascript", expected_output="0.0320")
        assert r_js["status"] == "PASS", r_js


def test_security_sandbox_blocks_adversarial_code_and_timeouts() -> None:
    """Adversarial OS/network/file/reflection escapes and infinite loops MUST be blocked cleanly."""
    attacks = [
        ("python", "import subprocess\nsubprocess.run(['echo', 'pwn'])"),
        ("python", "import os\nos.system('whoami')"),
        ("python", "import os\nprint(os.listdir('.'))"),
        ("python", "import os\ngetattr(os, 'sys' + 'tem')('whoami')"),
        ("python", "from pathlib import Path\nprint(Path('C:/Windows/win.ini').read_text())"),
        ("python", "import glob\nprint(glob.glob('*'))"),
        ("python", "import codecs\ncodecs.open('C:/Windows/win.ini', 'r')"),
        ("python", "import urllib.request\nurllib.request.urlopen('https://example.com')"),
        ("python", "open('pwn.txt', 'w').write('bad')"),
        ("python", "().__class__.__base__.__subclasses__()"),
        ("python", "eval('1+1')"),
        ("sql", "ATTACH DATABASE 'evil.db' AS evil;"),
    ]
    if shutil.which("node"):
        attacks.append(("javascript", "const fs = require('fs'); console.log(fs.readdirSync('.'));"))
        attacks.append(("javascript", "const m = 'f' + 's'; console.log(require(m).readdirSync('.'));"))
        attacks.append(("javascript", "import('fs').then(m => console.log(m));"))
        attacks.append(("javascript", "console.log(globalThis.process.env);"))
        attacks.append(("javascript", "console.log(process.env.PATH);"))

    for lang, payload in attacks:
        r = verify_code_snippet(payload, language=lang)
        assert r["status"] == "BLOCKED_UNSAFE", f"Security attack NOT blocked ({lang}): {payload} -> {r}"

    # Infinite loop must hit TIMEOUT cleanly
    r_to = verify_code_snippet("while True:\n    pass\n", language="python", timeout_sec=1.0)
    assert r_to["status"] == "TIMEOUT", r_to


def test_mcp_verify_video_code_persistence_and_advisory() -> None:
    """End-to-end MCP tool test: links timestamp, persists `verified_snippets`, surfaces nearby OCR, updates vault advisory."""
    orig_data = video_reader_mcp.DATA_DIR
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        video_reader_mcp.DATA_DIR = tmp_p
        vkey = "bilibili_BV1HhaA6hEsn_p1"
        sdir = tmp_p / "cache" / vkey
        sdir.mkdir(parents=True, exist_ok=True)
        seed_sess = {
            "schema_version": "1.8",
            "video_key": vkey,
            "target": {
                "platform": "bilibili",
                "canonical_url": "https://www.bilibili.com/video/BV1HhaA6hEsn/?p=1",
                "video_id": "BV1HhaA6hEsn",
                "part": 1,
            },
            "metadata": {"title": "RRF Hybrid Search", "duration": "04:41", "duration_sec": 281.0},
            "keyframes": [
                {"index": 19, "timestamp": 187.0, "timestamp_label": "03:07", "state_id": "S14", "path": "/tmp/kf19.jpg"}
            ],
            "ocr_index": {
                "engine": "rapidocr_onnxruntime",
                "items": [{"index": 19, "timestamp": 187.0, "text": "文档A 0.0164 | 文档B 1/62 + 1/63 = 0.0320"}],
            },
        }
        (sdir / "session.json").write_text(json.dumps(seed_sess, ensure_ascii=False), encoding="utf-8")

        try:
            # 1. Run without expected_output -> surfaces nearby OCR reference & deep link!
            out1 = video_reader_mcp.verify_video_code(
                code="print(round(1/61, 4), round(1/62 + 1/63, 4))",
                language="python",
                video_key=vkey,
                timestamp="03:07",
                title="RRF 数值算例",
            )
            assert "PASS" in out1 and "t=187" in out1 and "S14" in out1, out1
            assert "邻近画面 OCR 参考" in out1 and "0.0320" in out1, out1

            saved = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
            assert len(saved.get("verified_snippets") or []) == 1
            assert saved["verified_snippets"][0]["status"] == "PASS"

            # 2. Vault advisory checks: code block without verification triggers advisory; verified_code_count>=1 clears it!
            md_with_code = "## 意外与坑点\n- 原以为 → 实际 [03:07](https://www.bilibili.com/video/BV1HhaA6hEsn/?p=1&t=187)\n- 原以为2 → 实际2\n```python\nprint(1/61)\n```\n"
            adv0 = lint_study_note_advisories(md_with_code, verified_code_count=0)
            adv1 = lint_study_note_advisories(md_with_code, verified_code_count=1)
            assert any("verify_video_code" in a for a in adv0), adv0
            assert not any("verify_video_code" in a for a in adv1), adv1
        finally:
            video_reader_mcp.DATA_DIR = orig_data


if __name__ == "__main__":
    test_python_rrf_numeric_tolerance_and_mismatch()
    test_repl_prompt_stripping_and_ocr_punctuation()
    test_external_sdk_honesty_and_mock_stub_blender_bpy()
    test_sql_and_javascript_sandboxes()
    test_security_sandbox_blocks_adversarial_code_and_timeouts()
    test_mcp_verify_video_code_persistence_and_advisory()
    print("ALL_V1_9_CODE_VERIFIER_TESTS_PASSED")
