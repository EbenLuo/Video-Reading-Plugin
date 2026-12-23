"""Unit & integration tests for v2.2 Cognitive Loop, Goal-Driven Attention, Predict-Verify,
Auto-Rewind Code Verification, Evidence-Grounding Linter, and Hover Hesitation.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

import attention  # noqa: E402
import cognitive_loop  # noqa: E402
import knowledge_store  # noqa: E402
import transcript_engine  # noqa: E402
import video_reader_mcp  # noqa: E402


def test_code_evolution_and_hesitation_undo() -> None:
    ocr_items = [
        {"timestamp": 2.0, "text": "lr = 0.05 | scale = 10"},
        {"timestamp": 9.0, "text": "lr = 0.01 | scale = 0"},
        {"timestamp": 18.0, "text": "lr = 0.01 | scale = 5"},
        {"timestamp": 24.0, "text": "lr = 0.02 | scale = 10"},
    ]
    cues = [{"start": 17.5, "end": 21.0, "text": "Wait, no, let me undo that temporary change."}]
    anchors = transcript_engine.detect_audio_anchors(cues, total_duration=30.0)
    assert any(a["type"] == "correction" for a in anchors), f"English undo anchor missed: {anchors}"

    evo = cognitive_loop.analyze_code_evolution(ocr_items, audio_anchors=anchors)
    by_var = {v["variable"]: v["values"] for v in evo["variable_timelines"]}
    assert by_var["lr"] == ["0.05", "0.01", "0.02"], f"Bad lr timeline: {by_var}"
    assert by_var["scale"] == ["10", "0", "5", "10"], f"Bad scale timeline: {by_var}"
    assert any(
        r["variable"] == "scale" and r["reverted_value"] == "5" and r["final_value"] == "10"
        for r in evo["reverted_edits"]
    ), f"Missed reverted edit scale=5: {evo['reverted_edits']}"


def test_av_contradictions_bilingual_and_silent_counterexample() -> None:
    ocr_items = [
        {"timestamp": 3.0, "text": "batch_size = 64 | port = 9000"},
        {"timestamp": 12.0, "text": "CUDA RuntimeError: OOM_ERROR | STATUS: OOM_ERROR"},
        {"timestamp": 22.0, "text": "batch_size = 16 | STATUS: OK"},
    ]
    cues = [
        {"start": 0.5, "end": 6.0, "text": "Set batch_size to 32 and 把 port 改成 8080."},
        {"start": 10.0, "end": 15.0, "text": "Now everything looks completely healthy."},
    ]
    av = cognitive_loop.detect_av_contradictions(ocr_items, cues)
    n_map = {c["variable"]: (c["spoken_value"], c["screen_value"]) for c in av["numeric_contradictions"]}
    assert n_map.get("batch_size") == ("32", "64"), f"Missed EN numeric contradiction: {av}"
    assert n_map.get("port") == ("8080", "9000"), f"Missed ZH numeric contradiction: {av}"
    assert any("OOM_ERROR" in ce["error_tokens"] for ce in av["silent_counterexamples"]), f"Missed silent counterexample: {av}"


def test_ui_timeline_state_flips_and_same_canvas_erasure() -> None:
    ocr_items = [
        {"timestamp": 2.0, "text": "Settings | Enable Cache: OFF | Include Logs: OFF | Format: JSON | IarsiurrmerWhiteboard"},
        {"timestamp": 7.0, "text": "Settings | Enable Cache: ON | Include Logs: OFF | Format: JSON | TransformerWhiteboard | TEMP_WARN"},
        {"timestamp": 12.0, "text": "Settings | Enable Cache: ON | Include Logs: ON | Format: JSON | TransformerWhiteboard"},
        {"timestamp": 17.0, "text": "Settings | Enable Cache: ON | Include Logs: ON | Format: CSV | TransformerWhiteboard"},
        # Full scene cut to completely unrelated Python file -> must NOT trigger false erasures!
        {"timestamp": 24.0, "text": "def train_model(): | import torch | return loss"},
    ]
    tl = cognitive_loop.build_ui_and_whiteboard_timeline(ocr_items)
    flips = [s for s in tl["state_changes"] if s["kind"] == "state_flip"]
    assert [(f["control"], f["after"]) for f in flips] == [
        ("Enable Cache", "ON"),
        ("Include Logs", "ON"),
        ("Format", "CSV"),
    ], f"Bad UI flip order: {flips}"
    erased_toks = [e["token"] for e in tl["erased_elements"]]
    assert "TEMP_WARN" in erased_toks, f"Missed same-canvas erased element: {tl['erased_elements']}"
    assert "IarsiurrmerWhiteboard" not in erased_toks, f"OCR spelling jitter falsely flagged as erasure: {tl['erased_elements']}"
    assert "Settings" not in erased_toks, f"Full scene cut falsely flagged as erasure: {tl['erased_elements']}"


def test_goal_driven_hints_evidence_lint_predict_verify_and_code_rewind() -> None:
    # 1. Goal-driven attention hints boost cognitive conflicts
    cog_hints = cognitive_loop.build_cognitive_attention_hints(
        {
            "av_contradictions": {
                "numeric_contradictions": [
                    {"t": 4.0, "variable": "batch_size", "spoken_value": "32", "screen_value": "64"}
                ],
                "silent_counterexamples": [],
            },
            "code_evolution": {},
            "ui_timeline": {},
        }
    )
    hints = attention.build_attention_hints(
        [],
        visual_events=[],
        keyframes=[],
        total_duration=60.0,
        max_hints=5,
        goal="reproduce_code batch_size",
        cognitive_hints=cog_hints,
    )
    assert hints and hints[0]["kind"] == "av_contradiction", f"Cognitive conflict not prioritized: {hints}"

    # 2. Content-level evidence gate catches out-of-bounds timestamps AND ungrounded claims
    sess = {
        "metadata": {"duration_sec": 30.0},
        "cues": [{"start": 5.0, "end": 12.0, "text": "We define focal_loss with gamma 2.75 here."}],
        "ocr_index": {"items": [{"timestamp": 8.0, "text": "def focal_loss(logits, gamma=2.75):"}]},
    }
    good_note = "- [00:08](https://www.youtube.com/watch?v=abc&t=8s) 定义了 `focal_loss` 且默认 `gamma=2.75`。"
    w_ok, t_ok = knowledge_store.lint_study_note_evidence(good_note, sess)
    assert not w_ok and not t_ok, f"Grounded citation falsely flagged: {w_ok}, {t_ok}"

    bad_note = (
        "- [05:00](https://www.youtube.com/watch?v=abc&t=300s) 超时伪造时间戳。\n"
        "- [00:08](https://www.youtube.com/watch?v=abc&t=8s) 这里使用了 `AdamWOptimizer` 和 `weight_decay=999`。\n"
    )
    w_bad, t_bad = knowledge_store.lint_study_note_evidence(bad_note, sess)
    assert len(w_bad) == 1 and "越界" in w_bad[0], f"Missed out-of-bounds warning: {w_bad}"
    assert len(t_bad) == 1 and "证据核验提醒" in t_bad[0], f"Missed ungrounded claim advisory: {t_bad}"

    # 3. MCP Predict-Verify in read_video_segment + Auto-Rewind in verify_video_code
    old_data = video_reader_mcp.DATA_DIR
    try:
        with tempfile.TemporaryDirectory() as td:
            video_reader_mcp.DATA_DIR = Path(td)
            vk = "youtube_v22test1"
            sdir = Path(td) / "cache" / vk
            sdir.mkdir(parents=True, exist_ok=True)
            session = {
                "schema_version": "2.0",
                "video_key": vk,
                "target": {"platform": "youtube", "canonical_url": "https://www.youtube.com/watch?v=v22test1", "video_id": "v22test1", "part": 1},
                "metadata": {"title": "v2.2 Test", "duration_sec": 30.0},
                "cues": [{"start": 0.0, "end": 15.0, "text": "Testing normalize_scores."}],
                "segments": [
                    {
                        "segment_index": 1,
                        "title": "Part 1",
                        "start_time": 0.0,
                        "end_time": 15.0,
                        "start_label": "00:00",
                        "end_label": "00:15",
                        "deep_link": "https://www.youtube.com/watch?v=v22test1&t=0s",
                        "transcript": "[00:00] Testing normalize_scores.",
                        "char_count": 33,
                        "keyframes": [],
                    }
                ],
                "visual_events": [{"type": "local_change", "start": 7.0, "end": 8.0, "loc": "中央"}],
                "audio_anchors": [],
                "ocr_index": {
                    "items": [
                        {
                            "timestamp": 10.0,
                            "timestamp_label": "00:10",
                            "text": "def normalize_scores(xs): return xs",
                            "blocks": [{"text": "def normalize_scores(xs): return xs", "bbox": [0.2, 0.2, 0.8, 0.35]}],
                        }
                    ]
                },
            }
            (sdir / "session.json").write_text(json.dumps(session, ensure_ascii=False), encoding="utf-8")

            out_seg = video_reader_mcp.read_video_segment(vk, start_segment=1, prediction="预计代码不变直接通过")
            assert "预测—验证对照（Predict–Verify）" in out_seg and "预计代码不变直接通过" in out_seg

            out_fail = video_reader_mcp.verify_video_code(
                "normalize_scores([1, 2])",
                language="python",
                video_key=vk,
            )
            assert "跑不通自动回看纠偏建议（Auto-Rewind Zoom）" in out_fail and "00:10" in out_fail, f"Missed auto-rewind: {out_fail}"
    finally:
        video_reader_mcp.DATA_DIR = old_data


if __name__ == "__main__":
    test_code_evolution_and_hesitation_undo()
    print("PASS test_code_evolution_and_hesitation_undo")
    test_av_contradictions_bilingual_and_silent_counterexample()
    print("PASS test_av_contradictions_bilingual_and_silent_counterexample")
    test_ui_timeline_state_flips_and_same_canvas_erasure()
    print("PASS test_ui_timeline_state_flips_and_same_canvas_erasure")
    test_goal_driven_hints_evidence_lint_predict_verify_and_code_rewind()
    print("PASS test_goal_driven_hints_evidence_lint_predict_verify_and_code_rewind")
    print("ALL_V2_2_COGNITIVE_LOOP_TESTS_PASSED")
