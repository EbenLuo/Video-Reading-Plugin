"""Automated verification suite for Video-Reading-Plugin v1.6 core modules and MCP tools."""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
SERVER_DIR = ROOT_DIR / "server"
sys.path.insert(0, str(SERVER_DIR))

from attention import (
    build_activity_sparkline,
    build_attention_hints,
    format_attention_hints_markdown,
    render_interleaved_segment,
)
from knowledge_store import KnowledgeVault, lint_study_note, lint_study_note_advisories
from providers import extract_chapters_from_description
from transcript_engine import (
    build_video_segments,
    choose_adaptive_whisper_model,
    detect_audio_anchors,
    parse_subtitle_file,
    split_long_asr_segment,
)
from utils import build_timestamp_url, format_timestamp, resolve_video_target
from visual_engine import (
    build_motion_burst_sheets,
    compute_visual_diff_metrics,
    extract_change_regions,
    extract_smart_keyframes,
    parse_zoom_region,
    render_delta_overlay,
    slice_sprite_sheet_frames,
)
import video_reader_mcp


def test_manifests() -> None:
    plugin_manifest = json.loads((ROOT_DIR / "plugin.json").read_text(encoding="utf-8"))
    assert plugin_manifest["name"] == "video-reading-plugin"
    assert plugin_manifest["version"] == "2.5.0"
    assert (ROOT_DIR / plugin_manifest["logo"]).exists()

    mcp_manifest = json.loads((ROOT_DIR / "mcp_config.json").read_text(encoding="utf-8"))
    assert "video-reading-server" in mcp_manifest["mcpServers"]
    assert (ROOT_DIR / "rules" / "AGENTS.md").exists()
    assert (ROOT_DIR / "skills" / "video-deep-learning" / "SKILL.md").exists()


def test_url_resolution_and_deeplinks() -> None:
    yt = resolve_video_target("https://youtu.be/dQw4w9WgXcQ")
    assert yt.platform == "youtube"
    assert yt.video_id == "dQw4w9WgXcQ"
    assert build_timestamp_url(yt, 125.9) == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=125s"
    assert format_timestamp(125.9) == "02:05"

    bili = resolve_video_target("https://www.bilibili.com/video/BV1GJ411x7h7?p=3")
    assert bili.platform == "bilibili"
    assert bili.video_id == "BV1GJ411x7h7"
    assert bili.part == 3
    assert bili.video_key == "bilibili_BV1GJ411x7h7_p3"
    assert build_timestamp_url(bili, 90) == "https://www.bilibili.com/video/BV1GJ411x7h7/?p=3&t=90"


def test_subtitle_dedup_and_long_whisper_split() -> None:
    rolling_vtt = """WEBVTT

00:00:01.000 --> 00:00:03.000
大家好 欢迎来到

00:00:03.000 --> 00:00:03.050
大家好 欢迎来到
Transformer 架构精讲。

00:00:03.050 --> 00:00:06.200
Transformer 架构精讲。今天我们推导自注意力公式。
"""
    with tempfile.TemporaryDirectory() as tmp:
        vtt_path = Path(tmp) / "sample.vtt"
        vtt_path.write_text(rolling_vtt, encoding="utf-8")
        cues = parse_subtitle_file(vtt_path)
        assert len(cues) >= 1
        merged_text = " ".join(c["text"] for c in cues)
        assert "Transformer 架构精讲" in merged_text
        assert merged_text.count("欢迎来到") == 1

        desc = "00:00 课程导论\n05:00 自注意力机制推导\n12:30 多头注意力代码实现"
        chapters = extract_chapters_from_description(desc, 1200.0)
        assert len(chapters) == 3
        target = resolve_video_target("BV1GJ411x7h7")
        segs = build_video_segments(target, cues, chapters, total_duration=1200.0)
        assert len(segs) == 3

    # Test long monolithic Whisper segment splitting (e.g. 26s opening)
    long_txt = (
        "bpy获取几何节点属性数据，先切换到几何节点工作区，新建一个几何节点修改器。"
        "创建一个棱角球网格基本体，再串联存储已命名属性节点。最后通过随机值给顶点写入浮点属性a。"
    )
    split_cues = split_long_asr_segment(0.4, 26.3, long_txt, words=None, max_sec=7.5, max_chars=45)
    assert len(split_cues) >= 3
    assert all((c["end"] - c["start"]) <= 12.0 for c in split_cues)

    # Test adaptive Whisper model selection (pure English vs CJK/Japanese/Korean/French multilingual guard!)
    assert choose_adaptive_whisper_model("auto", "en,zh", 900.0, "12 Principles of Animation") == "base.en"
    assert choose_adaptive_whisper_model("auto", "zh,en", 900.0, "12 Principles of Animation") == "base.en"
    assert choose_adaptive_whisper_model("auto", "zh,en", 220.0, "人物侧面跳跃示范") == "small"
    assert choose_adaptive_whisper_model("auto", "zh,en", 220.0, "Blender アニメーション入門") == "small"
    assert choose_adaptive_whisper_model("auto", "zh,en", 220.0, "Python 튜토리얼 기초") == "small"
    assert choose_adaptive_whisper_model("auto", "zh,en", 220.0, "Introduction à l'animation 3D") == "small"
    assert choose_adaptive_whisper_model("auto", "zh,en", 1500.0, "长视频动画精讲") == "base"
    assert choose_adaptive_whisper_model("tiny", "zh,en", 220.0, "手动覆盖") == "tiny"


def test_dark_ide_tiled_detection_and_sprite_slicing() -> None:
    # Dark Blender UI simulation at 256x144: 90% screen stays dark gray (30), only bottom-right console tile changes
    bg = np.full((144, 256), 30.0, dtype=np.float32)
    edited = bg.copy()
    edited[108:144, 192:256] = 210.0  # Only 1 of 16 tiles changed!
    g_mad, local_top2, _local_edge = compute_visual_diff_metrics(bg, edited)
    assert g_mad < 13.0, f"Expected low global MAD on dark IDE, got {g_mad}"
    assert local_top2 >= 20.0, f"Expected high local tile MAD on dark IDE console edit, got {local_top2}"

    # White-canvas thin-line sketch simulation at 256x144 matching production scene-change threshold (>= 22.0)
    canvas = np.full((144, 256), 245.0, dtype=np.float32)
    sketched = canvas.copy()
    cv2.line(sketched, (28, 22), (108, 118), 25.0, 2)
    cv2.line(sketched, (108, 26), (32, 114), 25.0, 2)
    cv2.circle(sketched, (72, 72), 28, 25.0, 2)
    w_global, _w_local, w_edge = compute_visual_diff_metrics(canvas, sketched)
    assert w_global < 12.0, f"Expected small global MAD on thin white-canvas drawing, got {w_global}"
    assert w_edge >= 22.0, f"Expected Sobel edge delta >= production threshold 22.0, got {w_edge}"

    # Synthetic YouTube 3x3 storyboard sprite sheet slicing
    sheet = Image.new("RGB", (960, 540), (60, 90, 140))
    buf = io.BytesIO()
    sheet.save(buf, format="JPEG")
    sliced = slice_sprite_sheet_frames([(buf.getvalue(), 45.0, 3, 3)], total_duration=45.0)
    assert len(sliced) == 9
    assert sliced[0][0] == 0.0 and sliced[4][0] == 20.0

    # Synthetic 3-scene video keyframe extraction
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        vid_path = tmp_path / "synthetic.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (640, 360))
        colors = [(40, 80, 180), (40, 170, 90), (180, 70, 60)]
        for scene_idx, bgr in enumerate(colors):
            for _ in range(50):
                frame = np.full((360, 640, 3), bgr, dtype=np.uint8)
                cv2.putText(frame, f"Slide {scene_idx + 1}", (180, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
                writer.write(frame)
        writer.release()

        target = resolve_video_target("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        vis = extract_smart_keyframes(
            target,
            video_path=vid_path,
            visual_dir=tmp_path / "visuals",
            total_duration=15.0,
            max_keyframes=12,
        )
        assert len(vis["keyframes"]) >= 2
        assert len(vis["storyboards"]) >= 1


def test_knowledge_vault_history_and_cjk_search() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        vault = KnowledgeVault(Path(tmp))
        rec1 = vault.save_note(
            title="Blender 几何节点属性精读",
            video_url="https://www.bilibili.com/video/BV1KT41117Q7/",
            markdown_content="第一版笔记：evaluated_depsgraph_get",
            topic_tags=["Blender", "bpy"],
            video_key="bilibili_BV1KT41117Q7_p1",
        )
        rec2 = vault.save_note(
            title="Blender 几何节点属性精读",
            video_url="https://www.bilibili.com/video/BV1KT41117Q7/",
            markdown_content="第二版笔记：含 Store Named Attribute 与依赖图评估",
            topic_tags=["Blender", "bpy"],
            video_key="bilibili_BV1KT41117Q7_p1",
        )
        assert rec2["previous_revision_backup"] != ""
        assert Path(rec2["previous_revision_backup"]).exists()

        # Unspaced CJK compound search
        hits = vault.search_notes(query="几何节点依赖图", tag="Blender")
        assert len(hits) == 1
        assert hits[0]["note_id"] == rec1["note_id"]

    # Deterministic note linter tests (including labeled links, ?t=...&p=1 order, ### subheadings & nested sub-lists)
    bad_note = (
        "正文 [21:38](https://www.bilibili.com/video/BV16b411c7bH/?p=1&t=1300) "
        "与 [05:24 某图](https://www.bilibili.com/video/BV16b411c7bH/?t=325&p=1) 无图无题"
    )
    bad_warnings = lint_study_note(bad_note)
    assert any("1298" in w and "1300" in w for w in bad_warnings), f"Expected timestamp math warning: {bad_warnings}"
    assert any("324" in w and "325" in w for w in bad_warnings), f"Expected labeled/reordered link warning: {bad_warnings}"
    assert any("Mermaid" in w for w in bad_warnings)
    assert any("费曼" in w for w in bad_warnings)
    assert any("行动项" in w for w in bad_warnings)

    good_note = """# 测试规范笔记
```mermaid
flowchart LR
  A["原理"] --> B["实战"]
```
正文引用 [21:38](https://www.bilibili.com/video/BV16b411c7bH/?p=1&t=1298) 准确无误。
## 费曼自测题
### 基础巩固
1. 问题一？
   - *参考要点*：答案一。
     1. 子步骤一不应误算成题目
     2. 子步骤二不应误算成题目
   回看 [01:05 原图](https://www.bilibili.com/video/BV16b411c7bH/?t=65&p=1)。
2. 问题二？
   - *参考要点*：答案二。回看 [02:10](https://www.bilibili.com/video/BV16b411c7bH/?p=1&t=130)。
### 进阶迁移
3. 问题三？
   - *参考要点*：答案三。回看 [03:00](https://www.bilibili.com/video/BV16b411c7bH/?p=1&t=180)。
## 实践行动项（Action Items）
- [ ] 完成练习。
"""
    assert lint_study_note(good_note) == [], f"Unexpected lint warnings: {lint_study_note(good_note)}"

    # Verify indented sub-lists inside a 1-question Feynman block cannot spoof >=3 questions
    spoof_note = """# 伪装测试
```mermaid
flowchart LR
  A --> B
```
## 费曼自测题
1. 唯一的一道题？
   - *参考要点*：
     1. 嵌套项 1
     2. 嵌套项 2
   回看 [01:00](https://www.bilibili.com/video/BV16b411c7bH/?p=1&t=60)。
## 实践行动项
- [ ] 练习
"""
    spoof_warnings = lint_study_note(spoof_note)
    assert any("仅 1 道" in w for w in spoof_warnings), f"Expected spoof detection: {spoof_warnings}"


def test_overview_graceful_error_handling() -> None:
    """Ensures get_video_overview returns platform-accurate structured Markdown on YouTube & Bilibili gates."""
    orig_fetch = video_reader_mcp.fetch_video_metadata

    def _mock_yt_gate(*_args, **_kwargs):
        raise RuntimeError("ERROR: [youtube] uDqjIdI4bF4: Sign in to confirm you're not a bot.")

    def _mock_bili_gate(*_args, **_kwargs):
        raise RuntimeError("ERROR: [BiliBili] 13B4y1a7ae: HTTP Error 412: Precondition Failed")

    try:
        video_reader_mcp.fetch_video_metadata = _mock_yt_gate
        out_yt = video_reader_mcp.get_video_overview("https://www.youtube.com/watch?v=uDqjIdI4bF4")
        assert "视频概览获取未能完成" in out_yt
        assert "YouTube" in out_yt and "不会绕过" in out_yt and "config.json" in out_yt

        video_reader_mcp.fetch_video_metadata = _mock_bili_gate
        out_bili = video_reader_mcp.get_video_overview("BV13B4y1a7ae")
        assert "Bilibili" in out_bili and "登录 Bilibili" in out_bili and "登录 YouTube" not in out_bili
    finally:
        video_reader_mcp.fetch_video_metadata = orig_fetch


def test_subsecond_motion_burst_parsing_and_sheet() -> None:
    """Verifies v1.4.0 sub-second dense motion burst parsing ('MM:SS-MM:SS@0.25') and contact sheet builder."""
    ts_burst = video_reader_mcp._parse_timestamp_spec("08:47-08:49@0.25")
    assert len(ts_burst) == 9, f"Expected 9 sub-second timestamps, got {ts_burst}"
    assert ts_burst[0] == 527.0 and ts_burst[1] == 527.25 and ts_burst[-1] == 529.0

    ts_legacy = video_reader_mcp._parse_timestamp_spec("120-140:5")
    assert ts_legacy == [120.0, 125.0, 130.0, 135.0, 140.0]

    ts_colon_step = video_reader_mcp._parse_timestamp_spec("01:10-01:12:0.5")
    assert ts_colon_step == [70.0, 70.5, 71.0, 71.5, 72.0]

    ts_capped = video_reader_mcp._parse_timestamp_spec("00:00-00:10@0.1")
    assert len(ts_capped) == 36, f"Expected hard cap of 36 burst frames, got {len(ts_capped)}"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dummy_frames = []
        for i in range(6):
            p = tmp_path / f"f_{i}.jpg"
            Image.new("RGB", (320, 180), (40 + i * 30, 80, 120)).save(p, format="JPEG")
            dummy_frames.append({"timestamp": 10.0 + i * 0.25, "timestamp_label": f"00:10.{i*25:02d}", "path": str(p)})
        sheets = build_motion_burst_sheets(dummy_frames, tmp_path / "sheets")
        assert len(sheets) == 1 and Path(sheets[0]).exists()


def test_audio_anchors_hints_and_advisories() -> None:
    """Verifies P1 spoken anchor detection (ZH/EN), silence gaps, attention hints, and non-blocking advisories."""
    cues = [
        {"start": 0.0, "end": 4.0, "text": "大家好，look at this diagram carefully."},
        {"start": 5.0, "end": 9.0, "text": "不对，等一下，这里写错了，我们改一下。"},
        {"start": 18.0, "end": 22.0, "text": "大家看这一行代码，这是最关键的核心原理。"},
    ]
    anchors = detect_audio_anchors(cues, total_duration=30.0)
    types = [a["type"] for a in anchors]
    assert "deictic" in types and "correction" in types and "emphasis" in types and "silence_gap" in types
    gap = next(a for a in anchors if a["type"] == "silence_gap")
    assert gap["start"] == 9.0 and gap["end"] == 18.0 and gap["duration"] == 9.0

    hints = build_attention_hints(anchors, visual_events=[], keyframes=[{"timestamp": 0.5}], total_duration=30.0)
    assert len(hints) >= 2
    md = format_attention_hints_markdown(hints)
    assert "zoom_timestamps=" in md

    # Non-blocking advisories nudge for Prediction Errors section without breaking lint_study_note
    plain_note = "# 标题\n正文"
    adv_missing = lint_study_note_advisories(plain_note)
    assert any("意外与坑点" in a for a in adv_missing)

    rich_note = """# 标题
## 意外与坑点（Prediction Errors）
- 我原以为 A → 实际 B → 原因 [01:10](https://www.bilibili.com/video/BV16b411c7bH/?p=1&t=70)
- 我原以为 C → 实际 D → 原因 [02:00](https://www.bilibili.com/video/BV16b411c7bH/?p=1&t=120)
"""
    assert lint_study_note_advisories(rich_note) == []


def test_interleaved_transcript_and_sparkline() -> None:
    """Verifies P2 visual activity sparkline and chronological audio-visual interleaved rendering."""
    timeline = {
        "t": [0.0, 15.0, 30.0, 45.0, 60.0],
        "g": [0.0, 2.0, 18.0, 4.0, 0.5],
        "l": [0.0, 5.0, 30.0, 10.0, 1.0],
        "m8": [0.0, 8.0, 40.0, 12.0, 1.0],
    }
    spark = build_activity_sparkline(timeline, 0.0, 60.0, bin_sec=15.0)
    assert len(spark) == 8
    assert max(spark) > min(spark)

    seg = {"segment_index": 1, "start_time": 0.0, "end_time": 60.0}
    cues = [
        {"start": 5.0, "end": 8.0, "text": "大家看这一行代码"},
        {"start": 36.0, "end": 39.0, "text": "不对，等一下，退回去"},
    ]
    anchors = detect_audio_anchors(cues, total_duration=60.0)
    events = [
        {"type": "local_change", "start": 10.0, "end": 15.0, "loc": "右下"},
        {"type": "revisit", "t": 38.0, "start": 38.0, "end": 38.0, "revisit_of_t": 0.0},
    ]
    kfs = [{"index": 1, "timestamp": 12.0, "reason": "local_change", "path": "/tmp/kf_001.jpg"}]
    rendered = render_interleaved_segment(seg, cues, events, anchors, kfs)
    assert "〔指示〕" in rendered and "〔纠正〕" in rendered
    assert "局部变化（右下）" in rendered
    assert "疑似反例/撤销区间" in rendered
    assert rendered.index("[00:05]") < rendered.index("[00:10-00:15]") < rendered.index("[00:12]") < rendered.index("[00:38]")


def test_delta_regions_and_spatial_zoom() -> None:
    """Verifies P3 localized delta region extraction, non-occluding overlay rendering, and zoom_region parsing."""
    base = np.full((360, 640, 3), 30, dtype=np.uint8)
    edited = base.copy()
    cv2.rectangle(edited, (420, 260), (610, 340), (170, 190, 170), -1)
    regions, summary, g_mad = extract_change_regions(base, edited)
    assert g_mad < 18.0
    assert len(regions) >= 1 and regions[0]["loc"] == "右下"
    assert "右下" in summary
    delta_img = render_delta_overlay(edited, "#02 [00:15] Δ 右下", regions)
    assert delta_img.size == (640, 360)

    # Full-screen cut produces no noisy bounding boxes
    cut = np.full((360, 640, 3), 240, dtype=np.uint8)
    cut_regions, cut_summary, cut_g = extract_change_regions(base, cut)
    assert cut_g >= 18.0 and cut_regions == [] and cut_summary == "全屏切换"

    # Spatial region parser supports named locations and normalized bboxes
    assert parse_zoom_region("右下") == (0.45, 0.45, 1.0, 1.0)
    assert parse_zoom_region("center") == (0.18, 0.18, 0.82, 0.82)
    assert parse_zoom_region("0.5, 0.6, 1.0, 1.0") == (0.5, 0.6, 1.0, 1.0)
    assert parse_zoom_region("invalid") is None


def test_mcp_stdio_handshake() -> None:
    import anyio
    from mcp import ClientSession, StdioServerParameters, stdio_client

    with tempfile.TemporaryDirectory() as tmp:
        params = StdioServerParameters(
            command=sys.executable,
            args=[str(SERVER_DIR / "video_reader_mcp.py"), "--data-dir", tmp],
        )

        async def _handshake() -> list[str]:
            async with stdio_client(params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    res = await session.list_tools()
                    return [t.name for t in res.tools]

        tools = anyio.run(_handshake)
        expected = {
            "search_videos",
            "get_video_overview",
            "prepare_full_video",
            "read_video_segment",
            "search_in_video",
            "verify_video_code",
            "save_study_note",
            "query_study_vault",
        }
        assert set(tools) == expected, f"Tool set mismatch: actual={set(tools)} vs expected={expected}"
        print("MCP_STDIO_TOOLS_VERIFIED:", tools)


if __name__ == "__main__":
    test_manifests()
    test_url_resolution_and_deeplinks()
    test_subtitle_dedup_and_long_whisper_split()
    test_dark_ide_tiled_detection_and_sprite_slicing()
    test_knowledge_vault_history_and_cjk_search()
    test_overview_graceful_error_handling()
    test_subsecond_motion_burst_parsing_and_sheet()
    test_audio_anchors_hints_and_advisories()
    test_interleaved_transcript_and_sparkline()
    test_delta_regions_and_spatial_zoom()
    test_mcp_stdio_handshake()
    print("ALL_V1_6_PLUGIN_TESTS_PASSED")
