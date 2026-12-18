"""Automated verification suite for Video-Reading-Plugin core modules and MCP tools."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
SERVER_DIR = ROOT_DIR / "server"
sys.path.insert(0, str(SERVER_DIR))

from knowledge_store import KnowledgeVault
from providers import extract_chapters_from_description
from transcript_engine import (
    build_video_segments,
    deduplicate_and_compact_cues,
    parse_subtitle_file,
)
from utils import build_timestamp_url, format_timestamp, resolve_video_target
from visual_engine import extract_smart_keyframes
import video_reader_mcp


def test_manifests() -> None:
    plugin_manifest = json.loads((ROOT_DIR / "plugin.json").read_text(encoding="utf-8"))
    assert plugin_manifest["name"] == "video-reading-plugin"
    assert (ROOT_DIR / plugin_manifest["logo"]).exists()

    mcp_manifest = json.loads((ROOT_DIR / "mcp_config.json").read_text(encoding="utf-8"))
    assert "video-reading-server" in mcp_manifest["mcpServers"]
    assert (ROOT_DIR / "rules" / "AGENTS.md").exists()
    assert (ROOT_DIR / "skills" / "video-deep-learning" / "SKILL.md").exists()


def test_url_resolution_and_deeplinks() -> None:
    yt = resolve_video_target("https://youtu.be/dQw4w9WgXcQ")
    assert yt.platform == "youtube"
    assert yt.video_id == "dQw4w9WgXcQ"
    assert build_timestamp_url(yt, 125) == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=125s"

    bili = resolve_video_target("https://www.bilibili.com/video/BV1GJ411x7h7?p=3")
    assert bili.platform == "bilibili"
    assert bili.video_id == "BV1GJ411x7h7"
    assert bili.part == 3
    assert bili.video_key == "bilibili_BV1GJ411x7h7_p3"
    assert build_timestamp_url(bili, 90) == "https://www.bilibili.com/video/BV1GJ411x7h7/?p=3&t=90"

    bare_bv = resolve_video_target("BV1GJ411x7h7", part=2)
    assert bare_bv.platform == "bilibili"
    assert bare_bv.part == 2


def test_subtitle_dedup_and_segmentation() -> None:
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
        assert "自注意力公式" in merged_text
        # Verify rolling duplicate was deduplicated cleanly
        assert merged_text.count("欢迎来到") == 1

        desc = "00:00 课程导论\n05:00 自注意力机制推导\n12:30 多头注意力代码实现"
        chapters = extract_chapters_from_description(desc, 1200.0)
        assert len(chapters) == 3
        target = resolve_video_target("BV1GJ411x7h7")
        segs = build_video_segments(target, cues, chapters, total_duration=1200.0)
        assert len(segs) == 3
        assert segs[0]["title"] == "课程导论"


def test_visual_keyframe_and_storyboard_pipeline() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        vid_path = tmp_path / "synthetic.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (640, 360))
        # Generate 3 distinct colored slide scenes across 15 seconds (150 frames @ 10fps)
        colors = [(40, 80, 180), (40, 170, 90), (180, 70, 60)]
        for scene_idx, bgr in enumerate(colors):
            for _ in range(50):
                frame = np.full((360, 640, 3), bgr, dtype=np.uint8)
                cv2.putText(
                    frame,
                    f"Slide {scene_idx + 1}",
                    (180, 190),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5,
                    (255, 255, 255),
                    3,
                )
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
        assert Path(vis["storyboards"][0]).exists()


def test_knowledge_vault_and_mcp_registration() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        vault = KnowledgeVault(Path(tmp))
        rec = vault.save_note(
            title="Attention Is All You Need 精读笔记",
            video_url="https://www.bilibili.com/video/BV1GJ411x7h7/",
            markdown_content="## 核心公式\n$$\\text{Attention}(Q,K,V)=\\text{softmax}(QK^T/\\sqrt{d_k})V$$",
            topic_tags=["Transformer", "NLP"],
            summary="自注意力缩放点积推导",
            video_key="bilibili_BV1GJ411x7h7_p1",
        )
        assert Path(rec["file_path"]).exists()
        hits = vault.search_notes(query="softmax", tag="Transformer")
        assert len(hits) == 1
        loaded = vault.get_note(rec["note_id"])
        assert loaded is not None and "Attention" in loaded["content"]

    # Confirm MCPServer instance loaded cleanly
    assert video_reader_mcp.mcp is not None
    assert format_timestamp(3661) == "01:01:01"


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
            "inspect_video_frames",
            "save_study_note",
            "query_study_vault",
        }
        assert expected.issubset(set(tools)), f"Missing tools: {expected - set(tools)}"
        print("MCP_STDIO_TOOLS_VERIFIED:", tools)


if __name__ == "__main__":
    test_manifests()
    test_url_resolution_and_deeplinks()
    test_subtitle_dedup_and_segmentation()
    test_visual_keyframe_and_storyboard_pipeline()
    test_knowledge_vault_and_mcp_registration()
    test_mcp_stdio_handshake()
    print("ALL_PLUGIN_TESTS_PASSED")
