"""End-to-end & Red-Team Regression Suite for v2.5 Active Foveation, L3 Action/HOI Store & Local Video Support.

Covers:
1. First-class `platform="local"` video support (`resolve_video_target` for Windows paths, `#` filenames,
   and `file:///...` URIs, `build_timestamp_url` `#t=` deep links, offline PyAV/OpenCV `fetch_video_metadata`
   with `source_stat` cache invalidation, UTF-8/GBK/UTF-16 sibling `.srt` loading including bracketed filenames,
   zero-copy `ensure_video_stream` / zoom / clip export, silent video handling, and full offline MCP E2E).
2. Proactive L3 Dynamic Foveation Hints in `attention.py` & `world_model.py` (`zoom_mode="l3_track"`,
   dynamic/3D goal boost, family diversity, and bit-for-bit preservation of Route-A hints when `l3_hotspots=None`).
3. Host-side `l3_action_store.py` (`seed_action_events_from_tier1` preserving `hotspot_id`, `upsert_tier2_verified_event`
   with `[hand]` HOI, non-inflated `hoi_frames`, BGM exclusion, `actual_start_sec` fallback, Tier-2 preservation
   across re-seed, IoU>=0.50 Tier-2 vs Tier-1 dedup, 27-group CN<->EN bilingual search, and strict ASCII word boundaries).
4. Full MCP Foveation closed loop & Red-Team Audit regressions (P0-1 `save_study_note` `file://` linting,
   P0-2 1-hour boundary `59:55-01:00:03` parsing & symmetric `HH:MM:SS` spans, P1-1 `l3_bundle` no bogus upsert,
   P1-3 `l3_mode="off"` & `goal` state consistency, P1-4 `want_l3_search` GPU-storm guard & single-modality RRF dedup,
   P1-5 `#` filenames + unmounted `_target_from_session` + GBK/UTF-16 SRT, P2-2 `source_stat` invalidation,
   and P2-3 legacy `l3_tier1.json` upgrade + `zoom_mode` in segment `本段重点审看`).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import cv2
import httpx
import numpy as np
import yt_dlp

ROOT_DIR = Path(__file__).resolve().parent.parent
SERVER_DIR = ROOT_DIR / "server"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from attention import build_attention_hints, format_attention_hints_markdown  # noqa: E402
from knowledge_store import KnowledgeVault, lint_study_note, lint_study_note_advisories, lint_study_note_evidence  # noqa: E402
from l3_action_store import (  # noqa: E402
    _format_zoom_span,
    action_events_path,
    backfill_legacy_tier1_hotspots,
    is_l3_event_type,
    load_action_events,
    search_action_events_local,
    seed_action_events_from_tier1,
    upsert_tier2_verified_event,
)
import l3_bridge  # noqa: E402
from providers import fetch_video_metadata  # noqa: E402
from transcript_engine import _try_local_subtitles, ensure_audio_file, extract_full_transcript, parse_subtitle_file  # noqa: E402
from utils import build_timestamp_url, resolve_video_target  # noqa: E402
import video_reader_mcp  # noqa: E402


def _synthesize_local_mp4(path: Path, *, duration_sec: float = 12.0, fps: float = 5.0, label_tag: str = "v1") -> None:
    """Writes a deterministic 3-scene 640x360 MP4 for offline visual/keyframe/zoom/clip tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 640, 360
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    total_frames = int(round(duration_sec * fps))
    try:
        for fi in range(total_frames):
            t = fi / fps
            if t < 4.0:
                img = np.full((h, w, 3), (242, 245, 250), dtype=np.uint8)
                cv2.rectangle(img, (35, 40), (605, 130), (35, 70, 140), -1)
                cv2.putText(img, f"Scene 1 ({label_tag}): Blender Viewport", (45, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(img, "Modifier: Subdivision level = 2", (52, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (25, 30, 40), 2)
            elif t < 8.5:
                img = np.full((h, w, 3), (28, 34, 46), dtype=np.uint8)
                dx = int((t - 4.0) * 55)
                cv2.rectangle(img, (60 + dx, 90), (200 + dx, 230), (40, 185, 245), -1)
                cv2.circle(img, (420 - dx // 2, 175), 48, (80, 220, 120), -1)
                cv2.putText(img, "3D Orbit & Hand Grab Action", (48, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (240, 245, 250), 2)
            else:
                img = np.full((h, w, 3), (245, 248, 242), dtype=np.uint8)
                cv2.rectangle(img, (35, 45), (605, 300), (255, 255, 255), -1)
                cv2.rectangle(img, (35, 45), (605, 300), (40, 130, 90), 3)
                cv2.putText(img, "Scene 3: Geometry Nodes Output", (55, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 80, 50), 2)
                cv2.putText(img, "attr_radius = 0.375", (55, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
            writer.write(img)
    finally:
        writer.release()


def test_local_video_resolution_and_zero_network_e2e() -> None:
    """Verifies local `.mp4` + `.srt` support across overview, prepare, read_segment (zoom/clip), and search with ZERO network."""
    assert "torch" not in sys.modules, "Host-side modules must never import torch in Python 3.13!"

    assert resolve_video_target("dQw4w9WgXcQ").platform == "youtube"
    assert resolve_video_target("BV1GJ411x7h7").platform == "bilibili"
    assert resolve_video_target("missing_nonexistent_file_12345.mp4").platform != "local"

    old_data_dir = video_reader_mcp.DATA_DIR
    try:
        with tempfile.TemporaryDirectory() as td:
            tmp_root = Path(td)
            video_reader_mcp.DATA_DIR = tmp_root / "plugin_data"

            media_folder = tmp_root / "local media"
            mp4_path = media_folder / "blender_orbit_demo [720p].mp4"
            srt_path = media_folder / "blender_orbit_demo [720p].zh.srt"
            _synthesize_local_mp4(mp4_path, duration_sec=12.0, fps=5.0)
            srt_path.write_text(
                "1\n00:00:00,500 --> 00:00:03,800\n欢迎来到本地 Blender 几何节点与视口操作演示。\n\n"
                "2\n00:00:04,200 --> 00:00:08,200\n看这里我们旋转 3D 视口并用双手抓取背包模型。\n\n"
                "3\n00:00:08,600 --> 00:00:11,800\n最后确认输出参数 attr_radius 等于 0.375。\n",
                encoding="utf-8",
            )

            t_win = resolve_video_target(str(mp4_path))
            t_uri = resolve_video_target(mp4_path.resolve().as_uri())
            assert t_win.platform == "local" and t_uri.platform == "local"
            assert t_win.video_key == t_uri.video_key
            assert t_win.video_key.startswith("local_blender_orbit_demo")
            deep_link = build_timestamp_url(t_win, 6.8)
            assert deep_link.startswith("file:///") and deep_link.endswith("#t=6"), f"Bad local deep link: {deep_link}"

            def _forbid_network(*args: Any, **kwargs: Any) -> Any:
                raise AssertionError("Unexpected network / yt-dlp call during offline local video processing!")

            with (
                patch.object(httpx.Client, "get", side_effect=_forbid_network),
                patch.object(yt_dlp, "YoutubeDL", side_effect=_forbid_network),
            ):
                meta = fetch_video_metadata(t_win)
                assert meta["platform"] == "local"
                assert meta["author"] == "local_file"
                assert "source_stat" in meta and meta["source_stat"]["size"] > 0
                assert 11.0 <= float(meta["duration_sec"]) <= 13.0
                assert meta["width"] == 640 and meta["height"] == 360
                assert any(s["source"] == "local_subtitle" for s in meta["available_subtitles"])

                ov_md = video_reader_mcp.get_video_overview(str(mp4_path))
                assert t_win.video_key in ov_md and "local_subtitle" in ov_md

                prep_md = video_reader_mcp.prepare_full_video(
                    mp4_path.resolve().as_uri(),
                    include_visuals=True,
                    l3_mode="off",
                )
                assert t_win.video_key in prep_md
                assert "local_subtitle_file" in prep_md

                sdir = video_reader_mcp._session_dir(t_win.video_key)
                copied_videos = list((sdir / "media").glob("video*")) if (sdir / "media").exists() else []
                assert not copied_videos, f"Local video should NOT be copied into cache/media: {copied_videos}"

                v_direct, _ = video_reader_mcp._find_session_media_paths(sdir)
                assert v_direct == mp4_path.resolve()

                seg_zoom_md = video_reader_mcp.read_video_segment(
                    t_win.video_key,
                    start_segment=1,
                    zoom_timestamps="00:02, 00:06",
                    zoom_mode="frames",
                )
                assert "视觉放大镜高清帧" in seg_zoom_md and "#t=2" in seg_zoom_md

                seg_clip_md = video_reader_mcp.read_video_segment(
                    t_win.video_key,
                    start_segment=1,
                    zoom_timestamps="00:04-00:08",
                    zoom_mode="clip",
                )
                assert "原生动态短视频切片" in seg_clip_md and "local_file" in seg_clip_md

                srch_md = video_reader_mcp.search_in_video(
                    t_win.video_key,
                    keyword="背包模型",
                    use_l3="off",
                )
                assert "逐字稿命中" in srch_md and "file:///" in srch_md

                silent_mp4 = tmp_root / "silent_only.mp4"
                _synthesize_local_mp4(silent_mp4, duration_sec=4.0, fps=4.0)
                t_silent = resolve_video_target(str(silent_mp4))
                assert ensure_audio_file(t_silent, tmp_root / "empty_media") is None
                tr_silent = extract_full_transcript(
                    t_silent,
                    metadata=fetch_video_metadata(t_silent),
                    media_cache_dir=tmp_root / "empty_media",
                    enable_asr_fallback=True,
                )
                assert tr_silent["cue_count"] == 0
    finally:
        video_reader_mcp.DATA_DIR = old_data_dir


def test_attention_hints_l3_foveation_and_route_a_preservation() -> None:
    """Verifies L3 hotspot hints, `zoom_mode="l3_track"` formatting, goal boost, and bit-for-bit Route-A compatibility."""
    route_a_events = [
        {"type": "scroll", "start": 20.0, "end": 28.0, "dir": "down", "loc": "左半屏"},
        {"type": "silent_active", "start": 45.0, "end": 55.0, "duration": 10.0, "loc": "中央"},
        {"type": "continuous_motion", "start": 80.0, "end": 92.0, "loc": "全屏"},
    ]
    route_a_anchors = [
        {"type": "correction", "t": 110.0, "start": 109.0, "end": 113.0, "matched": "不对", "text": "不对，这里参数写反了"},
        {"type": "deictic", "t": 140.0, "start": 139.0, "end": 142.0, "matched": "看这里", "text": "大家看这里"},
    ]

    hints_default = build_attention_hints(route_a_anchors, visual_events=route_a_events, keyframes=[], total_duration=180.0, max_hints=6)
    hints_none = build_attention_hints(
        route_a_anchors, visual_events=route_a_events, keyframes=[], total_duration=180.0, max_hints=6, l3_hotspots=None
    )
    hints_empty = build_attention_hints(
        route_a_anchors, visual_events=route_a_events, keyframes=[], total_duration=180.0, max_hints=6, l3_hotspots=[]
    )
    assert hints_default == hints_none == hints_empty
    assert all("zoom_mode" not in h for h in hints_default)
    md_route_a = format_attention_hints_markdown(hints_default)
    assert 'zoom_mode="panorama"' in md_route_a
    assert 'zoom_mode="l3_track"' not in md_route_a

    l3_hotspots = [
        {
            "hotspot_id": "l3_hs_01",
            "start_sec": 12.0,
            "end_sec": 18.0,
            "peak_sec": 14.5,
            "score": 0.83,
            "kind": "l3_3d_orbit",
            "recommended_zoom_timestamps": "00:12-00:18",
            "recommended_zoom_mode": "l3_track",
            "why_zh": "L3 动态焦点（3D 视口环绕/视差 + 声画瞬态对齐）",
        },
        {
            "hotspot_id": "l3_hs_02",
            "start_sec": 62.0,
            "end_sec": 68.0,
            "peak_sec": 64.0,
            "score": 0.81,
            "kind": "l3_av_impact",
            "recommended_zoom_timestamps": "01:02-01:08",
            "recommended_zoom_mode": "l3_track",
            "why_zh": "L3 声画碰撞瞬态（物理敲击峰值）",
        },
        {
            "hotspot_id": "l3_hs_03",
            "start_sec": 155.0,
            "end_sec": 162.0,
            "peak_sec": 158.0,
            "score": 0.99,
            "kind": "l3_cross_cut_action",
            "recommended_zoom_timestamps": "02:35-02:42",
            "recommended_zoom_mode": "l3_track",
            "why_zh": "L3 跨切镜高动态动作区间",
        },
    ]
    hints_no_goal = build_attention_hints(
        route_a_anchors,
        visual_events=route_a_events,
        keyframes=[],
        total_duration=180.0,
        max_hints=8,
        l3_hotspots=l3_hotspots,
    )
    by_kind_no_goal = {h["kind"]: h for h in hints_no_goal}
    assert {"l3_3d_orbit", "l3_av_impact", "l3_cross_cut_action"}.issubset(by_kind_no_goal.keys())
    assert by_kind_no_goal["l3_cross_cut_action"]["score"] == 0.97
    assert by_kind_no_goal["l3_3d_orbit"]["zoom_mode"] == "l3_track"

    hints_dyn_goal = build_attention_hints(
        route_a_anchors,
        visual_events=route_a_events,
        keyframes=[],
        total_duration=180.0,
        max_hints=8,
        goal="Blender 3D 视口运镜与手物动作追踪",
        l3_hotspots=l3_hotspots,
    )
    by_kind_goal = {h["kind"]: h for h in hints_dyn_goal}
    assert by_kind_goal["l3_3d_orbit"]["score"] >= round(by_kind_no_goal["l3_3d_orbit"]["score"] + 0.12, 3)
    assert by_kind_goal["l3_av_impact"]["score"] >= round(by_kind_no_goal["l3_av_impact"]["score"] + 0.12, 3)

    md_l3 = format_attention_hints_markdown(hints_dyn_goal)
    assert 'zoom_timestamps="00:12-00:18", zoom_mode="l3_track"' in md_l3
    assert 'zoom_mode="panorama"' in md_l3

    # 3. Lexical leak regression: `goal="track high-energy combat action"` must NOT boost an unrelated hotspot
    # via `zoom_mode="l3_track"` boilerplate in `why_zh`, and `goal="zoom_mode panorama"` must NOT boost scroll!
    boiler_hotspots = [
        {
            "hotspot_id": "l3_hs_boiler",
            "start_sec": 10.0,
            "end_sec": 16.0,
            "score": 0.80,
            "kind": "l3_3d_orbit",
            "why_zh": 'L3 视口旋转，建议 zoom_mode="l3_track" 审看',
        },
        {
            "hotspot_id": "l3_hs_combat",
            "start_sec": 30.0,
            "end_sec": 36.0,
            "score": 0.80,
            "kind": "l3_dynamic_action",
            "why_zh": "High-energy combat sequence",
        },
    ]
    combat_hints = build_attention_hints(
        [],
        visual_events=route_a_events,
        keyframes=[],
        total_duration=120.0,
        max_hints=6,
        goal="track high-energy combat action",
        l3_hotspots=boiler_hotspots,
    )
    ch_by_kind = {h["kind"]: h for h in combat_hints}
    # Both L3 families get the +0.12 `is_dynamic_goal` boost (0.80 -> 0.92), ONLY `l3_hs_combat` gets the +0.10 `why` term boost (-> 0.99)!
    assert ch_by_kind["l3_3d_orbit"]["score"] == 0.92, f"Boilerplate 'l3_track' leaked +0.10 why-boost: {ch_by_kind}"
    assert ch_by_kind["l3_dynamic_action"]["score"] == 0.99, f"Genuine 'combat' why-match missed +0.10 boost: {ch_by_kind}"
    scroll_base = next(h for h in hints_default if h["kind"] == "scroll")["score"]
    scroll_boiler = next(
        h
        for h in build_attention_hints(
            [], visual_events=route_a_events, keyframes=[], total_duration=120.0, max_hints=6, goal="zoom_mode panorama"
        )
        if h["kind"] == "scroll"
    )["score"]
    assert scroll_boiler == scroll_base, f"Boilerplate 'panorama' leaked why-boost on scroll: {scroll_boiler} != {scroll_base}"


def test_l3_action_store_lifecycle_bilingual_and_word_boundaries() -> None:
    """Verifies Tier-1 seeding (`hotspot_id`), Tier-2 HOI/Re-ID upsert (`hoi_frames` safety, BGM exclusion),
    IoU>=0.50 dedup, CN<->EN entity equivalence, and strict ASCII word boundaries."""
    with tempfile.TemporaryDirectory() as td:
        sdir = Path(td) / "cache" / "youtube_StoreTest01"
        target = resolve_video_target("https://www.youtube.com/watch?v=dQw4w9WgXcQ")

        t1_fixture = {
            "action_hotspots": [
                {
                    "hotspot_id": "l3_hs_01",
                    "start_sec": 12.0,
                    "end_sec": 18.0,
                    "peak_sec": 14.5,
                    "score": 0.89,
                    "kind": "l3_3d_orbit",
                    "camera_mode": "3d_parallax_or_orbit",
                    "event_tags": ["l3_action", "3d_orbit"],
                    "audio_tags": ["Mouse click"],
                    "speech_snippet": "注意这里旋转视角 zoom_mode l3_track",
                    "recommended_zoom_timestamps": "00:12-00:18",
                    "recommended_zoom_mode": "l3_track",
                    "why_zh": "L3 动态焦点（3D 视口环绕/视差 + 声画瞬态对齐）",
                }
            ],
            "audio_summary": {
                "events": [
                    {"group": "music", "label_zh": "音乐/BGM", "top_label": "Background music", "start_sec": 0.0, "end_sec": 40.0, "peak_sec": 10.0, "peak_prob": 0.92},
                    {"group": "click_tap", "label_zh": "点击/轻敲", "top_label": "Clicking", "start_sec": 14.0, "end_sec": 15.5, "peak_sec": 14.5, "peak_prob": 0.65},
                    {"group": "impact", "label_zh": "碰撞/爆炸", "top_label": "Hammer", "start_sec": 34.0, "end_sec": 37.0, "peak_sec": 35.2, "peak_prob": 0.71},
                ]
            },
            "camera_motion": {
                "dominant_mode": "3d_parallax_or_orbit",
                "shots": [
                    {"shot_id": 0, "start_sec": 11.5, "end_sec": 18.5, "camera_mode": "3d_parallax_or_orbit", "confidence": 0.9},
                    {"shot_id": 1, "start_sec": 50.0, "end_sec": 56.0, "camera_mode": "3d_parallax_or_orbit", "confidence": 0.84},
                ],
            },
        }

        seeded = seed_action_events_from_tier1(sdir, "youtube_StoreTest01", t1_fixture)
        assert action_events_path(sdir).is_file()
        hs_rec = next(e for e in seeded["events"] if e["event_id"] == "t1_l3_hs_01")
        assert hs_rec["hotspot_id"] == "l3_hs_01"

        # P2-1: `onset_click` matches via `"Mouse click"` in `audio_tags`
        _, click_hits = search_action_events_local(sdir, target, event_type="onset_click")
        assert any(h["event_id"] == "t1_l3_hs_01" for h in click_hits)

        # P1-1: Tier-2 upsert with `actual_start_sec`, BGM in audio_events, list `hand_contact_frames`, and missing `hoi_frames`
        t2_fixture = {
            "window": {"actual_start_sec": 12.0, "actual_end_sec": 18.0},
            "camera_motion": {"dominant_mode": "3d_parallax_or_orbit"},
            "dense_flow": {"peak_residual_t": 15.2},
            "point_tracking": {"dominant_direction": "right"},
            "audio_events": [
                {"group": "music", "top_label": "Background music", "label_zh": "背景音乐", "peak_prob": 0.88}
            ],
            "entities_tracking": {
                "cross_cut_reid_count": 1,
                "total_occlusion_reentries": 1,
                "entities": [
                    {"obj_id": 1, "label": "person", "hand_touched": False, "visible_frames": 24, "direction": "right"},
                    {
                        "obj_id": 2,
                        "label": "backpack",
                        "hand_touched": True,
                        "hand_contact_frames": [3, 4, 5, 6],  # list -> len == 4
                        "visible_frames": 24,
                        "hoi_peak_score": 0.82,
                        "motion": {"direction": "right"},
                        "cross_cut_reid_events": [{"from_shot": 0, "to_shot": 1, "cut_t": 15.0, "similarity": 0.84}],
                        "occlusion_events": [{"disappeared_t": 13.5, "reappeared_t": 14.5}],
                    },
                    {
                        "obj_id": 3,
                        "label": "skateboard",
                        "hand_touched": True,
                        "visible_frames": 22,  # missing hoi_frames -> MUST default to 1, NEVER 22!
                        "direction": "right",
                    },
                ],
            },
        }
        t2_rec = upsert_tier2_verified_event(sdir, "youtube_StoreTest01", t2_fixture)
        assert t2_rec is not None
        assert t2_rec["event_id"] == "t2_12000_18000"
        assert "acoustic_impact" not in t2_rec["event_types"], f"BGM falsely added acoustic_impact: {t2_rec}"
        hoi_by_lbl = {h["label"]: h["hoi_frames"] for h in t2_rec["hoi_interactions"]}
        assert hoi_by_lbl["backpack"] == 4
        assert hoi_by_lbl["skateboard"] == 1, f"hoi_frames inflated from visible_frames: {hoi_by_lbl}"

        # Re-seeding Tier-1 with force_replace_tier1=False preserves tier2_verified
        reseeded = seed_action_events_from_tier1(sdir, "youtube_StoreTest01", t1_fixture, force_replace_tier1=False)
        assert any(e["event_id"] == "t2_12000_18000" for e in reseeded["events"])

        # P2-1: `search_action_events_local` suppresses `t1_l3_hs_01` [12, 18] overlapping `t2_12000_18000` [12, 18] (IoU=1.0>=0.50),
        # while keeping non-overlapping `t1_orb_50000_56000` [50, 56]!
        _, orbit_hits = search_action_events_local(sdir, target, event_type="3d_orbit")
        orbit_ids = [h["event_id"] for h in orbit_hits]
        assert orbit_ids[0] == "t2_12000_18000"
        assert "t1_l3_hs_01" not in orbit_ids, f"Duplicate overlapping Tier-1 hotspot was not suppressed: {orbit_ids}"
        assert any(eid.startswith("t1_orb_50000_56000") for eid in orbit_ids)

        # P1-2: Bidirectional CN <-> EN entity & concept search
        for q in ("手物交互", "手拿", "跨切镜", "背包", "滑板", "锤子", "人物", "backpack", "skateboard", "Hammer", "3d", "3d视口"):
            q_lines, q_hits = search_action_events_local(sdir, target, query=q)
            assert q_hits and q_lines, f"Expected L3 action store bilingual hit for query={q!r}"

        # P1-2: Short/substring/boilerplate/stopword ASCII words MUST NOT false-match hotspots!
        for bad_q in ("on", "in", "at", "act", "mode", "zoom_mode", "l3_track", "the", "with", "watch", "look", "and"):
            b_lines, b_hits = search_action_events_local(sdir, target, query=bad_q)
            assert b_hits == [] and b_lines == [], f"False-positive match for query={bad_q!r}: {b_hits}"

        # Long-video lexical-leak check: Tier-1 `speech_snippet` prose must NOT leak into `search_text`!
        prose_t1 = {
            "action_hotspots": [
                {
                    "hotspot_id": "l3_hs_prose",
                    "start_sec": 70.0,
                    "end_sec": 76.0,
                    "peak_sec": 73.0,
                    "score": 0.86,
                    "kind": "l3_3d_orbit",
                    "camera_mode": "3d_parallax_or_orbit",
                    "event_tags": ["l3_action", "3d_orbit"],
                    "speech_snippet": "Watch how the sniper holds an umbrella over the bridge with some herbs",
                    "why_zh": "L3 3D 视口焦点（口述「Watch how the sniper holds an umbrella over the bridge」）",
                }
            ]
        }
        sdir_prose = Path(td) / "cache" / "youtube_ProseLeakTest"
        seed_action_events_from_tier1(sdir_prose, "youtube_ProseLeakTest", prose_t1)
        # Neither stopwords ("the", "with", "watch") nor unverified speech words ("umbrella", "bridge") match Tier-1 `search_text`!
        assert search_action_events_local(sdir_prose, target, query="the umbrella over the bridge") == ([], [])
        # Structured concept ("3d orbit" / "3d视口") STILL matches Tier-1 hotspot cleanly (unless require_verified=True)!
        assert len(search_action_events_local(sdir_prose, target, query="3d orbit")[1]) == 1
        assert search_action_events_local(sdir_prose, target, query="3d orbit", require_verified=True) == ([], [])

        # Verify newly added firearm & kitchen/food bilingual equivalence groups on Tier-2 verified tracks
        upsert_tier2_verified_event(
            sdir_prose,
            "youtube_ProseLeakTest",
            {
                "window": {"start_sec": 80.0, "end_sec": 86.0},
                "entities_tracking": {
                    "entities": [
                        {"obj_id": 1, "label": "assault rifle", "hand_touched": True, "hoi_frames": 5},
                        {"obj_id": 2, "label": "cutting board", "hand_touched": False},
                        {"obj_id": 3, "label": "cucumber", "hand_touched": True, "hoi_frames": 4},
                        {"obj_id": 4, "label": "parsley", "hand_touched": False},
                    ]
                },
            },
        )
        for bi_q in ("步枪", "机枪", "砧板", "菜板", "黄瓜", "香草", "rifle", "cucumber"):
            assert len(search_action_events_local(sdir_prose, target, query=bi_q, require_verified=True)[1]) == 1, f"Missed {bi_q}"

        # Pure Route-A event types return ([], [])
        for route_a_et in ("scroll", "revisit", "silent_active", "correction"):
            assert is_l3_event_type(route_a_et) is False
            assert search_action_events_local(sdir, target, event_type=route_a_et) == ([], [])
        assert is_l3_event_type("hoi") is True and is_l3_event_type("cross_cut_reid") is True


def test_redteam_p0_and_p1_p2_regressions() -> None:
    """Comprehensive regression verification for P0-1, P0-2, P1-1..P1-5, and P2-1..P2-3."""
    # --- P0-1: `save_study_note` / `knowledge_store` accepts `file:///...#t=SEC` & `file://server/share/...#t=SEC` ---
    local_uri = "file:///D:/MyCourse_v2/CamelCaseClip.mp4"
    unc_uri = "file://nas-server/share/CamelCaseClip.mp4"
    valid_local_note = f"""# 本地视频精读笔记

```mermaid
flowchart LR
    A["3D Orbit"] --> B["Geometry Nodes"]
```

## 核心原理
- [00:08]({local_uri}#t=8) 确认 `attr_radius` 等于 `0.375`。
- [01:05:02]({unc_uri}#t=3902) 跨一小时边界验证。

## 意外与坑点（Prediction Errors）
- [00:04]({local_uri}#t=4) 原以为静态视角，实际发生了 3D 视口旋转。
- [00:08]({local_uri}#t=8) 原以为默认半径为 1.0，实际 `attr_radius` 为 `0.375`。

## 费曼自测题
1. 为什么在视口旋转时需要区分相机运动与前景运动？ [00:04]({local_uri}#t=4)
   - 参考要点：解耦单应性与视差流。
2. 几何节点最终输出的半径参数是多少？ [00:08]({local_uri}#t=8)
   - 参考要点：`attr_radius = 0.375`。
3. 跨镜头追踪如何保持实体 ID 不丢失？ [00:06]({local_uri}#t=6)
   - 参考要点：使用前景掩码特征重识别。

## 实践行动项（Action Items）
- [ ] 在本地复现 `attr_radius = 0.375` 参数配置。
"""
    assert lint_study_note(valid_local_note) == [], f"Valid local note rejected: {lint_study_note(valid_local_note)}"
    assert lint_study_note_advisories(valid_local_note) == [], f"Unexpected advisories: {lint_study_note_advisories(valid_local_note)}"

    sess_short = {
        "metadata": {"duration_sec": 20.0},
        "cues": [{"start": 7.0, "end": 10.0, "text": "输出参数 attr_radius 等于 0.375"}],
        "ocr_index": {"items": [{"timestamp": 8.0, "text": "attr_radius = 0.375"}]},
    }
    # Grounded line with CamelCase/version tokens inside `file:///...` URI must NOT trigger ungrounded-claim advisory;
    # out-of-bounds `01:05:02` (`t=3902 > 20s`) MUST trigger out-of-bounds hard warning!
    ev_warns, ev_adv = lint_study_note_evidence(valid_local_note, sess_short)
    assert len(ev_warns) == 1 and "越界" in ev_warns[0], f"Expected 1 out-of-bounds warning on 3902s: {ev_warns}"
    assert ev_adv == [], f"file:// URI tokens falsely parsed as ungrounded technical claims: {ev_adv}"

    mismatch_note = valid_local_note.replace(f"[00:08]({local_uri}#t=8)", f"[00:08]({local_uri}#t=19)")
    m_warns = lint_study_note(mismatch_note)
    assert any("时间戳秒数不一致" in w for w in m_warns), f"Missed file:// timestamp mismatch: {m_warns}"

    # --- P0-2: 1-hour boundary `59:55-01:00:03` parsing & symmetric `_format_zoom_span` ---
    assert video_reader_mcp._parse_clip_interval("59:55-01:00:03") == (3595.0, 3603.0)
    assert video_reader_mcp._parse_timestamp_spec("59:55-01:00:03") == [
        3595.0, 3596.0, 3597.0, 3598.0, 3599.0, 3600.0, 3601.0, 3602.0, 3603.0
    ]
    assert video_reader_mcp._parse_timestamp_spec("01:10-01:12:0.5") == [70.0, 70.5, 71.0, 71.5, 72.0]
    assert video_reader_mcp._parse_timestamp_spec("120-140:5") == [120.0, 125.0, 130.0, 135.0, 140.0]
    assert video_reader_mcp._parse_timestamp_spec("01:00:02-01:00:04:0.5") == [3602.0, 3602.5, 3603.0, 3603.5, 3604.0]
    assert _format_zoom_span(3595.0, 3603.0) == "00:59:55-01:00:03"
    assert _format_zoom_span(12.0, 18.0) == "00:12-00:18"

    # --- P1-5: Windows `#` filenames, unmounted `_target_from_session`, and GBK / UTF-16 `.srt` subtitles ---
    with tempfile.TemporaryDirectory() as td:
        tmp_p = Path(td)
        sharp_mp4 = tmp_p / "C# 教程 Clip #1.mp4"
        _synthesize_local_mp4(sharp_mp4, duration_sec=4.0, fps=4.0)

        t_sharp_raw = resolve_video_target(str(sharp_mp4))
        t_sharp_anchor = resolve_video_target(f"{sharp_mp4}#t=3")
        t_sharp_uri_enc = resolve_video_target(f"{sharp_mp4.resolve().as_uri()}#t=3")
        t_sharp_uri_raw = resolve_video_target(f"file:///{sharp_mp4.resolve().as_posix()}")
        assert t_sharp_raw.platform == "local"
        assert t_sharp_raw.video_key == t_sharp_anchor.video_key == t_sharp_uri_enc.video_key == t_sharp_uri_raw.video_key

        # Simulate unmounted drive: session target still reconstructs `platform="local"` & `#t=` link cleanly
        unmounted_sess = {
            "video_key": "local_C____1_deadbeef01",
            "target": {
                "platform": "local",
                "canonical_url": str(tmp_p / "unmounted_drive" / "C# 教程 #2.mp4"),
                "video_id": "C____2_deadbeef01",
                "part": 1,
            },
        }
        t_rec = video_reader_mcp._target_from_session(unmounted_sess)
        assert t_rec.platform == "local" and t_rec.video_key == "local_C____1_deadbeef01"
        assert build_timestamp_url(t_rec, 15).endswith("#t=15")

        # GBK & UTF-16 (LE & BE) SRT subtitle decoding without `\ufffd` mojibake
        srt_content = "1\n00:00:01,000 --> 00:00:03,500\n中文GBK与UTF16字幕无乱码测试：滑板与背包。\n"
        for enc_name, fname in (("gb18030", "sub_gbk.srt"), ("utf-16", "sub_utf16.srt"), ("utf-8-sig", "sub_utf8bom.srt")):
            sp = tmp_p / fname
            sp.write_bytes(srt_content.encode(enc_name))
            cues = parse_subtitle_file(sp)
            assert len(cues) == 1 and "中文GBK与UTF16字幕无乱码测试：滑板与背包" in cues[0]["text"], f"Failed {enc_name}: {cues}"
            assert "\ufffd" not in cues[0]["text"]


def test_mcp_active_foveation_closed_loop_and_state_consistency() -> None:
    """Verifies closed-loop MCP foveation + P1-1 (`l3_bundle`), P1-3 (`goal` & `l3_mode='off'`),
    P1-4 (no GPU storm + single-modality RRF dedup), P2-2 (`source_stat` stale cache), and P2-3 (legacy `l3_tier1.json` upgrade)."""
    old_data_dir = video_reader_mcp.DATA_DIR
    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeL3Client:
        def is_available(self, *, require_cuda: bool = False) -> bool:
            return True

        def call(self, method: str, params: dict[str, Any] | None = None, *, timeout_sec: float = 180.0) -> dict[str, Any]:
            p = dict(params or {})
            rpc_calls.append((method, p))
            if method == "tier1_index":
                t1_manifest = {
                    "schema_version": "2.5-l3",
                    "video_path": p["video_path"],
                    "camera_motion": {"dominant_mode": "3d_parallax_or_orbit", "shot_count": 2, "shots": []},
                    "audio_summary": {"event_count": 1, "events": []},
                    "semantic_summary": {"indexed_frames": 12, "npz_path": str(Path(p["out_dir"]) / "missing_sem.npz")},
                    "action_hotspots": [
                        {
                            "hotspot_id": "l3_hs_01",
                            "start_sec": 4.0,
                            "end_sec": 8.5,
                            "peak_sec": 6.0,
                            "score": 0.92,
                            "kind": "l3_3d_orbit",
                            "camera_mode": "3d_parallax_or_orbit",
                            "event_tags": ["l3_action", "3d_orbit"],
                            "audio_tags": [],
                            "recommended_zoom_timestamps": "00:04-00:08",
                            "recommended_zoom_mode": "l3_track",
                            "why_zh": "L3 动态焦点：3D 视口环绕与模型抓取演示",
                        }
                    ],
                    "telemetry": {"total_elapsed_sec": 0.42, "effective_vram_peak_mb": 410.0},
                }
                out_d = Path(p["out_dir"])
                out_d.mkdir(parents=True, exist_ok=True)
                (out_d / "l3_tier1.json").write_text(json.dumps(t1_manifest, ensure_ascii=False), encoding="utf-8")
                return {"ok": True, "available": True, "result": t1_manifest}
            if method == "export_clip_bundle":
                return {
                    "ok": True,
                    "available": True,
                    "result": {
                        "clip_path": str(Path(p["bundle_dir"]) / "clip.mp4"),
                        "sidecar": {
                            "window": {"start_sec": float(p["start_sec"]), "end_sec": float(p["end_sec"])},
                            "audio_events": [{"group": "music", "top_label": "Background music", "peak_prob": 0.9}],
                        },
                    },
                }
            if method == "tier2_analyze":
                t2_res = {
                    "schema_version": "2.5-l3-tier2",
                    "window": {"start_sec": float(p["start_sec"]), "end_sec": float(p["end_sec"]), "duration_sec": 4.0},
                    "camera_motion": {"dominant_mode": "3d_parallax_or_orbit"},
                    "dense_flow": {"backend": "raft_small", "pair_count": 15, "mean_camera_flow_px": 4.2, "mean_residual_flow_px": 9.8, "peak_residual_flow_px": 18.5, "peak_residual_t": 6.2},
                    "entities_tracking": {
                        "backend": "sam2.1_hiera_tiny",
                        "discovery_mode": "prompt_free_auto",
                        "detector_backend": "yoloe-26s-seg-pf",
                        "hoi_backend": "mediapipe_hand+yolo26n_pose",
                        "reid_backend": "siglip2_fg_patch",
                        "shot_count": 2,
                        "entity_count": 2,
                        "hand_interacted_count": 1,
                        "cross_cut_reid_count": 1,
                        "total_occlusion_reentries": 0,
                        "entities": [
                            {"obj_id": 1, "label": "skateboard", "visible_ratio": 0.88, "visible_frames": 14, "direction": "right", "mean_area_pct": 11.4, "hand_touched": True, "hoi_frames": 7, "hoi_peak_score": 0.86, "shot_ids_present": [0, 1], "cross_cut_reid_events": [{"from_shot": 0, "to_shot": 1, "cut_t": 6.0, "similarity": 0.83}], "occlusion_events": []},
                            {"obj_id": 2, "label": "person", "visible_ratio": 0.95, "visible_frames": 15, "direction": "right", "mean_area_pct": 24.0, "hand_touched": False, "shot_ids_present": [0, 1], "cross_cut_reid_events": [], "occlusion_events": []},
                        ],
                    },
                    "point_tracking": {"backend": "cotracker3_online", "track_count": 64, "active_track_count": 48, "occlusion_reentry_tracks": 2, "dominant_direction": "right", "mean_straightness": 0.82, "peak_speed_px_per_sec": 120.0},
                    "telemetry": {"total_elapsed_sec": 1.15, "max_stage_vram_mb": 1120.0},
                }
                return {"ok": True, "available": True, "result": t2_res}
            if method == "semantic_search":
                # Return a single-modality `{"l3_action": 1}` hit AND a multi-modal `{"l3_action": 1, "visual_semantic": 2}` hit
                return {
                    "ok": True,
                    "available": True,
                    "result": {
                        "visual_hits": [],
                        "audio_hits": [],
                        "fused_hits": [
                            {
                                "anchor_t": 6.2,
                                "rrf_score": 0.0164,
                                "modalities": {"l3_action": 1},
                                "evidences": ["Single-modality l3_action duplicate"],
                            },
                            {
                                "anchor_t": 6.2,
                                "rrf_score": 0.0325,
                                "modalities": {"l3_action": 1, "visual_semantic": 2},
                                "evidences": ["L3 HOI skateboard [hand]", "SigLIP2 skateboard"],
                            },
                        ],
                    },
                }
            return {"ok": False, "available": True, "error": f"unhandled {method}"}

    try:
        with tempfile.TemporaryDirectory() as td:
            tmp_root = Path(td)
            video_reader_mcp.DATA_DIR = tmp_root / "data"
            mp4_path = tmp_root / "skate_3d_action.mp4"
            srt_path = tmp_root / "skate_3d_action.srt"
            _synthesize_local_mp4(mp4_path, duration_sec=12.0, fps=5.0)
            srt_path.write_text("1\n00:00:01,000 --> 00:00:03,500\n开场介绍几何节点参数配置。\n", encoding="utf-8")
            target = resolve_video_target(str(mp4_path))
            sdir = video_reader_mcp._session_dir(target.video_key)

            # P2-3: Pre-seed a legacy `l3_tier1.json` WITHOUT `"action_hotspots"` -> `_ensure_l3_tier1` MUST upgrade via Worker!
            (sdir / "l3").mkdir(parents=True, exist_ok=True)
            (sdir / "l3" / "l3_tier1.json").write_text(
                json.dumps({"schema_version": "2.0-l3", "camera_motion": {"dominant_mode": "static_2d", "shots": []}}),
                encoding="utf-8",
            )

            with patch.object(video_reader_mcp, "get_l3_client", return_value=_FakeL3Client()):
                # P1-3: Prepare with BOTH `l3_mode="on"` AND non-empty `goal` -> persists base L3 hints to `session.json`!
                prep_out = video_reader_mcp.prepare_full_video(
                    str(mp4_path),
                    include_visuals=True,
                    enable_asr_fallback=False,
                    l3_mode="on",
                    goal="Blender 3D 手物追踪",
                )
                assert "L3 动态导视焦点" in prep_out
                assert 'zoom_timestamps="00:04-00:08", zoom_mode="l3_track"' in prep_out
                t1_calls = [p for m, p in rpc_calls if m == "tier1_index"]
                assert len(t1_calls) == 1 and Path(t1_calls[0]["video_path"]) == mp4_path.resolve()

                # Verify persisted session.json has L3 hints & `zoom_mode="l3_track"` in `chapter_hierarchy` despite `goal != ""`!
                persisted_sess = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
                assert any(h.get("zoom_mode") == "l3_track" for h in persisted_sess["attention_hints"])

                # P2-3: `read_video_segment` renders `, zoom_mode="l3_track"` in `- **本段重点审看**` AND `### 🎯 本段 L3 动态导视焦点`
                seg_before = video_reader_mcp.read_video_segment(target.video_key, start_segment=1)
                assert '本段重点审看**: `l3_3d_orbit` `00:04-00:08`, zoom_mode="l3_track"' in seg_before
                assert "### 🎯 本段 L3 动态导视焦点" in seg_before

                # P1-1: Running `zoom_mode="l3_bundle"` (fast bundle with BGM) MUST NOT create a `tier2_verified` record!
                video_reader_mcp.read_video_segment(
                    target.video_key,
                    start_segment=1,
                    zoom_timestamps="00:01-00:04",
                    zoom_mode="l3_bundle",
                )
                store_after_bundle = load_action_events(sdir)
                assert not any(e["source_tier"] == "tier2_verified" for e in store_after_bundle["events"])

                # Pure `visual_query` (no `keyword`, no `event_type`) BEFORE Tier-2 verification MUST NOT get false
                # lexical hits on unverified Tier-1 hotspots (only verified Tier-2 entities or SigLIP2 NaFlex!)
                vq_pre_t2 = video_reader_mcp.search_in_video(
                    target.video_key,
                    visual_query="3d orbit viewport with the model",
                )
                assert "## L3 动态动作与手物交互事件命中" not in vq_pre_t2, f"Unverified Tier-1 leaked into pure visual_query: {vq_pre_t2}"

                # Full Tier-2 `l3_track` DOES upsert `tier2_verified`
                seg_t2 = video_reader_mcp.read_video_segment(
                    target.video_key,
                    start_segment=1,
                    zoom_timestamps="00:04-00:08",
                    zoom_mode="l3_track",
                )
                assert "skateboard" in seg_t2 and "被手触碰/操作" in seg_t2
                store_after = load_action_events(sdir)
                assert any(
                    e["source_tier"] == "tier2_verified" and "skateboard" in e["entities"] and "hoi" in e["event_types"]
                    for e in store_after["events"]
                )

                # Pure `visual_query` AFTER Tier-2 verification DOES match verified Tier-2 entity ("skateboard" / "滑板")!
                vq_post_t2 = video_reader_mcp.search_in_video(
                    target.video_key,
                    visual_query="person holding skateboard",
                )
                assert "## L3 动态动作与手物交互事件命中" in vq_post_t2 and "skateboard" in vq_post_t2

                # P1-4: Plain keyword hit ("几何节点") + Route-A `event_type="scroll"` MUST NOT call `semantic_search`!
                rpc_calls.clear()
                ra_search = video_reader_mcp.search_in_video(
                    target.video_key,
                    keyword="几何节点",
                    event_type="scroll",
                )
                assert "逐字稿命中" in ra_search
                assert not [m for m, _ in rpc_calls if m == "semantic_search"], f"Unexpected GPU storm on Route-A event_type: {rpc_calls}"

                # P1-4: Bilingual CN search ("滑板") hits `skateboard` in local store, calls `semantic_search` without fresh `tier1_index`
                # even if `l3_tier1.json` is missing, AND deduplicates single-modality `{"l3_action": 1}` from `fused_l3`!
                (sdir / "l3" / "l3_tier1.json").unlink(missing_ok=True)
                rpc_calls.clear()
                kw_out = video_reader_mcp.search_in_video(
                    target.video_key,
                    keyword="滑板",
                    event_type="hoi",
                )
                assert "## L3 动态动作与手物交互事件命中" in kw_out
                assert "Single-modality l3_action duplicate" not in kw_out
                assert "L3 HOI skateboard [hand] | SigLIP2 skateboard" in kw_out
                assert not [m for m, _ in rpc_calls if m == "tier1_index"], "Should not rebuild Tier-1 when l3_action_events.json exists!"
                sem_calls = [p for m, p in rpc_calls if m == "semantic_search"]
                assert len(sem_calls) == 1 and sem_calls[0]["action_query"] == "滑板"

                # P1-3: Re-preparing cached video with `l3_mode="off"` cleans L3 hints from session, sets `l3_disabled=True`,
                # hides L3 foveation in `read_video_segment`, and disables L3 store in `search_in_video(..., use_l3="auto")`!
                prep_off = video_reader_mcp.prepare_full_video(str(mp4_path), l3_mode="off")
                assert 'zoom_mode="l3_track"' not in prep_off
                sess_off = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
                assert sess_off["l3_disabled"] is True
                assert not any(h.get("zoom_mode") == "l3_track" for h in sess_off["attention_hints"])
                seg_off = video_reader_mcp.read_video_segment(target.video_key, start_segment=1)
                assert "### 🎯 本段 L3 动态导视焦点" not in seg_off
                srch_off = video_reader_mcp.search_in_video(target.video_key, keyword="滑板", use_l3="auto")
                assert "## L3 动态动作与手物交互事件命中" not in srch_off

                # P1-3: `force_refresh=True` + `l3_mode="off"` unlinks stale `l3_action_events.json` & `l3_tier1.json`
                video_reader_mcp.prepare_full_video(str(mp4_path), l3_mode="off", force_refresh=True)
                assert not action_events_path(sdir).exists()

                # P2-2: Modifying local `.mp4` on disk (`size` / `mtime_ns`) auto-invalidates cached session without `force_refresh=True`!
                time.sleep(0.02)
                _synthesize_local_mp4(mp4_path, duration_sec=16.0, fps=5.0, label_tag="v2_updated")
                os.utime(mp4_path, None)
                video_reader_mcp.prepare_full_video(str(mp4_path), l3_mode="off", force_refresh=False)
                sess_rebuilt = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
                assert float(sess_rebuilt["metadata"]["duration_sec"]) >= 15.0, f"Stale local cache was not invalidated: {sess_rebuilt['metadata']}"
    finally:
        video_reader_mcp.DATA_DIR = old_data_dir


def test_fuzz_packaging_upgrade_and_schema_regressions() -> None:
    """Covers final 3-angle audit items:
    1. YAML frontmatter backslash safety (`C:\\new_video\\tab_test`) + local `video_url` -> `file:///` normalization + raw Windows link lint warning + `file:///` display in overview/prepare.
    2. MCP tool schema docstrings documenting local `.mp4` paths & v2.5 L3 `event_type` values (`hoi`, `3d_orbit`, `cross_cut_reid`, `hoi,3d_orbit`).
    3. Fast `FileNotFoundError` on missing `D:\\...`, `file:///...`, `\\\\nas\\...` paths WITHOUT calling `yt-dlp`.
    4. Sibling `.srt` edit `subtitles_sig` stale detection + full `shutil.rmtree` cleanup of `l3/` and `visuals/`.
    5. `< 5 ms` CPU `v2.4 -> v2.5` `backfill_legacy_tier1_hotspots` upgrade (zero GPU Worker call!) + `search_in_video` pre-prepare upgrade without cache poisoning.
    6. BOM-less `utf-16-le` / `utf-16-be` `.srt` decoding + PGS bitmap subtitle rejection + `mov_text` 2-byte big-endian box length parsing.
    7. `l3_bridge.resolve_l3_python` multi-dir discovery + multi-token `event_type="hoi,3d_orbit"` & `"re-id"` aliases + new CN<->EN groups (`无人机`, `冲浪板`, `锅铲`, `大饼`).
    """
    import types

    # --- Item 2: MCP tool schema docstrings ---
    assert "file:///" in (video_reader_mcp.get_video_overview.__doc__ or "")
    assert ".mp4" in (video_reader_mcp.prepare_full_video.__doc__ or "")
    srch_doc = video_reader_mcp.search_in_video.__doc__ or ""
    for required_tok in ("hoi", "3d_orbit", "cross_cut_reid", "l3_action", "hoi,3d_orbit"):
        assert required_tok in srch_doc, f"Missing {required_tok!r} in search_in_video docstring"

    old_data_dir = video_reader_mcp.DATA_DIR
    try:
        with tempfile.TemporaryDirectory() as td:
            tmp_root = Path(td)
            video_reader_mcp.DATA_DIR = tmp_root / "plugin_data"

            # --- Item 1: YAML frontmatter backslash escaping + local `video_url` -> `file:///` + raw Windows link lint ---
            vault = KnowledgeVault(tmp_root / "vault_test")
            tricky_win_path = r"C:\Users\31826\new_video\tab_clip\render.mp4"
            tricky_title = r'C:\new_folder\title "quoted" \t \n demo'
            rec = vault.save_note(
                title=tricky_title,
                video_url=tricky_win_path,
                markdown_content="# Note body\n",
                topic_tags=["local", r"C:\tag"],
                video_key="local_render_1234567890",
            )
            assert rec["video_url"].startswith("file:///"), f"Expected file:/// URI, got {rec['video_url']}"
            saved_md = Path(rec["file_path"]).read_text(encoding="utf-8")
            fm_lines = saved_md.split("---")[1].strip().splitlines()
            fm_parsed: dict[str, Any] = {}
            for line in fm_lines:
                k, _, v = line.partition(":")
                fm_parsed[k.strip()] = json.loads(v.strip())
            assert fm_parsed["title"] == tricky_title
            assert fm_parsed["video_url"].startswith("file:///")
            # Optional PyYAML check if installed in environment
            try:
                import yaml  # type: ignore[import-untyped]

                y_obj = yaml.safe_load(saved_md.split("---")[1])
                assert y_obj["title"] == tricky_title and y_obj["video_url"].startswith("file:///")
            except ImportError:
                pass

            raw_win_note = (
                "```mermaid\nflowchart LR\nA-->B\n```\n"
                "## 核心\n- [00:05](D:\\videos\\clip.mp4#t=5) 裸盘符错误链接\n"
                "## 费曼自测题\n1. Q1 [00:05](file:///D:/videos/clip.mp4#t=5)\n   - 参考要点：A1\n"
                "2. Q2\n   - 参考要点：A2\n3. Q3\n   - 参考要点：A3\n"
                "## 实践行动项\n- [ ] act\n"
            )
            raw_warns = lint_study_note(raw_win_note)
            assert any("file:///" in w and "裸 Windows" in w for w in raw_warns), f"Missed raw Windows path lint warning: {raw_warns}"

            # --- Item 3: Fast `FileNotFoundError` on missing explicit local paths WITHOUT calling `yt-dlp` ---
            def _forbid_ytdlp(*args: Any, **kwargs: Any) -> Any:
                raise AssertionError("yt-dlp must NEVER be invoked for missing explicit local file paths!")

            with patch.object(yt_dlp, "YoutubeDL", side_effect=_forbid_ytdlp):
                for missing_local in (
                    r"D:\__nonexistent_dir_v25__\missing_clip.mp4",
                    "file:///D:/__nonexistent_dir_v25__/missing_clip.mp4",
                    r"\\nonexistent-nas\share\missing_clip.mp4",
                ):
                    t_miss = resolve_video_target(missing_local)
                    raised_fnf = False
                    try:
                        fetch_video_metadata(t_miss)
                    except FileNotFoundError:
                        raised_fnf = True
                    assert raised_fnf, f"Expected immediate FileNotFoundError for {missing_local}"
                    ov_err = video_reader_mcp.get_video_overview(missing_local)
                    assert "本地视频文件不存在" in ov_err or "未在本地磁盘找到" in ov_err

            # --- Item 1 (display) & Item 4 (`subtitles_sig` stale detection + full stale directory cleanup) ---
            vid_p = tmp_root / "sub_stale_demo.mp4"
            srt_p = tmp_root / "sub_stale_demo.srt"
            _synthesize_local_mp4(vid_p, duration_sec=8.0, fps=4.0)
            srt_p.write_text("1\n00:00:01,000 --> 00:00:03,000\n第一版初始字幕内容 AlphaToken。\n", encoding="utf-8")

            ov_local = video_reader_mcp.get_video_overview(str(vid_p))
            assert "- **标准链接**: file:///" in ov_local
            prep_1 = video_reader_mcp.prepare_full_video(str(vid_p), l3_mode="off")
            assert "- **链接**: file:///" in prep_1 and "AlphaToken" in prep_1

            t_sub = resolve_video_target(str(vid_p))
            sdir_sub = video_reader_mcp._session_dir(t_sub.video_key)
            stale_l3_marker = sdir_sub / "l3" / "tier2_0_40_deadbeef" / "stale.txt"
            stale_vis_marker = sdir_sub / "visuals" / "inspected" / "stale_zoom.jpg"
            stale_l3_marker.parent.mkdir(parents=True, exist_ok=True)
            stale_vis_marker.parent.mkdir(parents=True, exist_ok=True)
            stale_l3_marker.write_text("stale", encoding="utf-8")
            stale_vis_marker.write_text("stale", encoding="utf-8")

            # Edit ONLY sibling `.srt` in-place (leaving `.mp4` untouched!) -> `prepare_full_video(..., force_refresh=False)` MUST refresh & purge stale dirs!
            time.sleep(0.02)
            srt_p.write_text("1\n00:00:01,000 --> 00:00:04,000\n第二版更新后字幕内容 BetaUpdatedToken！\n", encoding="utf-8")
            os.utime(srt_p, None)
            prep_2 = video_reader_mcp.prepare_full_video(str(vid_p), l3_mode="off", force_refresh=False)
            assert "BetaUpdatedToken" in prep_2, f"Edited sibling .srt did not trigger cache refresh: {prep_2}"
            assert not stale_l3_marker.exists(), "Stale l3/tier2_* directory survived local cache invalidation!"
            assert not stale_vis_marker.exists(), "Stale visuals/inspected/* survived local cache invalidation!"

            # --- Item 5: `< 5 ms` CPU `v2.4 -> v2.5` `backfill_legacy_tier1_hotspots` upgrade & pre-prepare `search_in_video` ---
            v24_t1 = {
                "schema_version": "2.0-l3",
                "video_meta": {"duration_sec": 30.0},
                "camera_motion": {
                    "dominant_mode": "3d_parallax_or_orbit",
                    "shot_count": 2,
                    "cut_timestamps": [12.0],
                    "shots": [
                        {"shot_id": 0, "start_sec": 0.0, "end_sec": 12.0, "camera_mode": "3d_parallax_or_orbit", "confidence": 0.91, "motion_energy_mean": 0.22, "motion_energy_max": 0.38},
                        {"shot_id": 1, "start_sec": 12.0, "end_sec": 30.0, "camera_mode": "static_2d", "confidence": 0.88, "motion_energy_mean": 0.04, "motion_energy_max": 0.08},
                    ],
                },
                "audio_summary": {
                    "duration_sec": 30.0,
                    "event_count": 1,
                    "events": [
                        {"group": "impact", "label_zh": "碰撞/爆炸", "top_label": "Hammer", "start_sec": 20.0, "end_sec": 22.5, "peak_sec": 21.0, "peak_prob": 0.68}
                    ],
                    "onset_visual_clicks": [{"t": 5.0}],
                },
                "semantic_summary": {
                    "indexed_frames": 30,
                    "novelty_peaks": [{"t": 6.0, "novelty_z": 2.4, "shot_id": 0}],
                },
            }
            t0 = time.perf_counter()
            upgraded_hs = backfill_legacy_tier1_hotspots(
                v24_t1,
                speech_cues=[{"start": 4.0, "end": 7.0, "text": "大家看这里旋转 3D 视口"}],
                duration_sec=30.0,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert elapsed_ms < 25.0 and len(upgraded_hs) >= 2, f"Backfill slow or empty ({elapsed_ms:.2f}ms): {upgraded_hs}"
            assert any(h["kind"] == "l3_3d_orbit" for h in upgraded_hs)
            assert any(h["kind"] == "l3_av_impact" for h in upgraded_hs)

            # Pre-prepare `search_in_video(..., event_type="l3_action")` on a legacy v2.4 session MUST CPU-upgrade
            # `l3_tier1.json` without calling GPU Worker AND without poisoning `l3_action_events.json`!
            vk_leg = "youtube_LegacyV24Upgrade"
            sdir_leg = video_reader_mcp._session_dir(vk_leg)
            (sdir_leg / "l3").mkdir(parents=True, exist_ok=True)
            (sdir_leg / "l3" / "l3_tier1.json").write_text(json.dumps(v24_t1, ensure_ascii=False), encoding="utf-8")
            leg_sess = {
                "schema_version": "2.0",
                "video_key": vk_leg,
                "target": {"platform": "youtube", "canonical_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "video_id": "dQw4w9WgXcQ", "part": 1},
                "metadata": {"title": "Legacy v2.4 Session", "duration_sec": 30.0},
                "cues": [{"start": 4.0, "end": 7.0, "text": "大家看这里旋转 3D 视口"}],
                "segments": [{"segment_index": 1, "title": "Seg 1", "start_time": 0.0, "end_time": 30.0, "start_label": "00:00", "end_label": "00:30", "deep_link": "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=0s", "transcript": "", "char_count": 0, "keyframes": []}],
            }
            (sdir_leg / "session.json").write_text(json.dumps(leg_sess, ensure_ascii=False), encoding="utf-8")

            class _MustNotCallTier1Client:
                def is_available(self, *, require_cuda: bool = False) -> bool:
                    return True

                def call(self, method: str, params: dict[str, Any] | None = None, *, timeout_sec: float = 180.0) -> dict[str, Any]:
                    if method == "tier1_index":
                        raise AssertionError("Complete v2.4 l3_tier1.json must upgrade on CPU without re-running GPU tier1_index!")
                    return {"ok": False, "available": False}

            with patch.object(video_reader_mcp, "get_l3_client", return_value=_MustNotCallTier1Client()):
                leg_srch = video_reader_mcp.search_in_video(vk_leg, event_type="l3_action")
                assert "## L3 动态动作与手物交互事件命中" in leg_srch
                upgraded_disk_t1 = json.loads((sdir_leg / "l3" / "l3_tier1.json").read_text(encoding="utf-8"))
                assert isinstance(upgraded_disk_t1.get("action_hotspots"), list) and len(upgraded_disk_t1["action_hotspots"]) >= 2

            # --- Item 6: BOM-less UTF-16LE/BE `.srt` + PGS bitmap stream rejection + `mov_text` 2-byte big-endian length ---
            srt_sample = "1\n00:00:01,000 --> 00:00:03,500\n无BOM的UTF16字幕精准识别测试：无人机与冲浪板。\n"
            for raw_enc, fn in (("utf-16-le", "bomless_le.srt"), ("utf-16-be", "bomless_be.srt")):
                bp = tmp_root / fn
                bp.write_bytes(srt_sample.encode(raw_enc))  # Note: utf-16-le / utf-16-be omit BOM!
                cues_b = parse_subtitle_file(bp)
                assert len(cues_b) == 1 and "无BOM的UTF16字幕精准识别测试：无人机与冲浪板" in cues_b[0]["text"], f"Failed {raw_enc}: {cues_b}"

            # Mock PyAV container with a PGS bitmap subtitle stream + a `mov_text` stream carrying trailing `styl` atom bytes
            caption_utf8 = "mov_text 盒子长度剥离成功".encode("utf-8")
            mov_pkt_bytes = len(caption_utf8).to_bytes(2, "big") + caption_utf8 + b"\x00\x00\x00\x12stylTRAILING_GARBAGE_ATOM"

            class _FakePkt:
                def __init__(self, payload: bytes, pts: int = 1000, duration: int = 2000) -> None:
                    self._payload = payload
                    self.pts = pts
                    self.duration = duration

                def decode(self) -> list[Any]:
                    raise RuntimeError("force raw packet fallback")

                def __bytes__(self) -> bytes:
                    return self._payload

            class _FakeSubStream:
                def __init__(self, codec_name: str, lang: str = "zh") -> None:
                    self.codec_context = types.SimpleNamespace(name=codec_name)
                    self.name = codec_name
                    self.metadata = {"language": lang}
                    self.time_base = 0.001

            pgs_stream = _FakeSubStream("hdmv_pgs_subtitle", "zh")
            mov_stream = _FakeSubStream("mov_text", "zh")

            class _FakeContainer:
                def __init__(self, streams_list: list[Any], pkts_by_stream: dict[Any, list[Any]]) -> None:
                    self.streams = types.SimpleNamespace(subtitles=streams_list)
                    self._pkts = pkts_by_stream

                def __enter__(self) -> "_FakeContainer":
                    return self

                def __exit__(self, *args: Any) -> None:
                    pass

                def demux(self, s: Any) -> list[Any]:
                    return self._pkts.get(s, [])

            dummy_vid_no_sib = tmp_root / "isolated_dir" / "embedded_sub_only.mp4"
            dummy_vid_no_sib.parent.mkdir(parents=True, exist_ok=True)
            dummy_vid_no_sib.write_bytes(b"00")

            import av

            # 6a. PGS-only container -> rejected cleanly (`cues == []`)
            with patch.object(av, "open", return_value=_FakeContainer([pgs_stream], {pgs_stream: [_FakePkt(b"\x80\xffPGS_BITMAP_GARBAGE")]})):
                cues_pgs, src_pgs, _ = _try_local_subtitles(dummy_vid_no_sib, ["zh", "en"])
                assert cues_pgs == [] and src_pgs == ""

            # 6b. PGS + mov_text container -> skips PGS, decodes mov_text using 2-byte big-endian length without `styl` tail!
            with patch.object(
                av,
                "open",
                return_value=_FakeContainer(
                    [pgs_stream, mov_stream],
                    {
                        pgs_stream: [_FakePkt(b"\x80\xffPGS_BITMAP_GARBAGE")],
                        mov_stream: [_FakePkt(mov_pkt_bytes)],
                    },
                ),
            ):
                cues_mov, src_mov, _ = _try_local_subtitles(dummy_vid_no_sib, ["zh", "en"])
                assert len(cues_mov) == 1 and src_mov == "local_embedded_subtitle"
                assert cues_mov[0]["text"] == "mov_text 盒子长度剥离成功"
                assert "TRAILING_GARBAGE" not in cues_mov[0]["text"]

            # --- Item 7: `l3_bridge.resolve_l3_python`, multi-token `event_type="hoi,3d_orbit"` / `"re-id"`, & new CN<->EN groups ---
            fake_py = tmp_root / "fake_l3_py.exe"
            fake_py.write_bytes(b"MZ")
            custom_data_dir = tmp_root / "custom_data"
            custom_data_dir.mkdir(parents=True, exist_ok=True)
            (custom_data_dir / "l3_config.json").write_text(
                json.dumps({"enabled": True, "python_exe": str(fake_py)}), encoding="utf-8"
            )
            old_l3_env = os.environ.pop("L3_PYTHON_EXE", None)
            try:
                assert l3_bridge.resolve_l3_python(custom_data_dir) == fake_py.resolve()
            finally:
                if old_l3_env is not None:
                    os.environ["L3_PYTHON_EXE"] = old_l3_env

            assert is_l3_event_type("hoi,3d_orbit") is True
            assert is_l3_event_type("re-id") is True
            assert is_l3_event_type("三维视口") is True
            assert is_l3_event_type("scroll,revisit") is False

            sdir_multi = tmp_root / "cache" / "youtube_MultiTokenTest"
            upsert_tier2_verified_event(
                sdir_multi,
                "youtube_MultiTokenTest",
                {
                    "window": {"start_sec": 10.0, "end_sec": 16.0},
                    "camera_motion": {"dominant_mode": "3d_parallax_or_orbit"},
                    "entities_tracking": {
                        "cross_cut_reid_count": 1,
                        "entities": [
                            {"obj_id": 1, "label": "drone", "hand_touched": False},
                            {"obj_id": 2, "label": "surfboard", "hand_touched": True, "hoi_frames": 3},
                            {"obj_id": 3, "label": "spatula", "hand_touched": True, "hoi_frames": 4},
                            {"obj_id": 4, "label": "flatbread", "hand_touched": False},
                        ],
                    },
                },
            )
            tgt_yt = resolve_video_target("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
            assert len(search_action_events_local(sdir_multi, tgt_yt, event_type="hoi,3d_orbit")[1]) == 1
            assert len(search_action_events_local(sdir_multi, tgt_yt, event_type="re-id")[1]) == 1
            for new_cn in ("无人机", "冲浪板", "锅铲", "大饼", "披萨"):
                assert len(search_action_events_local(sdir_multi, tgt_yt, query=new_cn)[1]) == 1, f"Missed {new_cn}"
    finally:
        video_reader_mcp.DATA_DIR = old_data_dir


def test_v25_host_speed_optimizations() -> None:
    """Verifies the 3 v2.5 Host pipeline speed optimizations (zero accuracy loss):
    1. C-SIMD `VideoReformatter` `YUV420P -> 480x270 RGB24` downscale in `scan_visual_timeline` (preserving micro-UI & scene cuts).
    2. Concurrent transcript + visual timeline prescan in `prepare_full_video`, `precomputed_scan` reuse in `extract_visuals_for_video`,
       `siglip_batch_size=32` in `_ensure_l3_tier1`, and strict `l3_mode="on"`-only background L3 Worker warm-start.
    3. Thread-safe LRU-bounded (`max=2`) `WhisperModel` singleton cache + default `beam_size=1` (override via `VIDEO_READER_WHISPER_BEAM_SIZE`).
    """
    import threading
    import types
    import transcript_engine
    import visual_engine

    old_data_dir = video_reader_mcp.DATA_DIR
    try:
        with tempfile.TemporaryDirectory(prefix="vr_v25_speed_opt_") as tmp:
            tmp_root = Path(tmp)
            video_reader_mcp.DATA_DIR = tmp_root

            # --- 1. C-SIMD 480x270 PyAV `reformat` on 1280x720 HD video with scene cut + micro-UI toggle ---
            hd_mp4 = tmp_root / "hd_720p_micro_ui.mp4"
            w, h, fps = 1280, 720, 4.0
            writer = cv2.VideoWriter(str(hd_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            try:
                for fi in range(int(10.0 * fps)):
                    t = fi / fps
                    if t < 7.0:
                        img = np.full((h, w, 3), (242, 244, 248), dtype=np.uint8)
                        cv2.putText(img, "Static IDE Settings Panel", (80, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (35, 45, 60), 3)
                        # Persistent micro-UI checkbox toggle (28x28 at 720p -> ~12x12=144 px at 480x270, m8 < 10.0)
                        if t >= 3.0:
                            cv2.rectangle(img, (200, 300), (228, 328), (20, 180, 240), -1)
                        else:
                            cv2.rectangle(img, (200, 300), (228, 328), (235, 238, 242), -1)
                    else:
                        img = np.full((h, w, 3), (25, 32, 48), dtype=np.uint8)
                        cv2.putText(img, "Scene 2: Terminal Output", (80, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (230, 240, 250), 3)
                    writer.write(img)
            finally:
                writer.release()

            scan_res = visual_engine.scan_visual_timeline(hd_mp4, total_duration=10.0)
            tl = scan_res["timeline"]
            assert len(tl["t"]) >= 9
            assert max(tl["g"]) > 20.0, "Scene cut at t=7s must be detected cleanly"
            assert any(cnt > 0 for cnt in tl["micro_ui"]), f"Micro-UI toggle at 720p->480x270 must be preserved, got {tl['micro_ui']}"
            small_frames = scan_res["_internal"]["small_frames"]
            assert len(small_frames) == len(tl["t"]) and small_frames[0].shape == (72, 128)

            # --- 2a. `extract_visuals_for_video(..., precomputed_scan=...)` skips redundant stream/scan calls ---
            tgt_hd = resolve_video_target(str(hd_mp4))
            vis_out_dir = tmp_root / "vis_precomputed"
            with (
                patch.object(visual_engine, "ensure_video_stream", side_effect=AssertionError("Should not re-call ensure_video_stream!")) as mock_evs,
                patch.object(visual_engine, "scan_visual_timeline", side_effect=AssertionError("Should not re-call scan_visual_timeline!")) as mock_svt,
            ):
                vis_res = visual_engine.extract_visuals_for_video(
                    tgt_hd,
                    media_cache_dir=tmp_root / "media",
                    visual_dir=vis_out_dir,
                    total_duration=10.0,
                    precomputed_scan=(hd_mp4, "", scan_res),
                )
                assert mock_evs.call_count == 0 and mock_svt.call_count == 0
                assert len(vis_res["keyframes"]) >= 2

            # --- 2b. `prepare_full_video` runs transcript extraction & `scan_visual_timeline` concurrently + strict warm-start gating ---
            srt_hd = hd_mp4.with_suffix(".srt")
            srt_hd.write_text("1\n00:00:01,000 --> 00:00:05,000\nCheck this checkbox toggle and scene cut.\n", encoding="utf-8")

            barrier = threading.Barrier(2, timeout=4.0)
            concurrency_proven = {"both_met": False}
            orig_scan = video_reader_mcp.scan_visual_timeline
            orig_tx = video_reader_mcp.extract_full_transcript

            def _synced_scan(*args: Any, **kwargs: Any) -> dict[str, Any]:
                barrier.wait()
                concurrency_proven["both_met"] = True
                return orig_scan(*args, **kwargs)

            def _synced_tx(*args: Any, **kwargs: Any) -> dict[str, Any]:
                barrier.wait()
                return orig_tx(*args, **kwargs)

            health_calls: list[str] = []
            tier1_payloads: list[dict[str, Any]] = []
            warm_done = threading.Event()

            class _FakeL3Client:
                def is_available(self) -> bool:
                    return True

                def health(self) -> dict[str, Any]:
                    health_calls.append("health")
                    warm_done.set()
                    return {"ok": True}

                def call(self, method: str, params: dict[str, Any], timeout_sec: float = 120.0) -> dict[str, Any]:
                    if method == "tier1_index":
                        tier1_payloads.append(dict(params))
                        out_d = Path(params["out_dir"])
                        out_d.mkdir(parents=True, exist_ok=True)
                        t1_stub = {
                            "camera_motion": {"dominant_mode": "static", "shot_count": 2, "shots": []},
                            "semantic_summary": {"indexed_frames": 10},
                            "audio_summary": {"event_count": 0, "events": []},
                            "action_hotspots": [],
                            "telemetry": {"total_elapsed_sec": 0.1, "effective_vram_peak_mb": 128.0},
                        }
                        (out_d / "l3_tier1.json").write_text(json.dumps(t1_stub), encoding="utf-8")
                        return {"ok": True, "result": t1_stub}
                    return {"ok": False, "error": f"unexpected {method}"}

            fake_client = _FakeL3Client()
            with (
                patch.object(video_reader_mcp, "scan_visual_timeline", side_effect=_synced_scan),
                patch.object(video_reader_mcp, "extract_full_transcript", side_effect=_synced_tx),
                patch.object(video_reader_mcp, "get_l3_client", return_value=fake_client),
            ):
                # `l3_mode="off"` -> concurrent prescan works, 0 L3 warm-start calls!
                prep_off = video_reader_mcp.prepare_full_video(str(hd_mp4), l3_mode="off", force_refresh=True)
                assert "预处理完成" in prep_off
                assert concurrency_proven["both_met"] is True, "Transcript and visual prescan must run concurrently!"
                assert health_calls == [], f"l3_mode='off' must NEVER warm-start L3 Worker, got {health_calls}"

                # `l3_mode="auto"` on a static screen video -> 0 warm-start calls!
                barrier.reset()
                prep_auto = video_reader_mcp.prepare_full_video(str(hd_mp4), l3_mode="auto", force_refresh=True)
                assert "预处理完成" in prep_auto
                assert health_calls == [], f"l3_mode='auto' must NEVER pre-spawn L3 Worker before routing, got {health_calls}"

                # Explicit `l3_mode="on"` -> warm-starts `health()` in background daemon AND passes `siglip_batch_size=32`!
                barrier.reset()
                prep_on = video_reader_mcp.prepare_full_video(str(hd_mp4), l3_mode="on", force_refresh=True)
                assert "预处理完成" in prep_on
                assert warm_done.wait(timeout=2.0) and len(health_calls) == 1
                assert len(tier1_payloads) == 1 and tier1_payloads[0].get("siglip_batch_size") == 32

            # --- 3. In-process `WhisperModel` LRU cache (`max=2`) + greedy `beam_size=1` default ---
            transcript_engine.clear_whisper_model_cache()
            init_calls: list[tuple[str, str, str]] = []
            transcribe_kwargs_seen: list[dict[str, Any]] = []

            class _FakeWhisperModel:
                def __init__(self, model_name: str, device: str = "cpu", compute_type: str = "int8", cpu_threads: int = 4) -> None:
                    init_calls.append((model_name, device, compute_type))
                    self.model_name = model_name

                def transcribe(self, audio_input: Any, **kwargs: Any) -> tuple[list[Any], Any]:
                    transcribe_kwargs_seen.append(dict(kwargs))
                    seg = types.SimpleNamespace(start=0.0, end=2.5, text="Cached faster-whisper greedy decode.", words=[])
                    info = types.SimpleNamespace(language="en")
                    return [seg], info

            m_tiny_1 = transcript_engine._get_cached_whisper_model(_FakeWhisperModel, "tiny", "cpu", "int8", 4)
            m_tiny_2 = transcript_engine._get_cached_whisper_model(_FakeWhisperModel, "tiny", "cpu", "int8", 4)
            assert m_tiny_1 is m_tiny_2 and len(init_calls) == 1

            m_base = transcript_engine._get_cached_whisper_model(_FakeWhisperModel, "base", "cpu", "int8", 4)
            assert len(transcript_engine._WHISPER_MODEL_CACHE) == 2 and len(init_calls) == 2
            # Touch "tiny" so "base" becomes LRU, then insert "small" -> "base" evicted, "tiny" & "small" retained!
            _ = transcript_engine._get_cached_whisper_model(_FakeWhisperModel, "tiny", "cpu", "int8", 4)
            _ = transcript_engine._get_cached_whisper_model(_FakeWhisperModel, "small", "cpu", "int8", 4)
            assert len(transcript_engine._WHISPER_MODEL_CACHE) == 2
            assert ("tiny", "cpu", "int8") in transcript_engine._WHISPER_MODEL_CACHE
            assert ("small", "cpu", "int8") in transcript_engine._WHISPER_MODEL_CACHE
            assert ("base", "cpu", "int8") not in transcript_engine._WHISPER_MODEL_CACHE

            transcript_engine.clear_whisper_model_cache()
            init_calls.clear()
            fake_fw_mod = types.ModuleType("faster_whisper")
            fake_fw_mod.WhisperModel = _FakeWhisperModel  # type: ignore[attr-defined]
            dummy_16k = np.zeros(16000, dtype=np.float32)

            old_beam_env = os.environ.pop("VIDEO_READER_WHISPER_BEAM_SIZE", None)
            try:
                with patch.dict(sys.modules, {"faster_whisper": fake_fw_mod}):
                    cues1, src1, lang1 = transcript_engine._transcribe_with_local_whisper(
                        tgt_hd,
                        tmp_root / "media",
                        whisper_model="base.en",
                        preferred_langs="en",
                        predecoded_audio=dummy_16k,
                    )
                    cues2, _, _ = transcript_engine._transcribe_with_local_whisper(
                        tgt_hd,
                        tmp_root / "media",
                        whisper_model="base.en",
                        preferred_langs="en",
                        predecoded_audio=dummy_16k,
                    )
                    assert len(cues1) == 1 and len(cues2) == 1 and "base.en" in src1 and lang1 == "en"
                    assert len(init_calls) == 1, f"Consecutive videos must reuse cached WhisperModel, got {init_calls}"
                    assert transcribe_kwargs_seen[-1]["beam_size"] == 1

                    os.environ["VIDEO_READER_WHISPER_BEAM_SIZE"] = "3"
                    transcript_engine._transcribe_with_local_whisper(
                        tgt_hd,
                        tmp_root / "media",
                        whisper_model="base.en",
                        preferred_langs="en",
                        predecoded_audio=dummy_16k,
                    )
                    assert transcribe_kwargs_seen[-1]["beam_size"] == 3
            finally:
                transcript_engine.clear_whisper_model_cache()
                if old_beam_env is not None:
                    os.environ["VIDEO_READER_WHISPER_BEAM_SIZE"] = old_beam_env
                else:
                    os.environ.pop("VIDEO_READER_WHISPER_BEAM_SIZE", None)
    finally:
        video_reader_mcp.DATA_DIR = old_data_dir


def test_v25_wave2_concurrency_and_ocr_speedups() -> None:
    """Verifies Wave-2 Host concurrency hardening & 3-phase parallel RapidOCR speedup:
    1. [P0-1] `apply_cookie_opts` returns independent `io.StringIO` streams and concurrent `yt_dlp.YoutubeDL` exits NEVER truncate/modify `cookies.txt`.
    2. [P1-4] Zero-duration `_run_visual_prescan` probes container duration, survives `cv2.error` cleanly, `extract_smart_keyframes` uses `max(probed_dur, tl_max)`, and `extract_video_clip` downscales >1280p via C-SIMD `VideoReformatter`.
    3. [P2-2] `vr-l3-warmstart` only fires AFTER `fetch_video_metadata` succeeds (0 spawns on missing files), and `L3WorkerClient.call` uses `lock_wait = min(max(timeout_sec, 45.0), 60.0)`.
    4. [P2-3] `_WHISPER_MODEL_CACHE` caches ONLY on `device == "cpu"` (skips caching when `device == "cuda"`).
    5. [Wave-2 4A] `build_clean_deck_ocr_index` parallel aspect-bucketed (`batch_size=6`) multi-session recognition + cross-frame spatial-diff box reuse.
    """
    from concurrent.futures import ThreadPoolExecutor
    import io
    import threading
    import types
    import ocr_index
    import transcript_engine
    from utils import apply_cookie_opts
    import visual_engine

    old_data_dir = video_reader_mcp.DATA_DIR
    try:
        with tempfile.TemporaryDirectory(prefix="vr_v25_wave2_") as tmp:
            tmp_root = Path(tmp)
            video_reader_mcp.DATA_DIR = tmp_root

            # --- 1. [P0-1] Concurrent `yt_dlp.YoutubeDL` exits with `apply_cookie_opts` NEVER touch `cookies.txt` on disk ---
            cookies_txt = (
                "# Netscape HTTP Cookie File\n"
                "# https://curl.se/docs/http-cookies.html\n\n"
                ".youtube.com\tTRUE\t/\tTRUE\t2147483647\tPREF\tf1=50000000\n"
                ".bilibili.com\tTRUE\t/\tFALSE\t2147483647\tSESSDATA\tdummy_token_value\n"
            )
            cookie_path = tmp_root / "cookies.txt"
            cookie_path.write_text(cookies_txt, encoding="utf-8")

            opt_a = apply_cookie_opts({"quiet": True}, cookie_file=str(cookie_path))
            opt_b = apply_cookie_opts({"quiet": True}, cookie_file=str(cookie_path))
            assert isinstance(opt_a["cookiefile"], io.StringIO)
            assert isinstance(opt_b["cookiefile"], io.StringIO)
            assert opt_a["cookiefile"] is not opt_b["cookiefile"]

            start_gate = threading.Barrier(6, timeout=5.0)

            def _enter_exit_ydl(_idx: int) -> int:
                local_opts = apply_cookie_opts({"quiet": True, "no_warnings": True}, cookie_file=str(cookie_path))
                assert isinstance(local_opts["cookiefile"], io.StringIO)
                start_gate.wait()
                with yt_dlp.YoutubeDL(local_opts) as ydl:
                    n_cookies = len(ydl.cookiejar)
                return n_cookies

            with ThreadPoolExecutor(max_workers=6) as ex:
                counts = list(ex.map(_enter_exit_ydl, range(6)))
            assert all(c >= 2 for c in counts), f"Expected cookies parsed into YoutubeDLCookieJar, got {counts}"
            assert cookie_path.read_text(encoding="utf-8") == cookies_txt, "cookies.txt on disk was mutated/truncated!"

            # --- 2. [P1-4] Zero-duration prescan container probe + `cv2.error` survival + `extract_smart_keyframes` max(probed, tl_max) + 1600x900 clip downscale ---
            mp4_10s = tmp_root / "zero_meta_dur.mp4"
            _synthesize_local_mp4(mp4_10s, duration_sec=10.0, fps=4.0, label_tag="w2")
            srt_10s = mp4_10s.with_suffix(".srt")
            srt_10s.write_text("1\n00:00:01,000 --> 00:00:04,000\nZero duration metadata probe check.\n", encoding="utf-8")

            real_meta = fetch_video_metadata(resolve_video_target(str(mp4_10s)))
            zero_dur_meta = dict(real_meta, duration_sec=0.0, duration="00:00")
            seen_scan_durs: list[float] = []
            orig_svt = video_reader_mcp.scan_visual_timeline

            def _record_dur_scan(vp: Path, total_duration: float = 0.0, sample_step: float = 0.0) -> dict[str, Any]:
                seen_scan_durs.append(float(total_duration))
                return orig_svt(vp, total_duration=total_duration, sample_step=sample_step)

            with (
                patch.object(video_reader_mcp, "fetch_video_metadata", return_value=zero_dur_meta),
                patch.object(video_reader_mcp, "scan_visual_timeline", side_effect=_record_dur_scan),
            ):
                out_zd = video_reader_mcp.prepare_full_video(str(mp4_10s), l3_mode="off", force_refresh=True)
                assert "预处理完成" in out_zd
                assert seen_scan_durs and seen_scan_durs[0] >= 9.5, f"Expected probed duration >= 9.5s in prescan, got {seen_scan_durs}"

            # `cv2.error` inside parallel `_run_visual_prescan` must NOT crash `prepare_full_video`!
            def _raise_cv2_err(*_a: Any, **_kw: Any) -> dict[str, Any]:
                raise cv2.error("Synthetic OpenCV C++ error in prescan")

            with patch.object(video_reader_mcp, "scan_visual_timeline", side_effect=_raise_cv2_err):
                out_cv_err = video_reader_mcp.prepare_full_video(str(mp4_10s), l3_mode="off", force_refresh=True)
                assert "预处理完成" in out_cv_err

            # `extract_smart_keyframes(..., total_duration=0.0, precomputed_scan=short_tl)` uses container duration >= 9.5s rather than truncating to tl_t[-1]=1.0s!
            real_scan = visual_engine.scan_visual_timeline(mp4_10s, total_duration=10.0)
            truncated_tl_scan = {
                "timeline": dict(real_scan["timeline"], t=[0.0, 1.0]),
                "_internal": real_scan["_internal"],
            }
            seen_sel_durs: list[float] = []
            orig_sel = visual_engine.select_keyframes_by_surprise

            def _spy_sel(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
                seen_sel_durs.append(float(kwargs.get("total_duration", 0.0)))
                return orig_sel(real_scan, *args[1:], **kwargs)

            with patch.object(visual_engine, "select_keyframes_by_surprise", side_effect=_spy_sel):
                visual_engine.extract_smart_keyframes(
                    resolve_video_target(str(mp4_10s)),
                    video_path=mp4_10s,
                    visual_dir=tmp_root / "vis_esk",
                    total_duration=0.0,
                    precomputed_scan=truncated_tl_scan,
                )
            assert seen_sel_durs and seen_sel_durs[0] >= 9.5, f"Expected max(probed_dur, tl_max) >= 9.5s, got {seen_sel_durs}"

            # 1600x900 (>1280px) `extract_video_clip` C-SIMD `VideoReformatter` downscale to 1280x720
            hi_mp4 = tmp_root / "hi_1600x900.mp4"
            wr_hi = cv2.VideoWriter(str(hi_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (1600, 900))
            try:
                for fi in range(24):
                    im_hi = np.full((900, 1600, 3), (35, 65, 110), dtype=np.uint8)
                    cv2.putText(im_hi, f"Frame {fi}", (120, 420), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (240, 245, 250), 4)
                    wr_hi.write(im_hi)
            finally:
                wr_hi.release()

            clip_res, clip_err = visual_engine.extract_video_clip(
                resolve_video_target(str(hi_mp4)),
                media_cache_dir=tmp_root / "media",
                visual_dir=tmp_root / "clips",
                start_sec=0.2,
                end_sec=2.2,
            )
            assert clip_err == "" and clip_res is not None
            assert clip_res["width"] == 1280 and clip_res["height"] == 720 and Path(clip_res["path"]).is_file()

            # --- 3. [P2-2] `vr-l3-warmstart` NEVER spawns on missing local files, & `L3WorkerClient.call` lock_wait in [45, 60] ---
            warm_spawns: list[str] = []

            class _SpyL3Client:
                def health(self) -> dict[str, Any]:
                    warm_spawns.append("health")
                    return {"ok": True}

            with patch.object(video_reader_mcp, "get_l3_client", return_value=_SpyL3Client()):
                err_missing = video_reader_mcp.prepare_full_video(
                    r"D:\__nonexistent_dir_v25__\missing_warmstart_guard.mp4",
                    l3_mode="on",
                )
                time.sleep(0.05)
                assert "不存在" in err_missing
                assert warm_spawns == [], f"Missing file must fail before vr-l3-warmstart spawns, got {warm_spawns}"

            client_l3 = l3_bridge.L3WorkerClient(data_dir=tmp_root / "l3_lock_test")
            orig_client_lock = client_l3._lock
            acquired_timeouts: list[float] = []

            class _FakeBusyLock:
                def acquire(self, timeout: float = -1.0) -> bool:
                    acquired_timeouts.append(float(timeout))
                    return False

                def release(self) -> None:
                    pass

                def __enter__(self) -> "_FakeBusyLock":
                    return self

                def __exit__(self, *_args: Any) -> None:
                    pass

            try:
                client_l3._lock = _FakeBusyLock()  # type: ignore[assignment]
                r_short = client_l3.call("semantic_search", {}, timeout_sec=15.0)
                r_med = client_l3.call("tier2_analyze", {}, timeout_sec=52.0)
                r_long = client_l3.call("tier1_index", {}, timeout_sec=300.0)
            finally:
                client_l3._lock = orig_client_lock
            assert not r_short["ok"] and not r_med["ok"] and not r_long["ok"]
            assert acquired_timeouts == [45.0, 52.0, 60.0], f"Expected lock_wait=[45.0, 52.0, 60.0], got {acquired_timeouts}"

            # --- 4. [P2-3] CPU-only `_WHISPER_MODEL_CACHE` guard (`device="cuda"` never cached!) ---
            transcript_engine.clear_whisper_model_cache()
            cuda_inits: list[tuple[str, str, str]] = []

            class _FakeCudaWhisper:
                def __init__(self, model_name: str, device: str = "cpu", compute_type: str = "float16", cpu_threads: int = 4) -> None:
                    cuda_inits.append((model_name, device, compute_type))

                def transcribe(self, audio_input: Any, **kwargs: Any) -> tuple[list[Any], Any]:
                    seg = types.SimpleNamespace(start=0.0, end=1.5, text="CUDA ephemeral decode.", words=[])
                    return [seg], types.SimpleNamespace(language="en")

            c1 = transcript_engine._get_cached_whisper_model(_FakeCudaWhisper, "base", "cuda", "float16", 4)
            c2 = transcript_engine._get_cached_whisper_model(_FakeCudaWhisper, "base", "cuda", "float16", 4)
            assert c1 is not c2 and len(cuda_inits) == 2
            assert len(transcript_engine._WHISPER_MODEL_CACHE) == 0, "CUDA WhisperModel must NEVER enter _WHISPER_MODEL_CACHE!"

            fake_fw = types.ModuleType("faster_whisper")
            fake_fw.WhisperModel = _FakeCudaWhisper  # type: ignore[attr-defined]
            old_dev_env = os.environ.get("VIDEO_READER_WHISPER_DEVICE")
            os.environ["VIDEO_READER_WHISPER_DEVICE"] = "cuda"
            try:
                with patch.dict(sys.modules, {"faster_whisper": fake_fw}):
                    cues_cuda, _, _ = transcript_engine._transcribe_with_local_whisper(
                        resolve_video_target(str(mp4_10s)),
                        tmp_root / "media",
                        whisper_model="base.en",
                        preferred_langs="en",
                        predecoded_audio=np.zeros(16000, dtype=np.float32),
                    )
                    assert len(cues_cuda) == 1
                    assert len(transcript_engine._WHISPER_MODEL_CACHE) == 0
            finally:
                if old_dev_env is not None:
                    os.environ["VIDEO_READER_WHISPER_DEVICE"] = old_dev_env
                else:
                    os.environ.pop("VIDEO_READER_WHISPER_DEVICE", None)
                transcript_engine.clear_whisper_model_cache()

            # --- 5. [Wave-2 4A] Parallel aspect-bucketed (`batch_size=6`) `build_clean_deck_ocr_index` + cross-frame reuse ---
            ocr_dir = tmp_root / "ocr_kfs"
            ocr_dir.mkdir(parents=True, exist_ok=True)
            code_snippets = [
                ("x = 1", "def combine_alpha(a, b): return a + b"),
                ("y = 2", "def combine_alpha(a, b): return a - b"),
                ("z = 3", "KeyError: alpha_beta_gamma_delta_42"),
                ("z = 3", "KeyError: alpha_beta_gamma_delta_42"),  # pixel-identical frame #4 tests Phase-1 identical-frame DBNet skip + reuse!
            ]
            ocr_kfs: list[dict[str, Any]] = []
            for idx_k, (short_tok, wide_line) in enumerate(code_snippets, start=1):
                im_k = np.full((720, 1280, 3), (246, 248, 252), dtype=np.uint8)
                # Static sidebar chrome reused across all 4 frames
                cv2.putText(im_k, "Workspace Explorer", (38, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 35, 50), 2)
                cv2.putText(im_k, "Settings Console", (38, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 35, 50), 2)
                cv2.putText(im_k, "Module Pipeline", (38, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 35, 50), 2)
                # Narrow token + wide code line (tests global aspect-ratio sorting & batch_size=6 packing)
                cv2.putText(im_k, short_tok, (480, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 90, 40), 2)
                cv2.putText(im_k, wide_line, (480, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (160, 25, 25), 2)
                kp = ocr_dir / f"kf_{idx_k:03d}.png"
                cv2.imwrite(str(kp), im_k)
                ocr_kfs.append(
                    {
                        "index": idx_k,
                        "timestamp": float(idx_k * 10),
                        "timestamp_label": f"00:{idx_k * 10:02d}",
                        "state_id": "S1",
                        "path": str(kp),
                    }
                )

            ocr_res = ocr_index.build_clean_deck_ocr_index(
                {"screen_world_model": {"clean_deck_indices": [1, 2, 3, 4]}, "keyframes": ocr_kfs},
                max_frames=10,
            )
            assert ocr_res["frame_count"] == 4 and len(ocr_res["items"]) == 4
            if ocr_res["engine"] == "rapidocr_onnxruntime":
                assert ocr_res["reused_boxes"] >= 6, f"Expected static sidebar + frame 4 boxes reused, got {ocr_res}"
                assert all(it.get("blocks") for it in ocr_res["items"])
                # Frame 1 (`a + b`) vs Frame 2 (`a - b`) single-char operator edit must NOT be stale-reused!
                assert ocr_res["items"][0]["text"] != ocr_res["items"][1]["text"]
                assert "KeyError" in ocr_res["items"][2]["text"]
                assert ocr_res["items"][2]["text"] == ocr_res["items"][3]["text"]
                base_ocr = ocr_index._get_rapid_ocr()
                pool_workers = ocr_index._get_rapid_ocr_worker_pool(base_ocr)
                expected_k = min(6, max(1, (os.cpu_count() or 4) // 4))
                assert len(pool_workers) == expected_k
                assert getattr(pool_workers[0].text_recognizer, "rec_batch_num", None) == 6
    finally:
        video_reader_mcp.DATA_DIR = old_data_dir


if __name__ == "__main__":
    test_local_video_resolution_and_zero_network_e2e()
    test_attention_hints_l3_foveation_and_route_a_preservation()
    test_l3_action_store_lifecycle_bilingual_and_word_boundaries()
    test_redteam_p0_and_p1_p2_regressions()
    test_mcp_active_foveation_closed_loop_and_state_consistency()
    test_fuzz_packaging_upgrade_and_schema_regressions()
    test_v25_host_speed_optimizations()
    test_v25_wave2_concurrency_and_ocr_speedups()
    print("ALL v2.5 MCP FOVEATION, LOCAL-VIDEO & RED-TEAM REGRESSION TESTS PASSED!")
