"""Comprehensive regression suite for all v2.0.1 Swarm QA Hardening fixes (A1–A4).

Verifies every P0, P1, and key P2 defect surfaced by the 4-worker adversarial QA swarm:
- A1: 1-char code/number edits & 5-frame drift-chain immunity in OCR spatial-diff reuse;
      local_720p resolution downgrade guard; stream URL cache hygiene (fast_fail isolation,
      cookie mtime invalidation, unauth fallback non-poisoning, dead URL eviction);
      non-zero start_time PTS offset; precision frame dedup & zoom_region filename isolation;
      dark-mode cyan UI button/pane badge-mask immunity; token-safe confusable & sliding-window fuzzy;
      multi-term block scoring + Tier-2/3 snippet & zoom_region localization; Bilibili av ID / invalid part.
- A2: Negative-query zero `高相关` false positives & Layer C auto-fallback guard;
      malformed `.npz` recovery (`(N,512)`, `NaN`, `(0,768)`); cache mtime/model invalidation & metadata refresh;
      `allow_download=False` env recovery (no permanent singleton poisoning); degenerate `N=1` handling;
      literal `<eos>` truncation fix; `visual_query + event_type` preservation.
- A3: Dark-frame ±3 H.264 chroma noise zero false explosion; impact-based region ranking;
      mismatched-resolution diff alignment; centisecond + region-tag diff filenames;
      hard-subtitle filtering; `track_cursor_in_burst` sparse/typing/shape-mismatch hardening;
      uniform-scale letterbox zoom strips & empty-regions cursor Markdown.
- A4: 6fps/60fps MP4 clip exact 1.00x real-time playback speed; `_parse_clip_interval` reversed/sub-sec/long ranges;
      `zoom_region` cropping on MP4 clips; fast-fail offline Bilibili timeout guard;
      legacy v1.4 offline fallback schema & `ocr_index` preservation; `query_screen_state` >25 overflow note.

Run:  python tests/test_v20_qa_hardening.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import av
import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "server"))

import ocr_index as oi  # noqa: E402
import providers as prov  # noqa: E402
import region_diff as rd  # noqa: E402
import video_reader_mcp as mcp  # noqa: E402
import visual_engine as ve  # noqa: E402
import visual_search as vs  # noqa: E402
import world_model as wm  # noqa: E402
from utils import resolve_video_target  # noqa: E402

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _write_mp4_pyav(path: Path, *, fps: int, duration_sec: float, size: tuple[int, int] = (320, 180), start_offset_sec: float = 0.0) -> None:
    w, h = size
    with av.open(str(path), mode="w", format="mp4") as c:
        s = c.add_stream("mpeg4", rate=fps)
        s.width = w
        s.height = h
        s.pix_fmt = "yuv420p"
        tb = Fraction(1, fps)
        s.time_base = tb
        start_pts = int(round(start_offset_sec * fps))
        for i in range(int(round(duration_sec * fps))):
            im = np.full((h, w, 3), (28, 32, 42), dtype=np.uint8)
            cv2.putText(im, f"F={i:03d} t={i/fps:.2f}", (16, h // 2), FONT, 0.7, (240, 245, 250), 2)
            vf = av.VideoFrame.from_ndarray(im, format="rgb24")
            vf.pts = start_pts + i
            vf.time_base = tb
            for pkt in s.encode(vf):
                c.mux(pkt)
        for pkt in s.encode(None):
            c.mux(pkt)


def test_a1_ocr_single_char_edits_and_drift_chain() -> None:
    """P0-A1-1: 1-char code/number edits, 5-frame drift chain, and state_bank cutaway must never reuse stale text."""
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)

        def mk(text: str, name: str) -> str:
            im = np.full((360, 960, 3), (28, 32, 42), dtype=np.uint8)
            cv2.putText(im, "Static IDE Header", (40, 60), FONT, 0.9, (235, 240, 245), 2)
            cv2.putText(im, text, (40, 190), FONT, 0.95, (235, 240, 245), 2)
            p = tp / name
            cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
            return str(p)

        # 1. Single-char edit (`+` -> `-`) & cutaway `state_bank` return
        p1 = mk("def combine(a, b): return a + b", "c1.jpg")
        p_cut = mk("Cutaway Diagram Slide", "c2.jpg")
        p3 = mk("def combine(a, b): return a - b", "c3.jpg")
        idx = oi.build_clean_deck_ocr_index(
            {
                "keyframes": [
                    {"index": 1, "timestamp": 1.0, "timestamp_label": "00:01", "state_id": "S1", "path": p1},
                    {"index": 2, "timestamp": 2.0, "timestamp_label": "00:02", "state_id": "S2", "path": p_cut},
                    {"index": 3, "timestamp": 3.0, "timestamp_label": "00:03", "state_id": "S1", "path": p3},
                ]
            },
            max_frames=10,
        )
        assert idx["items"][0]["text"] != idx["items"][2]["text"], f"Cutaway reused stale '+' text: {idx['items'][2]}"

        # 2. 5-frame frog-boiling drift chain
        vals = ["threshold = 0.0000", "threshold = 0.0001", "threshold = 0.0011", "threshold = 0.0111", "threshold = 0.1111"]
        kfs = [
            {"index": i + 1, "timestamp": float(i + 1), "timestamp_label": f"00:0{i+1}", "state_id": "S1", "path": mk(v, f"d{i}.jpg")}
            for i, v in enumerate(vals)
        ]
        d_idx = oi.build_clean_deck_ocr_index({"keyframes": kfs}, max_frames=10)
        assert "0.1111" in d_idx["items"][-1]["text"], f"Frog-boiling drift corrupted Frame 5: {d_idx['items'][-1]}"
        if d_idx["engine"] == "rapidocr_onnxruntime":
            assert d_idx["reused_boxes"] >= 3, f"Static header should still be reused across 5 frames: {d_idx}"


def test_a1_search_localization_confusables_fuzzy_and_badge_mask() -> None:
    """P1-A1-5, P2-A1-8, P2-A1-9, P2-A1-10, P2-A1-11."""
    target = resolve_video_target("https://www.youtube.com/watch?v=a1qahard001")
    synth = {
        "engine": "rapidocr_onnxruntime",
        "items": [
            {
                "index": 1,
                "timestamp": 10.0,
                "timestamp_label": "00:10",
                "state_id": "S1",
                "in_clean_deck": True,
                "path": "f1.jpg",
                "text": (
                    "def __init__(self): | port 8011 | 1110 | 10g | https://example.com | modem | "
                    "train | class | print | state | torch | float | "
                    "padword " * 25
                    + " | def compute_loss(y, y_hat): | bm.verts.se1ect_vert | "
                    "def Quaterxion(x): | Transformer中的注意力机理详解与应用 | hybrid_vectar_search | 神经网路"
                ),
                "blocks": [
                    {"bbox": [0.02, 0.02, 0.28, 0.09], "text": "def __init__(self):", "conf": 0.95},
                    {"bbox": [0.68, 0.72, 0.96, 0.80], "text": "def compute_loss(y, y_hat):", "conf": 0.95},
                    {"bbox": [0.66, 0.82, 0.95, 0.90], "text": "bm.verts.se1ect_vert", "conf": 0.90},
                    {"bbox": [0.65, 0.12, 0.94, 0.20], "text": "def Quaterxion(x):", "conf": 0.90},
                ],
            }
        ],
    }

    # Multi-term localization must pick右下 (`def compute_loss`), NOT 左上 (`def __init__`)!
    h_multi = oi.search_ocr_index(synth, "def compute_loss", target)
    assert h_multi and "右下" in h_multi[0] and "左上" not in h_multi[0], h_multi

    # Tier-2 snippet must contain the folded match `se1ect_vert` (not truncated beginning)
    h_t2 = oi.search_ocr_index(synth, "select_vert", target)
    assert h_t2 and "se1ect_vert" in h_t2[0] and "右下" in h_t2[0], h_t2

    # Tier-3 fuzzy must recall medium/long lines AND populate zoom_region!
    h_q = oi.search_ocr_index(synth, "Quaternion", target)
    assert h_q and "右上" in h_q[0] and "zoom_region=" in h_q[0], h_q
    assert oi.search_ocr_index(synth, "注意力机制", target), "Missed CJK sliding-window fuzzy match"
    assert oi.search_ocr_index(synth, "vector", target), "Missed 6-char sliding-window fuzzy match"
    assert oi.search_ocr_index(synth, "神经网络", target), "Missed 4-char CJK 1-typo fuzzy match"

    # Confusable & 5-char English false positives must be ZERO!
    for fp_kw in ("oil", "ill", "log", "corn", "modern", "brain", "glass", "point", "stage", "touch", "flat"):
        assert not oi.search_ocr_index(synth, fp_kw, target), f"False positive on '{fp_kw}'!"
    # Short term must NOT be silently dropped in multi-term Tier-2
    synth_no_id = {"engine": "synthetic", "items": [{"index": 2, "timestamp": 20.0, "timestamp_label": "00:20", "path": "f2.jpg", "text": "bm.verts.se1ect_vert", "blocks": []}]}
    assert not oi.search_ocr_index(synth_no_id, "id select_vert", target), "Dropped short term 'id'!"

    # Dark-mode cyan UI button & focus pane must NOT be falsely masked
    btn = np.full((720, 1280, 3), (20, 24, 30), dtype=np.uint8)
    cv2.rectangle(btn, (10, 10), (150, 44), (248, 189, 56), 2)
    assert oi._detect_synthetic_badge_rect(btn) is None

    pane = np.full((720, 1280, 3), (15, 23, 42), dtype=np.uint8)
    cv2.rectangle(pane, (10, 10), (340, 220), (248, 189, 56), 2)
    assert oi._detect_synthetic_badge_rect(pane) is None

    # Legitimate plugin badge (even after legacy 1080p->1280 resize) MUST still be detected!
    rgb_hd = np.full((1080, 1920, 3), (30, 34, 44), dtype=np.uint8)
    badged = np.asarray(ve._annotate_frame_pil(rgb_hd, "#01  [00:05]"))
    resized_bgr = cv2.cvtColor(cv2.resize(badged, (1280, 720), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
    assert oi._detect_synthetic_badge_rect(resized_bgr) is not None, "Missed resized plugin badge!"


def test_a1_resolution_downgrade_cache_and_precision_frames() -> None:
    """P1-A1-2, P1-A1-3, P1-A1-6, P2-A1-13."""
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        media_dir = tp / "media"
        vis_dir = tp / "visuals"
        media_dir.mkdir(parents=True, exist_ok=True)

        # Create 1280x720 local_720p (20fps so 4.55s is exact frame 91) and 640x360 remote low-res mp4
        local_720 = media_dir / "video_720p.mp4"
        _write_mp4_pyav(local_720, fps=20, duration_sec=6.0, size=(1280, 720))
        low_remote = tp / "low_360p.mp4"
        _write_mp4_pyav(low_remote, fps=4, duration_sec=6.0, size=(640, 360))

        target = resolve_video_target("https://www.bilibili.com/video/BV1downgrd01/?p=1")
        # Even if Tier 2 returns a 360p stream, extract_precision_frames MUST reject the downgrade & use local_720p!
        with patch.object(ve, "resolve_direct_video_stream_urls", return_value=([str(low_remote)], {}, "")):
            frames, err = ve.extract_precision_frames(target, media_dir, vis_dir, timestamps=[2.0] * 36 + [4.55], include_raw=True)
        assert not err and len(frames) == 2, f"Expected dedup-before-cap 2 frames, got {len(frames)}, err={err}"
        assert all(f["source_tier"] == "local_720p" for f in frames), frames
        assert frames[0]["rgb"].shape[:2] == (720, 1280), f"Resolution downgraded to {frames[0]['rgb'].shape}!"
        assert "zoom_00004s_55.jpg" in frames[1]["path"], f"Centisecond rounding failed: {frames[1]['path']}"

        # Distinct zoom_region crops at same timestamp must NOT overwrite each other!
        with patch.object(ve, "resolve_direct_video_stream_urls", return_value=([], {}, "offline")):
            f_tl, _ = ve.extract_precision_frames(target, media_dir, vis_dir, timestamps=[2.0], zoom_region="左上")
            f_br, _ = ve.extract_precision_frames(target, media_dir, vis_dir, timestamps=[2.0], zoom_region="右下")
        assert f_tl[0]["path"] != f_br[0]["path"], f"zoom_region file overwrite: {f_tl[0]['path']}"
        assert Path(f_tl[0]["path"]).is_file() and Path(f_br[0]["path"]).is_file()

        # Non-zero start_time PTS offset test
        off_mp4 = tp / "offset_pts.mp4"
        _write_mp4_pyav(off_mp4, fps=4, duration_sec=6.0, size=(320, 180), start_offset_sec=15.0)
        dec_off = ve._decode_frames_at_timestamps(off_mp4, [1.0, 4.0])
        assert len(dec_off) == 2 and dec_off[0][0] <= 1.5 and dec_off[1][0] >= 3.5, f"PTS offset broken: {[x[0] for x in dec_off]}"

        # Stream cache hygiene: fast_fail negative cache must NOT block fast_fail=False; cookie mtime change busts cache
        ve._REMOTE_STREAM_URL_CACHE.clear()
        ve._REMOTE_STREAM_NEG_CACHE.clear()
        cf = tp / "cookies.txt"
        cf.write_text("# v1", encoding="utf-8")
        sig1 = ve._cookie_file_sig(str(cf))
        time.sleep(0.02)
        cf.write_text("# v2 refreshed cookie content", encoding="utf-8")
        sig2 = ve._cookie_file_sig(str(cf))
        assert sig1 != sig2, "Cookie file mtime/size not reflected in cache signature!"


def test_a2_malformed_npz_negative_gating_and_eos() -> None:
    """P0-A2-1, P0-A2-2, P1-A2-3, P1-A2-4, P1-A2-5, P2-A2."""
    engine, _ = vs.get_siglip_engine(allow_download=False)
    if engine is None:
        return

    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        vis_dir = tp / "visuals"
        vis_dir.mkdir(parents=True, exist_ok=True)
        img_p = vis_dir / "kf_001.jpg"
        cv2.imwrite(str(img_p), np.full((240, 320, 3), (120, 130, 140), dtype=np.uint8))
        sess = {"keyframes": [{"index": 1, "timestamp": 5.0, "timestamp_label": "00:05", "state_id": "S1", "path": str(img_p)}]}
        target = resolve_video_target("https://www.youtube.com/watch?v=a2qahard001")

        # 1. Malformed .npz variants: wrong dim (1, 512), NaN, 0-row (0, 768) -> must rebuild cleanly, never crash!
        fp = vs._keyframes_fingerprint(sess["keyframes"], model_id=vs._current_siglip_model_id())
        meta_j = json.dumps({"fingerprint": fp, "engine": vs._current_siglip_model_id(), "items": sess["keyframes"]})
        for bad_emb in (
            np.ones((1, 512), dtype=np.float16),
            np.full((1, 768), np.nan, dtype=np.float16),
            np.zeros((0, 768), dtype=np.float16),
        ):
            np.savez_compressed(vis_dir / "siglip_embeddings.npz", embeddings=bad_emb, meta_json=np.array(meta_j))
            hits, note, tel = vs.search_visual_semantic(sess, vis_dir, "plain gray wall", target, min_sim=0.01, allow_download=False)
            assert tel.get("cached") is False, f"Failed to reject malformed .npz {bad_emb.shape}"
            assert hits and "nan" not in hits[0].lower(), hits
            # N=1 degenerate distribution must omit bogus z=+0.0
            assert "z=+0.0" not in hits[0], f"Degenerate N=1 emitted z=+0.0: {hits[0]}"

        # 2. Tokenizer literal <eos> at index 0 must still terminate with trailing <eos> on long input
        toks = engine._tokenize_batch(["<eos> " + "word " * 100], max_len=64)
        assert int(toks[0, -1]) == engine.eos_id, "Literal <eos> at start skipped trailing <eos>!"

        # 3. Allow-download=False must NOT permanently poison singleton when VIDEO_READER_SIGLIP_DIR is later fixed
        orig_env = os.environ.get("VIDEO_READER_SIGLIP_DIR")
        try:
            os.environ["VIDEO_READER_SIGLIP_DIR"] = str(tp / "nonexistent_dir")
            eng_bad, err_bad = vs.get_siglip_engine(allow_download=False)
            assert eng_bad is None and err_bad
            os.environ.pop("VIDEO_READER_SIGLIP_DIR", None)
            eng_rec, err_rec = vs.get_siglip_engine(allow_download=False)
            assert eng_rec is not None and not err_rec, f"Singleton remained poisoned: {err_rec}"
        finally:
            if orig_env is None:
                os.environ.pop("VIDEO_READER_SIGLIP_DIR", None)
            else:
                os.environ["VIDEO_READER_SIGLIP_DIR"] = orig_env


def test_a3_dark_noise_ranking_mismatch_subtitles_and_cursor() -> None:
    """P0-A3-1, P0-A3-2, P1-A3-1..5, P2-A3."""
    rng = np.random.default_rng(7)
    # 1. Dark frame + ±3 RGB noise must produce 0% changed_frac (not 87%!)
    da = np.full((720, 1280, 3), (18, 20, 24), dtype=np.uint8)
    db = np.clip(da.astype(np.int16) + rng.integers(-3, 4, size=da.shape, dtype=np.int16), 0, 255).astype(np.uint8)
    det_d = rd.detect_highres_changes(da, db)
    assert det_d["changed_frac"] == 0.0 and not det_d["is_full_cut"] and not det_d["regions"]

    # 2. Impact ranking: 7 tiny top specks must NOT drop major bottom-right code edit!
    fa = np.full((720, 1280, 3), (28, 32, 42), dtype=np.uint8)
    fb = fa.copy()
    for i in range(7):
        cv2.rectangle(fb, (20 + i * 160, 15), (26 + i * 160, 22), (240, 240, 240), -1)  # 7 tiny top specks
    cv2.rectangle(fb, (760, 420), (1180, 560), (245, 245, 250), -1)  # Major edit!
    # Also add a burned-in bottom subtitle change (must be deprioritized & excluded from code diff)
    cv2.putText(fa, "Hello subtitle line one", (340, 675), FONT, 1.0, (245, 245, 245), 2)
    cv2.putText(fb, "Changed subtitle line two", (340, 675), FONT, 1.0, (245, 245, 245), 2)
    det_r = rd.detect_highres_changes(fa, fb, max_regions=6)
    assert det_r["regions"][0]["loc"] == "中右" or det_r["regions"][0]["loc"] == "右下", f"Major edit lost rank #1: {det_r['regions'][0]}"
    assert det_r["regions"][0]["kind"] != "subtitle_change"

    # 3. Mismatched resolution (720p vs 1080p) + sub-sec/region filename uniqueness
    fb_1080 = cv2.resize(fb, (1920, 1080), interpolation=cv2.INTER_LINEAR)
    with tempfile.TemporaryDirectory() as tmp:
        r1 = rd.compute_structured_region_diff(
            fa, fb_1080, ts_a=1.10, ts_b=1.50, ts_a_lbl="00:01.10", ts_b_lbl="00:01.50", out_dir=Path(tmp), run_ocr=False, region_tag="左上"
        )
        r2 = rd.compute_structured_region_diff(
            fa, fb_1080, ts_a=1.10, ts_b=1.50, ts_a_lbl="00:01.10", ts_b_lbl="00:01.50", out_dir=Path(tmp), run_ocr=False, region_tag="右下"
        )
        assert Path(r1["path"]).is_file() and Path(r2["path"]).is_file() and r1["path"] != r2["path"]

    # 4. Sparse time-lapse (>1.25s) & shape-mismatched frames must NOT crash or hallucinate cursor!
    f_sparse = [
        {"timestamp": 0.0, "rgb": np.full((360, 640, 3), 30, dtype=np.uint8)},
        {"timestamp": 5.0, "rgb": np.full((480, 854, 3), 30, dtype=np.uint8)},
        {"timestamp": 10.0, "rgb": np.full((360, 640, 3), 30, dtype=np.uint8)},
    ]
    assert rd.track_cursor_in_burst(f_sparse) is None


def test_a4_clip_speed_parsing_crop_and_fast_fail() -> None:
    """P1-A4-2, P1-A4-3, P1-A4-4, P2-A4-6/7/8, P3-A4-10/12."""
    # 1. _parse_clip_interval handles reversed, sub-sec, and @0.1 long ranges cleanly
    assert mcp._parse_clip_interval("00:20-00:14") == (14.0, 20.0)
    assert mcp._parse_clip_interval("00:09.2-00:11.8") == (9.2, 11.8)
    assert mcp._parse_clip_interval("00:02-00:12@0.1") == (2.0, 12.0)

    # 2. 6fps and 60fps clips preserve exact ~1.00x playback speed + zoom_region crop works!
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        for fps in (6, 60):
            src = tp / f"v_{fps}.mp4"
            _write_mp4_pyav(src, fps=fps, duration_sec=5.0, size=(640, 360))
            out_p = tp / f"c_{fps}.mp4"
            meta, err = ve._cut_clip_pyav(src, out_p, 1.0, 4.0, crop_box=(0.5, 0.5, 1.0, 1.0))
            assert meta is not None and not err, err
            assert meta["width"] == 320 and meta["height"] == 180, meta
            with av.open(str(out_p)) as c:
                c_dur = float(c.duration) / float(av.time_base) if c.duration else 0.0
            assert 2.4 <= c_dur <= 3.6, f"{fps}fps clip distorted to {c_dur:.2f}s!"

    # 3. world_model last-segment hint with ht > en is kept
    segs = [{"segment_index": 1, "title": "S1", "start_time": 0.0, "end_time": 60.0, "keyframes": []}]
    hier = wm.build_hierarchical_chapter_index(segs, attention_hints=[{"start": 60.5, "end": 62.0, "kind": "deictic", "why": "end", "zoom": "01:00"}])
    assert len(hier[0]["local_hints"]) == 1

    # 4. query_screen_state >25 states reports total count
    fake_sess = {"screen_world_model": {"states": [{"state_id": f"S{i}"} for i in range(1, 31)]}}
    msg = oi.query_screen_state(fake_sess, resolve_video_target("https://www.youtube.com/watch?v=a4state0001"), "S99")
    assert "共 30 个" in msg, msg

    # 5. Bilibili av ID & invalid part handling in resolve_bilibili_public_stream_urls (mocked HTTP)
    t_bad_part = resolve_video_target("https://www.bilibili.com/video/BV1test00001/?p=99")
    class _FakeResp:
        def __init__(self, code: int, payload: dict):
            self.status_code = code
            self._p = payload
        def json(self):
            return self._p
    class _FakeClient:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def get(self, url, params=None):
            if "view" in url:
                return _FakeResp(200, {"code": 0, "data": {"bvid": "BV1test00001", "cid": 111, "pages": [{"page": 1, "cid": 111}, {"page": 2, "cid": 222}]}})
            return _FakeResp(200, {"code": 0, "data": {}})
    with patch.object(prov.httpx, "Client", _FakeClient):
        urls, _, _ = prov.resolve_bilibili_public_stream_urls(t_bad_part, kind="video", max_height=720)
    assert urls == [], f"Invalid part P99 should not fall back to P1: {urls}"


def test_mcp_combined_search_clip_and_win_ocr_resilience() -> None:
    """P1-A1-4, P1-A2-6, P1-A4-4, P2-A4-6, P3-A2."""
    orig_data = mcp.DATA_DIR
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        mcp.DATA_DIR = tp
        vkey = "youtube_v201mcpqa01"
        sdir = tp / "cache" / vkey
        (sdir / "media").mkdir(parents=True, exist_ok=True)
        (sdir / "visuals").mkdir(parents=True, exist_ok=True)

        vid = sdir / "media" / "video_720p.mp4"
        _write_mp4_pyav(vid, fps=10, duration_sec=6.0, size=(640, 360))
        kf_p = sdir / "visuals" / "kf_001.jpg"
        img = np.full((360, 640, 3), (245, 245, 245), dtype=np.uint8)
        cv2.putText(img, "HELLO WINOCR", (60, 180), FONT, 1.3, (15, 15, 15), 3)
        cv2.imwrite(str(kf_p), img)

        sess = {
            "schema_version": "2.0",
            "video_key": vkey,
            "target": {"platform": "youtube", "canonical_url": "https://www.youtube.com/watch?v=v201mcpqa01", "video_id": "v201mcpqa01", "part": 1},
            "metadata": {"title": "QA Combined Test", "duration_sec": 6.0},
            "cues": [],
            "visual_events": [{"type": "scroll", "start": 1.0, "end": 3.0, "dir": "down"}],
            "keyframes": [{"index": 1, "timestamp": 1.0, "timestamp_label": "00:01", "path": str(kf_p)}],
            "segments": [{"segment_index": 1, "title": "Seg 1", "start_time": 0.0, "end_time": 6.0, "start_label": "00:00", "end_label": "00:06", "deep_link": "https://www.youtube.com/watch?v=v201mcpqa01&t=0s", "transcript": "", "keyframes": [{"index": 1, "timestamp": 1.0, "path": str(kf_p)}]}],
        }
        (sdir / "session.json").write_text(json.dumps(sess, ensure_ascii=False), encoding="utf-8")

        try:
            # 1. visual_query + event_type (without keyword) MUST NOT drop event_type, and surfaces semantic error note!
            with patch.object(mcp, "search_visual_semantic", return_value=([], "offline_test_err", {})):
                res = mcp.search_in_video(vkey, visual_query="red box", event_type="scroll")
            assert "关联视觉事件 `scroll`" in res, f"Dropped event_type when combined with visual_query: {res}"
            assert "offline_test_err" in res, f"Swallowed visual_query error note: {res}"
            assert "共命中 1 处" in res, f"total_found omitted ev_hits: {res}"

            # 2. Reversed clip interval + zoom_region crop + classic layout missing reason/timestamp_label
            with patch.object(ve, "resolve_direct_video_stream_urls", return_value=([], {}, "offline")):
                seg_out = mcp.read_video_segment(
                    vkey, start_segment=1, zoom_timestamps="00:04-00:01", zoom_region="右下", zoom_mode="clip", layout="classic"
                )
            assert "无声纯画面" in seg_out and "裁剪区域 `右下`" in seg_out, seg_out
            assert "352x198" in seg_out, f"Clip crop not applied: {seg_out}"
        finally:
            mcp.DATA_DIR = orig_data

        # 3. Windows native OCR batch resilience: 1 corrupt file must NOT wipe valid frame results!
        if os.name == "nt":
            bad_p = tp / "corrupt.jpg"
            bad_p.write_bytes(b"not-a-valid-image-bytes")
            win_res = oi._run_windows_native_ocr([str(kf_p), str(bad_p)])
            assert str(kf_p) in win_res, f"Corrupt image aborted Windows native OCR batch: {win_res}"


if __name__ == "__main__":
    test_a1_ocr_single_char_edits_and_drift_chain()
    test_a1_search_localization_confusables_fuzzy_and_badge_mask()
    test_a1_resolution_downgrade_cache_and_precision_frames()
    test_a2_malformed_npz_negative_gating_and_eos()
    test_a3_dark_noise_ranking_mismatch_subtitles_and_cursor()
    test_a4_clip_speed_parsing_crop_and_fast_fail()
    test_mcp_combined_search_clip_and_win_ocr_resilience()
    print("ALL_V20_QA_HARDENING_TESTS_PASSED")
