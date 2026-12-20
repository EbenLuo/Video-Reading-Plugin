"""Deterministic verification suite for Route A — Phase A1:
1. On-demand 1080p HTTP-Range direct seeking (zero full-video download, custom Referer forwarding, Tier-3 local 720p fallback)
2. Full-keyframe OCR coverage (recovers non-clean-deck persistent-IDE historical error frames) + layout bboxes + zoom_region
3. Spatial-diff static-box reuse across consecutive IDE frames (faster rec with zero missed changes)
4. OCR-confusable folding (`l/1`, `O/0`, `rn/m`) & fuzzy typo-tolerant matching

Run:  python tests/test_route_a1.py
"""

from __future__ import annotations

import http.server
import socketserver
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "server"))

import ocr_index  # noqa: E402
import visual_engine as ve  # noqa: E402
from utils import resolve_video_target  # noqa: E402

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _write_test_mp4(path: Path, duration_sec: float = 12.0, fps: float = 4.0, size: tuple[int, int] = (640, 360)) -> None:
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    try:
        total = int(round(duration_sec * fps))
        for i in range(total):
            t = i / fps
            img = np.full((h, w, 3), (25, 30, 40), dtype=np.uint8)
            cv2.rectangle(img, (20, 20), (w - 20, h - 20), (60, 120, 200), 2)
            cv2.putText(img, f"T={t:05.2f}s  FRAME={i:03d}", (60, h // 2), FONT, 1.1, (240, 245, 250), 2)
            writer.write(img)
    finally:
        writer.release()


def test_a1_ranged_1080p_and_local_720p_fallback() -> None:
    """Tier-2 HTTP-Range extracts exact frames with Referer header & zero full-file write; Tier-3 falls back to local 720p."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        remote_mp4 = tmp_p / "remote_1080p.mp4"
        _write_test_mp4(remote_mp4, duration_sec=16.0, fps=4.0, size=(640, 360))
        file_size = remote_mp4.stat().st_size

        stats = {"requests": 0, "bytes_sent": 0, "referers": set()}

        class RangeHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                stats["requests"] += 1
                if self.headers.get("Referer"):
                    stats["referers"].add(self.headers.get("Referer"))
                rng = self.headers.get("Range")
                start, end, status = 0, file_size - 1, 200
                if rng and rng.startswith("bytes="):
                    a, b = rng[6:].split(",")[0].strip().split("-", 1)
                    start = int(a) if a else 0
                    end = min(int(b), file_size - 1) if b else file_size - 1
                    status = 206
                length = end - start + 1
                self.send_response(status)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(length))
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.end_headers()
                with remote_mp4.open("rb") as f:
                    f.seek(start)
                    rem = length
                    while rem > 0:
                        chunk = f.read(min(32768, rem))
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                            stats["bytes_sent"] += len(chunk)
                        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                            break
                        rem -= len(chunk)

        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), RangeHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()

        try:
            target = resolve_video_target("https://www.bilibili.com/video/BV1a1range01/?p=1")
            media_dir = tmp_p / "media"
            vis_dir = tmp_p / "visuals"
            stream_url = f"http://127.0.0.1:{port}/stream_1080p.mp4"

            with patch.object(
                ve,
                "resolve_direct_video_stream_urls",
                return_value=([stream_url], {"Referer": "https://www.bilibili.com/", "User-Agent": "A1Test/1.0"}, ""),
            ), patch.object(ve, "ensure_video_stream", side_effect=AssertionError("Must NOT download full video!")):
                frames, err = ve.extract_precision_frames(
                    target, media_dir, vis_dir, timestamps=[2.0, 10.0, 14.0]
                )
            assert not err and len(frames) == 3, f"Expected 3 ranged frames, got {len(frames)}, err={err}"
            assert all(f["source_tier"] == "ranged_1080p" for f in frames), frames
            assert "https://www.bilibili.com/" in stats["referers"], f"Referer header missing: {stats}"
            assert not list(media_dir.glob("video_1080p.*")), "Must NOT write full video_1080p.* to disk!"

            # Tier-3 fallback: when remote 1080p fails & local 720p exists, MUST use local_720p without downloading!
            media_dir.mkdir(parents=True, exist_ok=True)
            local_720 = media_dir / "video_720p.mp4"
            _write_test_mp4(local_720, duration_sec=8.0, fps=4.0, size=(640, 360))
            with patch.object(
                ve, "resolve_direct_video_stream_urls", return_value=([], {}, "offline")
            ), patch.object(ve, "ensure_video_stream", side_effect=AssertionError("Must NOT download when local 720p exists!")):
                frames720, err720 = ve.extract_precision_frames(
                    target, media_dir, vis_dir, timestamps=[1.5, 5.0]
                )
            assert not err720 and len(frames720) == 2
            assert all(f["source_tier"] == "local_720p" for f in frames720), frames720
        finally:
            server.shutdown()


def test_a1_ocr_full_keyframe_bbox_reuse_and_fuzzy_search() -> None:
    """OCR indexes non-deck IDE error frames, reuses unchanged static chrome boxes, saves bboxes, and handles typos."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)

        def _make_ide_frame(bottom_right_text: str, fname: str) -> str:
            img = np.full((720, 1280, 3), (245, 247, 250), dtype=np.uint8)
            # Identical static top-left sidebar & header chrome across both frames
            cv2.putText(img, "Workspace Explorer", (40, 110), FONT, 0.9, (25, 35, 50), 2)
            cv2.putText(img, "Settings Console", (40, 190), FONT, 0.9, (25, 35, 50), 2)
            cv2.putText(img, "Module Pipeline", (40, 270), FONT, 0.9, (25, 35, 50), 2)
            # Dynamic bottom-right terminal panel
            cv2.rectangle(img, (680, 440), (1240, 680), (255, 255, 255), -1)
            cv2.rectangle(img, (680, 440), (1240, 680), (40, 70, 120), 2)
            cv2.putText(img, bottom_right_text, (710, 565), FONT, 1.0, (170, 20, 20), 2)
            p = tmp_p / fname
            cv2.imwrite(str(p), img)
            return str(p)

        p1 = _make_ide_frame("KeyError: alpha_beta", "kf_001.jpg")
        p2 = _make_ide_frame("Result: status OK", "kf_002.jpg")

        session = {
            "screen_world_model": {"clean_deck_indices": [2]},  # Only #2 is in clean deck; #1 is earlier IDE error!
            "keyframes": [
                {"index": 1, "timestamp": 12.0, "timestamp_label": "00:12", "state_id": "S1", "path": p1},
                {"index": 2, "timestamp": 45.0, "timestamp_label": "00:45", "state_id": "S1", "path": p2},
            ],
        }
        idx = ocr_index.build_clean_deck_ocr_index(session, max_frames=30)
        assert idx["frame_count"] == 2, f"Expected both keyframes indexed (not just clean deck): {idx}"
        if idx["engine"] == "rapidocr_onnxruntime":
            assert idx["reused_boxes"] >= 1, f"Expected static sidebar boxes reused across frames: {idx}"
            assert all(it.get("blocks") for it in idx["items"]), "Expected normalized OCR blocks persisted"

        target = resolve_video_target("https://www.youtube.com/watch?v=a1ocrtest01")
        hits_err = ocr_index.search_ocr_index(idx, "KeyError alpha_beta", target)
        assert hits_err and "#01" in hits_err[0], f"Failed to rescue non-deck IDE error frame #01: {hits_err}"
        if idx["engine"] == "rapidocr_onnxruntime":
            assert "右下" in hits_err[0] and "zoom_region=" in hits_err[0], f"Expected bbox location + zoom_region: {hits_err[0]}"

    # Deterministic unit check of OCR-confusable folding & fuzzy typo tolerance (engine-independent)
    synth_idx = {
        "engine": "synthetic",
        "items": [
            {
                "index": 5,
                "timestamp": 88.0,
                "timestamp_label": "01:28",
                "state_id": "S3",
                "in_clean_deck": True,
                "path": "kf_005.jpg",
                "text": "bm.verts.se1ect_vert | Model X9OO-A | QuatemoinRotation",
                "blocks": [
                    {"bbox": [0.55, 0.70, 0.90, 0.82], "text": "bm.verts.se1ect_vert", "conf": 0.91},
                    {"bbox": [0.10, 0.15, 0.40, 0.25], "text": "Model X9OO-A", "conf": 0.88},
                ],
            }
        ],
    }
    target = resolve_video_target("https://www.youtube.com/watch?v=a1fuzzy0001")
    h1 = ocr_index.search_ocr_index(synth_idx, "select_vert", target)
    assert h1 and "形近容错" in h1[0] and "右下" in h1[0], f"Confusable folding l/1 failed: {h1}"

    h2 = ocr_index.search_ocr_index(synth_idx, "X900-A", target)
    assert h2 and "形近容错" in h2[0], f"Confusable folding O/0 failed: {h2}"

    h3 = ocr_index.search_ocr_index(synth_idx, "QuaternionRotation", target)
    assert h3 and "模糊容错" in h3[0], f"Fuzzy typo tolerance failed: {h3}"


if __name__ == "__main__":
    test_a1_ranged_1080p_and_local_720p_fallback()
    test_a1_ocr_full_keyframe_bbox_reuse_and_fuzzy_search()
    print("ALL_ROUTE_A1_TESTS_PASSED")
