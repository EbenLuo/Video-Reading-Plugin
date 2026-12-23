"""Track B Builder: Event-Logged Realistic Tech-Tutorial Dynamic Arena (4 Screencasts -> 16 Objective Questions).

Zero manual authoring, zero circular self-validation:
Generates 4 realistic 1280x720 H.264/AAC screencasts directly from deterministic ground-truth scripts
(real Python git commit history, real mouse click logs, deliberate audio-visual numeric contradictions,
and progressive whiteboard drawing + long code scroll). Ground-truth answers are exported directly from
the event scripts — completely independent of any plugin code.
"""

from __future__ import annotations

import json
import math
import wave
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_ROOT = Path(r"D:\video-l3-data\eval_dynamic_v2")
TRACK_B_DIR = OUT_ROOT / "track_b"
REPO_BENCH_DIR = Path(__file__).resolve().parent

W, H = 1280, 720
FPS = 10
SR = 16000


def _font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = (
        [r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\cour.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]
        if mono
        else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\msyh.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for c in cands:
        if Path(c).is_file():
            try:
                return ImageFont.truetype(c, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _write_wav(path: Path, samples: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _encode_av_mp4(frames: list[np.ndarray], audio_f32: np.ndarray, out_mp4: Path, fps: int = FPS) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(out_mp4), mode="w", format="mp4", options={"movflags": "faststart"}) as out:
        vs = out.add_stream("libx264", rate=fps)
        vs.codec_context.width = W
        vs.codec_context.height = H
        vs.codec_context.pix_fmt = "yuv420p"
        vs.codec_context.options = {"preset": "fast", "crf": "18"}

        aus = out.add_stream("aac", rate=SR)
        aus.codec_context.layout = "mono"

        for i, rgb in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv420p")
            vf.pts = i
            vf.time_base = Fraction(1, fps)
            for pkt in vs.encode(vf):
                out.mux(pkt)
        for pkt in vs.encode(None):
            out.mux(pkt)

        # Encode mono float audio in 1024-sample chunks
        pcm = np.clip(audio_f32 * 32767.0, -32768, 32767).astype(np.int16)
        chunk_sz = 1024
        pts = 0
        for st in range(0, len(pcm), chunk_sz):
            blk = pcm[st : st + chunk_sz]
            if len(blk) == 0:
                continue
            af = av.AudioFrame.from_ndarray(blk.reshape(1, -1), format="s16", layout="mono")
            af.sample_rate = SR
            af.pts = pts
            af.time_base = Fraction(1, SR)
            pts += len(blk)
            for pkt in aus.encode(af):
                out.mux(pkt)
        for pkt in aus.encode(None):
            out.mux(pkt)


def _draw_cursor(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    poly = [(x, y), (x, y + 24), (x + 7, y + 18), (x + 12, y + 28), (x + 16, y + 26), (x + 11, y + 16), (x + 19, y + 16)]
    draw.polygon(poly, fill=(255, 255, 255), outline=(10, 10, 10))


def _render_ide_frame(
    filename: str,
    code_lines: list[str],
    terminal_lines: list[tuple[str, tuple[int, int, int]]],
    *,
    status_badge: tuple[str, tuple[int, int, int]] | None = None,
    highlight_line: int | None = None,
) -> np.ndarray:
    img = Image.new("RGB", (W, H), (24, 26, 32))
    d = ImageDraw.Draw(img)
    f_ui = _font(18, mono=False)
    f_code = _font(24, mono=True)
    f_term = _font(20, mono=True)

    # Top title bar + left sidebar (realistic static IDE chrome!)
    d.rectangle([0, 0, W, 44], fill=(34, 37, 46))
    d.text((20, 10), f"VS Code  -  {filename}", fill=(220, 226, 236), font=f_ui)
    if status_badge is not None:
        btxt, bcol = status_badge
        d.rectangle([W - 310, 6, W - 16, 38], fill=bcol)
        d.text((W - 294, 10), btxt, fill=(255, 255, 255), font=f_ui)

    # Left Explorer sidebar
    d.rectangle([0, 44, 210, H], fill=(28, 31, 38))
    d.text((16, 62), "EXPLORER", fill=(130, 140, 160), font=_font(15))
    for i, item in enumerate(["src/", f"  {filename}", "  test_metrics.py", "README.md"]):
        col = (240, 244, 250) if filename in item else (155, 164, 180)
        d.text((16, 94 + i * 28), item, fill=col, font=_font(16, mono=True))

    # Code editor area
    d.rectangle([210, 44, W, 485], fill=(20, 22, 28))
    for idx, line in enumerate(code_lines, start=1):
        y = 62 + (idx - 1) * 34
        if y > 455:
            break
        if highlight_line == idx:
            d.rectangle([212, y - 3, W - 4, y + 29], fill=(45, 58, 86))
        d.text((224, y), f"{idx:2d}", fill=(105, 114, 130), font=f_code)
        d.text((272, y), line, fill=(232, 238, 248), font=f_code)

    # Bottom terminal panel
    d.rectangle([210, 485, W, H], fill=(15, 17, 22))
    d.line([(210, 485), (W, 485)], fill=(65, 72, 88), width=2)
    d.text((226, 494), "TERMINAL  (bash)", fill=(150, 165, 185), font=_font(15))
    for i, (tline, tcol) in enumerate(terminal_lines):
        d.text((226, 524 + i * 28), tline, fill=tcol, font=f_term)

    return np.asarray(img)


def _build_b1_code_evolution() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Video B1 (32s): 4-commit Python code evolution with silent mid-edit, transient ZeroDivisionError, and undo."""
    dur = 32
    n_frames = dur * FPS
    v1_code = [
        "learning_rate = 0.05",
        "scale = 10",
        "",
        "def normalize_scores(xs):",
        "    total = sum(xs) * scale",
        "    if total == 0:",
        "        return [0.0 for _ in xs]",
        "    return [round(x / total, 4) for x in xs]",
        "",
        "print(normalize_scores([2, 3, 5]))",
    ]
    v2_bug_code = [
        "learning_rate = 0.01",
        "scale = 0",
        "",
        "def normalize_scores(xs):",
        "    total = sum(xs) * scale",
        "    return [round(x / total, 4) for x in xs]",
        "",
        "print(normalize_scores([2, 3, 5]))",
    ]
    v3_hesitate_code = [
        "learning_rate = 0.01",
        "scale = 5",
        "",
        "def normalize_scores(xs):",
        "    total = sum(xs) * scale",
        "    return [round(x / total, 4) for x in xs]",
        "",
        "print(normalize_scores([2, 3, 5]))",
    ]
    v4_final_code = [
        "learning_rate = 0.02",
        "scale = 10",
        "",
        "def normalize_scores(xs):",
        "    total = sum(xs) * scale",
        "    if total == 0:",
        "        return [0.0 for _ in xs]",
        "    return [round(x / total, 4) for x in xs]",
        "",
        "print(normalize_scores([2, 3, 5]))",
    ]

    frames: list[np.ndarray] = []
    for fi in range(n_frames):
        t = fi / float(FPS)
        if t < 7.0:
            code, term, hl = v1_code, [("$ python calc_metrics.py", (190, 200, 215)), ("[0.02, 0.03, 0.05]", (110, 235, 140))], 1
        elif t < 14.0:
            # Silent mid-video edit!
            code, term, hl = v2_bug_code, [("$ # editing parameters...", (150, 160, 175))], 2
        elif t < 19.5:
            # Transient terminal error!
            code = v2_bug_code
            term = [
                ("$ python calc_metrics.py", (190, 200, 215)),
                ("Traceback (most recent call last):", (245, 105, 105)),
                ('  File "calc_metrics.py", line 6, in normalize_scores', (245, 105, 105)),
                ("ZeroDivisionError: division by zero", (255, 85, 85)),
            ]
            hl = 6
        elif t < 24.0:
            # Hesitation / temporary edit that will be UNDONE!
            code = v3_hesitate_code
            term = [("$ # trying scale = 5 ...", (240, 210, 110))]
            hl = 2
        else:
            # Final fixed code + passing run
            code = v4_final_code
            term = [
                ("$ python calc_metrics.py", (190, 200, 215)),
                ("[0.02, 0.03, 0.05]", (110, 235, 140)),
                ("ALL_TESTS_PASSED (3 passed in 0.04s)", (95, 240, 130)),
            ]
            hl = 1
        frames.append(_render_ide_frame("calc_metrics.py", code, term, highlight_line=hl))

    # Subtle ambient tone so audio track is valid
    t_aud = np.arange(dur * SR, dtype=np.float32) / SR
    audio = 0.01 * np.sin(2.0 * math.pi * 220.0 * t_aud)
    mp4 = TRACK_B_DIR / "B1_code_evolution_debug.mp4"
    _encode_av_mp4(frames, audio, mp4)

    # Deliberately vague transcript that DOES NOT spell out the silent edits or exact error name!
    cues = [
        {"start": 0.0, "end": 6.5, "text": "Let us start with our score normalization helper script."},
        {"start": 7.0, "end": 13.5, "text": "Now I will adjust a couple of parameters here on screen."},
        {"start": 14.0, "end": 19.0, "text": "Oops, when we run the script it crashes in the terminal."},
        {"start": 20.0, "end": 23.8, "text": "Wait, no, let me undo that temporary change."},
        {"start": 24.5, "end": 31.5, "text": "Great, after restoring the safety check everything passes cleanly."},
    ]
    meta = {
        "video_id": "B1_code_evolution_debug",
        "title": "Python Score Normalization Refactor and Debugging Tutorial",
        "video_path": str(mp4.resolve()),
        "duration_sec": float(dur),
        "cues": cues,
        "ground_truth_commits": [
            {"t": 0.0, "learning_rate": "0.05", "scale": "10"},
            {"t": 7.0, "learning_rate": "0.01", "scale": "0"},
            {"t": 20.0, "learning_rate": "0.01", "scale": "5", "reverted": True},
            {"t": 24.0, "learning_rate": "0.02", "scale": "10"},
        ],
        "final_code_gt": "\n".join(v4_final_code),
    }

    qs = [
        {
            "question_id": "B1_Q1",
            "track": "track_b_tech_arena",
            "capability": "code_evolution_git_log",
            "video_id": meta["video_id"],
            "video_path": meta["video_path"],
            "question": "Was `learning_rate` changed mid-video, and what exact ordered sequence of values did it take?",
            "answer_type": "ordered_value_sequence",
            "ground_truth": {"variable": "learning_rate", "sequence": ["0.05", "0.01", "0.02"]},
            "gt_source": "event_script:B1_git_log",
        },
        {
            "question_id": "B1_Q2",
            "track": "track_b_tech_arena",
            "capability": "transient_terminal_error",
            "video_id": meta["video_id"],
            "video_path": meta["video_path"],
            "question": "What exact Python exception appeared briefly in the terminal before the final fix?",
            "answer_type": "exact_token",
            "ground_truth": {"token": "ZeroDivisionError", "window_sec": [14.0, 19.5]},
            "gt_source": "event_script:B1_terminal_log",
        },
        {
            "question_id": "B1_Q3",
            "track": "track_b_tech_arena",
            "capability": "hesitation_undo",
            "video_id": meta["video_id"],
            "video_path": meta["video_path"],
            "question": "Which temporary assignment for `scale` was tried during hesitation and then undone?",
            "answer_type": "reverted_assignment",
            "ground_truth": {"variable": "scale", "reverted_value": "5", "final_value": "10", "window_sec": [20.0, 24.0]},
            "gt_source": "event_script:B1_undo_log",
        },
        {
            "question_id": "B1_Q4",
            "track": "track_b_tech_arena",
            "capability": "final_code_execution",
            "video_id": meta["video_id"],
            "video_path": meta["video_path"],
            "question": "Reconstruct the final `calc_metrics.py` code and verify its output matches `[0.02, 0.03, 0.05]`.",
            "answer_type": "code_execution_match",
            "ground_truth": {"expected_stdout": "[0.02, 0.03, 0.05]", "must_contain": ["learning_rate = 0.02", "scale = 10", "if total == 0"]},
            "gt_source": "event_script:B1_final_commit",
        },
    ]
    return meta, qs


def _build_b2_av_contradiction() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Video B2 (28s): Deliberate speech-vs-screen numeric contradictions, silent OOM counterexample, beep sync, isoluminant LED."""
    dur = 28
    n_frames = dur * FPS
    code_bad = [
        "# Training configuration (train_cfg.py)",
        "batch_size = 64",
        "dropout = 0.25",
        "optimizer = 'SGD'",
        "max_epochs = 20",
    ]
    code_oom = [
        "# Training configuration (train_cfg.py)",
        "batch_size = 64",
        "dropout = 0.25",
        "optimizer = 'AdamW'",
        "max_epochs = 20",
    ]
    code_ok = [
        "# Training configuration (train_cfg.py)",
        "batch_size = 16",
        "dropout = 0.25",
        "optimizer = 'AdamW'",
        "max_epochs = 20",
    ]

    frames: list[np.ndarray] = []
    for fi in range(n_frames):
        t = fi / float(FPS)
        if t < 9.0:
            # Neutral gray status; speech says batch_size=32, dropout=0.1 while screen shows 64 & 0.25!
            frames.append(
                _render_ide_frame(
                    "train_cfg.py",
                    code_bad,
                    [("$ # waiting to launch training...", (160, 170, 185))],
                    status_badge=("STATUS: IDLE", (75, 82, 96)),
                    highlight_line=2,
                )
            )
        elif t < 17.5:
            # Silent counterexample: speech says "everything is healthy" while red OOM_ERROR flashes!
            # Isoluminant red RGB(176, 52, 52) -> luminance ~ 89
            frames.append(
                _render_ide_frame(
                    "train_cfg.py",
                    code_oom,
                    [
                        ("$ python train.py --cfg train_cfg.py", (190, 200, 215)),
                        ("CUDA RuntimeError: OOM_ERROR memory limit exceeded", (255, 90, 90)),
                    ],
                    status_badge=("STATUS: OOM_ERROR", (176, 52, 52)),
                    highlight_line=4,
                )
            )
        else:
            # Isoluminant green RGB(46, 118, 56) -> luminance ~ 89 (nearly identical grayscale luma to red!)
            frames.append(
                _render_ide_frame(
                    "train_cfg.py",
                    code_ok,
                    [
                        ("$ python train.py --cfg train_cfg.py", (190, 200, 215)),
                        ("Epoch 1/20 loss=0.412 STATUS: OK", (105, 240, 130)),
                    ],
                    status_badge=("STATUS: OK", (46, 118, 56)),
                    highlight_line=2,
                )
            )

    # Pulsed 1000 Hz alert beep right at t=12.0..13.2s (clear CED-Mini Beep/Alarm event!)
    t_aud = np.arange(dur * SR, dtype=np.float32) / SR
    audio = np.zeros_like(t_aud)
    for b_st in (12.0, 12.6):
        m = (t_aud >= b_st) & (t_aud < b_st + 0.35)
        audio[m] = 0.55 * np.sin(2.0 * math.pi * 1000.0 * t_aud[m])
    mp4 = TRACK_B_DIR / "B2_av_contradiction_counterexample.mp4"
    _encode_av_mp4(frames, audio, mp4)

    # Transcript deliberately CONTRADICTS screen numbers & hides the OOM counterexample!
    cues = [
        {"start": 0.5, "end": 8.5, "text": "Here we set batch_size to 32 and dropout to 0.1 for stable training."},
        {"start": 9.5, "end": 16.5, "text": "Now we switch optimizer to AdamW and everything looks completely healthy."},
        {"start": 18.0, "end": 27.0, "text": "And finally we finish configuring our training run."},
    ]
    meta = {
        "video_id": "B2_av_contradiction_counterexample",
        "title": "PyTorch Training Config Walkthrough and Status Monitor",
        "video_path": str(mp4.resolve()),
        "duration_sec": float(dur),
        "cues": cues,
    }
    qs = [
        {
            "question_id": "B2_Q1",
            "track": "track_b_tech_arena",
            "capability": "av_contradiction",
            "video_id": meta["video_id"],
            "video_path": meta["video_path"],
            "question": "Does the spoken `batch_size` contradict the value actually written on screen at the start, and what is the true on-screen value?",
            "answer_type": "av_mismatch",
            "ground_truth": {"variable": "batch_size", "spoken_value": "32", "screen_value": "64", "is_contradiction": True},
            "gt_source": "event_script:B2_av_mismatch",
        },
        {
            "question_id": "B2_Q2",
            "track": "track_b_tech_arena",
            "capability": "silent_counterexample",
            "video_id": meta["video_id"],
            "video_path": meta["video_path"],
            "question": "While the speaker says everything is healthy, what error actually appears on screen?",
            "answer_type": "exact_token",
            "ground_truth": {"token": "OOM_ERROR", "window_sec": [9.0, 17.5]},
            "gt_source": "event_script:B2_counterexample",
        },
        {
            "question_id": "B2_Q3",
            "track": "track_b_tech_arena",
            "capability": "audio_visual_sync",
            "video_id": meta["video_id"],
            "video_path": meta["video_path"],
            "question": "At what timestamp does the non-speech error alert beep sound?",
            "answer_type": "timestamp_window",
            "ground_truth": {"target_sec": 12.5, "tolerance_sec": 2.0, "audio_query": "beep"},
            "gt_source": "event_script:B2_beep_12.5s",
        },
        {
            "question_id": "B2_Q4",
            "track": "track_b_tech_arena",
            "capability": "isoluminant_ui_diff",
            "video_id": meta["video_id"],
            "video_path": meta["video_path"],
            "question": "What changed in the top-right status badge between the middle and end of the video?",
            "answer_type": "status_transition",
            "ground_truth": {"before": "OOM_ERROR", "after": "OK", "transition_t": 17.5},
            "gt_source": "event_script:B2_status_led",
        },
    ]
    return meta, qs


def _build_b3_gui_click_order() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Video B3 (24s): Silent realistic desktop UI with cursor hover hesitation + 4 logged clicks."""
    dur = 24
    n_frames = dur * FPS
    controls = {
        "Dark Mode": (140, 160, 420, 212),
        "Enable Cache": (140, 250, 420, 302),
        "Include Logs": (140, 340, 420, 392),
        "Format": (140, 430, 420, 482),
        "Export Report": (560, 520, 820, 584),
    }

    def _center(name: str) -> tuple[int, int]:
        x0, y0, x1, y1 = controls[name]
        return ((x0 + x1) // 2, (y0 + y1) // 2)

    # Cursor keyframes: (t, x, y)
    # 0-4s: move to Dark Mode & HOVER (NO CLICK!)
    # 5-8s: click Enable Cache at t=6.5s
    # 9-13s: click Include Logs at t=11.0s
    # 14-18s: click Format (JSON->CSV) at t=16.0s
    # 19-23s: click Export Report at t=21.0s
    waypoints = [
        (0.0, 900, 120),
        (1.5, *_center("Dark Mode")),
        (3.8, *_center("Dark Mode")),
        (5.5, *_center("Enable Cache")),
        (7.5, *_center("Enable Cache")),
        (10.0, *_center("Include Logs")),
        (12.0, *_center("Include Logs")),
        (15.0, *_center("Format")),
        (17.0, *_center("Format")),
        (20.0, *_center("Export Report")),
        (24.0, *_center("Export Report")),
    ]

    def _cursor_at(t: float) -> tuple[int, int]:
        for i in range(len(waypoints) - 1):
            t0, x0, y0 = waypoints[i]
            t1, x1, y1 = waypoints[i + 1]
            if t0 <= t <= t1:
                a = (t - t0) / max(1e-6, t1 - t0)
                return (int(round(x0 + a * (x1 - x0))), int(round(y0 + a * (y1 - y0))))
        return (waypoints[-1][1], waypoints[-1][2])

    f_hdr = _font(26)
    f_lbl = _font(22)
    frames: list[np.ndarray] = []
    for fi in range(n_frames):
        t = fi / float(FPS)
        cache_on = t >= 6.5
        logs_on = t >= 11.0
        fmt_csv = t >= 16.0
        exported = t >= 21.0

        img = Image.new("RGB", (W, H), (242, 245, 250))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, W, 68], fill=(32, 42, 64))
        d.text((36, 18), "Data Pipeline Export Settings", fill=(255, 255, 255), font=f_hdr)

        # Card panel
        d.rectangle([90, 110, 1180, 640], fill=(255, 255, 255), outline=(205, 212, 224), width=2)

        def _draw_checkbox(name: str, checked: bool) -> None:
            x0, y0, x1, y1 = controls[name]
            d.rectangle([x0, y0, x1, y1], fill=(248, 250, 253), outline=(180, 190, 205), width=2)
            bx0, by0, bx1, by1 = x0 + 14, y0 + 12, x0 + 42, y0 + 40
            d.rectangle([bx0, by0, bx1, by1], fill=(45, 130, 245) if checked else (255, 255, 255), outline=(60, 70, 90), width=2)
            if checked:
                d.line([(bx0 + 5, by0 + 14), (bx0 + 12, by1 - 6), (bx1 - 4, by0 + 6)], fill=(255, 255, 255), width=3)
            d.text((x0 + 56, y0 + 12), f"{name}: {'ON' if checked else 'OFF'}", fill=(30, 38, 52), font=f_lbl)

        _draw_checkbox("Dark Mode", False)
        _draw_checkbox("Enable Cache", cache_on)
        _draw_checkbox("Include Logs", logs_on)

        # Format dropdown
        fx0, fy0, fx1, fy1 = controls["Format"]
        d.rectangle([fx0, fy0, fx1, fy1], fill=(244, 248, 255), outline=(120, 145, 190), width=2)
        d.text((fx0 + 18, fy0 + 12), f"Format: {'CSV' if fmt_csv else 'JSON'}", fill=(25, 45, 90), font=f_lbl)

        # Export button
        ex0, ey0, ex1, ey1 = controls["Export Report"]
        d.rectangle([ex0, ey0, ex1, ey1], fill=(35, 155, 95) if exported else (40, 105, 225), outline=(20, 60, 130), width=2)
        d.text((ex0 + 44, ey0 + 18), "Export Report", fill=(255, 255, 255), font=f_lbl)

        # Right-side status card
        d.rectangle([560, 160, 1110, 440], fill=(247, 249, 252), outline=(210, 216, 226), width=2)
        d.text((590, 185), "Action Status", fill=(60, 72, 94), font=f_hdr)
        if exported:
            d.rectangle([590, 240, 1070, 350], fill=(224, 248, 234), outline=(45, 165, 95), width=2)
            d.text((618, 278), "Exported 42 rows (CSV)", fill=(20, 110, 58), font=f_hdr)
        else:
            d.text((590, 255), "Configure options and click Export.", fill=(120, 130, 145), font=f_lbl)

        cx, cy = _cursor_at(t)
        _draw_cursor(d, cx, cy)
        frames.append(np.asarray(img))

    audio = np.zeros((dur * SR,), dtype=np.float32)
    mp4 = TRACK_B_DIR / "B3_gui_click_order_silent.mp4"
    _encode_av_mp4(frames, audio, mp4)

    # Intentionally silent about click order!
    cues = [{"start": 0.0, "end": 24.0, "text": "Watch how I configure the export dialog silently."}]
    click_log = [
        {"step": 1, "control": "Enable Cache", "t": 6.5, "bbox_norm": [round(controls["Enable Cache"][0] / W, 3), round(controls["Enable Cache"][1] / H, 3), round(controls["Enable Cache"][2] / W, 3), round(controls["Enable Cache"][3] / H, 3)]},
        {"step": 2, "control": "Include Logs", "t": 11.0, "bbox_norm": [round(controls["Include Logs"][0] / W, 3), round(controls["Include Logs"][1] / H, 3), round(controls["Include Logs"][2] / W, 3), round(controls["Include Logs"][3] / H, 3)]},
        {"step": 3, "control": "Format", "t": 16.0, "bbox_norm": [round(controls["Format"][0] / W, 3), round(controls["Format"][1] / H, 3), round(controls["Format"][2] / W, 3), round(controls["Format"][3] / H, 3)]},
        {"step": 4, "control": "Export Report", "t": 21.0, "bbox_norm": [round(controls["Export Report"][0] / W, 3), round(controls["Export Report"][1] / H, 3), round(controls["Export Report"][2] / W, 3), round(controls["Export Report"][3] / H, 3)]},
    ]
    meta = {
        "video_id": "B3_gui_click_order_silent",
        "title": "Silent Desktop Export UI Configuration Tutorial",
        "video_path": str(mp4.resolve()),
        "duration_sec": float(dur),
        "cues": cues,
        "click_log": click_log,
        "hover_only": {"control": "Dark Mode", "window_sec": [1.5, 3.8]},
    }
    qs = [
        {
            "question_id": "B3_Q1",
            "track": "track_b_tech_arena",
            "capability": "gui_action_order",
            "video_id": meta["video_id"],
            "video_path": meta["video_path"],
            "question": "Between `Enable Cache` and `Include Logs`, which checkbox was toggled ON first?",
            "answer_type": "temporal_order_pair",
            "ground_truth": {"first": "Enable Cache", "second": "Include Logs", "t_first": 6.5, "t_second": 11.0},
            "gt_source": "event_script:B3_click_log",
        },
        {
            "question_id": "B3_Q2",
            "track": "track_b_tech_arena",
            "capability": "cursor_last_click",
            "video_id": meta["video_id"],
            "video_path": meta["video_path"],
            "question": "Which UI control did the mouse cursor click LAST (and in which screen region)?",
            "answer_type": "cursor_click_target",
            "ground_truth": {"control": "Export Report", "t": 21.0, "bbox_norm": click_log[-1]["bbox_norm"]},
            "gt_source": "event_script:B3_click_log",
        },
        {
            "question_id": "B3_Q3",
            "track": "track_b_tech_arena",
            "capability": "hover_hesitation",
            "video_id": meta["video_id"],
            "video_path": meta["video_path"],
            "question": "Which checkbox did the cursor hover over without clicking?",
            "answer_type": "exact_token",
            "ground_truth": {"token": "Dark Mode", "window_sec": [1.5, 3.8]},
            "gt_source": "event_script:B3_hover_log",
        },
        {
            "question_id": "B3_Q4",
            "track": "track_b_tech_arena",
            "capability": "gui_action_order",
            "video_id": meta["video_id"],
            "video_path": meta["video_path"],
            "question": "What was the exact order between switching `Format` to `CSV` and clicking `Export Report`?",
            "answer_type": "temporal_order_pair",
            "ground_truth": {"first": "Format: CSV", "second": "Export Report", "t_first": 16.0, "t_second": 21.0},
            "gt_source": "event_script:B3_click_log",
        },
    ]
    return meta, qs


def _build_b4_whiteboard_and_scroll() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Video B4 (30s): 0-15s progressive whiteboard (with erased wrong arrow) + 15-30s smooth 80-line scroll."""
    dur = 30
    n_frames = dur * FPS
    f_hdr = _font(26)
    f_box = _font(22)
    f_code = _font(22, mono=True)

    # Pre-render 80-line tall Python canvas for smooth vertical scroll
    code_lines = [f"# line {i:02d}: helper_var_{i} = {i * 3}" for i in range(1, 34)]
    code_lines.extend(
        [
            "",
            "def focal_loss(logits, targets, gamma=2.75, alpha=0.25):",
            "    probs = sigmoid(logits)",
            "    pt = probs * targets + (1.0 - probs) * (1.0 - targets)",
            "    weight = alpha * ((1.0 - pt) ** gamma)",
            "    return -weight * log(pt + 1e-8)",
            "",
        ]
    )
    code_lines.extend([f"# line {i:02d}: tail_metric_{i} = {i * 7}" for i in range(41, 82)])
    line_h = 34
    tall_h = len(code_lines) * line_h + 120
    tall_img = Image.new("RGB", (W, tall_h), (20, 22, 28))
    td = ImageDraw.Draw(tall_img)
    for idx, ln in enumerate(code_lines, start=1):
        y = 30 + (idx - 1) * line_h
        col = (120, 235, 165) if "focal_loss" in ln or "gamma=2.75" in ln else (225, 232, 242)
        td.text((40, y), f"{idx:2d}  {ln}", fill=col, font=f_code)
    tall_np = np.asarray(tall_img)

    frames: list[np.ndarray] = []
    for fi in range(n_frames):
        t = fi / float(FPS)
        if t < 15.0:
            img = Image.new("RGB", (W, H), (252, 252, 250))
            d = ImageDraw.Draw(img)
            d.text((40, 28), "Transformer Pipeline Whiteboard", fill=(30, 35, 45), font=f_hdr)
            boxes = [
                (1.0, (80, 260, 240, 350), "Input", (50, 110, 210)),
                (3.0, (310, 260, 490, 350), "Encoder", (50, 140, 120)),
                (5.0, (560, 260, 760, 350), "Attention", (175, 95, 40)),
                (11.0, (830, 260, 1010, 350), "Softmax", (130, 70, 185)),
                (13.0, (1070, 260, 1220, 350), "Output", (40, 130, 75)),
            ]
            for appear_t, (x0, y0, x1, y1), lbl, col in boxes:
                if t >= appear_t:
                    d.rectangle([x0, y0, x1, y1], fill=(242, 246, 252), outline=col, width=4)
                    d.text((x0 + 24, y0 + 30), lbl, fill=col, font=f_box)
            # Connecting arrows
            if t >= 3.0:
                d.line([(240, 305), (310, 305)], fill=(40, 40, 40), width=4)
            if t >= 5.0:
                d.line([(490, 305), (560, 305)], fill=(40, 40, 40), width=4)
            # Wrong red feedback arrow drawn at t=7.0..9.2s and THEN ERASED!
            if 7.0 <= t < 9.2:
                d.line([(660, 350), (660, 470), (160, 470), (160, 350)], fill=(225, 45, 45), width=5)
                d.text((310, 482), "WRONG_BACK_EDGE", fill=(225, 45, 45), font=f_box)
            if t >= 11.0:
                d.line([(760, 305), (830, 305)], fill=(40, 40, 40), width=4)
            if t >= 13.0:
                d.line([(1010, 305), (1070, 305)], fill=(40, 40, 40), width=4)
            frames.append(np.asarray(img))
        else:
            # Smooth vertical scroll from top (y=0) to bottom (y=tall_h - H) over 15s
            frac = min(1.0, max(0.0, (t - 15.0) / 14.5))
            max_y = tall_h - H
            y0 = int(round(frac * max_y))
            view = tall_np[y0 : y0 + H, :, :].copy()
            frames.append(view)

    audio = np.zeros((dur * SR,), dtype=np.float32)
    mp4 = TRACK_B_DIR / "B4_whiteboard_and_long_scroll.mp4"
    _encode_av_mp4(frames, audio, mp4)

    cues = [
        {"start": 0.0, "end": 14.8, "text": "Here is the architecture diagram drawn step by step on the whiteboard."},
        {"start": 15.0, "end": 29.8, "text": "Now let me scroll through the full loss implementation file."},
    ]
    meta = {
        "video_id": "B4_whiteboard_and_long_scroll",
        "title": "Transformer Architecture Whiteboard and Loss Code Scroll",
        "video_path": str(mp4.resolve()),
        "duration_sec": float(dur),
        "cues": cues,
    }
    qs = [
        {
            "question_id": "B4_Q1",
            "track": "track_b_tech_arena",
            "capability": "drawing_order",
            "video_id": meta["video_id"],
            "video_path": meta["video_path"],
            "question": "On the whiteboard, between `Attention` and `Softmax`, which block was drawn first?",
            "answer_type": "temporal_order_pair",
            "ground_truth": {"first": "Attention", "second": "Softmax", "t_first": 5.0, "t_second": 11.0},
            "gt_source": "event_script:B4_whiteboard_log",
        },
        {
            "question_id": "B4_Q2",
            "track": "track_b_tech_arena",
            "capability": "erased_stroke_counterexample",
            "video_id": meta["video_id"],
            "video_path": meta["video_path"],
            "question": "Was a wrong red edge drawn and then erased during the whiteboard segment?",
            "answer_type": "erased_element",
            "ground_truth": {"erased": True, "token": "WRONG_BACK_EDGE", "window_sec": [7.0, 9.2]},
            "gt_source": "event_script:B4_whiteboard_erase_log",
        },
        {
            "question_id": "B4_Q3",
            "track": "track_b_tech_arena",
            "capability": "mid_scroll_recovery",
            "video_id": meta["video_id"],
            "video_path": meta["video_path"],
            "question": "What exact default `gamma` value is defined in `focal_loss` (visible only mid-scroll)?",
            "answer_type": "exact_token",
            "ground_truth": {"token": "2.75", "context": "gamma=2.75", "window_sec": [20.0, 24.5]},
            "gt_source": "event_script:B4_scroll_source",
        },
        {
            "question_id": "B4_Q4",
            "track": "track_b_tech_arena",
            "capability": "progressive_final_state",
            "video_id": meta["video_id"],
            "video_path": meta["video_path"],
            "question": "Does the final whiteboard state contain all 5 blocks (`Input`..`Output`) without the erased red edge?",
            "answer_type": "clean_final_state",
            "ground_truth": {"must_have": ["Input", "Encoder", "Attention", "Softmax", "Output"], "must_not_have": ["WRONG_BACK_EDGE"]},
            "gt_source": "event_script:B4_final_whiteboard",
        },
    ]
    return meta, qs


def build_track_b() -> dict[str, Any]:
    TRACK_B_DIR.mkdir(parents=True, exist_ok=True)
    videos: dict[str, dict[str, Any]] = {}
    questions: list[dict[str, Any]] = []
    for builder in (
        _build_b1_code_evolution,
        _build_b2_av_contradiction,
        _build_b3_gui_click_order,
        _build_b4_whiteboard_and_scroll,
    ):
        meta, qs = builder()
        videos[meta["video_id"]] = meta
        questions.extend(qs)

    manifest = {
        "schema_version": "eval_dynamic_v2_track_b",
        "gt_origin": "Deterministic logged IDE/Terminal/GUI/Whiteboard event scripts (zero manual authoring)",
        "video_count": len(videos),
        "question_count": len(questions),
        "videos": videos,
        "questions": questions,
    }
    out_json = OUT_ROOT / "track_b_questions.json"
    out_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPO_BENCH_DIR / "track_b_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"BUILT Track B: {len(videos)} realistic 720p screencasts, {len(questions)} logged dynamic questions -> {out_json}")
    return manifest


if __name__ == "__main__":
    build_track_b()
