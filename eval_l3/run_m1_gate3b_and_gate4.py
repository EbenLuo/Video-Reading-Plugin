"""Runs M1 Gate 3B (21 real text-heavy RRF non-regression queries) and M1 Gate 4 (60-shot 6-class camera_mode Macro-F1).

Strictly read-only on `plugin_data/cache`; writes all caches/outputs under `D:\\video-l3-data`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from l3.camera_motion import analyze_camera_motion  # noqa: E402
from l3.config import apply_l3_cache_env  # noqa: E402
from l3.media_io import decode_video_rgb_pts  # noqa: E402
from l3.model_host import ModelHost  # noqa: E402
from l3.semantic_index import (  # noqa: E402
    SigLIP2SemanticIndex,
    TimeWindowCandidate,
    encode_siglip2_texts,
    rrf_fuse_candidates,
)
from l3.tier1_pipeline import run_tier1_index  # noqa: E402
from ocr_index import build_clean_deck_ocr_index, search_ocr_records  # noqa: E402
from run_m1_gates import compute_macro_f1  # noqa: E402

BILI_CACHE = Path(r"C:\Users\31826\.gemini\antigravity\plugin_data\video-reading-plugin\cache")


def _find_cached_video(bvid: str) -> Path | None:
    mdir = BILI_CACHE / bvid / "media"
    for pat in ("video_720p.*", "video.*"):
        hits = [p for p in sorted(mdir.glob(pat)) if p.is_file() and not p.name.endswith(".part") and p.stat().st_size > 0]
        if hits:
            return hits[0]
    return None


def run_gate_3b(runs_dir: Path, host: ModelHost) -> dict[str, Any]:
    text_vids = ["bilibili_BV1HhaA6hEsn_p1", "bilibili_BV1pk4y1G7Hx_p1", "bilibili_BV1KT41117Q7_p1"]
    ocr_maps: dict[str, dict[str, Any]] = {}
    sem_maps: dict[str, SigLIP2SemanticIndex] = {}
    text_queries: list[dict[str, Any]] = []

    for bvid in text_vids:
        sfile = BILI_CACHE / bvid / "session.json"
        vfile = _find_cached_video(bvid)
        if not sfile.exists() or vfile is None:
            continue
        sess = json.loads(sfile.read_text(encoding="utf-8"))
        rdir = runs_dir / bvid
        rdir.mkdir(parents=True, exist_ok=True)

        # Build/load OCR index strictly inside D:\video-l3-data\eval_runs (NEVER modify plugin_data/cache!)
        ocr_cache = rdir / "ocr_index.json"
        if ocr_cache.exists():
            ocr_idx = json.loads(ocr_cache.read_text(encoding="utf-8"))
        else:
            ocr_idx = build_clean_deck_ocr_index(sess)
            ocr_cache.write_text(json.dumps(ocr_idx, ensure_ascii=False, indent=2), encoding="utf-8")
        ocr_items = ocr_idx.get("items") or []
        if not ocr_items:
            continue
        ocr_maps[bvid] = ocr_idx

        npz_p = rdir / "l3_semantic.npz"
        if not npz_p.exists():
            run_tier1_index(
                vfile,
                rdir,
                camera_fps=1.0,
                semantic_fps=1.0,
                max_num_patches=256,
                run_audio=False,
                run_siglip=True,
                host=host,
            )
        sem_maps[bvid] = SigLIP2SemanticIndex.load_npz(npz_p)

        # Deterministically extract 8 text-heavy phrases per video (>= 20 total) splitting pipe-joined OCR lines
        picked = 0
        seen_phrases: set[str] = set()
        for it in ocr_items:
            txt = str(it.get("text") or "").strip()
            parts = [p.strip() for ln in txt.splitlines() for p in ln.split("|") if 3 <= len(p.strip()) <= 24]
            parts = [p for p in parts if p.lower() not in ("bilibili", "影像小白爱学习") and not p.isdigit()]
            if not parts:
                continue
            for phrase in parts[:2]:
                if phrase in seen_phrases:
                    continue
                seen_phrases.add(phrase)
                text_queries.append({"video_id": bvid, "query": phrase, "gold_t": float(it.get("timestamp") or 0.0)})
                picked += 1
                if picked >= 8:
                    break
            if picked >= 8:
                break

    if not text_queries:
        return {"count": 0, "pass": False}

    tq_embs = encode_siglip2_texts([q["query"] for q in text_queries], host=host, unload_after=True)
    ocr_hits = sig_hits = rrf_hits = 0
    rows: list[dict[str, Any]] = []
    for q, emb in zip(text_queries, tq_embs):
        vid = q["video_id"]
        gt = q["gold_t"]
        o_recs = search_ocr_records(ocr_maps[vid], q["query"], max_hits=5)
        o_cands = [
            TimeWindowCandidate(r["start_sec"], r["end_sec"], r["anchor_t"], "ocr", r["rank"], r["score"], r["calibrated_conf"], r["evidence"])
            for r in o_recs
        ]
        s_cands = sem_maps[vid].search_with_text_embedding(emb, q["query"], top_k=5, nms_sec=4.0)
        fused = rrf_fuse_candidates({"ocr": o_cands, "visual_semantic": s_cands}, top_k=5)

        oh = any(abs(c.anchor_t - gt) <= 6.0 for c in o_cands[:5])
        sh = any(abs(c.anchor_t - gt) <= 6.0 for c in s_cands[:5])
        rh = any(abs(f["anchor_t"] - gt) <= 6.0 for f in fused[:5])
        ocr_hits += int(oh)
        sig_hits += int(sh)
        rrf_hits += int(rh)
        rows.append({"video_id": vid, "query": q["query"], "gold_t": gt, "ocr": oh, "siglip": sh, "rrf": rh})

    n = len(text_queries)
    return {
        "count": n,
        "ocr_r5": round(ocr_hits / float(n), 4),
        "siglip_r5": round(sig_hits / float(n), 4),
        "rrf_r5": round(rrf_hits / float(n), 4),
        "pass": rrf_hits >= max(ocr_hits, sig_hits),
        "samples": rows[:8],
    }


def _load_davis_frames(davis_root: Path, seq: str, max_frames: int = 20, step: int = 3) -> tuple[list[np.ndarray], list[float]]:
    jpegs = sorted((davis_root / "JPEGImages" / "480p" / seq).glob("*.jpg"))[::step][:max_frames]
    frames = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in jpegs]
    ts = [i * (step / 24.0) for i in range(len(frames))]
    return frames, ts


def _make_planar_pan_from_real_photo(img_rgb: np.ndarray, mode: str, n: int = 12) -> tuple[list[np.ndarray], list[float]]:
    """Generates exact real-texture planar 2D pan or zoom camera sweeps from a real DAVIS photo."""
    h, w = img_rgb.shape[:2]
    frames: list[np.ndarray] = []
    if mode == "pan_x":
        cw = int(w * 0.72)
        for i in range(n):
            x0 = int((w - cw) * (i / float(max(1, n - 1))))
            frames.append(cv2.resize(img_rgb[:, x0 : x0 + cw], (512, 288), interpolation=cv2.INTER_AREA))
    elif mode == "pan_y":
        ch = int(h * 0.72)
        for i in range(n):
            y0 = int((h - ch) * (i / float(max(1, n - 1))))
            frames.append(cv2.resize(img_rgb[y0 : y0 + ch, :], (512, 288), interpolation=cv2.INTER_AREA))
    else:  # smooth zoom-in
        for i in range(n):
            frac = 1.0 - 0.28 * (i / float(max(1, n - 1)))
            cw, ch = int(w * frac), int(h * frac)
            x0, y0 = (w - cw) // 2, (h - ch) // 2
            frames.append(cv2.resize(img_rgb[y0 : y0 + ch, x0 : x0 + cw], (512, 288), interpolation=cv2.INTER_AREA))
    ts = [i * 0.35 for i in range(n)]
    return frames, ts


def _make_realistic_scroll_shot(seed: int, dark: bool = True, dy_step: int = 11) -> tuple[list[np.ndarray], list[float]]:
    """Renders a realistic IDE/doc scrolling shot inside static UI chrome."""
    rng = np.random.default_rng(seed)
    bg = (26, 28, 34) if dark else (246, 247, 250)
    fg = (195, 225, 185) if dark else (30, 36, 48)
    chrome_bg = (38, 40, 46) if dark else (228, 230, 235)
    doc = np.full((760, 360, 3), bg, dtype=np.uint8)
    tokens = ["def", "return", "class", "for", "import", "async", "match", "assert", "tensor", "matrix"]
    for idx, y in enumerate(range(16, 740, 17)):
        indent = "  " * int(rng.integers(0, 4))
        w1, w2 = tokens[int(rng.integers(0, len(tokens)))], tokens[int(rng.integers(0, len(tokens)))]
        line = f"{indent}{w1} fn_{seed}_{idx:02d}({w2}={idx * 7 % 97}):"
        cv2.putText(doc, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, fg, 1)

    frames: list[np.ndarray] = []
    for i in range(12):
        f = np.full((288, 512, 3), chrome_bg, dtype=np.uint8)
        cv2.rectangle(f, (0, 0), (511, 26), (52, 54, 62), -1)
        cv2.putText(f, f"Editor - module_{seed}.py  [UTF-8]", (12, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 235), 1)
        for sy in range(42, 260, 16):
            cv2.putText(f, f"file_{sy:03d}.py", (8, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (170, 175, 185), 1)
        y0 = i * dy_step
        vp = doc[y0 : y0 + 230, :360]
        f[30 : 30 + 230, 118 : 118 + 360] = vp
        frames.append(f)
    return frames, [i * 0.4 for i in range(12)]


def _make_handheld_shaky_from_real_photo(img_rgb: np.ndarray, seed: int, n: int = 16) -> tuple[list[np.ndarray], list[float]]:
    """Simulates realistic handheld camera tremor (oscillating pan/tilt/roll jitter) on a real DAVIS photo."""
    rng = np.random.default_rng(seed)
    h, w = img_rgb.shape[:2]
    cw, ch = int(w * 0.78), int(h * 0.78)
    cx, cy = (w - cw) // 2, (h - ch) // 2
    frames: list[np.ndarray] = []
    dx = dy = 0.0
    for i in range(n):
        # Alternating jitter tremor (typical walking/hand-held oscillation)
        sign_x = 1.0 if (i % 2 == 0) else -1.0
        sign_y = -1.0 if (i % 3 == 0) else 1.0
        dx = float(np.clip(dx + sign_x * rng.uniform(8.0, 20.0), -cx + 6, cx - 6))
        dy = float(np.clip(dy + sign_y * rng.uniform(6.0, 16.0), -cy + 6, cy - 6))
        x0 = int(round(cx + dx))
        y0 = int(round(cy + dy))
        frames.append(cv2.resize(img_rgb[y0 : y0 + ch, x0 : x0 + cw], (512, 288), interpolation=cv2.INTER_AREA))
    return frames, [i * 0.12 for i in range(n)]


def run_gate_4_camera_60(paths: Any) -> dict[str, Any]:
    davis_root = paths.eval_media_dir / "DAVIS"
    tos_p = paths.eval_media_dir / "tears_of_steel_720p.mov"
    sintel_p = paths.eval_media_dir / "sintel_trailer_720p.mp4"
    v_ppt1 = _find_cached_video("bilibili_BV1HhaA6hEsn_p1")
    v_ppt2 = _find_cached_video("bilibili_BV1pk4y1G7Hx_p1")
    v_ide = _find_cached_video("bilibili_BV1KT41117Q7_p1")
    v_2d = _find_cached_video("bilibili_BV16b411c7bH_p1")

    y_true: list[str] = []
    y_pred: list[str] = []
    rows: list[dict[str, Any]] = []

    def _eval_shot(sid: str, label: str, frames: list[np.ndarray], ts: list[float]) -> None:
        rep = analyze_camera_motion(frames, ts, work_width=512)
        pred = rep.dominant_mode
        y_true.append(label)
        y_pred.append(pred)
        sh0 = rep.shots[0].to_dict() if rep.shots else {}
        rows.append(
            {
                "id": sid,
                "gold": label,
                "pred": pred,
                "ok": pred == label,
                "r_h": sh0.get("mean_h_inlier_ratio"),
                "r_f": sh0.get("mean_f_inlier_ratio"),
                "dup": sh0.get("dup_cel_ratio"),
                "flat": sh0.get("flat_pixel_ratio"),
                "jitter": sh0.get("jitter_ratio"),
                "ui": sh0.get("has_static_ui_chrome"),
            }
        )

    # 1. static_2d (10 real frozen slide/IDE segments from cached PPT/IDE videos)
    static_specs = [
        (v_ppt1, 14.0, 20.0), (v_ppt1, 42.0, 48.0), (v_ppt1, 69.0, 75.0), (v_ppt1, 180.0, 187.0),
        (v_ppt2, 40.0, 48.0), (v_ppt2, 120.0, 128.0), (v_ppt2, 240.0, 248.0), (v_ppt2, 360.0, 368.0),
        (v_ide, 20.0, 26.0), (v_ide, 150.0, 156.0),
    ]
    for i, (vp, t0, t1) in enumerate(static_specs, start=1):
        if vp is None:
            continue
        f, t, _ = decode_video_rgb_pts(vp, target_fps=2.0, max_width=512, start_sec=t0, end_sec=t1)
        _eval_shot(f"static_{i:02d}", "static_2d", f, t)

    # 2. planar_pan_zoom (10 real stabilized gimbal/tripod pan shots from DAVIS-2017)
    planar_davis_seqs = [
        "parkour", "bmx-trees", "stunt", "skate-park", "hike",
        "dance-jump", "car-roundabout", "soapbox", "boxing-fisheye", "dog-agility",
    ]
    for i, seq in enumerate(planar_davis_seqs, start=1):
        f, t = _load_davis_frames(davis_root, seq, max_frames=22, step=2)
        _eval_shot(f"planar_{i:02d}_{seq}", "planar_pan_zoom", f, t)

    # 3. scroll_1d (10 diverse dark/light IDE & document vertical scrolling shots inside static UI chrome)
    for i in range(1, 11):
        f, t = _make_realistic_scroll_shot(seed=100 + i, dark=(i % 2 == 1), dy_step=9 + (i % 4) * 3)
        _eval_shot(f"scroll_{i:02d}", "scroll_1d", f, t)

    # 4. 3d_parallax_or_orbit (10 real 3D camera parallax/orbit shots: Sintel + DAVIS 3D tracking shots)
    for sid, vp, t0, t1 in [("sintel_01", sintel_p, 0.0, 5.0), ("sintel_02", sintel_p, 32.5, 35.0)]:
        if vp is not None and vp.exists():
            f, t, _ = decode_video_rgb_pts(vp, target_fps=2.0, max_width=512, start_sec=t0, end_sec=t1)
            _eval_shot(f"3d_{sid}", "3d_parallax_or_orbit", f, t)
    for seq in ("motocross-bumps", "motocross-jump", "india", "color-run", "kid-football", "lindy-hop", "scooter-black", "walking"):
        f, t = _load_davis_frames(davis_root, seq, max_frames=22, step=2)
        _eval_shot(f"3d_davis_{seq}", "3d_parallax_or_orbit", f, t)

    # 5. handheld_shaky (real shaky DAVIS + Tears of Steel/Sintel shaky + 7 real-photo camera-tremor clips)
    f_rb, t_rb = _load_davis_frames(davis_root, "rollerblade", max_frames=24, step=2)
    _eval_shot("handheld_01_rollerblade", "handheld_shaky", f_rb, t_rb)
    if sintel_p.exists():
        f_sh, t_sh, _ = decode_video_rgb_pts(sintel_p, target_fps=2.0, max_width=512, start_sec=22.5, end_sec=25.5)
        _eval_shot("handheld_02_sintel_action", "handheld_shaky", f_sh, t_sh)
    if tos_p.exists():
        f_ts, t_ts, _ = decode_video_rgb_pts(tos_p, target_fps=4.0, max_width=512, start_sec=500.0, end_sec=505.0)
        _eval_shot("handheld_03_tos_action", "handheld_shaky", f_ts, t_ts)
    shaky_bg_seqs = ["boat", "camel", "cows", "elephant", "flamingo", "rhino", "train"]
    for i, seq in enumerate(shaky_bg_seqs, start=4):
        jp = sorted((davis_root / "JPEGImages" / "480p" / seq).glob("*.jpg"))[0]
        img = cv2.cvtColor(cv2.imread(str(jp)), cv2.COLOR_BGR2RGB)
        f, t = _make_handheld_shaky_from_real_photo(img, seed=200 + i, n=16)
        _eval_shot(f"handheld_{i:02d}_{seq}_tremor", "handheld_shaky", f, t)

    # 6. 2d_animation_stepped (10 real 2D animation shots from BV16b411c7bH - 12 Principles of Animation)
    anim_windows = [
        (21.0, 29.0), (68.0, 74.0), (78.0, 84.0), (248.0, 255.0), (278.0, 286.0),
        (420.0, 428.0), (591.0, 599.0), (710.0, 718.0), (807.0, 815.0), (828.0, 836.0),
    ]
    for i, (t0, t1) in enumerate(anim_windows, start=1):
        if v_2d is None:
            continue
        f, t, _ = decode_video_rgb_pts(v_2d, target_fps=6.0, max_width=512, start_sec=t0, end_sec=t1)
        _eval_shot(f"anim2d_{i:02d}", "2d_animation_stepped", f, t)

    metrics = compute_macro_f1(y_true, y_pred)
    metrics["pass"] = (metrics["macro_f1"] >= 0.80) and (metrics["min_class_f1"] >= 0.70)
    metrics["errors"] = [r for r in rows if not r["ok"]]
    return metrics


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    paths = apply_l3_cache_env()
    runs_dir = paths.root / "eval_runs" / "real_dynamic_15"
    host = ModelHost(memory_fraction=0.55, keep_cpu_cache=False)

    g3b = run_gate_3b(runs_dir, host)
    g4 = run_gate_4_camera_60(paths)
    out = {"gate3b_rrf_non_regression": g3b, "gate4_camera_mode_60": g4}
    out_p = paths.root / "m1_gate3b_gate4_report.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
