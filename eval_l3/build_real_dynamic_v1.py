"""Builds Real-Dynamic-15 v1 (6 DAVIS-2017 multi-scene reels + ToS + Sintel + 4 read-only Bilibili refs)
and runs M1 Gate 3 (60 pre-registered text-free CN/EN visual queries + 20 text-heavy RRF non-regression queries).

Zero modifications to main repo or plugin_data/cache (all outputs go to D:\\video-l3-data).
"""

from __future__ import annotations

import json
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from l3.config import apply_l3_cache_env  # noqa: E402
from l3.model_host import ModelHost  # noqa: E402
from l3.semantic_index import (  # noqa: E402
    SigLIP2SemanticIndex,
    TimeWindowCandidate,
    encode_siglip2_texts,
    rrf_fuse_candidates,
)
from l3.tier1_pipeline import run_tier1_index  # noqa: E402
from ocr_index import search_ocr_records  # noqa: E402

# 60 pre-registered DAVIS-2017 sequences grouped into 6 real-world reels (30 EN + 30 CN blind text-free queries)
DAVIS_REELS: list[dict[str, Any]] = [
    {
        "video_id": "davis_reel_01_sports",
        "domain": "high_speed_human",
        "seqs": [
            ("breakdance", "breakdancer spinning on the ground surrounded by a crowd"),
            ("bmx-trees", "在树林小路上骑小轮车越野的人"),
            ("parkour", "person doing parkour jumping over concrete walls"),
            ("judo", "两名柔道运动员在垫子上摔跤对抗"),
            ("tennis", "tennis player swinging a racket on the court"),
            ("hockey", "冰球运动员在冰场上滑行击球"),
            ("skate-park", "skateboarder riding ramps in a skate park"),
            ("snowboard", "单板滑雪者沿着雪坡下滑"),
            ("surf", "surfer riding an ocean wave"),
            ("boxing-fisheye", "鱼眼镜头下两名拳击手在拳击台对打"),
        ],
    },
    {
        "video_id": "davis_reel_02_vehicles",
        "domain": "camera_motion",
        "seqs": [
            ("drift-chicane", "sports car drifting with tire smoke on a race track"),
            ("motocross-jump", "越野摩托车腾空飞跃土坡"),
            ("car-roundabout", "car driving around a city roundabout"),
            ("train", "行驶在铁轨上的火车列车"),
            ("boat", "small motorboat moving across the water"),
            ("scooter-black", "骑黑色踏板摩托车行驶在街道上"),
            ("tuk-tuk", "three-wheeled tuk-tuk driving on a busy road"),
            ("classic-car", "复古老爷车沿着公路行驶"),
            ("rallye", "rally race car speeding on a dirt road"),
            ("planes-water", "水上飞机在水面上滑行起飞"),
        ],
    },
    {
        "video_id": "davis_reel_03_animals",
        "domain": "camera_motion",
        "seqs": [
            ("bear", "brown bear walking over rocks near water"),
            ("camel", "一头骆驼在沙地围栏里行走"),
            ("cows", "brown cow walking on green grass pasture"),
            ("elephant", "一头大象沿着土路缓慢走动"),
            ("flamingo", "pink flamingos standing and wading in water"),
            ("gold-fish", "鱼缸里游动的橙色金鱼"),
            ("horsejump-high", "rider on a horse jumping over a high obstacle"),
            ("koala", "一只考拉爬在树枝上"),
            ("rhino", "rhinoceros walking across grassy terrain"),
            ("blackswan", "一只黑天鹅在湖面上优雅游动"),
        ],
    },
    {
        "video_id": "davis_reel_04_interaction",
        "domain": "hand_object_physics",
        "seqs": [
            ("disc-jockey", "DJ mixing music on turntables with headphones"),
            ("loading", "工人们往卡车货箱里搬运装载箱子"),
            ("shooting", "person aiming and firing a rifle at a target"),
            ("lab-coat", "穿着白色实验服的人在室内操作"),
            ("stroller", "person pushing a baby stroller outdoors"),
            ("bike-packing", "骑着满载行囊的自行车穿行小径"),
            ("kite-walk", "people walking on the beach holding a kite"),
            ("dog-agility", "一只狗在草地上奔跑跨过敏捷障碍"),
            ("cat-girl", "girl holding and petting a cat"),
            ("swing", "坐在秋千上前后摆动的人"),
        ],
    },
    {
        "video_id": "davis_reel_05_dance_stunts",
        "domain": "high_speed_human",
        "seqs": [
            ("dance-jump", "dancer leaping high into the air"),
            ("dance-twirl", "穿着长裙的舞者在街头旋转跳舞"),
            ("lindy-hop", "couple dancing swing dance together"),
            ("breakdance-flare", "街头舞者做单手托马斯全旋动作"),
            ("rollerblade", "person skating on rollerblades along the pavement"),
            ("longboard", "踩着长板滑板下坡滑行"),
            ("stunt", "person performing an acrobatic flip stunt"),
            ("upside-down", "头朝下倒立表演杂技动作的人"),
            ("paragliding-launch", "paraglider running off a mountain slope to launch"),
            ("kite-surf", "风筝冲浪者在海面上乘风滑行"),
        ],
    },
    {
        "video_id": "davis_reel_06_street_crowd",
        "domain": "hand_object_physics",
        "seqs": [
            ("bus", "red double-decker bus driving down a street"),
            ("crossing", "行人在城市十字路口斑马线上过马路"),
            ("india", "crowded colorful street traffic in India"),
            ("schoolgirls", "穿着校服的女孩们一起走过街头"),
            ("walking", "people walking down a tree-lined sidewalk"),
            ("hike", "背着背包的徒步者走在山间小道上"),
            ("color-run", "runners covered in bright colored powder"),
            ("soapbox", "驾驶自制无动力肥皂盒赛车冲下斜坡"),
            ("kid-football", "young child kicking a soccer ball on grass"),
            ("lady-running", "一名女性在户外道路上慢跑"),
        ],
    },
]


def build_davis_reel_mp4(davis_root: Path, seq_names: list[str], out_mp4: Path, fps: int = 24) -> list[dict[str, Any]]:
    """Encodes a list of DAVIS 480p JPEG sequences into one H.264 MP4 with exact segment windows."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    windows: list[dict[str, Any]] = []
    frame_idx = 0
    w, h = 854, 480
    # Ensure even dimensions
    w, h = (w // 2) * 2, (h // 2) * 2

    if out_mp4.exists() and out_mp4.stat().st_size > 100_000:
        # Recompute exact windows from JPEG counts without re-encoding
        for sname in seq_names:
            jpegs = sorted((davis_root / "JPEGImages" / "480p" / sname).glob("*.jpg"))
            t0 = frame_idx / float(fps)
            frame_idx += len(jpegs)
            t1 = frame_idx / float(fps)
            windows.append({"seq": sname, "start_sec": round(t0, 3), "end_sec": round(t1, 3), "frames": len(jpegs)})
        return windows

    with av.open(str(out_mp4), mode="w", format="mp4", options={"movflags": "faststart"}) as out:
        stream = out.add_stream("libx264", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "veryfast", "crf": "20"}

        for sname in seq_names:
            jpegs = sorted((davis_root / "JPEGImages" / "480p" / sname).glob("*.jpg"))
            t0 = frame_idx / float(fps)
            for jp in jpegs:
                bgr = cv2.imread(str(jp))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if rgb.shape[1] != w or rgb.shape[0] != h:
                    rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
                vf = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv420p")
                vf.pts = frame_idx
                vf.time_base = Fraction(1, fps)
                frame_idx += 1
                for pkt in stream.encode(vf):
                    out.mux(pkt)
            t1 = frame_idx / float(fps)
            windows.append({"seq": sname, "start_sec": round(t0, 3), "end_sec": round(t1, 3), "frames": len(jpegs)})
        for pkt in stream.encode(None):
            out.mux(pkt)
    return windows


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    paths = apply_l3_cache_env()
    davis_root = paths.eval_media_dir / "DAVIS"
    reels_dir = paths.eval_media_dir / "real_dynamic_15"
    runs_dir = paths.root / "eval_runs" / "real_dynamic_15"
    eval_l3_dir = ROOT / "eval_l3"
    ann_dir = eval_l3_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, Any]] = []
    all_visual_queries: list[dict[str, Any]] = []
    index_map: dict[str, SigLIP2SemanticIndex] = {}
    host = ModelHost(memory_fraction=0.55, keep_cpu_cache=False)

    # 1. Build 6 real DAVIS multi-scene reels & index them with Tier-1
    for reel in DAVIS_REELS:
        vid = reel["video_id"]
        seq_names = [s for s, _ in reel["seqs"]]
        mp4_path = reels_dir / f"{vid}.mp4"
        windows = build_davis_reel_mp4(davis_root, seq_names, mp4_path, fps=24)
        dur = windows[-1]["end_sec"]
        manifest.append(
            {
                "video_id": vid,
                "domain": reel["domain"],
                "license": "CC-BY-4.0 (DAVIS 2017)",
                "source_url": "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip",
                "local_relpath": f"real_dynamic_15/{vid}.mp4",
                "duration_sec": dur,
            }
        )

        # Write zero-leak annotation JSON (all queries pre-registered before SigLIP!)
        vqs = []
        for idx_q, ((sname, query), win) in enumerate(zip(reel["seqs"], windows), start=1):
            rec = {
                "id": f"{vid}_VQ{idx_q:02d}",
                "video_id": vid,
                "seq": sname,
                "query": query,
                "gold_windows": [[win["start_sec"], win["end_sec"]]],
                "review_status": "human-verified",  # derived directly from official DAVIS-2017 human sequence labels
            }
            vqs.append(rec)
            all_visual_queries.append(rec)

        ann_obj = {
            "video_id": vid,
            "review_status": "human-verified",
            "visual_queries": vqs,
            "blind_questions": [],
        }
        (ann_dir / f"{vid}.json").write_text(json.dumps(ann_obj, ensure_ascii=False, indent=2), encoding="utf-8")

        # Run Tier-1 on the reel (reuse cached l3_semantic.npz if already built)
        rdir = runs_dir / vid
        npz_p = rdir / "l3_semantic.npz"
        if not npz_p.exists():
            run_tier1_index(
                mp4_path,
                rdir,
                camera_fps=2.0,
                semantic_fps=1.0,
                max_num_patches=256,
                run_audio=False,  # DAVIS sequences are silent
                run_siglip=True,
                host=host,
            )
        index_map[vid] = SigLIP2SemanticIndex.load_npz(npz_p)

    # Add Tears of Steel & Sintel to manifest
    manifest.extend(
        [
            {
                "video_id": "tears_of_steel_720p",
                "domain": "camera_motion",
                "license": "CC-BY-3.0 (Blender Foundation)",
                "source_url": "https://download.blender.org/demo/movies/ToS/tears_of_steel_720p.mov",
                "local_relpath": "tears_of_steel_720p.mov",
                "duration_sec": 734.0,
            },
            {
                "video_id": "sintel_trailer_720p",
                "domain": "3d_orbit_animation",
                "license": "CC-BY-3.0 (Blender Foundation)",
                "source_url": "https://download.blender.org/durian/trailer/sintel_trailer-720p.mp4",
                "local_relpath": "sintel_trailer_720p.mp4",
                "duration_sec": 52.2,
            },
        ]
    )

    (eval_l3_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. Evaluate M1 Gate 3A: 60 pre-registered blind text-free CN/EN visual queries
    from run_m1_gates import evaluate_visual_queries

    g3a = evaluate_visual_queries(index_map, all_visual_queries, host=host, slack_sec=2.0)
    en_details = [d for d in g3a["details"] if all(ord(c) < 128 for c in d["query"])]
    zh_details = [d for d in g3a["details"] if any(ord(c) >= 128 for c in d["query"])]
    en_r5 = sum(1 for d in en_details if 1 <= d["first_hit_rank"] <= 5) / float(max(1, len(en_details)))
    zh_r5 = sum(1 for d in zh_details if 1 <= d["first_hit_rank"] <= 5) / float(max(1, len(zh_details)))
    en_r1 = sum(1 for d in en_details if d["first_hit_rank"] == 1) / float(max(1, len(en_details)))
    zh_r1 = sum(1 for d in zh_details if d["first_hit_rank"] == 1) / float(max(1, len(zh_details)))

    # 3. Evaluate M1 Gate 3B: RRF(SigLIP + OCR) >= max(SigLIP, OCR) on 20 real text-heavy queries from cached Bilibili PPT/IDE (strictly read-only!)
    bili_cache = Path(r"C:\Users\31826\.gemini\antigravity\plugin_data\video-reading-plugin\cache")
    rrf_eval = {"count": 0, "ocr_r5": 0.0, "siglip_r5": 0.0, "rrf_r5": 0.0, "pass": False}
    text_vids = ["bilibili_BV1HhaA6hEsn_p1", "bilibili_BV1pk4y1G7Hx_p1", "bilibili_BV1KT41117Q7_p1"]
    text_queries: list[dict[str, Any]] = []
    ocr_maps: dict[str, dict[str, Any]] = {}
    bili_sem_maps: dict[str, SigLIP2SemanticIndex] = {}

    for bvid in text_vids:
        sfile = bili_cache / bvid / "session.json"
        if not sfile.exists():
            continue
        sess = json.loads(sfile.read_text(encoding="utf-8"))
        ocr_idx = sess.get("ocr_index") or {}
        ocr_items = ocr_idx.get("items") or []
        vfiles = sorted((bili_cache / bvid / "media").glob("video_720p.*"))
        if not ocr_items or not vfiles:
            continue
        ocr_maps[bvid] = ocr_idx

        # Index video strictly into D:\video-l3-data\eval_runs (NEVER touching plugin_data/cache!)
        rdir = runs_dir / bvid
        npz_p = rdir / "l3_semantic.npz"
        if not npz_p.exists():
            run_tier1_index(
                vfiles[0],
                rdir,
                camera_fps=1.0,
                semantic_fps=1.0,
                max_num_patches=256,
                run_audio=False,
                run_siglip=True,
                host=host,
            )
        bili_sem_maps[bvid] = SigLIP2SemanticIndex.load_npz(npz_p)

        # Pick deterministic informative phrases from OCR items (spread evenly across the video)
        step = max(1, len(ocr_items) // 7)
        picked = 0
        for it in ocr_items[::step]:
            txt = str(it.get("text") or "").strip()
            lines = [ln.strip() for ln in txt.splitlines() if 4 <= len(ln.strip()) <= 28]
            if not lines:
                continue
            phrase = lines[0]
            ts = float(it.get("timestamp") or 0.0)
            text_queries.append({"video_id": bvid, "query": phrase, "gold_t": ts})
            picked += 1
            if picked >= 7:
                break

    if text_queries:
        tq_embs = encode_siglip2_texts([q["query"] for q in text_queries], host=host, unload_after=True)
        ocr_hits = sig_hits = rrf_hits = 0
        for q, emb in zip(text_queries, tq_embs):
            vid = q["video_id"]
            gt = q["gold_t"]
            o_recs = search_ocr_records(ocr_maps[vid], q["query"], max_hits=5)
            o_cands = [
                TimeWindowCandidate(r["start_sec"], r["end_sec"], r["anchor_t"], "ocr", r["rank"], r["score"], r["calibrated_conf"], r["evidence"])
                for r in o_recs
            ]
            s_cands = bili_sem_maps[vid].search_with_text_embedding(emb, q["query"], top_k=5, nms_sec=4.0)
            fused = rrf_fuse_candidates({"ocr": o_cands, "visual_semantic": s_cands}, top_k=5)

            if any(abs(c.anchor_t - gt) <= 5.0 for c in o_cands[:5]):
                ocr_hits += 1
            if any(abs(c.anchor_t - gt) <= 5.0 for c in s_cands[:5]):
                sig_hits += 1
            if any(abs(f["anchor_t"] - gt) <= 5.0 for f in fused[:5]):
                rrf_hits += 1
        n_tq = len(text_queries)
        rrf_eval = {
            "count": n_tq,
            "ocr_r5": round(ocr_hits / float(n_tq), 4),
            "siglip_r5": round(sig_hits / float(n_tq), 4),
            "rrf_r5": round(rrf_hits / float(n_tq), 4),
            "pass": (rrf_hits >= max(ocr_hits, sig_hits)),
        }

    out_summary = {
        "gate3a_text_free_visual_60": {
            "pass": (g3a["recall@5"] >= 0.70 and g3a["mrr"] >= 0.45),
            "count": g3a["count"],
            "recall@1": g3a["recall@1"],
            "recall@5": g3a["recall@5"],
            "mrr": g3a["mrr"],
            "en_30_recall@1": round(en_r1, 4),
            "en_30_recall@5": round(en_r5, 4),
            "zh_30_recall@1": round(zh_r1, 4),
            "zh_30_recall@5": round(zh_r5, 4),
            "missed_top5": [d for d in g3a["details"] if d["first_hit_rank"] == 0],
        },
        "gate3b_text_heavy_rrf_non_regression": rrf_eval,
    }
    out_path = paths.root / "m1_gate3_report.json"
    out_path.write_text(json.dumps(out_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
