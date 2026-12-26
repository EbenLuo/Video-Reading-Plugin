"""Host-side L3 Action & HOI Event Store (`<sdir>/l3/l3_action_events.json`).

Architectural Guarantee (Plan 1: Dual-Environment Decoupling):
- Pure Python 3.13 stdlib (zero torch / cv2 / numpy / PyAV imports) so Host-side indexing,
  Tier-1 hotspot seeding, Tier-2 verified track persistence, and `< 1 ms` bilingual event search
  run with zero GPU/VRAM overhead.
- Thread-safe + atomic temp-file `os.replace` writes.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from utils import ResolvedVideoTarget, build_timestamp_url, format_timestamp

SCHEMA_VERSION = "2.5.0"
_ACTION_STORE_LOCK = threading.RLock()

# Canonical L3 event_type mapping (strictly disjoint from Route-A screen events like scroll/revisit/silent_active)
_L3_EVENT_TYPE_ALIASES: dict[str, str] = {
    "l3_action": "l3_action",
    "l3_dynamic_action": "l3_action",
    "dynamic_action": "l3_action",
    "l3_verified_track": "l3_action",
    "dynamic": "l3_action",
    "action": "l3_action",
    "hoi": "hoi",
    "hand": "hoi",
    "hand_interaction": "hoi",
    "hand_object_interaction": "hoi",
    "手物交互": "hoi",
    "手部交互": "hoi",
    "手物": "hoi",
    "手部": "hoi",
    "3d_orbit": "3d_orbit",
    "camera_3d_orbit": "3d_orbit",
    "l3_3d_orbit": "3d_orbit",
    "orbit": "3d_orbit",
    "parallax": "3d_orbit",
    "3d_parallax_or_orbit": "3d_orbit",
    "3d": "3d_orbit",
    "3d视口": "3d_orbit",
    "三维视口": "3d_orbit",
    "cross_cut_reid": "cross_cut_reid",
    "reid": "cross_cut_reid",
    "re-id": "cross_cut_reid",
    "cross_cut": "cross_cut_reid",
    "cross-cut": "cross_cut_reid",
    "l3_cross_cut_action": "cross_cut_reid",
    "cross_cut_action": "cross_cut_reid",
    "跨切镜": "cross_cut_reid",
    "切镜": "cross_cut_reid",
    "重识别": "cross_cut_reid",
    "occlusion": "occlusion",
    "occlusion_recovery": "occlusion",
    "occluded": "occlusion",
    "遮挡": "occlusion",
    "跨遮挡": "occlusion",
    "acoustic_impact": "acoustic_impact",
    "av_impact": "acoustic_impact",
    "l3_av_impact": "acoustic_impact",
    "audio_impact": "acoustic_impact",
    "音画冲击": "acoustic_impact",
    "声画冲击": "acoustic_impact",
    "onset_click": "onset_click",
    "click_onset": "onset_click",
}

_PURE_ROUTE_A_EVENT_TYPES: set[str] = {
    "scroll",
    "revisit",
    "silent",
    "silent_active",
    "correction",
    "undo",
    "counterexample",
    "uncovered",
    "uncovered_screen",
    "transient",
    "blindspot",
    "deictic",
    "emphasis",
    "scene_cut",
    "local_change",
    "motion",
    "continuous_motion",
}

_BGM_GROUPS: set[str] = {"music", "bgm", "background_music", "singing", "speech", "narration"}

_DIRECTION_BILINGUAL: dict[str, str] = {
    "right": "right 向右 右移",
    "left": "left 向左 左移",
    "up": "up 向上 上移",
    "down": "down 向下 下移",
    "up-right": "up-right 右上",
    "up-left": "up-left 左上",
    "down-right": "down-right 右下",
    "down-left": "down-left 左下",
    "stationary": "stationary 静止 原地",
}

_BILINGUAL_TYPE_TOKENS: dict[str, str] = {
    "l3_action": "l3_action dynamic_action 动态 动作 运动",
    "hoi": "hoi hand hand_interaction 手物交互 手部交互 手拿 手握 手持 触碰 抓取 操作",
    "hand_interaction": "hoi hand hand_interaction 手物交互 手部交互 手拿 手握 手持 触碰 抓取 操作",
    "3d_orbit": "3d_orbit camera_3d_orbit 3d 3d视口 视口 环绕 视差 旋转视角 建模 orbit parallax",
    "cross_cut_reid": "cross_cut_reid reid cross-cut cross_cut 跨切镜 跨镜头 重识别 保号 切镜",
    "cross_cut_action": "cross_cut_action cross_cut_reid reid 跨切镜 切镜 连续动作",
    "occlusion": "occlusion 遮挡 跨遮挡 重现 被遮挡",
    "acoustic_impact": "acoustic_impact av_impact 声学 冲击 声画 物理音效",
    "onset_click": "onset_click click 瞬态 点击 鼠标 敲击 声画同步",
}

# Bidirectional CN <-> EN equivalence groups for open-world entities & L3 action concepts
_BILINGUAL_EQUIV_GROUPS: tuple[tuple[str, ...], ...] = (
    ("person", "people", "human", "pedestrian", "人", "人物", "行人"),
    ("skateboard", "skate", "滑板"),
    ("backpack", "rucksack", "knapsack", "bag", "背包", "双肩包", "书包", "包"),
    ("handbag", "purse", "tote", "手提包", "挎包"),
    ("bicycle", "bike", "cycling", "自行车", "单车"),
    ("car", "vehicle", "automobile", "sedan", "suv", "truck", "汽车", "轿车", "车辆", "卡车", "车"),
    ("motorcycle", "motorbike", "scooter", "摩托车", "机车"),
    ("dog", "puppy", "hound", "狗", "小狗", "犬"),
    ("cat", "kitten", "猫", "小猫"),
    ("ball", "sports ball", "basketball", "football", "soccer", "球", "篮球", "足球"),
    ("cup", "mug", "glass", "杯子", "水杯", "马克杯"),
    ("bottle", "flask", "瓶子", "水瓶"),
    ("cutting board", "chopping board", "board", "砧板", "菜板", "案板"),
    ("knife", "cleaver", "kitchen knife", "dagger", "刀", "菜刀", "厨刀", "小刀"),
    ("cucumber", "zucchini", "pickle", "黄瓜", "青瓜"),
    ("herb", "herbs", "parsley", "cilantro", "coriander", "mint", "basil", "香草", "欧芹", "香菜", "薄荷"),
    ("pan", "pot", "wok", "bowl", "锅", "平底锅", "炒锅", "碗"),
    ("wrench", "spanner", "screwdriver", "hammer", "pliers", "tool", "扳手", "螺丝刀", "锤子", "钳子", "工具"),
    ("phone", "cell phone", "smartphone", "mobile", "手机", "智能手机"),
    ("laptop", "notebook", "computer", "keyboard", "mouse", "电脑", "笔记本电脑", "键盘", "鼠标"),
    ("helmet", "hard hat", "头盔", "安全帽"),
    (
        "rifle",
        "machine gun",
        "assault rifle",
        "sniper",
        "gun",
        "pistol",
        "firearm",
        "weapon",
        "步枪",
        "机枪",
        "突击步枪",
        "狙击枪",
        "手枪",
        "枪",
        "枪械",
        "武器",
    ),
    ("guitar", "violin", "piano", "instrument", "吉他", "小提琴", "钢琴", "乐器"),
    ("book", "paper", "document", "书", "书本", "纸", "文档"),
    ("box", "carton", "package", "parcel", "crate", "箱子", "盒子", "包裹", "纸箱"),
    ("chair", "seat", "stool", "table", "desk", "椅子", "座椅", "桌子", "书桌"),
    ("drone", "quadcopter", "uav", "无人机", "航拍机"),
    ("boat", "ship", "kayak", "canoe", "sailboat", "yacht", "watercraft", "船", "小船", "皮划艇", "帆船", "游艇"),
    ("surfboard", "surfing", "冲浪板", "冲浪"),
    ("snowboard", "ski", "skis", "滑雪板", "单板", "双板"),
    ("bus", "coach", "minibus", "公交车", "巴士", "大巴"),
    ("horse", "pony", "stallion", "马", "骏马", "小马"),
    ("bird", "eagle", "duck", "swan", "goose", "pigeon", "鸟", "小鸟", "飞鸟", "老鹰", "鸭子", "天鹅"),
    ("racket", "tennis racket", "badminton racket", "网球拍", "球拍", "羽毛球拍"),
    ("umbrella", "parasol", "雨伞", "伞"),
    ("flatbread", "pizza", "dough", "pancake", "tortilla", "naan", "大饼", "薄饼", "面饼", "披萨", "烙饼"),
    ("spatula", "turner", "ladle", "scoop", "锅铲", "铲子", "炒勺"),
    ("hand", "hoi", "hand_interaction", "手", "手拿", "手握", "手持", "手物交互", "手部交互"),
    ("3d", "orbit", "3d_orbit", "parallax", "3d视口", "视口", "环绕", "视差", "建模"),
    ("reid", "cross_cut_reid", "cross_cut", "跨切镜", "重识别", "跨镜头", "保号"),
    ("occlusion", "occluded", "遮挡", "跨遮挡", "被遮挡"),
    ("approaching", "approach", "逼近", "靠近", "迎面", "走近", "3d逼近"),
    ("receding", "recede", "远离", "远去", "退远", "3d远离"),
    ("camera_zoom_only", "optical_zoom", "镜头变焦", "光学变焦"),
)

_BOILERPLATE_RE = re.compile(r"\b(?:zoom_mode|zoom_timestamps|l3_track|l3_bundle|panorama)\b", re.IGNORECASE)
_QUERY_SPLIT_RE = re.compile(r"[\s,;|/，；、]+")
_PURE_ASCII_TOK_RE = re.compile(r"^[a-z0-9_-]+$")
_ALLOWED_SHORT_ASCII: set[str] = {"3d", "up", "vr", "ar", "ui", "pc", "tv"}
_QUERY_STOP_ASCII: set[str] = {
    "mode",
    "zoom",
    "zoom_mode",
    "zoom_timestamps",
    "panorama",
    "the",
    "and",
    "for",
    "with",
    "from",
    "into",
    "over",
    "under",
    "some",
    "this",
    "that",
    "here",
    "there",
    "look",
    "watch",
    "notice",
    "about",
    "have",
    "has",
    "are",
    "was",
    "were",
}


def _ascii_word_in_text(term: str, text_low: str) -> bool:
    """Matches an ASCII token on strict alphanumeric word boundaries (`act` != `action`, `3d` == `3d视口`)."""
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text_low))


def _strip_boilerplate(text: str) -> str:
    return _BOILERPLATE_RE.sub(" ", text or "")


def _format_hms_always(seconds: float) -> str:
    val = _safe_float(seconds, 0.0)
    total = 0 if val < 0 else int(val)
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def _format_zoom_span(start_sec: float, end_sec: float) -> str:
    """Formats `[start_sec, end_sec]` using symmetric `HH:MM:SS-HH:MM:SS` whenever `end_sec >= 3600`."""
    st = max(0.0, _safe_float(start_sec, 0.0))
    en = max(st, _safe_float(end_sec, st))
    if int(en) >= 3600 or int(st) >= 3600:
        return f"{_format_hms_always(st)}-{_format_hms_always(en)}"
    return f"{format_timestamp(st)}-{format_timestamp(en)}"


_EVENT_TYPE_SPLIT_RE = re.compile(r"[,|;，]+")
_LEGACY_DEICTIC_RE = re.compile(
    r"(?:看这里|注意看|注意这|看我手|拿起|旋转|拖动|点击|按住|观察|演示|"
    r"\b(?:watch|look\s+at|notice|grab|rotate|orbit|drag|hold|press)\b)",
    re.IGNORECASE,
)


def _parse_l3_event_types(event_type: str) -> list[str]:
    """Splits single or multi-token `event_type` (`"hoi,3d_orbit"`) into canonical L3 event types."""
    raw = (event_type or "").strip().lower()
    if not raw:
        return []
    tokens = [t.strip() for t in _EVENT_TYPE_SPLIT_RE.split(raw) if t.strip()]
    out: list[str] = []
    for tok in tokens:
        if tok in _PURE_ROUTE_A_EVENT_TYPES:
            continue
        if tok == "all":
            if "all" not in out:
                out.append("all")
        elif tok in _L3_EVENT_TYPE_ALIASES:
            canon = _L3_EVENT_TYPE_ALIASES[tok]
            if canon not in out:
                out.append(canon)
    return out


def action_events_path(sdir: Path) -> Path:
    """Returns `<sdir>/l3/l3_action_events.json`."""
    return Path(sdir) / "l3" / "l3_action_events.json"


def is_l3_event_type(event_type: str) -> bool:
    """Returns True ONLY when `event_type` contains at least one L3 dynamic/HOI/3D/Re-ID/acoustic event type."""
    parsed = _parse_l3_event_types(event_type)
    return any(t != "all" for t in parsed)


def load_action_events(sdir: Path) -> dict[str, Any]:
    """Safely loads `<sdir>/l3/l3_action_events.json` (returns empty schema if missing/corrupt)."""
    p = action_events_path(sdir)
    with _ACTION_STORE_LOCK:
        if not p.is_file():
            return {"schema_version": SCHEMA_VERSION, "events": []}
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {"schema_version": SCHEMA_VERSION, "events": []}
    if not isinstance(obj, dict) or not isinstance(obj.get("events"), list):
        return {"schema_version": SCHEMA_VERSION, "events": []}
    clean_events = [e for e in obj["events"] if isinstance(e, dict)]
    out = dict(obj)
    out.setdefault("schema_version", SCHEMA_VERSION)
    out["events"] = clean_events
    return out


def _save_action_events_atomic(sdir: Path, payload: dict[str, Any]) -> None:
    target_p = action_events_path(sdir)
    l3_dir = target_p.parent
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    with _ACTION_STORE_LOCK:
        l3_dir.mkdir(parents=True, exist_ok=True)
        tmp_p = l3_dir / f"l3_action_events.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            tmp_p.write_text(text, encoding="utf-8")
            os.replace(tmp_p, target_p)
        except OSError:
            try:
                if tmp_p.exists():
                    tmp_p.unlink()
            except OSError:
                pass


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _interval_iou(a_st: float, a_en: float, b_st: float, b_en: float) -> float:
    a0, a1 = min(a_st, a_en), max(a_st + 0.5, a_en)
    b0, b1 = min(b_st, b_en), max(b_st + 0.5, b_en)
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    if inter <= 0.0:
        return 0.0
    union = max(1e-6, (a1 - a0) + (b1 - b0) - inter)
    return inter / union


def _intervals_overlap_or_near(
    a_st: float,
    a_en: float,
    b_st: float,
    b_en: float,
    *,
    min_iou: float = 0.35,
    max_center_dist: float = 4.0,
) -> bool:
    c_a = 0.5 * (a_st + a_en)
    c_b = 0.5 * (b_st + b_en)
    if abs(c_a - c_b) <= max_center_dist:
        return True
    return _interval_iou(a_st, a_en, b_st, b_en) >= min_iou


def _dedup_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        s = str(raw or "").strip()
        if not s:
            continue
        k = s.lower()
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out


def _expand_bilingual_equivalents(structured_tokens: list[str], free_text_low: str) -> list[str]:
    """Expands structured entity/event tokens (plus >=2-char CJK terms in free text) via `_BILINGUAL_EQUIV_GROUPS`."""
    struct_low = " | ".join(t.strip().lower() for t in structured_tokens if t and t.strip())
    struct_exact = {t.strip().lower() for t in structured_tokens if t and t.strip()}
    additions: list[str] = []
    for grp in _BILINGUAL_EQUIV_GROUPS:
        hit = False
        for syn in grp:
            s_low = syn.lower()
            if _PURE_ASCII_TOK_RE.fullmatch(s_low) or " " in s_low:
                if s_low in struct_exact or (struct_low and _ascii_word_in_text(s_low, struct_low)):
                    hit = True
                    break
            else:
                if s_low in struct_exact or (len(s_low) >= 2 and (s_low in struct_low or s_low in free_text_low)):
                    hit = True
                    break
        if hit:
            additions.extend(grp)
    return additions


def _build_search_text(
    *,
    kind: str,
    event_types: list[str],
    camera_mode: str,
    entities: list[str],
    hoi_interactions: list[dict[str, Any]],
    audio_tags: list[str],
    direction: str,
    summary_zh: str,
    extra_text: str = "",
) -> str:
    clean_summary = _strip_boilerplate(summary_zh)
    clean_extra = _strip_boilerplate(extra_text)
    parts: list[str] = [kind, camera_mode, clean_summary, clean_extra]
    parts.extend(event_types)
    for et in event_types:
        et_low = et.lower()
        if et_low in _BILINGUAL_TYPE_TOKENS:
            parts.append(_BILINGUAL_TYPE_TOKENS[et_low])
    if camera_mode == "3d_parallax_or_orbit" or kind == "l3_3d_orbit":
        parts.append(_BILINGUAL_TYPE_TOKENS["3d_orbit"])
    if kind == "l3_av_impact":
        parts.append(_BILINGUAL_TYPE_TOKENS["acoustic_impact"])
    parts.extend(entities)
    hoi_labels: list[str] = []
    for h in hoi_interactions:
        lbl = str(h.get("label") or "").strip()
        if lbl:
            hoi_labels.append(lbl)
        h_dir = str(h.get("direction") or "").lower()
        parts.append(f"{lbl} [hand]")
        parts.append(_BILINGUAL_TYPE_TOKENS["hoi"])
        if h_dir:
            parts.append(_DIRECTION_BILINGUAL.get(h_dir, h_dir))
    parts.extend(audio_tags)
    if direction:
        parts.append(_DIRECTION_BILINGUAL.get(direction.lower(), direction))

    structured_pool = list(entities) + hoi_labels + list(event_types) + list(audio_tags) + ([camera_mode] if camera_mode else [])
    if hoi_interactions:
        structured_pool.append("hoi")
    free_low = f"{clean_summary} {clean_extra}".lower()
    parts.extend(_expand_bilingual_equivalents(structured_pool, free_low))

    joined = _strip_boilerplate(" ".join(str(p) for p in parts if p))
    return re.sub(r"\s+", " ", joined).strip().lower()


def _is_non_bgm_physical_audio_event(ev: Any) -> bool:
    if isinstance(ev, str):
        s_low = ev.strip().lower()
        return bool(s_low) and ("music" not in s_low) and ("bgm" not in s_low) and ("音乐" not in s_low)
    if not isinstance(ev, dict):
        return False
    grp = str(ev.get("group") or "").strip().lower()
    top_lbl = str(ev.get("top_label") or "").strip().lower()
    lbl_zh = str(ev.get("label_zh") or "").strip()
    if grp in _BGM_GROUPS or "music" in grp or "music" in top_lbl or "singing" in top_lbl:
        return False
    if "音乐" in lbl_zh or "BGM" in lbl_zh.upper():
        return False
    return True


def backfill_legacy_tier1_hotspots(
    t1_data: dict[str, Any],
    speech_cues: list[dict[str, Any]] | None = None,
    duration_sec: float = 0.0,
) -> list[dict[str, Any]]:
    """Upgrades a pre-v2.5 (`v2.4.0`) `l3_tier1.json` in `< 5 ms` on CPU by deriving `action_hotspots`
    from cached `camera_motion.shots`, `audio_summary` (`events` & `onset_visual_clicks`),
    `semantic_summary.novelty_peaks`, and optional `speech_cues` — zero GPU Worker re-run required."""
    if not isinstance(t1_data, dict):
        return []
    existing_hs = t1_data.get("action_hotspots")
    if isinstance(existing_hs, list):
        return existing_hs

    cam = t1_data.get("camera_motion") if isinstance(t1_data.get("camera_motion"), dict) else {}
    aud = t1_data.get("audio_summary") if isinstance(t1_data.get("audio_summary"), dict) else {}
    sem = t1_data.get("semantic_summary") if isinstance(t1_data.get("semantic_summary"), dict) else {}
    shots = [s for s in (cam.get("shots") or []) if isinstance(s, dict)]
    cut_ts = sorted(_safe_float(t, -1.0) for t in (cam.get("cut_timestamps") or []) if _safe_float(t, -1.0) >= 0.0)
    aud_evs = [
        e for e in (aud.get("events") or []) if isinstance(e, dict) and _is_non_bgm_physical_audio_event(e)
    ]
    clicks = [c for c in (aud.get("onset_visual_clicks") or []) if isinstance(c, dict) and c.get("t") is not None]
    nov_peaks = [p for p in (sem.get("novelty_peaks") or []) if isinstance(p, dict) and p.get("t") is not None]
    cues = [c for c in (speech_cues or []) if isinstance(c, dict) and str(c.get("text") or "").strip()]

    max_shot_end = max((_safe_float(s.get("end_sec"), 0.0) for s in shots), default=0.0)
    dur = max(
        _safe_float(duration_sec, 0.0),
        _safe_float((t1_data.get("video_meta") or {}).get("duration_sec"), 0.0),
        _safe_float(aud.get("duration_sec"), 0.0),
        max_shot_end,
    )

    def _clamp_win(st_v: float, en_v: float) -> tuple[float, float]:
        s0 = max(0.0, st_v)
        e0 = max(s0 + 3.5, en_v)
        if e0 - s0 > 10.0:
            mid = 0.5 * (s0 + e0)
            s0, e0 = max(0.0, mid - 5.0), mid + 5.0
        if dur > 1.0:
            e0 = min(dur, e0)
            if e0 - s0 < min(3.0, dur):
                s0 = max(0.0, e0 - min(4.5, dur))
        return round(s0, 3), round(max(s0 + 0.5, e0), 3)

    raw_cands: list[dict[str, Any]] = []

    # 1. 3D parallax / viewport orbit & high-motion shots
    for sh in shots:
        s_st = _safe_float(sh.get("start_sec"), 0.0)
        s_en = _safe_float(sh.get("end_sec"), s_st)
        span = s_en - s_st
        if span < 1.2:
            continue
        c_mode = str(sh.get("camera_mode") or "static_2d").strip()
        m_mean = _safe_float(sh.get("motion_energy_mean"), 0.0)
        m_max = _safe_float(sh.get("motion_energy_max"), m_mean)
        conf = _safe_float(sh.get("confidence"), 0.78)
        pk = round(0.5 * (s_st + s_en), 3)
        if c_mode == "3d_parallax_or_orbit" and span >= 1.5:
            w_st, w_en = _clamp_win(s_st, min(s_en, s_st + 9.0))
            raw_cands.append(
                {
                    "start_sec": w_st,
                    "end_sec": w_en,
                    "peak_sec": round(min(w_en, max(w_st, pk)), 3),
                    "score": 0.82 + min(0.09, 0.06 * conf + 0.05 * m_max),
                    "kind": "l3_3d_orbit",
                    "camera_mode": c_mode,
                    "event_tags": ["l3_action", "3d_orbit"],
                    "audio_tags": [],
                    "why_zh": f"L3 动态焦点（3D 视口环绕/视差，时长 {w_en - w_st:.1f}s）",
                    "signals": {"motion": round(m_max, 3), "camera_conf": round(conf, 3)},
                }
            )
        elif m_max >= 0.14 or (c_mode in ("handheld_shaky", "planar_pan_zoom") and m_mean >= 0.10):
            w_st, w_en = _clamp_win(pk - 3.0, pk + 3.0)
            raw_cands.append(
                {
                    "start_sec": w_st,
                    "end_sec": w_en,
                    "peak_sec": pk,
                    "score": 0.76 + min(0.14, 0.25 * m_max),
                    "kind": "l3_dynamic_action",
                    "camera_mode": c_mode,
                    "event_tags": ["l3_action"],
                    "audio_tags": [],
                    "why_zh": f"L3 高动态镜头区间（相机模式 {c_mode}）",
                    "signals": {"motion": round(m_max, 3)},
                }
            )

    # 2. Rapid multi-cut action montage clusters (>=2 cuts within 5.5s)
    for idx_c in range(len(cut_ts) - 1):
        c0 = cut_ts[idx_c]
        near_cuts = [c for c in cut_ts[idx_c:] if c - c0 <= 5.5]
        if len(near_cuts) >= 2:
            w_st, w_en = _clamp_win(c0 - 1.5, near_cuts[-1] + 2.0)
            pk = round(0.5 * (w_st + w_en), 3)
            raw_cands.append(
                {
                    "start_sec": w_st,
                    "end_sec": w_en,
                    "peak_sec": pk,
                    "score": min(0.90, 0.79 + 0.03 * len(near_cuts)),
                    "kind": "l3_cross_cut_action",
                    "camera_mode": str(cam.get("dominant_mode") or "scene_cut"),
                    "event_tags": ["l3_action", "cross_cut_reid"],
                    "audio_tags": [],
                    "why_zh": f"L3 跨切镜连续动作区间（含 {len(near_cuts)} 次快速切镜）",
                    "signals": {"cut_count": len(near_cuts)},
                }
            )

    # 3. Physical non-BGM acoustic events & onset-visual clicks
    for aev in aud_evs:
        prob = _safe_float(aev.get("peak_prob"), 0.0)
        if prob < 0.25:
            continue
        a_st = _safe_float(aev.get("start_sec"), 0.0)
        a_en = max(a_st + 1.0, _safe_float(aev.get("end_sec"), a_st + 2.0))
        pk = round(_safe_float(aev.get("peak_sec"), 0.5 * (a_st + a_en)), 3)
        w_st, w_en = _clamp_win(a_st - 1.5, a_en + 1.5)
        top_lbl = str(aev.get("top_label") or aev.get("group") or "impact").strip()
        lbl_zh = str(aev.get("label_zh") or top_lbl).strip()
        tags = ["l3_action", "acoustic_impact"]
        if "click" in top_lbl.lower():
            tags.append("onset_click")
        raw_cands.append(
            {
                "start_sec": w_st,
                "end_sec": w_en,
                "peak_sec": round(min(w_en, max(w_st, pk)), 3),
                "score": 0.77 + min(0.16, 0.20 * prob),
                "kind": "l3_av_impact",
                "camera_mode": str(cam.get("dominant_mode") or "static_2d"),
                "event_tags": tags,
                "audio_tags": [top_lbl],
                "why_zh": f"L3 声画物理事件焦点（{lbl_zh}: {top_lbl}, p={prob:.2f}）",
                "signals": {"audio_prob": round(prob, 3)},
            }
        )

    for clk in clicks[:16]:
        t_c = round(_safe_float(clk.get("t"), 0.0), 3)
        w_st, w_en = _clamp_win(t_c - 2.0, t_c + 3.0)
        raw_cands.append(
            {
                "start_sec": w_st,
                "end_sec": w_en,
                "peak_sec": t_c,
                "score": 0.79,
                "kind": "l3_av_impact",
                "camera_mode": str(cam.get("dominant_mode") or "static_2d"),
                "event_tags": ["l3_action", "onset_click"],
                "audio_tags": ["Clicking"],
                "why_zh": "L3 声画同步瞬态点击焦点",
                "signals": {"onset_click": True},
            }
        )

    # 4. Semantic novelty peaks
    for npk in nov_peaks[:16]:
        nz = _safe_float(npk.get("novelty_z"), 0.0)
        if nz < 1.8:
            continue
        t_n = round(_safe_float(npk.get("t"), 0.0), 3)
        w_st, w_en = _clamp_win(t_n - 2.5, t_n + 3.0)
        raw_cands.append(
            {
                "start_sec": w_st,
                "end_sec": w_en,
                "peak_sec": t_n,
                "score": 0.75 + min(0.14, (nz - 1.5) * 0.05),
                "kind": "l3_dynamic_action",
                "camera_mode": str(cam.get("dominant_mode") or "static_2d"),
                "event_tags": ["l3_action"],
                "audio_tags": [],
                "why_zh": f"L3 视觉语义突变焦点（novelty_z={nz:.2f}）",
                "signals": {"novelty_z": round(nz, 3)},
            }
        )

    if not raw_cands:
        return []

    # Enrich candidates with co-occurring audio / novelty / deictic speech signals within +-3.5s
    for cand in raw_cands:
        pk = cand["peak_sec"]
        bonus = 0.0
        for aev in aud_evs:
            apk = _safe_float(aev.get("peak_sec"), _safe_float(aev.get("start_sec"), -99.0))
            if abs(apk - pk) <= 3.5:
                bonus += 0.03
                tl = str(aev.get("top_label") or "").strip()
                if tl and tl not in cand["audio_tags"]:
                    cand["audio_tags"].append(tl)
                if "acoustic_impact" not in cand["event_tags"]:
                    cand["event_tags"].append("acoustic_impact")
                break
        if any(abs(_safe_float(c.get("t"), -99.0) - pk) <= 2.5 for c in clicks):
            bonus += 0.02
            if "onset_click" not in cand["event_tags"]:
                cand["event_tags"].append("onset_click")
        if any(abs(_safe_float(p.get("t"), -99.0) - pk) <= 3.0 for p in nov_peaks):
            bonus += 0.02
        speech_snip = ""
        for cue in cues:
            c_st = _safe_float(cue.get("start"), -99.0)
            c_en = _safe_float(cue.get("end"), c_st + 2.0)
            if c_st - 2.0 <= pk <= c_en + 2.0:
                txt = str(cue.get("text") or "").strip()
                if _LEGACY_DEICTIC_RE.search(txt):
                    speech_snip = txt[:64]
                    bonus += 0.03
                    if "deictic_action" not in cand["event_tags"]:
                        cand["event_tags"].append("deictic_action")
                    break
        cand["speech_snippet"] = speech_snip
        cand["score"] = round(max(0.72, min(0.96, cand["score"] + bonus)), 3)

    # Temporal NMS & budget cap
    raw_cands.sort(key=lambda c: (-c["score"], c["start_sec"]))
    budget = min(16, max(4, int(dur // 45.0) + 4)) if dur > 0 else 8
    kept: list[dict[str, Any]] = []
    for cand in raw_cands:
        if len(kept) >= budget:
            break
        if any(
            _intervals_overlap_or_near(
                cand["start_sec"],
                cand["end_sec"],
                prev["start_sec"],
                prev["end_sec"],
                min_iou=0.35,
                max_center_dist=4.5,
            )
            for prev in kept
        ):
            continue
        kept.append(cand)

    kept.sort(key=lambda c: c["start_sec"])
    hotspots: list[dict[str, Any]] = []
    for idx, c in enumerate(kept, start=1):
        st_s, en_s = c["start_sec"], c["end_sec"]
        hotspots.append(
            {
                "hotspot_id": f"l3_hs_{idx:02d}",
                "start_sec": st_s,
                "end_sec": en_s,
                "peak_sec": c["peak_sec"],
                "score": c["score"],
                "kind": c["kind"],
                "camera_mode": c["camera_mode"],
                "event_tags": _dedup_preserve(c["event_tags"]),
                "audio_tags": _dedup_preserve(c["audio_tags"]),
                "speech_snippet": c.get("speech_snippet", ""),
                "signals": c.get("signals") or {},
                "recommended_zoom_timestamps": _format_zoom_span(st_s, en_s),
                "recommended_zoom_mode": "l3_track",
                "why_zh": c["why_zh"],
            }
        )
    return hotspots


def seed_action_events_from_tier1(
    sdir: Path,
    video_key: str,
    t1_data: dict[str, Any],
    force_replace_tier1: bool = False,
) -> dict[str, Any]:
    """Seeds `<sdir>/l3/l3_action_events.json` from `l3_tier1.json` (`action_hotspots` + standalone physical audio/3D shots).

    Preserves all existing `source_tier == "tier2_verified"` records unless `force_replace_tier1=True`.
    """
    t1 = t1_data or {}
    with _ACTION_STORE_LOCK:
        existing = load_action_events(sdir)
        preserved_t2: list[dict[str, Any]] = (
            []
            if force_replace_tier1
            else [e for e in (existing.get("events") or []) if e.get("source_tier") == "tier2_verified"]
        )

        t1_events: list[dict[str, Any]] = []

        # 1. Primary `action_hotspots` produced by Tier-1 active foveation scorer
        for idx, hs in enumerate(t1.get("action_hotspots") or [], start=1):
            if not isinstance(hs, dict):
                continue
            hs_id = str(hs.get("hotspot_id") or f"l3_hs_{idx:02d}").strip()
            ev_id = hs_id if hs_id.startswith("t1_") else f"t1_{hs_id}"
            st = round(max(0.0, _safe_float(hs.get("start_sec", hs.get("start", 0.0)))), 3)
            en = round(max(st, _safe_float(hs.get("end_sec", hs.get("end", st)))), 3)
            pk = round(_safe_float(hs.get("peak_sec"), 0.5 * (st + en)), 3)
            score = round(max(0.0, min(1.0, _safe_float(hs.get("score"), 0.85))), 4)
            kind = str(hs.get("kind") or "l3_dynamic_action").strip()
            cam_mode = str(hs.get("camera_mode") or "").strip()

            raw_tags = [str(t).strip() for t in (hs.get("event_tags") or hs.get("event_types") or []) if str(t).strip()]
            audio_tags = _dedup_preserve(
                [str(a) for a in (hs.get("audio_tags") or []) if _is_non_bgm_physical_audio_event(str(a))]
            )
            ev_types = ["l3_action"] + raw_tags
            if kind == "l3_3d_orbit" or cam_mode == "3d_parallax_or_orbit":
                ev_types.append("3d_orbit")
            if kind == "l3_av_impact" or audio_tags:
                ev_types.append("acoustic_impact")
            if any("click" in t.lower() for t in audio_tags):
                ev_types.append("onset_click")
            if kind == "l3_cross_cut_action":
                ev_types.append("cross_cut_reid")
            ev_types = _dedup_preserve(ev_types)

            z_end = max(st + 2.0, en)
            rec_zoom = str(hs.get("recommended_zoom_timestamps") or _format_zoom_span(st, z_end))
            rec_mode = str(hs.get("recommended_zoom_mode") or "l3_track")
            why_zh = str(hs.get("why_zh") or hs.get("summary_zh") or "L3 动态焦点区间").strip()

            # For `tier1_hotspot`, NEVER dump raw `speech_snippet` prose (or spoken quotes inside `why_zh`) into `search_text`;
            # only index structured `kind`, `event_types`, `camera_mode`, `audio_tags`, and bilingual action/concept tags.
            search_txt = _build_search_text(
                kind=kind,
                event_types=ev_types,
                camera_mode=cam_mode,
                entities=[],
                hoi_interactions=[],
                audio_tags=audio_tags,
                direction="",
                summary_zh="",
                extra_text="",
            )
            t1_events.append(
                {
                    "event_id": ev_id,
                    "hotspot_id": hs_id,
                    "source_tier": "tier1_hotspot",
                    "start_sec": st,
                    "end_sec": en,
                    "anchor_t": pk,
                    "score": score,
                    "kind": kind,
                    "event_types": ev_types,
                    "camera_mode": cam_mode,
                    "entities": [],
                    "hoi_interactions": [],
                    "audio_tags": audio_tags,
                    "direction": "",
                    "cross_cut_reid_count": 0,
                    "occlusion_count": 0,
                    "recommended_zoom_timestamps": rec_zoom,
                    "recommended_zoom_mode": rec_mode,
                    "summary_zh": why_zh,
                    "search_text": search_txt,
                }
            )

        # 2. Standalone high-confidence non-BGM physical audio events (`peak_prob >= 0.45`) not overlapped by hotspots
        aud_events = ((t1.get("audio_summary") or {}).get("events")) or []
        cand_aud = [
            ev
            for ev in aud_events
            if isinstance(ev, dict)
            and _safe_float(ev.get("peak_prob"), 0.0) >= 0.45
            and _is_non_bgm_physical_audio_event(ev)
        ]
        cand_aud.sort(key=lambda e: -_safe_float(e.get("peak_prob"), 0.0))
        added_aud = 0
        for ev in cand_aud:
            if added_aud >= 6:
                break
            a_st = max(0.0, _safe_float(ev.get("start_sec", ev.get("peak_sec", 0.0))))
            a_en = max(a_st + 1.0, _safe_float(ev.get("end_sec"), a_st + 2.0))
            a_pk = _safe_float(ev.get("peak_sec"), 0.5 * (a_st + a_en))
            if any(_intervals_overlap_or_near(a_st, a_en, ex["start_sec"], ex["end_sec"]) for ex in t1_events):
                continue
            prob = _safe_float(ev.get("peak_prob"), 0.45)
            grp = str(ev.get("group") or "impact").strip()
            top_lbl = str(ev.get("top_label") or grp).strip()
            lbl_zh = str(ev.get("label_zh") or grp).strip()
            audio_tags = _dedup_preserve([top_lbl, lbl_zh, grp])
            ev_types_raw = ["l3_action", "acoustic_impact", grp]
            if any("click" in t.lower() for t in audio_tags):
                ev_types_raw.append("onset_click")
            ev_types = _dedup_preserve(ev_types_raw)
            z_st = max(0.0, a_st - 1.0)
            z_en = max(z_st + 4.0, a_en + 1.5)
            rec_zoom = _format_zoom_span(z_st, z_en)
            summary_zh = f"L3 高置信声学物理事件：{lbl_zh}（{top_lbl}, p={prob:.2f}）"
            aud_hs_id = f"aud_{int(round(a_pk * 1000))}"
            t1_events.append(
                {
                    "event_id": f"t1_{aud_hs_id}",
                    "hotspot_id": aud_hs_id,
                    "source_tier": "tier1_hotspot",
                    "start_sec": round(a_st, 3),
                    "end_sec": round(a_en, 3),
                    "anchor_t": round(a_pk, 3),
                    "score": round(min(0.92, max(0.72, prob)), 4),
                    "kind": "l3_av_impact",
                    "event_types": ev_types,
                    "camera_mode": "",
                    "entities": [],
                    "hoi_interactions": [],
                    "audio_tags": audio_tags,
                    "direction": "",
                    "cross_cut_reid_count": 0,
                    "occlusion_count": 0,
                    "recommended_zoom_timestamps": rec_zoom,
                    "recommended_zoom_mode": "l3_track",
                    "summary_zh": summary_zh,
                    "search_text": _build_search_text(
                        kind="l3_av_impact",
                        event_types=ev_types,
                        camera_mode="",
                        entities=[],
                        hoi_interactions=[],
                        audio_tags=audio_tags,
                        direction="",
                        summary_zh="",
                    ),
                }
            )
            added_aud += 1

        # 3. Standalone `3d_parallax_or_orbit` shots (`duration >= 2.5s`) not overlapped by hotspots
        shots = ((t1.get("camera_motion") or {}).get("shots")) or []
        orbit_shots: list[tuple[float, dict[str, Any]]] = []
        for sh in shots:
            if not isinstance(sh, dict):
                continue
            sh_mode = str(sh.get("camera_mode") or sh.get("motion_type") or sh.get("mode") or "").strip()
            if sh_mode != "3d_parallax_or_orbit":
                continue
            s_st = max(0.0, _safe_float(sh.get("start_sec"), 0.0))
            s_en = _safe_float(sh.get("end_sec"), s_st)
            dur = s_en - s_st
            if dur >= 2.5:
                energy = _safe_float(sh.get("motion_energy_mean"), 1.0)
                conf = _safe_float(sh.get("confidence"), 0.8)
                orbit_shots.append((conf * math.log1p(dur) * (1.0 + 0.1 * energy), sh))
        orbit_shots.sort(key=lambda pair: -pair[0])
        added_orb = 0
        for _, sh in orbit_shots:
            if added_orb >= 6:
                break
            s_st = round(max(0.0, _safe_float(sh.get("start_sec"), 0.0)), 3)
            s_en = round(max(s_st + 2.5, _safe_float(sh.get("end_sec"), s_st + 2.5)), 3)
            if any(_intervals_overlap_or_near(s_st, s_en, ex["start_sec"], ex["end_sec"]) for ex in t1_events):
                continue
            s_pk = round(0.5 * (s_st + s_en), 3)
            conf = _safe_float(sh.get("confidence"), 0.82)
            z_en = min(s_en, s_st + 12.0)
            rec_zoom = _format_zoom_span(s_st, z_en)
            summary_zh = f"L3 3D 视口环绕/视差镜头（时长 {s_en - s_st:.1f}s，置信度 {conf:.2f}）"
            ev_types = ["l3_action", "3d_orbit"]
            orb_hs_id = f"orb_{int(round(s_st * 1000))}_{int(round(s_en * 1000))}"
            t1_events.append(
                {
                    "event_id": f"t1_{orb_hs_id}",
                    "hotspot_id": orb_hs_id,
                    "source_tier": "tier1_hotspot",
                    "start_sec": s_st,
                    "end_sec": s_en,
                    "anchor_t": s_pk,
                    "score": round(min(0.91, max(0.74, conf)), 4),
                    "kind": "l3_3d_orbit",
                    "event_types": ev_types,
                    "camera_mode": "3d_parallax_or_orbit",
                    "entities": [],
                    "hoi_interactions": [],
                    "audio_tags": [],
                    "direction": "",
                    "cross_cut_reid_count": 0,
                    "occlusion_count": 0,
                    "recommended_zoom_timestamps": rec_zoom,
                    "recommended_zoom_mode": "l3_track",
                    "summary_zh": summary_zh,
                    "search_text": _build_search_text(
                        kind="l3_3d_orbit",
                        event_types=ev_types,
                        camera_mode="3d_parallax_or_orbit",
                        entities=[],
                        hoi_interactions=[],
                        audio_tags=[],
                        direction="",
                        summary_zh="",
                    ),
                }
            )
            added_orb += 1

        merged = preserved_t2 + t1_events
        merged.sort(
            key=lambda e: (
                0 if e.get("source_tier") == "tier2_verified" else 1,
                _safe_float(e.get("start_sec"), 0.0),
                -_safe_float(e.get("score"), 0.0),
            )
        )
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "video_key": video_key,
            "updated_at": round(time.time(), 3),
            "events": merged,
        }
        _save_action_events_atomic(sdir, payload)
        return payload


def upsert_tier2_verified_event(
    sdir: Path,
    video_key: str,
    t2_result: dict[str, Any],
) -> dict[str, Any] | None:
    """Extracts open-world entities, `[hand]` HOI interactions, camera motion, and Re-ID/occlusion stats
    from a completed Tier-2 `l3_track` result and atomically upserts into `l3_action_events.json`."""
    if not isinstance(t2_result, dict) or not t2_result:
        return None

    bundle = t2_result.get("clip_bundle") if isinstance(t2_result.get("clip_bundle"), dict) else {}
    sidecar = (
        t2_result.get("sidecar")
        if isinstance(t2_result.get("sidecar"), dict)
        else (bundle.get("sidecar") if isinstance(bundle.get("sidecar"), dict) else {})
    )
    if not sidecar and bundle.get("sidecar_path") and Path(str(bundle["sidecar_path"])).is_file():
        try:
            loaded_sc = json.loads(Path(str(bundle["sidecar_path"])).read_text(encoding="utf-8"))
            if isinstance(loaded_sc, dict):
                sidecar = loaded_sc
        except Exception:
            sidecar = {}

    win = t2_result.get("window") or sidecar.get("window") or {}
    st_raw = (
        win.get("start_sec")
        if win.get("start_sec") is not None
        else win.get("actual_start_sec", win.get("requested_start_sec", t2_result.get("start_sec", 0.0)))
    )
    en_raw = (
        win.get("end_sec")
        if win.get("end_sec") is not None
        else win.get("actual_end_sec", win.get("requested_end_sec", t2_result.get("end_sec", st_raw)))
    )
    st = round(max(0.0, _safe_float(st_raw, 0.0)), 3)
    en = round(_safe_float(en_raw, st), 3)
    if en <= st:
        return None

    cam = t2_result.get("camera_motion") or sidecar.get("camera_motion") or {}
    flow = t2_result.get("dense_flow") or cam.get("dense_flow") or {}
    et_block = t2_result.get("entities_tracking") if isinstance(t2_result.get("entities_tracking"), dict) else {}
    pts = t2_result.get("point_tracking") or sidecar.get("point_tracking") or sidecar.get("tracks_summary") or {}

    raw_entities = et_block.get("entities")
    if raw_entities is None:
        sc_ents = sidecar.get("entities")
        if isinstance(sc_ents, list):
            raw_entities = sc_ents
        elif isinstance(sc_ents, dict):
            raw_entities = sc_ents.get("entities") or sc_ents.get("items") or []
        else:
            raw_entities = []

    raw_audio_evs = [
        aev
        for aev in (t2_result.get("audio_events") or sidecar.get("audio_events") or [])
        if _is_non_bgm_physical_audio_event(aev)
    ]

    # Skip pure fast clip bundles that carry zero tracking, camera, flow, or physical acoustic metadata
    is_bundle_only_empty = (
        ("entities_tracking" not in t2_result)
        and (not cam)
        and (not flow)
        and (not pts)
        and (not raw_entities)
        and (not raw_audio_evs)
        and bool(bundle)
    )
    if is_bundle_only_empty:
        return None

    camera_mode = str(cam.get("dominant_mode") or "").strip()

    entity_labels: list[str] = []
    entity_display_bits: list[str] = []
    hoi_interactions: list[dict[str, Any]] = []
    kin3d_summaries: list[dict[str, Any]] = []
    kin3d_extra_tokens: list[str] = []
    per_ent_reid = 0
    per_ent_occ = 0
    first_ent_dir = ""

    for idx, ent in enumerate(raw_entities or [], start=1):
        if not isinstance(ent, dict):
            continue
        raw_lbl = str(ent.get("label") or "").strip()
        has_hand_suffix = "[hand]" in raw_lbl.lower()
        base_lbl = re.sub(r"\s*\[hand\]\s*", "", raw_lbl, flags=re.IGNORECASE).strip() or "object"
        entity_labels.append(base_lbl)

        is_hoi = bool(ent.get("hand_touched") or ent.get("hoi_active") or has_hand_suffix)
        motion_sub = ent.get("motion") if isinstance(ent.get("motion"), dict) else {}
        ent_dir = str(motion_sub.get("direction") or ent.get("direction") or "").strip()
        if ent_dir and ent_dir != "stationary" and not first_ent_dir:
            first_ent_dir = ent_dir

        ent_dir3d = str(ent.get("direction_3d") or "").strip()
        if ent_dir3d and ent_dir3d != "in_plane":
            raw_z_val = ent.get("z_disp_norm")
            z_norm_f: float | None = None
            if raw_z_val is not None and not isinstance(raw_z_val, bool):
                try:
                    zf = float(raw_z_val)
                    if math.isfinite(zf):
                        z_norm_f = round(zf, 4)
                except (TypeError, ValueError):
                    z_norm_f = None
            kin3d_summaries.append(
                {
                    "label": base_lbl,
                    "direction_3d": ent_dir3d,
                    "z_disp_norm": z_norm_f,
                }
            )
            kin3d_extra_tokens.append(f"{base_lbl} {ent_dir3d}")

        disp_lbl = f"{base_lbl} [hand]" if (is_hoi and "hand" not in base_lbl.lower()) else base_lbl
        if disp_lbl not in entity_display_bits:
            entity_display_bits.append(disp_lbl)

        if is_hoi and base_lbl.lower() != "hand":
            track_id = ent.get("track_id") if ent.get("track_id") is not None else ent.get("obj_id", idx)
            raw_hf = ent.get("hoi_frames")
            if raw_hf is None:
                raw_hf = ent.get("hand_contact_frames")
            if raw_hf is None:
                raw_hf = ent.get("contact_frames")
            if isinstance(raw_hf, (list, tuple)):
                hoi_frames = max(1, len(raw_hf))
            else:
                hf_int = int(_safe_float(raw_hf, 0.0))
                hoi_frames = hf_int if hf_int > 0 else 1

            hoi_peak = round(
                _safe_float(
                    ent.get("hoi_peak_score")
                    or ent.get("hoi_score")
                    or ent.get("seed_conf")
                    or 0.75,
                    0.75,
                ),
                3,
            )
            hoi_interactions.append(
                {
                    "label": base_lbl,
                    "track_id": int(track_id) if isinstance(track_id, (int, float)) else track_id,
                    "hoi_frames": hoi_frames,
                    "contact_frames": hoi_frames,
                    "hoi_peak_score": hoi_peak,
                    "direction": ent_dir,
                }
            )
            if ent_dir and ent_dir != "stationary":
                first_ent_dir = ent_dir

        e_reids = ent.get("cross_cut_reid_events")
        if isinstance(e_reids, list) and e_reids:
            per_ent_reid += len(e_reids)
        elif ent.get("reid_matched"):
            per_ent_reid += int(ent["reid_matched"]) if isinstance(ent["reid_matched"], int) else 1

        e_occs = ent.get("occlusion_events")
        if isinstance(e_occs, list) and e_occs:
            per_ent_occ += len(e_occs)
        elif ent.get("occlusion_recovered"):
            per_ent_occ += int(ent["occlusion_recovered"]) if isinstance(ent["occlusion_recovered"], int) else 1

    entities_clean = _dedup_preserve(entity_labels)

    top_reid_list = et_block.get("cross_cut_reid_events")
    cross_cut_reid_count = max(
        int(_safe_float(et_block.get("cross_cut_reid_count"), 0.0)),
        len(top_reid_list) if isinstance(top_reid_list, list) else 0,
        per_ent_reid,
    )

    top_occ_list = et_block.get("occlusion_events")
    occlusion_count = max(
        int(_safe_float(et_block.get("total_occlusion_reentries"), 0.0)),
        int(_safe_float(et_block.get("occlusion_count"), 0.0)),
        len(top_occ_list) if isinstance(top_occ_list, list) else 0,
        per_ent_occ,
    )

    dom_dir = str(pts.get("dominant_direction") or first_ent_dir or "").strip()

    peak_t_raw = flow.get("peak_residual_t")
    if peak_t_raw is not None and st <= _safe_float(peak_t_raw, -1.0) <= en:
        anchor_t = round(_safe_float(peak_t_raw), 3)
    else:
        anchor_t = round(0.5 * (st + en), 3)

    audio_tags: list[str] = []
    for aev in raw_audio_evs:
        if isinstance(aev, dict):
            for k in ("top_label", "label_zh", "group"):
                if aev.get(k):
                    audio_tags.append(str(aev[k]))
        elif isinstance(aev, str) and aev.strip():
            audio_tags.append(aev.strip())
    audio_tags = _dedup_preserve(audio_tags)

    event_types: list[str] = ["l3_action"]
    if hoi_interactions:
        event_types.extend(["hoi", "hand_interaction"])
    if camera_mode == "3d_parallax_or_orbit":
        event_types.append("3d_orbit")
    if cross_cut_reid_count > 0:
        event_types.append("cross_cut_reid")
    if occlusion_count > 0:
        event_types.append("occlusion")
    if audio_tags:
        event_types.append("acoustic_impact")
        if any("click" in t.lower() for t in audio_tags):
            event_types.append("onset_click")
    event_types = _dedup_preserve(event_types)

    span_lbl = _format_zoom_span(st, en)
    summary_parts: list[str] = []
    if entity_display_bits:
        summary_parts.append("实体 " + ", ".join(entity_display_bits[:6]))
    if hoi_interactions:
        hoi_bits: list[str] = []
        for h in hoi_interactions[:4]:
            d_note = f", 向{h['direction']}" if h.get("direction") else ""
            hoi_bits.append(f"{h['label']} ({h['hoi_frames']}帧{d_note})")
        summary_parts.append("手物交互 " + "、".join(hoi_bits))
    if cross_cut_reid_count > 0:
        summary_parts.append(f"跨切镜重识别 {cross_cut_reid_count} 次")
    if occlusion_count > 0:
        summary_parts.append(f"跨遮挡重现 {occlusion_count} 次")
    if camera_mode == "3d_parallax_or_orbit":
        summary_parts.append("3D 视口环绕/视差")
    elif camera_mode and not summary_parts:
        summary_parts.append(f"相机模式 {camera_mode}")
    if dom_dir and dom_dir != "stationary" and not hoi_interactions:
        summary_parts.append(f"主方向 {dom_dir}")

    detail_zh = "；".join(summary_parts) if summary_parts else "动态窗口已实测核验"
    summary_zh = f"L3 实测追踪 [{span_lbl}]：{detail_zh}"

    score = round(
        min(
            0.99,
            0.91
            + (0.04 if hoi_interactions else 0.0)
            + (0.02 if cross_cut_reid_count > 0 else 0.0)
            + (0.01 if occlusion_count > 0 else 0.0)
            + (0.01 if camera_mode == "3d_parallax_or_orbit" else 0.0),
        ),
        4,
    )

    event_id = f"t2_{int(round(st * 1000))}_{int(round(en * 1000))}"
    rec: dict[str, Any] = {
        "event_id": event_id,
        "source_tier": "tier2_verified",
        "start_sec": st,
        "end_sec": en,
        "anchor_t": anchor_t,
        "score": score,
        "kind": "l3_verified_track",
        "event_types": event_types,
        "camera_mode": camera_mode,
        "entities": entities_clean,
        "hoi_interactions": hoi_interactions,
        "entities_3d_kinematics": kin3d_summaries,
        "audio_tags": audio_tags,
        "direction": dom_dir,
        "cross_cut_reid_count": cross_cut_reid_count,
        "occlusion_count": occlusion_count,
        "recommended_zoom_timestamps": span_lbl,
        "recommended_zoom_mode": "l3_track",
        "summary_zh": summary_zh,
        "search_text": _build_search_text(
            kind="l3_verified_track",
            event_types=event_types,
            camera_mode=camera_mode,
            entities=entities_clean,
            hoi_interactions=hoi_interactions,
            audio_tags=audio_tags,
            direction=dom_dir,
            summary_zh=summary_zh,
            extra_text=" ".join(kin3d_extra_tokens),
        ),
    }

    with _ACTION_STORE_LOCK:
        store = load_action_events(sdir)
        other_events = [e for e in (store.get("events") or []) if e.get("event_id") != event_id]
        merged = [rec] + other_events
        merged.sort(
            key=lambda e: (
                0 if e.get("source_tier") == "tier2_verified" else 1,
                _safe_float(e.get("start_sec"), 0.0),
                -_safe_float(e.get("score"), 0.0),
            )
        )
        payload = {
            "schema_version": SCHEMA_VERSION,
            "video_key": video_key or str(store.get("video_key") or ""),
            "updated_at": round(time.time(), 3),
            "events": merged,
        }
        _save_action_events_atomic(sdir, payload)
    return rec


def _event_matches_l3_type(ev: dict[str, Any], canonical_type: str) -> bool:
    if canonical_type == "all":
        return True
    ev_types = {str(t).strip().lower() for t in (ev.get("event_types") or [])}
    kind = str(ev.get("kind") or "").strip().lower()
    cam_mode = str(ev.get("camera_mode") or "").strip().lower()

    if canonical_type == "l3_action":
        return True
    if canonical_type == "hoi":
        return bool(ev_types & {"hoi", "hand_interaction"}) or bool(ev.get("hoi_interactions"))
    if canonical_type == "3d_orbit":
        return ("3d_orbit" in ev_types) or (kind == "l3_3d_orbit") or (cam_mode == "3d_parallax_or_orbit")
    if canonical_type == "cross_cut_reid":
        return (
            bool(ev_types & {"cross_cut_reid", "cross_cut_action"})
            or (kind == "l3_cross_cut_action")
            or int(_safe_float(ev.get("cross_cut_reid_count"), 0.0)) > 0
        )
    if canonical_type == "occlusion":
        return ("occlusion" in ev_types) or int(_safe_float(ev.get("occlusion_count"), 0.0)) > 0
    if canonical_type == "acoustic_impact":
        return ("acoustic_impact" in ev_types) or (kind == "l3_av_impact") or bool(ev.get("audio_tags"))
    if canonical_type == "onset_click":
        return ("onset_click" in ev_types) or any("click" in str(t).lower() for t in (ev.get("audio_tags") or []))
    return canonical_type in ev_types


def _token_matches_event_text(tok: str, search_txt: str) -> bool:
    if _PURE_ASCII_TOK_RE.fullmatch(tok):
        if tok in _QUERY_STOP_ASCII:
            return False
        if len(tok) < 3 and tok not in _ALLOWED_SHORT_ASCII:
            return False
        return _ascii_word_in_text(tok, search_txt)

    # Mixed ASCII+CJK token (e.g. "3d视口"): verify leading/trailing ASCII boundaries if needed
    return tok in search_txt


def _expand_query_token_equivalents(tok: str) -> list[str]:
    out: list[str] = []
    for grp in _BILINGUAL_EQUIV_GROUPS:
        for syn in grp:
            if syn.lower() == tok:
                out.extend(s.lower() for s in grp if s.lower() != tok)
                break
    return out


def _score_query_match(ev: dict[str, Any], raw_query: str) -> tuple[int, float]:
    """Returns `(matched_term_count, match_quality)` against `ev['search_text']` with ASCII word boundaries."""
    q = _strip_boilerplate(raw_query or "").strip().lower()
    if not q:
        return (0, 0.0)
    if ev.get("source_tier") == "tier1_hotspot":
        # Never fall back to prose `summary_zh` (which may embed `speech_snippet`) for unverified Tier-1 hotspots
        raw_search = str(ev.get("search_text") or "")
        if not raw_search:
            raw_search = _build_search_text(
                kind=str(ev.get("kind") or ""),
                event_types=[str(x) for x in (ev.get("event_types") or [])],
                camera_mode=str(ev.get("camera_mode") or ""),
                entities=[],
                hoi_interactions=[],
                audio_tags=[str(x) for x in (ev.get("audio_tags") or [])],
                direction="",
                summary_zh="",
            )
    else:
        raw_search = str(ev.get("search_text") or "") or str(ev.get("summary_zh") or "")
    search_txt = _strip_boilerplate(raw_search).lower()

    tokens = [t for t in _QUERY_SPLIT_RE.split(q) if t]
    if not tokens:
        return (0, 0.0)

    matched = 0
    quality = 0.0
    if _PURE_ASCII_TOK_RE.fullmatch(q):
        if (len(q) >= 3 or q in _ALLOWED_SHORT_ASCII) and q not in _QUERY_STOP_ASCII and _ascii_word_in_text(q, search_txt):
            quality += 1.5
    elif " " in q and all(_PURE_ASCII_TOK_RE.fullmatch(p) for p in q.split()):
        if _ascii_word_in_text(q, search_txt):
            quality += 1.5
    elif q in search_txt:
        quality += 1.5

    for tok in tokens:
        if _PURE_ASCII_TOK_RE.fullmatch(tok):
            if tok in _QUERY_STOP_ASCII or (len(tok) < 3 and tok not in _ALLOWED_SHORT_ASCII):
                continue
        alias = _L3_EVENT_TYPE_ALIASES.get(tok)
        if _token_matches_event_text(tok, search_txt):
            matched += 1
            quality += 1.0
        elif alias and alias != "l3_action" and _event_matches_l3_type(ev, alias):
            matched += 1
            quality += 0.95
        else:
            # Check CN<->EN equivalence group fallback (covers pre-existing records lacking expanded search_text)
            eq_syns = _expand_query_token_equivalents(tok)
            if any(_token_matches_event_text(syn, search_txt) for syn in eq_syns):
                matched += 1
                quality += 0.92
            elif len(tok) >= 4 and re.search(r"[\u4e00-\u9fff]", tok):
                # Bigram overlap for compound Chinese queries (e.g. "手部交互背包" -> "手部" + "交互" + "背包")
                bigrams = [tok[i : i + 2] for i in range(len(tok) - 1)]
                hits = sum(1 for bg in bigrams if bg in search_txt)
                if bigrams and (hits / len(bigrams)) >= 0.5:
                    matched += 1
                    quality += 0.75 * (hits / len(bigrams))

    return matched, quality


def search_action_events_local(
    sdir: Path,
    target: ResolvedVideoTarget,
    *,
    query: str = "",
    event_type: str = "",
    max_hits: int = 10,
    require_verified: bool = False,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Fast `< 1 ms` Host-side search over `<sdir>/l3/l3_action_events.json`.

    Returns `([], [])` cleanly if `event_type` is a Route-A screen event (e.g. `"scroll"`, `"revisit"`)
    so Route-A `query_visual_events` handles those without L3 noise.
    When `require_verified=True` (used for pure `visual_query` without `keyword` or `event_type`), restricts
    lexical hits to `source_tier == "tier2_verified"` entity/HOI records.
    """
    raw_et = (event_type or "").strip().lower()
    canon_ets: list[str] = []
    if raw_et:
        canon_ets = _parse_l3_event_types(raw_et)
        if not canon_ets:
            return [], []

    q_clean = (query or "").strip()
    if not q_clean and not canon_ets:
        return [], []

    store = load_action_events(sdir)
    events = store.get("events") or []
    if not events:
        return [], []

    valid_q_tokens = [
        t
        for t in _QUERY_SPLIT_RE.split(_strip_boilerplate(q_clean).lower())
        if t and not (_PURE_ASCII_TOK_RE.fullmatch(t) and (t in _QUERY_STOP_ASCII or (len(t) < 3 and t not in _ALLOWED_SHORT_ASCII)))
    ]
    if q_clean and not valid_q_tokens and not canon_ets:
        return [], []
    total_q_terms = max(1, len(valid_q_tokens)) if q_clean else 0

    scored: list[tuple[int, int, float, float, float, dict[str, Any]]] = []
    for ev in events:
        if require_verified and ev.get("source_tier") != "tier2_verified":
            continue
        ev_type_hits = 0
        if canon_ets:
            ev_type_hits = sum(1 for cet in canon_ets if _event_matches_l3_type(ev, cet))
            if ev_type_hits <= 0:
                continue
        if q_clean:
            m_cnt, m_qual = _score_query_match(ev, q_clean)
            if m_cnt <= 0:
                continue
            m_qual += 0.08 * max(0, ev_type_hits - 1)
            full_match = 1 if m_cnt >= total_q_terms else 0
        else:
            m_cnt, m_qual, full_match = 1, 1.0 + 0.08 * max(0, ev_type_hits - 1), 1

        is_t2 = 1 if ev.get("source_tier") == "tier2_verified" else 0
        ev_score = _safe_float(ev.get("score"), 0.5)
        st_sec = _safe_float(ev.get("start_sec"), 0.0)
        # Rank tier2_verified strictly above tier1_hotspot among matching records
        scored.append((is_t2, full_match, m_qual, ev_score, -st_sec, ev))

    if not scored:
        return [], []

    scored.sort(key=lambda item: (-item[0], -item[1], -item[2], -item[3], -item[4]))
    limit = max(1, int(max_hits))

    # Suppress any Tier-1 hotspot overlapping (IoU >= 0.50) an already-selected Tier-2 verified track
    chosen: list[dict[str, Any]] = []
    chosen_t2: list[dict[str, Any]] = []
    for item in scored:
        ev = item[5]
        if ev.get("source_tier") == "tier2_verified":
            chosen.append(ev)
            chosen_t2.append(ev)
        else:
            ev_st = _safe_float(ev.get("start_sec"), 0.0)
            ev_en = _safe_float(ev.get("end_sec"), ev_st)
            if any(
                _interval_iou(ev_st, ev_en, _safe_float(v.get("start_sec")), _safe_float(v.get("end_sec"))) >= 0.50
                for v in chosen_t2
            ):
                continue
            chosen.append(ev)
        if len(chosen) >= limit:
            break

    lines: list[str] = []
    for ev in chosen:
        st_s = _safe_float(ev.get("start_sec"), 0.0)
        en_s = _safe_float(ev.get("end_sec"), st_s)
        anc_s = _safe_float(ev.get("anchor_t"), st_s)
        link = build_timestamp_url(target, anc_s)
        tier_badge = "✅ `tier2_verified`" if ev.get("source_tier") == "tier2_verified" else "🎯 `tier1_hotspot`"
        span_str = _format_zoom_span(st_s, en_s)
        rec_zoom = str(ev.get("recommended_zoom_timestamps") or span_str)
        rec_mode = str(ev.get("recommended_zoom_mode") or "l3_track")
        summary = str(ev.get("summary_zh") or ev.get("kind") or "L3 动态事件")
        lines.append(
            f"- [{format_timestamp(anc_s)}]({link}) {tier_badge} (`{span_str}`) {summary} "
            f"→ `zoom_timestamps=\"{rec_zoom}\", zoom_mode=\"{rec_mode}\"`"
        )
    return lines, chosen


def format_segment_l3_foveation_markdown(
    sdir: Path,
    target: ResolvedVideoTarget,
    seg_start: float,
    seg_end: float,
    *,
    is_last_segment: bool = False,
    max_items: int = 4,
) -> str:
    """Formats overlapping L3 Tier-1 hotspots & Tier-2 verified tracks for `read_video_segment`."""
    if not action_events_path(sdir).is_file():
        return ""
    store = load_action_events(sdir)
    events = store.get("events") or []
    if not events:
        return ""

    overlapping: list[dict[str, Any]] = []
    for ev in events:
        ev_st = _safe_float(ev.get("start_sec"), 0.0)
        ev_en = _safe_float(ev.get("end_sec"), ev_st)
        if ev_en >= seg_start and (ev_st < seg_end or (is_last_segment and ev_st <= seg_end + 1.0)):
            overlapping.append(ev)

    if not overlapping:
        return ""

    # Deduplicate Tier-1 hotspots already verified by an overlapping Tier-2 track
    t2_evs = [e for e in overlapping if e.get("source_tier") == "tier2_verified"]
    t1_evs = [
        e
        for e in overlapping
        if e.get("source_tier") != "tier2_verified"
        and not any(
            _intervals_overlap_or_near(
                _safe_float(e.get("start_sec")),
                _safe_float(e.get("end_sec")),
                _safe_float(v.get("start_sec")),
                _safe_float(v.get("end_sec")),
                min_iou=0.45,
                max_center_dist=3.0,
            )
            for v in t2_evs
        )
    ]
    t2_evs.sort(key=lambda e: _safe_float(e.get("start_sec"), 0.0))
    t1_evs.sort(key=lambda e: (-_safe_float(e.get("score"), 0.0), _safe_float(e.get("start_sec"), 0.0)))
    picked = (t2_evs + t1_evs)[: max(1, int(max_items))]
    picked.sort(key=lambda e: _safe_float(e.get("start_sec"), 0.0))

    lines = ["\n### 🎯 本段 L3 动态导视焦点"]
    for ev in picked:
        st_s = _safe_float(ev.get("start_sec"), 0.0)
        en_s = _safe_float(ev.get("end_sec"), st_s)
        anc_s = _safe_float(ev.get("anchor_t"), st_s)
        link = build_timestamp_url(target, anc_s)
        is_v = ev.get("source_tier") == "tier2_verified"
        status_tag = "✅ 已实测追踪" if is_v else f"🔍 待追踪 (`score={_safe_float(ev.get('score'), 0.0):.2f}`)"
        span_str = _format_zoom_span(st_s, en_s)
        rec_zoom = str(ev.get("recommended_zoom_timestamps") or span_str)
        rec_mode = str(ev.get("recommended_zoom_mode") or "l3_track")
        summary = str(ev.get("summary_zh") or ev.get("kind") or "L3 动态焦点")
        lines.append(
            f"- [{format_timestamp(anc_s)}]({link}) **{status_tag}** (`{span_str}`) "
            f"{summary} → `zoom_timestamps=\"{rec_zoom}\", zoom_mode=\"{rec_mode}\"`"
        )
    return "\n".join(lines)
