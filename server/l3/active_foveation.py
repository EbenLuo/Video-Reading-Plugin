"""v2.5 Active Foveation Engine: Multi-Signal Temporal Hotspot Discovery & Cross-Tier L3 Action Retrieval.

Pure lightweight CPU module (stdlib + numpy + TimeWindowCandidate only, zero GPU / heavy model imports):
1. `discover_l3_action_hotspots`: Fuses camera-compensated foreground/3D parallax motion, SigLIP2 novelty,
   CED-Mini + onset-visual acoustic impacts, bilingual spoken deictic cues, and multi-cut rapid action
   montage signals on a 0.5s grid into NMS-spaced 4-10s Tier-2 tracking hotspot windows.
2. `query_l3_action_candidates`: Searches unified `l3_action_events.json` (Tier-1 hotspots + Tier-2
   verified open-world HOI / cross-cut Re-ID tracks) with bilingual synonym expansion & structured
   `event_type` filtering, returning RRF-ready `TimeWindowCandidate` items (`modality="l3_action"`).
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from .semantic_index import TimeWindowCandidate

# Canonical physical floor in [0, 1] CameraMotionReport energy units:
# In `camera_motion.py`, `e_val = min(1.0, (p90_disp / 25.0) * 0.65 + (mad / 30.0) * 0.35)`,
# so 1.0 corresponds to ~25 px displacement and 0.06 corresponds to the 1.5 px physical floor.
_RAW_PIXEL_SCALE_REF = 25.0
_CANON_FLOOR_2D = 0.06  # ~1.5 px physical displacement floor
_CANON_FLOOR_3D = 0.035  # ~0.9 px smooth 3D turntable floor (suppresses 0.0 px frozen-mouse pauses)
_CANON_DEADZONE = 0.045
_CANON_QUANTILE_REF = 0.24  # ~6.0 px physical reference so low-noise static clips never stretch to 1.0

_DEICTIC_ZH_RE = re.compile(
    r"(?:看这里|注意看|注意这|看我手|拿起|旋转|拖动|点击|按住|切到|观察|演示)"
)
_DEICTIC_EN_RE = re.compile(
    r"\b(?:watch|watching|look\s+at|notice|grab|grabbing|rotate|rotating|orbit|orbiting|drag|dragging|hold|holding|press|pressing)\b",
    re.IGNORECASE,
)
_STRONG_DEICTIC_RE = re.compile(
    r"(?:看这里|注意看|注意这|看我手|\bwatch\b|\blook\s+at\b|\bnotice\b)",
    re.IGNORECASE,
)

# Physical / transient acoustic groups & keywords (continuous BGM/speech excluded)
_BGM_SPEECH_GROUPS = {"music", "speech", "narration", "singing"}
_BGM_SPEECH_LABELS = {
    "music",
    "background music",
    "theme music",
    "musical instrument",
    "singing",
    "speech",
    "narration",
    "conversation",
    "monologue",
}
_HIGH_IMPACT_AUDIO_KEYWORDS = (
    "impact",
    "explosion",
    "boom",
    "bang",
    "slam",
    "smash",
    "crash",
    "thump",
    "whack",
    "knock",
    "shatter",
    "glass",
    "gunshot",
    "fusillade",
    "hammer",
    "chop",
    "clatter",
    "click",
    "click_tap",
    "tap",
    "mechanical",
    "engine",
    "motor",
    "tool",
    "drill",
    "saw",
    "footsteps",
    "water",
    "splash",
)
_REACTION_AUDIO_KEYWORDS = (
    "applause",
    "clap",
    "cheering",
    "laughter",
    "laugh",
    "giggle",
    "chuckle",
    "alert_beep",
    "beep",
    "alarm",
    "buzzer",
    "bell",
    "ding",
)

# Bilingual synonym clusters for `query_l3_action_candidates`
_CONCEPT_HOI_TERMS = (
    "hand",
    "hands",
    "hoi",
    "hold",
    "holding",
    "held",
    "grab",
    "grabbing",
    "pick",
    "picking",
    "touch",
    "touching",
    "manipulate",
    "carry",
    "carrying",
    "手",
    "手物",
    "手部",
    "手持",
    "手拿",
    "手握",
    "拿起",
    "拿着",
    "拿",
    "握",
    "抓",
    "捡",
    "端",
    "拎",
    "举",
    "操控",
    "触摸",
)
_CONCEPT_3D_TERMS = (
    "3d",
    "orbit",
    "orbiting",
    "parallax",
    "viewport",
    "turntable",
    "rotate",
    "rotating",
    "rotation",
    "blender",
    "cad",
    "mesh",
    "旋转",
    "环绕",
    "视口",
    "视差",
    "三维",
    "转视角",
    "建模",
)
_CONCEPT_REID_TERMS = (
    "cut",
    "cuts",
    "cross-cut",
    "crosscut",
    "cross_cut",
    "reid",
    "re-id",
    "montage",
    "multi-angle",
    "切镜",
    "跨切镜",
    "跨镜头",
    "重识别",
    "切换镜头",
    "多机位",
    "蒙太奇",
)
_CONCEPT_OCCLUSION_TERMS = (
    "occlusion",
    "occluded",
    "behind",
    "reappear",
    "遮挡",
    "被挡",
    "重现",
    "穿插",
)
_CONCEPT_IMPACT_TERMS = (
    "impact",
    "onset",
    "click",
    "explosion",
    "boom",
    "crash",
    "slam",
    "bang",
    "knock",
    "shatter",
    "applause",
    "clap",
    "laughter",
    "laugh",
    "冲击",
    "碰撞",
    "撞击",
    "爆炸",
    "点击",
    "敲击",
    "摔碎",
    "掌声",
    "鼓掌",
    "笑声",
)
_CONCEPT_GENERIC_ACTION_TERMS = (
    "action hotspot",
    "dynamic action",
    "fast motion",
    "fast action",
    "hotspot",
    "动作热点",
    "动态动作",
    "运动峰值",
    "高能动作",
    "前景运动",
)

# General bilingual physical entity & motion direction equivalents (bridges CN queries <-> EN open-world labels,
# kept 1:1 synchronized with Host `server/l3_action_store.py:_BILINGUAL_EQUIV_GROUPS`)
_BILINGUAL_EQUIVALENT_GROUPS: tuple[tuple[str, ...], ...] = (
    ("person", "people", "human", "man", "woman", "pedestrian", "player", "rider", "skater", "dancer", "人", "人物", "行人", "选手", "骑手"),
    ("skateboard", "skate", "滑板"),
    ("surfboard", "冲浪板"),
    ("snowboard", "滑雪板", "单板"),
    ("bicycle", "bike", "cycling", "自行车", "单车"),
    ("motorcycle", "motorbike", "scooter", "摩托车", "机车", "电动车"),
    ("car", "automobile", "sedan", "suv", "vehicle", "汽车", "轿车", "车辆", "小车", "车"),
    ("truck", "pickup", "lorry", "卡车", "货车"),
    ("bus", "公交车", "巴士"),
    ("boat", "ship", "kayak", "watercraft", "yacht", "船", "小船", "皮划艇"),
    ("airplane", "aircraft", "drone", "飞机", "无人机"),
    ("backpack", "knapsack", "rucksack", "schoolbag", "背包", "双肩包", "书包"),
    ("bag", "handbag", "purse", "tote", "suitcase", "luggage", "包", "手提包", "挎包", "行李箱"),
    ("cup", "mug", "glass", "杯子", "水杯", "马克杯", "玻璃杯"),
    ("bottle", "flask", "瓶子", "水瓶", "饮料瓶"),
    ("bowl", "plate", "dish", "碗", "盘子"),
    ("cutting board", "chopping board", "board", "砧板", "菜板", "案板"),
    ("cucumber", "zucchini", "pickle", "黄瓜", "青瓜"),
    ("herb", "herbs", "parsley", "cilantro", "coriander", "mint", "basil", "香草", "欧芹", "香菜", "薄荷"),
    ("pan", "pot", "wok", "skillet", "锅", "平底锅", "炒锅"),
    ("flatbread", "pizza", "pancake", "dough", "大饼", "薄饼", "面饼", "披萨"),
    ("spatula", "turner", "ladle", "锅铲", "铲子"),
    ("colander", "strainer", "sieve", "沥水篮", "滤网", "漏勺"),
    ("wrench", "spanner", "扳手"),
    ("hammer", "锤子", "铁锤"),
    ("screwdriver", "螺丝刀", "改锥"),
    ("pliers", "钳子"),
    ("tool", "equipment", "hardware", "工具", "器材", "器械"),
    ("knife", "blade", "cleaver", "kitchen knife", "dagger", "刀", "小刀", "菜刀", "厨刀"),
    (
        "rifle",
        "machine gun",
        "assault rifle",
        "sniper",
        "gun",
        "pistol",
        "firearm",
        "weapon",
        "shotgun",
        "步枪",
        "机枪",
        "突击步枪",
        "狙击枪",
        "手枪",
        "猎枪",
        "霰弹枪",
        "枪",
        "枪械",
        "武器",
    ),
    ("scissors", "剪刀"),
    ("phone", "cell phone", "smartphone", "cellphone", "mobile", "手机", "智能手机"),
    ("laptop", "notebook computer", "computer", "笔记本电脑", "电脑"),
    ("keyboard", "键盘"),
    ("mouse", "鼠标"),
    ("camera", "相机", "摄像头", "摄影机"),
    ("book", "notebook", "paper", "document", "书", "书本", "笔记本", "纸", "文档"),
    ("box", "cardboard box", "package", "parcel", "carton", "crate", "箱子", "盒子", "纸箱", "包裹"),
    ("ball", "sports ball", "basketball", "soccer", "football", "tennis ball", "球", "篮球", "足球", "网球"),
    ("racket", "tennis racket", "badminton racket", "球拍", "网球拍", "羽毛球拍"),
    ("umbrella", "雨伞", "伞"),
    ("helmet", "hard hat", "头盔", "安全帽"),
    ("guitar", "violin", "piano", "instrument", "吉他", "小提琴", "钢琴", "乐器"),
    ("dog", "puppy", "hound", "狗", "小狗", "犬"),
    ("cat", "kitten", "猫", "小猫"),
    ("horse", "马"),
    ("bird", "鸟"),
    ("chair", "seat", "stool", "table", "desk", "椅子", "座椅", "凳子", "桌子", "书桌"),
    ("hand", "hoi", "hand_interaction", "手", "手拿", "手握", "手持", "手物交互", "手部交互"),
    ("3d", "orbit", "3d_orbit", "parallax", "viewport", "3d视口", "三维视口", "视口", "环绕", "视差", "建模"),
    ("reid", "cross_cut_reid", "cross_cut", "跨切镜", "重识别", "跨镜头", "保号"),
    ("occlusion", "occluded", "遮挡", "跨遮挡", "被遮挡"),
    ("approaching", "approach", "逼近", "靠近", "迎面", "走近", "3d逼近"),
    ("receding", "recede", "远离", "远去", "退远", "3d远离"),
    ("camera_zoom_only", "optical_zoom", "镜头变焦", "光学变焦"),
    ("left", "leftward", "向左", "往左", "左移", "左侧"),
    ("right", "rightward", "向右", "往右", "右移", "右侧"),
    ("up", "upward", "向上", "往上", "上移", "跳起"),
    ("down", "downward", "向下", "往下", "下移", "下落"),
)

_EVENT_TYPE_ALIASES: dict[str, str] = {
    "l3_action": "any_action",
    "dynamic": "any_action",
    "dynamic_action": "any_action",
    "action": "any_action",
    "l3_dynamic_action": "any_action",
    "l3_verified_track": "any_action",
    "hoi": "hoi",
    "hand": "hoi",
    "hand_interaction": "hoi",
    "hand_object_interaction": "hoi",
    "手物": "hoi",
    "手部": "hoi",
    "手物交互": "hoi",
    "手部交互": "hoi",
    "3d_orbit": "3d_orbit",
    "camera_3d_orbit": "3d_orbit",
    "3d": "3d_orbit",
    "orbit": "3d_orbit",
    "parallax": "3d_orbit",
    "l3_3d_orbit": "3d_orbit",
    "3d_parallax_or_orbit": "3d_orbit",
    "三维视口": "3d_orbit",
    "cross_cut_reid": "cross_cut_reid",
    "reid": "cross_cut_reid",
    "re-id": "cross_cut_reid",
    "cross_cut": "cross_cut_reid",
    "cross_cut_action": "cross_cut_reid",
    "l3_cross_cut_action": "cross_cut_reid",
    "跨切镜": "cross_cut_reid",
    "切镜": "cross_cut_reid",
    "重识别": "cross_cut_reid",
    "occlusion": "occlusion",
    "occlusion_recovery": "occlusion",
    "occluded": "occlusion",
    "遮挡": "occlusion",
    "onset_click": "onset_click",
    "click_onset": "onset_click",
    "acoustic_impact": "acoustic_impact",
    "av_impact": "acoustic_impact",
    "audio_impact": "acoustic_impact",
    "l3_av_impact": "acoustic_impact",
    "音画冲击": "acoustic_impact",
}


def _get_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _finite_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _parse_time_sec(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        fv = float(val)
        return fv if math.isfinite(fv) else None
    s = str(val).strip()
    if not s:
        return None
    try:
        fv = float(s)
        return fv if math.isfinite(fv) else None
    except ValueError:
        pass
    parts = s.split(":")
    if 2 <= len(parts) <= 3:
        try:
            nums = [float(p) for p in parts]
            if not all(math.isfinite(x) for x in nums):
                return None
            if len(nums) == 2:
                return nums[0] * 60.0 + nums[1]
            return nums[0] * 3600.0 + nums[1] * 60.0 + nums[2]
        except ValueError:
            return None
    return None


def _fmt_clock(sec_int: int, *, force_hours: bool = False) -> str:
    s = max(0, int(sec_int))
    if force_hours or s >= 3600:
        hh = s // 3600
        mm = (s % 3600) // 60
        ss = s % 60
        return f"{hh:02d}:{mm:02d}:{ss:02d}"
    mm = s // 60
    ss = s % 60
    return f"{mm:02d}:{ss:02d}"


def _format_zoom_timestamps(
    start_sec: float,
    end_sec: float,
    peak_sec: float,
    duration_sec: float,
) -> str:
    """Formats integer-aligned `MM:SS-MM:SS` (or `HH:MM:SS-HH:MM:SS` for >=1h) spanning 4..12s (`end > start`)."""
    max_dur = max(1, int(math.ceil(max(duration_sec, end_sec, 1.0))))
    z_start = max(0, int(math.floor(max(0.0, start_sec))))
    z_end = min(max_dur, int(math.ceil(max(start_sec + 0.5, end_sec))))

    if max_dur >= 4:
        if (z_end - z_start) < 4:
            z_end = min(max_dur, z_start + 4)
            if (z_end - z_start) < 4:
                z_start = max(0, z_end - 4)
        elif (z_end - z_start) > 12:
            pk = int(round(peak_sec))
            z_start = max(0, min(pk - 6, max_dur - 12))
            z_end = min(max_dur, z_start + 12)
    else:
        if z_end <= z_start:
            z_start = max(0, min(z_start, max_dur - 1))
            z_end = max(z_start + 1, min(max_dur, z_start + 1))

    if z_end <= z_start:
        z_end = z_start + 1

    use_hours = (z_end >= 3600) or (duration_sec >= 3600.0 and z_start >= 3600)
    # Keep symmetric clock format across both endpoints whenever z_end >= 3600
    force_hh = z_end >= 3600 or use_hours
    return f"{_fmt_clock(z_start, force_hours=force_hh)}-{_fmt_clock(z_end, force_hours=force_hh)}"


def _smooth_1d_3tap(arr: np.ndarray) -> np.ndarray:
    if len(arr) < 3:
        return arr.copy()
    out = arr.copy()
    out[1:-1] = 0.20 * arr[:-2] + 0.60 * arr[1:-1] + 0.20 * arr[2:]
    out[0] = 0.75 * arr[0] + 0.25 * arr[1]
    out[-1] = 0.75 * arr[-1] + 0.25 * arr[-2]
    return out


def _gaussian_smooth_1d(arr: np.ndarray, dt: float, sigma_sec: float = 2.0) -> np.ndarray:
    """Fast 1D truncated Gaussian convolution used to center flat-top saturated plateaus cleanly."""
    if len(arr) < 3 or sigma_sec <= 0.0 or dt <= 0.0:
        return arr.copy()
    rad = max(1, min(len(arr) // 2, int(round(3.0 * sigma_sec / dt))))
    offsets = np.arange(-rad, rad + 1, dtype=np.float64) * dt
    kernel = np.exp(-0.5 * (offsets / sigma_sec) ** 2)
    kernel /= float(np.sum(kernel))
    return np.convolve(arr, kernel, mode="same")


def _deposit_gaussian_pulse(
    curve: np.ndarray,
    grid_t: np.ndarray,
    dt: float,
    center_t: float,
    amp: float,
    sigma_sec: float,
) -> None:
    if amp <= 0.0 or not math.isfinite(center_t) or len(curve) == 0:
        return
    rad = 3.2 * max(0.25, sigma_sec)
    lo = max(0, int(math.floor((center_t - rad) / dt)))
    hi = min(len(curve), int(math.ceil((center_t + rad) / dt)) + 1)
    if hi <= lo:
        return
    sub_t = grid_t[lo:hi]
    pulse = float(amp) * np.exp(-0.5 * ((sub_t - center_t) / max(0.15, sigma_sec)) ** 2)
    np.maximum(curve[lo:hi], pulse, out=curve[lo:hi])


def _deposit_span_envelope(
    curve: np.ndarray,
    grid_t: np.ndarray,
    dt: float,
    start_t: float,
    end_t: float,
    peak_t: float,
    amp: float,
    taper_sigma: float = 0.75,
) -> None:
    if amp <= 0.0 or len(curve) == 0:
        return
    s_t = min(start_t, end_t)
    e_t = max(start_t, end_t)
    rad = 3.0 * max(0.25, taper_sigma)
    lo = max(0, int(math.floor((s_t - rad) / dt)))
    hi = min(len(curve), int(math.ceil((e_t + rad) / dt)) + 1)
    if hi <= lo:
        return
    sub_t = grid_t[lo:hi]
    dist_outside = np.where(sub_t < s_t, s_t - sub_t, np.where(sub_t > e_t, sub_t - e_t, 0.0))
    outer = np.exp(-0.5 * (dist_outside / max(0.15, taper_sigma)) ** 2)
    pk_emphasis = 0.82 + 0.18 * np.exp(-0.5 * ((sub_t - peak_t) / 1.5) ** 2)
    env = float(amp) * outer * pk_emphasis
    np.maximum(curve[lo:hi], env, out=curve[lo:hi])


def _classify_audio_event_weight(group: str, top_label: str) -> float:
    g = (group or "").strip().lower()
    lbl = (top_label or "").strip().lower()
    if g in _BGM_SPEECH_GROUPS or lbl in _BGM_SPEECH_LABELS:
        return 0.0
    combined = f"{g} {lbl}"
    if any(k in combined for k in _HIGH_IMPACT_AUDIO_KEYWORDS):
        return 1.0
    if any(k in combined for k in _REACTION_AUDIO_KEYWORDS):
        return 0.85
    if g in ("keyboard", "crowd_chatter", "sigh_breath"):
        return 0.45
    return 0.65 if (g or lbl) else 0.0


def _normalize_shots(cam_report: Any) -> list[dict[str, Any]]:
    raw_shots = _get_attr_or_key(cam_report, "shots") or []
    shots: list[dict[str, Any]] = []
    for i, sh in enumerate(raw_shots):
        s_sec = _finite_float(_get_attr_or_key(sh, "start_sec"), -1.0)
        e_sec = _finite_float(_get_attr_or_key(sh, "end_sec"), -1.0)
        if s_sec < 0.0 and e_sec < 0.0:
            continue
        if s_sec < 0.0:
            s_sec = max(0.0, e_sec)
        if e_sec < s_sec:
            e_sec = s_sec
        s_idx_raw = _get_attr_or_key(sh, "start_idx")
        e_idx_raw = _get_attr_or_key(sh, "end_idx")
        m_mean_raw = _get_attr_or_key(sh, "motion_energy_mean")
        m_max_raw = _get_attr_or_key(sh, "motion_energy_max")
        mode = str(_get_attr_or_key(sh, "camera_mode") or "static_2d").strip()
        # Distinguish explicitly zero shot motion from omitted dict keys
        has_energy_keys = (m_mean_raw is not None) or (m_max_raw is not None)
        shots.append(
            {
                "shot_id": int(_finite_float(_get_attr_or_key(sh, "shot_id"), float(i))),
                "start_idx": int(s_idx_raw) if isinstance(s_idx_raw, (int, np.integer)) else None,
                "end_idx": int(e_idx_raw) if isinstance(e_idx_raw, (int, np.integer)) else None,
                "start_sec": max(0.0, s_sec),
                "end_sec": max(0.0, e_sec),
                "camera_mode": mode,
                "confidence": _finite_float(_get_attr_or_key(sh, "confidence"), 0.7),
                "mean_h_inlier_ratio": _finite_float(_get_attr_or_key(sh, "mean_h_inlier_ratio"), 0.0),
                "mean_f_inlier_ratio": _finite_float(_get_attr_or_key(sh, "mean_f_inlier_ratio"), 0.0),
                "motion_energy_mean": max(0.0, _finite_float(m_mean_raw, 0.0)),
                "motion_energy_max": max(0.0, _finite_float(m_max_raw, 0.0)),
                "has_energy_keys": has_energy_keys,
            }
        )
    shots.sort(key=lambda x: (x["start_sec"], x["end_sec"]))
    return shots


def discover_l3_action_hotspots(
    *,
    cam_report: Any,
    audio_summary: dict[str, Any] | None = None,
    novelty_peaks: list[dict[str, Any]] | None = None,
    novelty_curve: dict[str, Any] | None = None,
    speech_cues: list[dict[str, Any]] | None = None,
    duration_sec: float = 0.0,
    max_hotspots: int = 0,
    min_spacing_sec: float = 7.0,
) -> list[dict[str, Any]]:
    """Discovers top dynamic L3 Tier-2 tracking hotspot windows via multi-signal temporal fusion."""
    dur = _finite_float(duration_sec, 0.0)
    if cam_report is None or dur <= 0.5:
        return []

    shots = _normalize_shots(cam_report)

    # Extract & sanitize optional raw frame timestamps + motion energy (+ optional per-frame 3D orbit score)
    raw_ts = _get_attr_or_key(cam_report, "timestamps")
    raw_en = _get_attr_or_key(cam_report, "frame_motion_energy")
    raw_o3d = _get_attr_or_key(cam_report, "frame_3d_orbit")
    valid_ts: list[float] = []
    valid_en: list[float] = []
    valid_o3d: list[float] = []
    has_raw_frame_arrays = False
    has_frame_3d_orbit = False
    if raw_ts is not None and raw_en is not None:
        ts_arr = list(raw_ts)
        en_arr = list(raw_en)
        o3d_arr = list(raw_o3d) if raw_o3d is not None else []
        n_pair = min(len(ts_arr), len(en_arr))
        # Guard degenerate single-frame video
        if len(ts_arr) <= 1 and len(en_arr) <= 1:
            return []
        has_raw_frame_arrays = n_pair >= 2
        has_o3d_in = len(o3d_arr) >= n_pair and n_pair >= 2
        if has_raw_frame_arrays:
            # Backfill shot-start index s0 (which camera_motion.py leaves at 0.0 across shot boundaries)
            # from s0+1 inside the same multi-frame shot so continuous rapid-cut action doesn't dip at cuts.
            clean_en = [max(0.0, _finite_float(en_arr[i], 0.0)) for i in range(n_pair)]
            clean_o3d = (
                [min(1.0, max(0.0, _finite_float(o3d_arr[i], 0.0))) for i in range(n_pair)]
                if has_o3d_in
                else [0.0] * n_pair
            )
            for sh in shots:
                s0, s1 = sh.get("start_idx"), sh.get("end_idx")
                if s0 is not None and s1 is not None and 0 <= s0 < s1 < n_pair:
                    if clean_en[s0] == 0.0 and clean_en[s0 + 1] > 0.0:
                        clean_en[s0] = clean_en[s0 + 1]
                    if has_o3d_in and clean_o3d[s0] == 0.0 and clean_o3d[s0 + 1] > 0.0:
                        clean_o3d[s0] = clean_o3d[s0 + 1]
            triples: list[tuple[float, float, float]] = []
            for i in range(n_pair):
                tv = _parse_time_sec(ts_arr[i])
                if tv is not None and 0.0 <= tv <= dur + 1.0:
                    triples.append((min(dur, max(0.0, tv)), clean_en[i], clean_o3d[i]))
            if len(triples) <= 1:
                return []
            triples.sort(key=lambda p: p[0])
            for tv, ev, ov in triples:
                if valid_ts and abs(tv - valid_ts[-1]) < 1e-4:
                    valid_en[-1] = max(valid_en[-1], ev)
                    valid_o3d[-1] = max(valid_o3d[-1], ov)
                else:
                    valid_ts.append(tv)
                    valid_en.append(ev)
                    valid_o3d.append(ov)
            if len(valid_ts) <= 1 or (valid_ts[-1] - valid_ts[0]) < 0.25:
                return []
            has_frame_3d_orbit = has_o3d_in and len(valid_o3d) == len(valid_ts)
    else:
        # Check single-frame shot summary when raw frame arrays are omitted
        if not shots:
            return []
        if len(shots) == 1:
            sh0 = shots[0]
            if (
                sh0["start_idx"] is not None
                and sh0["end_idx"] is not None
                and sh0["end_idx"] <= sh0["start_idx"]
            ) or (sh0["end_sec"] - sh0["start_sec"] < 0.25 and dur <= 1.0):
                return []

    if max_hotspots < 0:
        return []
    if max_hotspots == 0:
        if dur <= 180.0:
            eff_max = 4
        elif dur <= 900.0:
            eff_max = 6
        else:
            eff_max = 8
    else:
        eff_max = int(max_hotspots)

    eff_spacing = max(1.0, _finite_float(min_spacing_sec, 7.0))

    # 1. Build 0.5s dense timeline grid over [0, dur] (cap step gently only for extreme >10h inputs)
    dt = 0.5 if dur <= 36000.0 else (dur / 72000.0)
    n_grid = max(3, int(math.floor(dur / dt)) + 1)
    grid_t = np.minimum(np.arange(n_grid, dtype=np.float64) * dt, dur)

    # Map each grid sample to enclosing/nearest shot metadata
    grid_shot_idx = np.full((n_grid,), -1, dtype=np.int32)
    grid_cam_mode: list[str] = ["static_2d"] * n_grid
    for si, sh in enumerate(shots):
        lo = max(0, int(math.floor((sh["start_sec"] - 1e-3) / dt)))
        hi = min(n_grid, int(math.ceil((sh["end_sec"] + 1e-3) / dt)) + 1)
        for gi in range(lo, hi):
            if sh["start_sec"] - 1e-3 <= grid_t[gi] <= sh["end_sec"] + 1e-3:
                grid_shot_idx[gi] = si
                grid_cam_mode[gi] = sh["camera_mode"]
    if shots:
        for gi in range(n_grid):
            if grid_shot_idx[gi] < 0:
                tg = float(grid_t[gi])
                best_si = min(
                    range(len(shots)),
                    key=lambda idx: min(abs(tg - shots[idx]["start_sec"]), abs(tg - shots[idx]["end_sec"])),
                )
                if min(abs(tg - shots[best_si]["start_sec"]), abs(tg - shots[best_si]["end_sec"])) <= 2.5:
                    grid_shot_idx[gi] = best_si
                    grid_cam_mode[gi] = shots[best_si]["camera_mode"]

    # Extract & sanitize cut timestamps strictly inside (0, dur)
    raw_cuts = _get_attr_or_key(cam_report, "cut_timestamps") or []
    cut_ts = sorted(
        {
            round(ct, 3)
            for c in raw_cuts
            for ct in [_parse_time_sec(c)]
            if ct is not None and 0.05 < ct < dur - 0.05
        }
    )

    # 2a. Signal 1: `motion_norm` [0, 1] with physical floor + robust quantile + camera-mode compensation
    raw_m = np.zeros((n_grid,), dtype=np.float64)
    if has_raw_frame_arrays and len(valid_ts) >= 2:
        ts_np = np.asarray(valid_ts, dtype=np.float64)
        en_np = np.asarray(valid_en, dtype=np.float64)
        raw_m = np.interp(grid_t, ts_np, en_np, left=en_np[0], right=en_np[-1])
        # Zero out regions >1.5s outside sampled frame range
        raw_m = np.where((grid_t >= ts_np[0] - 1.5) & (grid_t <= ts_np[-1] + 1.5), raw_m, 0.0)
    elif shots:
        for si, sh in enumerate(shots):
            mask = grid_shot_idx == si
            if not np.any(mask):
                continue
            if not sh["has_energy_keys"] and sh["camera_mode"] == "3d_parallax_or_orbit":
                base_sh = 0.22
            else:
                base_sh = 0.65 * sh["motion_energy_mean"] + 0.35 * sh["motion_energy_max"]
            if base_sh > 0.0:
                mid = 0.5 * (sh["start_sec"] + sh["end_sec"])
                half_w = max(1.0, 0.5 * (sh["end_sec"] - sh["start_sec"]))
                center_profile = 0.88 + 0.12 * np.clip(1.0 - np.abs(grid_t[mask] - mid) / half_w, 0.0, 1.0)
                raw_m[mask] = base_sh * center_profile

    raw_m = np.where(np.isfinite(raw_m) & (raw_m > 0.0), raw_m, 0.0)
    max_raw_m = float(np.max(raw_m)) if raw_m.size else 0.0
    if max_raw_m > 1.05:
        # Caller supplied raw pixel displacements -> convert to canonical [0, 1] scale (25 px = 1.0, 1.5 px = 0.06)
        e_canon = np.clip(raw_m / _RAW_PIXEL_SCALE_REF, 0.0, 1.0)
    else:
        e_canon = np.clip(raw_m, 0.0, 1.0)

    e_canon = _smooth_1d_3tap(e_canon)
    p95 = float(np.percentile(e_canon, 95)) if e_canon.size else 0.0
    denom = max(p95, _CANON_QUANTILE_REF)

    is_3d_grid = np.array([m == "3d_parallax_or_orbit" for m in grid_cam_mode], dtype=bool)
    is_pan_zoom_grid = np.array([m in ("planar_pan_zoom", "pan_zoom") for m in grid_cam_mode], dtype=bool)
    is_scroll_grid = np.array([m == "scroll_1d" for m in grid_cam_mode], dtype=bool)

    # On uncut / multi-action shots (> 12.0s) when per-frame `frame_3d_orbit` is available,
    # localize 3D orbit boost strictly to sub-intervals with real 3D epipolar parallax (>= 0.15).
    grid_long_shot_mask = np.zeros((n_grid,), dtype=bool)
    for si, sh in enumerate(shots):
        if (sh["end_sec"] - sh["start_sec"]) > 12.0:
            grid_long_shot_mask |= grid_shot_idx == si

    grid_o3d = np.zeros((n_grid,), dtype=np.float64)
    if has_frame_3d_orbit and len(valid_ts) >= 2:
        ts_o3d_np = np.asarray(valid_ts, dtype=np.float64)
        o3d_np = np.asarray(valid_o3d, dtype=np.float64)
        grid_o3d = np.interp(grid_t, ts_o3d_np, o3d_np, left=0.0, right=0.0)
        grid_o3d = np.where((grid_t >= ts_o3d_np[0] - 1.5) & (grid_t <= ts_o3d_np[-1] + 1.5), grid_o3d, 0.0)
        grid_o3d = np.clip(_smooth_1d_3tap(grid_o3d), 0.0, 1.0)

    if has_frame_3d_orbit:
        eligible_3d_grid = is_3d_grid & ((~grid_long_shot_mask) | (grid_o3d >= 0.15))
    else:
        eligible_3d_grid = is_3d_grid

    # Physical floor check: 2D requires >= 0.06 (~1.5 px); 3D orbit requires >= 0.035 (~0.9 px) when raw array present
    eff_floor = np.where(eligible_3d_grid, _CANON_FLOOR_3D, _CANON_FLOOR_2D)
    motion_norm = np.where(
        e_canon >= eff_floor,
        np.clip((e_canon - _CANON_DEADZONE) / max(0.12, denom - _CANON_DEADZONE), 0.0, 1.0),
        0.0,
    )

    # Boost active 3D parallax/orbit regions (+0.22); slightly discount uniform 2D pan_zoom (* 0.85) & 1D scroll
    active_3d_mask = eligible_3d_grid & ((e_canon >= _CANON_FLOOR_3D) | (not has_raw_frame_arrays))
    motion_norm = np.where(active_3d_mask, np.clip(motion_norm + 0.22, 0.0, 1.0), motion_norm)

    if np.any(is_pan_zoom_grid):
        high_res_pan = np.zeros((n_grid,), dtype=bool)
        for si, sh in enumerate(shots):
            if sh["camera_mode"] in ("planar_pan_zoom", "pan_zoom"):
                # High foreground residual inside pan/zoom: low H inlier ratio + strong local spike
                has_fg_spike = (sh["mean_h_inlier_ratio"] > 0.0 and sh["mean_h_inlier_ratio"] < 0.65) and (
                    sh["motion_energy_max"] >= max(0.55, 1.75 * max(sh["motion_energy_mean"], 0.1))
                )
                if has_fg_spike:
                    high_res_pan |= (grid_shot_idx == si) & (e_canon >= 0.50)
        discount_pan = is_pan_zoom_grid & (~high_res_pan)
        motion_norm = np.where(discount_pan, motion_norm * 0.85, motion_norm)

    if np.any(is_scroll_grid):
        motion_norm = np.where(is_scroll_grid, motion_norm * 0.65, motion_norm)

    motion_norm = np.clip(_smooth_1d_3tap(motion_norm), 0.0, 1.0)

    # 2b. Signal 2: `novelty_norm` [0, 1] from SigLIP2 `novelty_curve` and/or `novelty_peaks`
    novelty_norm = np.zeros((n_grid,), dtype=np.float64)
    if isinstance(novelty_curve, dict):
        nc_ts = novelty_curve.get("timestamps")
        nc_vals = novelty_curve.get("novelty_norm")
        is_z = False
        if nc_vals is None and novelty_curve.get("novelty_z") is not None:
            nc_vals = novelty_curve.get("novelty_z")
            is_z = True
        if nc_ts is not None and nc_vals is not None:
            ts_l = list(nc_ts)
            vl_l = list(nc_vals)
            m_len = min(len(ts_l), len(vl_l))
            pts: list[tuple[float, float]] = []
            for i in range(m_len):
                tv = _parse_time_sec(ts_l[i])
                vv = _finite_float(vl_l[i], 0.0)
                if tv is not None:
                    if is_z:
                        vv = (vv + 1.0) / 5.0
                    pts.append((tv, max(0.0, min(1.0, vv))))
            if len(pts) >= 2:
                pts.sort(key=lambda x: x[0])
                nt_np = np.array([p[0] for p in pts], dtype=np.float64)
                nv_np = np.array([p[1] for p in pts], dtype=np.float64)
                novelty_norm = np.clip(np.interp(grid_t, nt_np, nv_np, left=0.0, right=0.0), 0.0, 1.0)
                novelty_norm = _smooth_1d_3tap(novelty_norm)
            elif len(pts) == 1:
                _deposit_gaussian_pulse(novelty_norm, grid_t, dt, pts[0][0], pts[0][1], 1.25)

    if novelty_peaks:
        for pk in novelty_peaks:
            if not isinstance(pk, dict):
                continue
            t_pk = _parse_time_sec(pk.get("t", pk.get("peak_sec", pk.get("timestamp"))))
            if t_pk is None or not (0.0 <= t_pk <= dur):
                continue
            if pk.get("novelty_norm") is not None:
                amp = max(0.0, min(1.0, _finite_float(pk.get("novelty_norm"), 0.0)))
            else:
                z_val = _finite_float(pk.get("novelty_z", pk.get("z_score", pk.get("z"))), 0.0)
                amp = max(0.0, min(1.0, (z_val - 0.5) / 4.5))
            _deposit_gaussian_pulse(novelty_norm, grid_t, dt, t_pk, amp, 1.25)
    novelty_norm = np.clip(novelty_norm, 0.0, 1.0)

    # 2c. Signal 3: `audio_impact_norm` [0, 1] from `onset_visual_clicks` + physical non-BGM `events`
    audio_impact_norm = np.zeros((n_grid,), dtype=np.float64)
    parsed_clicks: list[tuple[float, float]] = []
    parsed_audio_evs: list[dict[str, Any]] = []
    if isinstance(audio_summary, dict):
        for clk in audio_summary.get("onset_visual_clicks") or []:
            if not isinstance(clk, dict):
                continue
            tc = _parse_time_sec(clk.get("visual_t", clk.get("t")))
            if tc is None or not (0.0 <= tc <= dur):
                continue
            fz = _finite_float(clk.get("flux_z"), 5.5)
            sc = _finite_float(clk.get("score"), 0.0)
            amp = 0.75 + 0.25 * max(
                min(1.0, max(0.0, (fz - 4.5) / 5.5)),
                min(1.0, max(0.0, (sc - 2.5) / 5.0)),
            )
            amp = max(0.75, min(1.0, amp))
            _deposit_gaussian_pulse(audio_impact_norm, grid_t, dt, tc, amp, 1.0)
            parsed_clicks.append((tc, amp))

        for ev in audio_summary.get("events") or []:
            if not isinstance(ev, dict):
                continue
            grp = str(ev.get("group") or "").strip()
            top_lbl = str(ev.get("top_label") or "").strip()
            w_grp = _classify_audio_event_weight(grp, top_lbl)
            if w_grp <= 0.0:
                continue
            es = _parse_time_sec(ev.get("start_sec", ev.get("start")))
            ee = _parse_time_sec(ev.get("end_sec", ev.get("end")))
            ep = _parse_time_sec(ev.get("peak_sec", ev.get("t")))
            if es is None and ep is None:
                continue
            if es is None:
                es = max(0.0, float(ep) - 1.0)  # type: ignore[arg-type]
            if ee is None or ee < es:
                ee = es + 1.5
            if ep is None:
                ep = 0.5 * (es + ee)
            prob = max(0.0, min(1.0, _finite_float(ev.get("peak_prob", ev.get("prob")), 0.0)))
            if prob < 0.08:
                continue
            if prob >= 0.12:
                prob_scaled = min(1.0, 0.38 + 0.62 * ((prob - 0.12) / 0.48))
            else:
                prob_scaled = (prob / 0.12) * 0.30
            amp = min(1.0, prob_scaled * w_grp)
            _deposit_span_envelope(audio_impact_norm, grid_t, dt, es, ee, ep, amp, taper_sigma=0.75)
            parsed_audio_evs.append(
                {
                    "start_sec": es,
                    "end_sec": ee,
                    "peak_sec": ep,
                    "group": grp,
                    "top_label": top_lbl,
                    "peak_prob": prob,
                }
            )
    audio_impact_norm = np.clip(audio_impact_norm, 0.0, 1.0)

    # 2d. Signal 4: `deictic_boost` [0, 0.25] from bilingual spoken action/pointing cues
    deictic_boost = np.zeros((n_grid,), dtype=np.float64)
    parsed_cues: list[dict[str, Any]] = []
    if speech_cues:
        for cue in speech_cues:
            if not isinstance(cue, dict):
                continue
            txt = " ".join(str(cue.get("text") or "").split())
            if not txt:
                continue
            cs = _parse_time_sec(cue.get("start", cue.get("start_sec")))
            if cs is None or cs > dur:
                continue
            ce = _parse_time_sec(cue.get("end", cue.get("end_sec")))
            if ce is None or ce <= cs:
                ce = min(dur, cs + 2.5)
            cs = max(0.0, cs)
            ce = min(dur, max(cs, ce))
            is_deictic = bool(_DEICTIC_ZH_RE.search(txt) or _DEICTIC_EN_RE.search(txt))
            parsed_cues.append(
                {
                    "start": cs,
                    "end": ce,
                    "text": txt,
                    "is_deictic": is_deictic,
                }
            )
            if is_deictic:
                amp = 0.25 if _STRONG_DEICTIC_RE.search(txt) else 0.20
                # Spoken deictic cues often precede or overlap the physical gesture by ~0.5..1.5s
                _deposit_span_envelope(
                    deictic_boost,
                    grid_t,
                    dt,
                    max(0.0, cs - 0.4),
                    min(dur, ce + 1.4),
                    min(dur, 0.5 * (cs + ce) + 0.3),
                    amp,
                    taper_sigma=0.85,
                )
    deictic_boost = np.clip(deictic_boost, 0.0, 0.25)

    # 2e. Signal 5: `rapid_cut_boost` [0, 0.25] (>=2 active motion-carrying cuts within an 8.0s rolling window)
    rapid_cut_boost = np.zeros((n_grid,), dtype=np.float64)
    if len(cut_ts) >= 2:
        # Require elevated motion on BOTH sides of a cut so `Static -> Active Shot -> Static` never masquerades as montage
        active_cut_list: list[float] = []
        for ct in cut_ts:
            pre_lo = max(0, int(math.floor(max(0.0, ct - 1.6) / dt)))
            pre_hi = min(n_grid, int(math.floor(max(0.0, ct - 0.1) / dt)) + 1)
            post_lo = max(0, int(math.ceil(min(dur, ct + 0.1) / dt)))
            post_hi = min(n_grid, int(math.ceil(min(dur, ct + 1.6) / dt)) + 1)
            pre_m = float(np.max(motion_norm[pre_lo:pre_hi])) if pre_hi > pre_lo else 0.0
            post_m = float(np.max(motion_norm[post_lo:post_hi])) if post_hi > post_lo else 0.0
            if pre_m >= 0.30 and post_m >= 0.30:
                active_cut_list.append(ct)

        if len(active_cut_list) >= 2:
            cuts_arr = np.asarray(active_cut_list, dtype=np.float64)
            rad_m = max(1, int(round(1.5 / dt)))
            local_motion = np.zeros((n_grid,), dtype=np.float64)
            for gi in range(n_grid):
                local_motion[gi] = float(np.max(motion_norm[max(0, gi - rad_m) : min(n_grid, gi + rad_m + 1)]))

            # Find all 8.0s windows [ct_i, ct_j] containing >=2 active cuts (ct_j - ct_i <= 8.0)
            for i_c in range(len(cuts_arr)):
                j_c = i_c
                while j_c + 1 < len(cuts_arr) and (cuts_arr[j_c + 1] - cuts_arr[i_c]) <= 8.0:
                    j_c += 1
                n_cuts_win = j_c - i_c + 1
                if n_cuts_win < 2:
                    continue
                base_c = 0.17 if n_cuts_win == 2 else (0.21 if n_cuts_win == 3 else 0.25)
                span_s = max(0.0, float(cuts_arr[i_c]) - 1.5)
                span_e = min(dur, float(cuts_arr[j_c]) + 1.5)
                lo = max(0, int(math.floor(span_s / dt)))
                hi = min(n_grid, int(math.ceil(span_e / dt)) + 1)
                if hi <= lo:
                    continue
                sub_t = grid_t[lo:hi]
                d_nearest_cut = np.min(np.abs(sub_t[:, None] - cuts_arr[i_c : j_c + 1][None, :]), axis=1)
                prox = 0.78 + 0.22 * np.exp(-0.5 * (d_nearest_cut / 1.5) ** 2)
                vals = np.where(local_motion[lo:hi] >= 0.35, base_c * prox, 0.0)
                np.maximum(rapid_cut_boost[lo:hi], vals, out=rapid_cut_boost[lo:hi])
    rapid_cut_boost = np.clip(rapid_cut_boost, 0.0, 0.25)

    # 3. Composite dynamic salience curve S(t) in [0, 1] with strict static-screen suppression gate
    has_dynamic_evidence = (
        (motion_norm >= 0.28)
        | active_3d_mask
        | ((audio_impact_norm >= 0.55) & (motion_norm >= 0.15))
    )
    if not np.any(has_dynamic_evidence):
        return []

    av_synergy = 0.10 * audio_impact_norm * np.clip(motion_norm / 0.30, 0.0, 1.0)
    raw_salience = (
        0.52 * motion_norm
        + 0.18 * novelty_norm
        + 0.22 * audio_impact_norm
        + av_synergy
        + deictic_boost
        + rapid_cut_boost
        + np.where(active_3d_mask, 0.14, 0.0)
    )
    salience = np.where(has_dynamic_evidence, np.clip(raw_salience, 0.0, 1.0), 0.0)
    min_salience_peak = 0.18
    if float(np.max(salience)) < min_salience_peak:
        return []

    # 4. Greedy peak picking with plateau-centering tie-breaker & Temporal NMS
    # (`abs(peak_a - peak_b) >= min_spacing_sec`, outside accepted windows, & window IoU < 0.30)
    plateau_center_score = np.where(
        salience >= min_salience_peak,
        salience + 0.035 * _gaussian_smooth_1d(salience, dt, sigma_sec=2.0) + 0.015 * e_canon,
        0.0,
    )
    order = np.argsort(-plateau_center_score)
    selected_raw: list[dict[str, Any]] = []
    min_win_dur = min(4.0, dur)
    max_win_dur = min(10.0, dur)

    for idx_np in order:
        if len(selected_raw) >= eff_max:
            break
        pk_i = int(idx_np)
        s_pk = float(salience[pk_i])
        if s_pk < min_salience_peak:
            if float(plateau_center_score[pk_i]) <= 0.0:
                break
            continue
        peak_sec = float(grid_t[pk_i])

        if any(
            abs(peak_sec - prev["peak_sec"]) < eff_spacing
            or (prev["start_sec"] - 0.5) <= peak_sec <= (prev["end_sec"] + 0.5)
            for prev in selected_raw
        ):
            continue

        # Inspect local neighborhood (+-1.5s) to check cross-cut montage status before forming window
        nb_rad = max(1, int(round(1.5 / dt)))
        nb_lo = max(0, pk_i - nb_rad)
        nb_hi = min(n_grid, pk_i + nb_rad + 1)
        c_local = float(np.max(rapid_cut_boost[nb_lo:nb_hi]))
        m_local = float(np.max(motion_norm[nb_lo:nb_hi]))
        nearby_cuts = [ct for ct in cut_ts if abs(ct - peak_sec) <= 3.0]
        want_cross_cut = (
            (not bool(active_3d_mask[pk_i]))
            and c_local >= 0.12
            and m_local >= 0.35
            and len(nearby_cuts) >= 1
        )

        if want_cross_cut:
            # Intentionally span across nearby cut(s) with >=1.8s margin on each side for cross-cut Re-ID
            anchor_ct = min(nearby_cuts, key=lambda ct: abs(ct - peak_sec))
            w_start = min(peak_sec - 2.5, anchor_ct - 2.2)
            w_end = max(peak_sec + 2.5, anchor_ct + 2.2)
            # If a second cut lies close within max_win_dur, cover it cleanly if it fits <= 9.0s
            for ct2 in nearby_cuts:
                cand_s = min(w_start, ct2 - 1.5)
                cand_e = max(w_end, ct2 + 1.5)
                if (cand_e - cand_s) <= min(9.0, max_win_dur):
                    w_start, w_end = cand_s, cand_e
        else:
            # Expand around peak while salience stays >= 45% of peak (base +-2.5s -> 5.0s window)
            thresh_w = max(0.14, 0.45 * s_pk)
            li = pk_i
            while li > 0 and salience[li - 1] >= thresh_w and (peak_sec - float(grid_t[li - 1])) <= 5.0:
                li -= 1
            ri = pk_i
            while (
                ri + 1 < n_grid
                and salience[ri + 1] >= thresh_w
                and (float(grid_t[ri + 1]) - peak_sec) <= 5.0
            ):
                ri += 1
            w_start = min(float(grid_t[li]), peak_sec - 2.5)
            w_end = max(float(grid_t[ri]), peak_sec + 2.5)

            # Snap non-cross-cut windows cleanly to shot boundaries within 1.2s of window edges
            left_cuts = [ct for ct in cut_ts if abs(ct - w_start) <= 1.2 and ct <= peak_sec - 0.5]
            if left_cuts:
                w_start = max(left_cuts)
            right_cuts = [ct for ct in cut_ts if abs(ct - w_end) <= 1.2 and ct >= peak_sec + 0.5]
            if right_cuts:
                w_end = min(right_cuts)

        # Clamp to [0, dur] and enforce [min_win_dur (4.0s), max_win_dur (10.0s)] window span
        w_start = max(0.0, w_start)
        w_end = min(dur, w_end)
        if (w_end - w_start) > max_win_dur:
            half = 0.5 * max_win_dur
            w_start = max(0.0, min(peak_sec - half, dur - max_win_dur))
            w_end = min(dur, w_start + max_win_dur)
        if (w_end - w_start) < min_win_dur:
            mid = 0.5 * (w_start + w_end)
            w_start = max(0.0, mid - 0.5 * min_win_dur)
            w_end = min(dur, w_start + min_win_dur)
            if (w_end - w_start) < min_win_dur:
                w_start = max(0.0, w_end - min_win_dur)
        # Ensure peak_sec lies inside [w_start, w_end]
        if peak_sec < w_start:
            shift = w_start - peak_sec
            w_start = max(0.0, w_start - shift)
            w_end = max(w_start + min_win_dur, min(dur, w_end - shift))
        elif peak_sec > w_end:
            shift = peak_sec - w_end
            w_end = min(dur, w_end + shift)
            w_start = min(w_end - min_win_dur, max(0.0, w_start + shift))

        # Temporal 1D window IoU NMS (< 0.30)
        iou_conflict = False
        for prev in selected_raw:
            inter = max(0.0, min(w_end, prev["end_sec"]) - max(w_start, prev["start_sec"]))
            if inter > 0.0:
                union = max(1e-6, (w_end - w_start) + (prev["end_sec"] - prev["start_sec"]) - inter)
                if (inter / union) >= 0.30:
                    iou_conflict = True
                    break
        if iou_conflict:
            continue

        selected_raw.append(
            {
                "pk_i": pk_i,
                "peak_sec": peak_sec,
                "start_sec": w_start,
                "end_sec": w_end,
                "raw_salience": s_pk,
            }
        )

    if not selected_raw:
        return []

    # Sort chronologically so hotspot IDs follow timeline order
    selected_raw.sort(key=lambda item: (item["start_sec"], item["peak_sec"]))

    # 5-7. Classify `kind`, gather tags/signals, format zoom timestamps & concise Chinese `why_zh`
    hotspots: list[dict[str, Any]] = []
    for idx, item in enumerate(selected_raw, start=1):
        pk_i = item["pk_i"]
        start_sec = float(item["start_sec"])
        end_sec = float(item["end_sec"])
        peak_sec = float(item["peak_sec"])
        s_pk = float(item["raw_salience"])

        w_lo = max(0, int(math.floor(start_sec / dt)))
        w_hi = min(n_grid, int(math.ceil(end_sec / dt)) + 1)
        p_lo = max(w_lo, pk_i - max(1, int(round(1.5 / dt))))
        p_hi = min(w_hi, pk_i + max(1, int(round(1.5 / dt))) + 1)
        if p_hi <= p_lo:
            p_lo, p_hi = pk_i, min(n_grid, pk_i + 1)

        m_val = float(np.max(motion_norm[p_lo:p_hi]))
        n_val = float(np.max(novelty_norm[p_lo:p_hi]))
        a_val = float(np.max(audio_impact_norm[p_lo:p_hi]))
        d_val = float(np.max(deictic_boost[p_lo:p_hi]))
        c_val = float(np.max(rapid_cut_boost[p_lo:p_hi]))

        camera_mode = grid_cam_mode[pk_i]
        if has_frame_3d_orbit and bool(grid_long_shot_mask[pk_i]) and camera_mode == "3d_parallax_or_orbit":
            win_o3d_mean = float(np.mean(grid_o3d[w_lo:w_hi])) if w_hi > w_lo else 0.0
            pk_o3d_mean = float(np.mean(grid_o3d[p_lo:p_hi])) if p_hi > p_lo else 0.0
            local_3d_orbit_score = max(win_o3d_mean, pk_o3d_mean)
            if local_3d_orbit_score < 0.15:
                camera_mode = "static_2d"
        elif camera_mode != "3d_parallax_or_orbit" and w_hi > w_lo:
            frac_3d = float(np.mean(active_3d_mask[w_lo:w_hi]))
            if frac_3d >= 0.40:
                camera_mode = "3d_parallax_or_orbit"

        internal_cuts = [ct for ct in cut_ts if (start_sec + 0.25) < ct < (end_sec - 0.25)]

        if camera_mode == "3d_parallax_or_orbit":
            kind = "l3_3d_orbit"
        elif len(internal_cuts) >= 1 and c_val >= 0.12 and m_val >= 0.35:
            kind = "l3_cross_cut_action"
        elif a_val >= 0.50:
            kind = "l3_av_impact"
        else:
            kind = "l3_dynamic_action"

        has_onset_click = any((start_sec - 0.4) <= tc <= (end_sec + 0.4) for tc, _ in parsed_clicks)
        audio_tags: list[str] = []
        if has_onset_click:
            audio_tags.append("onset_click")
        for aev in parsed_audio_evs:
            if aev["end_sec"] >= (start_sec - 0.3) and aev["start_sec"] <= (end_sec + 0.3):
                for tag_cand in (aev["group"], aev["top_label"]):
                    if tag_cand and tag_cand not in audio_tags:
                        audio_tags.append(tag_cand)

        event_tags: list[str] = ["l3_action"]
        if kind == "l3_3d_orbit" or camera_mode == "3d_parallax_or_orbit":
            event_tags.append("3d_orbit")
        if kind == "l3_cross_cut_action" or (len(internal_cuts) >= 1 and c_val >= 0.12):
            event_tags.append("cross_cut_reid")
        if has_onset_click:
            event_tags.append("onset_click")
        if a_val >= 0.45 or any(t != "onset_click" for t in audio_tags):
            event_tags.append("acoustic_impact")
        if d_val >= 0.10:
            event_tags.append("deictic_action")
        if n_val >= 0.55:
            event_tags.append("visual_novelty")
        event_tags = list(dict.fromkeys(event_tags))

        # Best overlapping spoken snippet (<= 48 chars), prioritizing deictic cues
        ov_cues = [
            c
            for c in parsed_cues
            if c["end"] >= (start_sec - 0.8) and c["start"] <= (end_sec + 0.4)
        ]
        speech_snippet = ""
        if ov_cues:
            ov_cues.sort(key=lambda c: (0 if c["is_deictic"] else 1, abs(0.5 * (c["start"] + c["end"]) - peak_sec)))
            raw_txt = ov_cues[0]["text"]
            speech_snippet = raw_txt if len(raw_txt) <= 48 else (raw_txt[:47] + "…")

        # Calibrate genuine hotspot score into [0.72, 0.97] for seamless Attention Hints integration
        cal_score = 0.72 + 0.25 * min(1.0, max(0.0, (s_pk - min_salience_peak) / (0.85 - min_salience_peak)))
        cal_score = min(0.97, max(0.72, cal_score))

        zoom_ts_str = _format_zoom_timestamps(start_sec, end_sec, peak_sec, dur)

        why_parts: list[str] = []
        if kind == "l3_3d_orbit":
            why_parts.append("检测到 3D 视口旋转/视差运镜")
        elif kind == "l3_cross_cut_action":
            why_parts.append(f"检测到跨切镜连续高动态动作（跨越 {len(internal_cuts)} 处切镜，适合跨镜 Re-ID）")
        elif kind == "l3_av_impact":
            why_parts.append("检测到音画同步瞬态冲击/交互动作")
        else:
            why_parts.append("检测到显著前景运动峰值")

        sig_notes: list[str] = [f"运动={m_val:.2f}"]
        if n_val >= 0.40:
            sig_notes.append(f"语义新颖度={n_val:.2f}")
        if audio_tags:
            sig_notes.append(f"声学=[{', '.join(audio_tags[:3])}]")
        if d_val >= 0.10:
            if speech_snippet:
                short_sp = speech_snippet if len(speech_snippet) <= 18 else (speech_snippet[:17] + "…")
                sig_notes.append(f"口头指代「{short_sp}」")
            else:
                sig_notes.append("伴随口头动作指代")
        why_zh = f"{'；'.join(why_parts)}（{'，'.join(sig_notes)}），建议用 zoom_mode=\"l3_track\" 追踪动态细节。"

        hotspots.append(
            {
                "hotspot_id": f"l3_hs_{idx:02d}",
                "start_sec": float(round(start_sec, 2)),
                "end_sec": float(round(end_sec, 2)),
                "peak_sec": float(round(peak_sec, 2)),
                "score": float(round(cal_score, 3)),
                "kind": kind,
                "camera_mode": camera_mode,
                "event_tags": event_tags,
                "audio_tags": audio_tags,
                "speech_snippet": speech_snippet,
                "signals": {
                    "motion_norm": float(round(m_val, 3)),
                    "novelty_norm": float(round(n_val, 3)),
                    "audio_impact_norm": float(round(a_val, 3)),
                    "deictic_boost": float(round(d_val, 3)),
                    "rapid_cut_boost": float(round(c_val, 3)),
                },
                "recommended_zoom_timestamps": zoom_ts_str,
                "recommended_zoom_mode": "l3_track",
                "why_zh": why_zh,
            }
        )

    return hotspots


def _is_ascii_token(tok: str) -> bool:
    return bool(tok) and all(ord(ch) < 128 for ch in tok)


def _term_in_text(term: str, text_lower: str) -> bool:
    t = (term or "").strip().lower()
    if not t or not text_lower:
        return False
    if _is_ascii_token(t):
        if len(t) <= 2 and t not in ("3d", "up"):
            return False
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", text_lower))
    return t in text_lower


def _expand_bilingual_query_terms(query_lower: str) -> list[tuple[str, tuple[str, ...]]]:
    """Finds bilingual equivalence groups triggered by `query_lower`."""
    matched_groups: list[tuple[str, tuple[str, ...]]] = []
    for grp in _BILINGUAL_EQUIVALENT_GROUPS:
        for term in grp:
            if _term_in_text(term, query_lower):
                matched_groups.append((term, grp))
                break
    return matched_groups


_TEMPLATE_BOILERPLATE_RE = re.compile(
    r"(?:检测到|显著前景运动峰值|连续高动态动作|音画同步瞬态|建议用[^。]*|追踪动态细节|未核验\s*Tier-1\s*)"
)


def _extract_query_tokens(query_lower: str) -> list[str]:
    """Extracts standalone Latin/numeric tokens (>=2 chars) and CJK bigrams/phrases not already stop-words."""
    tokens: list[str] = []
    stop_en = {
        "the",
        "and",
        "with",
        "from",
        "into",
        "over",
        "this",
        "that",
        "what",
        "where",
        "when",
        "dynamic",
        "state",
    }
    for m in re.finditer(r"[a-z0-9][a-z0-9_-]{1,}", query_lower):
        tok = m.group(0)
        if tok not in stop_en:
            tokens.append(tok)
    # Strip CS compound false-friends like "动态规划" before CJK bigram slicing
    cleaned_cjk = re.sub(r"动态(?:规划|类型|内存|链接|数组|绑定|路由|代理)", " ", query_lower)
    stop_cjk = {
        "这个",
        "那个",
        "什么",
        "哪里",
        "视频",
        "画面",
        "时候",
        "一下",
        "里面",
        "检测",
        "测到",
        "建议",
        "细节",
        "追踪",
        "连续",
        "同步",
        "状态",
        "转移",
        "规划",
        "方程",
    }
    for m in re.finditer(r"[\u4e00-\u9fff]{2,}", cleaned_cjk):
        run = m.group(0)
        if len(run) <= 4 and run not in stop_cjk:
            tokens.append(run)
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            if bg not in stop_cjk:
                tokens.append(bg)
    return list(dict.fromkeys(tokens))


def _extract_hoi_contact_frame_count(item: dict[str, Any], *, default_when_active: int = 0) -> int:
    """Extracts HOI contact frame count from int OR list/tuple fields (NEVER falls back to visible_frames!)."""
    for key in ("hoi_frames", "contact_frames", "hand_contact_frames"):
        if key not in item or item[key] is None:
            continue
        val = item[key]
        if isinstance(val, (list, tuple, set)):
            return len(val) if len(val) > 0 else default_when_active
        iv = int(_finite_float(val, 0.0))
        if iv > 0:
            return iv
    return default_when_active


def _temporal_iou_1d(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0.0:
        return 0.0
    union = max(1e-6, (a_end - a_start) + (b_end - b_start) - inter)
    return inter / union


def _normalize_action_record(raw: dict[str, Any], *, default_tier: str) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    win = raw.get("window") if isinstance(raw.get("window"), dict) else {}
    s_sec = _parse_time_sec(raw.get("start_sec", win.get("start_sec")))
    e_sec = _parse_time_sec(raw.get("end_sec", win.get("end_sec")))
    p_sec = _parse_time_sec(raw.get("peak_sec", raw.get("anchor_t")))
    if s_sec is None and p_sec is None:
        return None
    if s_sec is None:
        s_sec = max(0.0, float(p_sec) - 2.5)  # type: ignore[arg-type]
    if e_sec is None or e_sec <= s_sec:
        e_sec = s_sec + 4.0
    if p_sec is None or not (s_sec <= p_sec <= e_sec):
        p_sec = 0.5 * (s_sec + e_sec)

    raw_tier = str(raw.get("source_tier") or "").strip().lower()
    if raw_tier in ("tier2_verified", "tier2"):
        source_tier = "tier2_verified"
    elif raw_tier in ("tier1_hotspot", "tier1"):
        source_tier = "tier1_hotspot"
    elif (
        raw.get("hoi_interactions")
        or raw.get("entities")
        or raw.get("verified") is True
        or "tier2" in str(raw.get("source") or "").lower()
    ):
        source_tier = "tier2_verified"
    else:
        source_tier = default_tier

    kind = str(
        raw.get("kind")
        or ("l3_tier2_verified" if source_tier == "tier2_verified" else "l3_dynamic_action")
    ).strip()
    camera_mode = str(raw.get("camera_mode") or "").strip()

    # Entities: support list[str] or list[dict]
    entity_labels: list[str] = []
    directions: list[str] = []
    hand_touched_entities = 0
    entity_reid_hits = 0
    entity_occ_hits = 0
    max_hoi_frames = 0
    for ent in raw.get("entities") or []:
        if isinstance(ent, str) and ent.strip():
            lbl = ent.strip()
            if lbl not in entity_labels:
                entity_labels.append(lbl)
        elif isinstance(ent, dict):
            lbl = str(ent.get("label") or ent.get("name") or "").strip()
            if lbl and lbl not in entity_labels:
                entity_labels.append(lbl)
            for dk in ("direction", "direction_3d", "motion_direction", "dominant_direction", "dir_zh"):
                dv = str(ent.get(dk) or "").strip()
                if dv and dv not in directions:
                    directions.append(dv)
            is_ent_ht = bool(ent.get("hand_touched") or ent.get("hoi_active"))
            ent_cf = _extract_hoi_contact_frame_count(ent, default_when_active=1 if is_ent_ht else 0)
            if is_ent_ht or ent_cf > 0:
                hand_touched_entities += 1
                max_hoi_frames = max(max_hoi_frames, max(1, ent_cf))
            if (
                ent.get("cross_cut_matched")
                or ent.get("reid_matched")
                or len(ent.get("cross_cut_reid_events") or []) > 0
                or len(ent.get("shots_present") or ent.get("shot_ids_present") or []) > 1
            ):
                entity_reid_hits += 1
            if (
                ent.get("occlusion_recovered")
                or len(ent.get("occlusion_events") or []) > 0
                or int(_finite_float(ent.get("occlusion_count"), 0.0)) > 0
            ):
                entity_occ_hits += 1

    # HOI interactions: support list[dict] or list[str] (NEVER fall back to visible_frames!)
    hoi_list: list[dict[str, Any]] = []
    hoi_labels: list[str] = []
    for hoi in raw.get("hoi_interactions") or []:
        if isinstance(hoi, dict):
            clean_h = dict(hoi)
            hoi_list.append(clean_h)
            hlbl = str(hoi.get("label") or hoi.get("object") or hoi.get("target") or "").strip()
            if hlbl and hlbl not in hoi_labels:
                hoi_labels.append(hlbl)
            if hlbl and hlbl not in entity_labels:
                entity_labels.append(hlbl)
            cf = _extract_hoi_contact_frame_count(hoi, default_when_active=1)
            max_hoi_frames = max(max_hoi_frames, cf)
            for dk in ("direction", "motion_direction", "dir_zh"):
                dv = str(hoi.get(dk) or "").strip()
                if dv and dv not in directions:
                    directions.append(dv)
        elif isinstance(hoi, str) and hoi.strip():
            hlbl = hoi.strip()
            hoi_list.append({"label": hlbl})
            if hlbl not in hoi_labels:
                hoi_labels.append(hlbl)
            if hlbl and hlbl not in entity_labels:
                entity_labels.append(hlbl)
            max_hoi_frames = max(max_hoi_frames, 1)

    for dk in ("dominant_direction", "direction", "direction_3d"):
        dv = str(raw.get(dk) or "").strip()
        if dv and dv not in directions:
            directions.append(dv)
    for dv in raw.get("directions") or []:
        if isinstance(dv, str) and dv.strip() and dv.strip() not in directions:
            directions.append(dv.strip())
    for k3d in raw.get("entities_3d_kinematics") or []:
        if isinstance(k3d, dict):
            klbl = str(k3d.get("label") or "").strip()
            if klbl and klbl not in entity_labels:
                entity_labels.append(klbl)
            kdir = str(k3d.get("direction_3d") or "").strip()
            if kdir and kdir not in directions:
                directions.append(kdir)
    z_kin_raw = raw.get("z_kinematics_summary")
    if isinstance(z_kin_raw, dict) and str(z_kin_raw.get("camera_zoom_state") or "") == "optical_zoom":
        if "camera_zoom_only" not in directions:
            directions.append("camera_zoom_only")

    # Event types / tags
    ev_types: list[str] = []
    for src_key in ("event_types", "event_tags"):
        for t in raw.get(src_key) or []:
            ts = str(t or "").strip()
            if ts and ts not in ev_types:
                ev_types.append(ts)
    if kind and kind not in ev_types:
        ev_types.append(kind)
    if "l3_action" not in ev_types:
        ev_types.insert(0, "l3_action")

    # Audio tags
    audio_tags: list[str] = []
    for at in raw.get("audio_tags") or raw.get("audio_events") or []:
        if isinstance(at, str) and at.strip():
            if at.strip() not in audio_tags:
                audio_tags.append(at.strip())
        elif isinstance(at, dict):
            for k in ("group", "top_label", "label_zh"):
                v = str(at.get(k) or "").strip()
                if v and v not in audio_tags:
                    audio_tags.append(v)

    cross_cut_reid_count = max(
        int(_finite_float(raw.get("cross_cut_reid_count"), 0.0)),
        len(raw.get("cross_cut_links") or []),
        entity_reid_hits,
    )
    occlusion_count = max(
        int(_finite_float(raw.get("occlusion_count"), 0.0)),
        entity_occ_hits,
    )
    hand_count = max(
        int(_finite_float(raw.get("hand_interacted_count"), 0.0)),
        len(hoi_list),
        hand_touched_entities,
    )

    ev_types_lower = {e.lower() for e in ev_types}
    audio_tags_lower = {a.lower() for a in audio_tags}
    has_hoi = (source_tier == "tier2_verified" and (len(hoi_list) > 0 or hand_count > 0)) or bool(
        ev_types_lower & {"hoi", "hand_interaction", "hand", "hand_object_interaction"}
    )
    is_3d_orbit = (camera_mode == "3d_parallax_or_orbit") or bool(
        ev_types_lower & {"3d_orbit", "l3_3d_orbit", "camera_3d_orbit"}
    )
    has_cross_cut = (cross_cut_reid_count > 0) or bool(
        ev_types_lower & {"cross_cut_reid", "l3_cross_cut_action", "cross_cut_action", "reid"}
    )
    has_occlusion = (occlusion_count > 0) or bool(ev_types_lower & {"occlusion", "occlusion_recovery"})
    has_onset_click = bool(ev_types_lower & {"onset_click", "click_onset"}) or bool(
        audio_tags_lower & {"onset_click", "click_onset"}
    )
    has_av_impact = has_onset_click or (kind == "l3_av_impact") or bool(
        ev_types_lower & {"acoustic_impact", "l3_av_impact", "av_impact", "audio_impact"}
    )

    base_score = _finite_float(
        raw.get("score", raw.get("confidence")),
        0.84 if source_tier == "tier2_verified" else 0.78,
    )
    base_score = max(0.30, min(0.99, base_score))

    summary_zh = str(raw.get("summary_zh") or raw.get("why_zh") or "").strip()
    search_text = str(raw.get("search_text") or "").strip()
    speech_snippet = str(raw.get("speech_snippet") or "").strip()

    zoom_ts = str(raw.get("recommended_zoom_timestamps") or "").strip()
    if not zoom_ts:
        zoom_ts = _format_zoom_timestamps(s_sec, e_sec, p_sec, max(e_sec, 4.0))
    zoom_mode = str(raw.get("recommended_zoom_mode") or "l3_track").strip() or "l3_track"

    raw_bbox = raw.get("bbox")
    bbox: list[float] | None = None
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        vals = [_finite_float(x, -1.0) for x in raw_bbox]
        if all(0.0 <= v <= 1.0 for v in vals) and vals[2] > vals[0] and vals[3] > vals[1]:
            bbox = [round(v, 4) for v in vals]

    cleaned_summary_for_blob = _TEMPLATE_BOILERPLATE_RE.sub(" ", summary_zh)
    blob = " | ".join(
        filter(
            None,
            [
                " ".join(entity_labels),
                " ".join(hoi_labels),
                " ".join(directions),
                " ".join(audio_tags),
                " ".join(ev_types),
                camera_mode,
                kind,
                cleaned_summary_for_blob,
                search_text,
                speech_snippet,
            ],
        )
    ).lower()

    raw_hs_id = str(raw.get("hotspot_id") or "").strip()
    raw_ev_id = str(raw.get("event_id") or "").strip()
    dedup_ids: set[str] = set()
    for id_val in (raw_hs_id, raw_ev_id):
        if id_val:
            dedup_ids.add(id_val)
            if id_val.startswith("t1_") and len(id_val) > 3:
                dedup_ids.add(id_val[3:])
            else:
                dedup_ids.add(f"t1_{id_val}")

    return {
        "hotspot_id": raw_hs_id or raw_ev_id,
        "event_id": raw_ev_id or raw_hs_id,
        "dedup_ids": dedup_ids,
        "start_sec": float(s_sec),
        "end_sec": float(e_sec),
        "peak_sec": float(p_sec),
        "source_tier": source_tier,
        "kind": kind,
        "camera_mode": camera_mode,
        "base_score": base_score,
        "event_types": ev_types,
        "ev_types_lower": ev_types_lower,
        "audio_tags": audio_tags,
        "entities": entity_labels,
        "hoi_interactions": hoi_list,
        "hoi_labels": hoi_labels,
        "max_hoi_frames": max_hoi_frames,
        "directions": directions,
        "cross_cut_reid_count": cross_cut_reid_count,
        "occlusion_count": occlusion_count,
        "has_hoi": has_hoi,
        "is_3d_orbit": is_3d_orbit,
        "has_cross_cut": has_cross_cut,
        "has_occlusion": has_occlusion,
        "has_onset_click": has_onset_click,
        "has_av_impact": has_av_impact,
        "summary_zh": summary_zh,
        "search_text": search_text,
        "speech_snippet": speech_snippet,
        "recommended_zoom_timestamps": zoom_ts,
        "recommended_zoom_mode": zoom_mode,
        "bbox": bbox,
        "blob_lower": blob,
    }


def _matches_single_event_type(rec: dict[str, Any], raw_tok: str) -> bool:
    canon = _EVENT_TYPE_ALIASES.get(raw_tok, raw_tok)
    if canon == "any_action":
        return True
    if canon == "hoi":
        return bool(rec["has_hoi"])
    if canon == "3d_orbit":
        return bool(rec["is_3d_orbit"])
    if canon == "cross_cut_reid":
        return bool(rec["has_cross_cut"])
    if canon == "occlusion":
        return bool(rec["has_occlusion"])
    if canon == "onset_click":
        return bool(rec["has_onset_click"])
    if canon == "acoustic_impact":
        return bool(rec["has_av_impact"])
    return (
        raw_tok in rec["ev_types_lower"]
        or raw_tok == rec["kind"].lower()
        or raw_tok == rec["camera_mode"].lower()
    )


def _build_action_evidence(rec: dict[str, Any]) -> str:
    if rec["source_tier"] == "tier2_verified":
        ents = rec["entities"]
        hoi_lbls = rec["hoi_labels"]
        details: list[str] = []
        if rec["directions"]:
            d0 = rec["directions"][0]
            details.append(f"向{d0}" if _is_ascii_token(d0) else d0)
        if rec["has_hoi"]:
            if rec["max_hoi_frames"] > 0:
                details.append(f"{rec['max_hoi_frames']}f HOI")
            else:
                details.append("HOI")
        if rec["cross_cut_reid_count"] > 0:
            details.append(f"Re-ID={rec['cross_cut_reid_count']}")
        if rec["occlusion_count"] > 0:
            details.append(f"occlusion={rec['occlusion_count']}")
        if rec["is_3d_orbit"]:
            details.append("3D orbit")

        if rec["has_hoi"]:
            subj = "person" if "person" in [e.lower() for e in ents] else (ents[0] if ents else "hand")
            objs = [lbl for lbl in (hoi_lbls or ents) if lbl.lower() != subj.lower()]
            pair_str = f"{subj} + {', '.join(objs[:2])}" if objs else ", ".join(ents[:3]) or "object"
            suffix = f" ({', '.join(details)})" if details else ""
            return f"L3 Track [hand]: {pair_str}{suffix}"

        ent_str = ", ".join(ents[:3]) if ents else (rec["summary_zh"][:48] or rec["kind"])
        suffix = f" ({', '.join(details)})" if details else ""
        return f"L3 Track: {ent_str}{suffix}"

    desc = rec["summary_zh"] or rec["camera_mode"] or "dynamic hotspot"
    if len(desc) > 76:
        desc = desc[:75] + "…"
    return f"L3 Hotspot ({rec['kind']}): {desc}"


def query_l3_action_candidates(
    *,
    action_events_data: dict[str, Any] | None = None,
    tier1_data: dict[str, Any] | None = None,
    query: str = "",
    event_type: str = "",
    top_k: int = 10,
) -> list[TimeWindowCandidate]:
    """Queries unified L3 action events (Tier-2 verified tracks + Tier-1 hotspots) for RRF fusion."""
    k_limit = max(0, int(top_k))
    if k_limit == 0:
        return []

    records: list[dict[str, Any]] = []
    seen_hs_ids: set[str] = set()

    if isinstance(action_events_data, dict):
        raw_evs = action_events_data.get("events")
        if not isinstance(raw_evs, list):
            raw_evs = action_events_data.get("action_events")
        if isinstance(raw_evs, list):
            for raw in raw_evs:
                norm = _normalize_action_record(raw, default_tier="tier1_hotspot")
                if norm is not None:
                    records.append(norm)
                    seen_hs_ids.update(norm["dedup_ids"])

    # Fallback to (or backfill missing Tier-1 hotspots from) `tier1_data["action_hotspots"]`
    if isinstance(tier1_data, dict):
        t1_hs = tier1_data.get("action_hotspots")
        if isinstance(t1_hs, list):
            for raw in t1_hs:
                norm = _normalize_action_record(raw, default_tier="tier1_hotspot")
                if norm is None:
                    continue
                if norm["dedup_ids"] and (norm["dedup_ids"] & seen_hs_ids):
                    continue
                # Avoid duplicating a hotspot already represented in `action_events_data` (IoU >= 0.50)
                dup = False
                for ex in records:
                    if ex["source_tier"] == "tier1_hotspot":
                        if _temporal_iou_1d(norm["start_sec"], norm["end_sec"], ex["start_sec"], ex["end_sec"]) >= 0.50:
                            dup = True
                            break
                if not dup:
                    records.append(norm)
                    seen_hs_ids.update(norm["dedup_ids"])

    if not records:
        return []

    ev_tokens = [
        tok.strip().lower()
        for tok in re.split(r"[,|;，]+", event_type or "")
        if tok.strip()
    ]
    q_clean = " ".join((query or "").strip().lower().split())

    # Pre-analyze query intent & bilingual terms once
    q_wants_hoi = any(_term_in_text(t, q_clean) for t in _CONCEPT_HOI_TERMS) if q_clean else False
    q_wants_3d = any(_term_in_text(t, q_clean) for t in _CONCEPT_3D_TERMS) if q_clean else False
    q_wants_reid = any(_term_in_text(t, q_clean) for t in _CONCEPT_REID_TERMS) if q_clean else False
    q_wants_occ = any(_term_in_text(t, q_clean) for t in _CONCEPT_OCCLUSION_TERMS) if q_clean else False
    q_wants_impact = any(_term_in_text(t, q_clean) for t in _CONCEPT_IMPACT_TERMS) if q_clean else False
    q_wants_generic_action = (
        any(_term_in_text(t, q_clean) for t in _CONCEPT_GENERIC_ACTION_TERMS) if q_clean else False
    )
    q_bilingual_groups = _expand_bilingual_query_terms(q_clean) if q_clean else []
    q_tokens = _extract_query_tokens(q_clean) if q_clean else []

    scored: list[tuple[float, float, dict[str, Any]]] = []
    for rec in records:
        ev_match_count = 0
        if ev_tokens:
            ev_match_count = sum(1 for tok in ev_tokens if _matches_single_event_type(rec, tok))
            if ev_match_count == 0:
                continue

        q_score = 0.0
        blob = rec["blob_lower"]
        ent_blob = " ".join(rec["entities"]).lower()
        hoi_blob = " ".join(rec["hoi_labels"]).lower()

        if q_clean:
            if q_wants_hoi:
                if rec["has_hoi"]:
                    q_score += 0.36
                elif "deictic_action" in rec["ev_types_lower"] and _term_in_text("手", blob):
                    q_score += 0.12
            if q_wants_3d and rec["is_3d_orbit"]:
                q_score += 0.36
            if q_wants_reid and rec["has_cross_cut"]:
                q_score += 0.36
            if q_wants_occ and rec["has_occlusion"]:
                q_score += 0.36
            if q_wants_impact and (rec["has_av_impact"] or bool(rec["audio_tags"])):
                q_score += 0.30
            if q_wants_generic_action:
                q_score += 0.15

            # Bilingual entity / direction group matching (e.g. "滑板" <-> "skateboard", "向右" <-> "right")
            for _, grp in q_bilingual_groups:
                if any(_term_in_text(syn, hoi_blob) for syn in grp):
                    q_score += 0.42
                elif any(_term_in_text(syn, ent_blob) for syn in grp):
                    q_score += 0.34
                elif any(_term_in_text(syn, blob) for syn in grp):
                    q_score += 0.22

            # Direct open-world token matching across entities, HOI, audio_tags, summary_zh, search_text
            tok_hits = 0
            for tok in q_tokens:
                if _term_in_text(tok, hoi_blob):
                    q_score += 0.26
                    tok_hits += 1
                elif _term_in_text(tok, ent_blob):
                    q_score += 0.20
                    tok_hits += 1
                elif _term_in_text(tok, blob):
                    q_score += 0.10
                    tok_hits += 1
                if tok_hits >= 5:
                    break

            # When `event_type` was NOT explicitly requested, require positive text/concept relevance
            if not ev_tokens and q_score <= 0.0:
                continue

        tier_boost = 0.15 if rec["source_tier"] == "tier2_verified" else 0.0
        ev_boost = 0.12 * min(2, ev_match_count)
        richness_boost = (
            (0.04 if rec["has_hoi"] else 0.0)
            + (0.03 if rec["cross_cut_reid_count"] > 0 else 0.0)
            + (0.02 if rec["occlusion_count"] > 0 else 0.0)
        )
        total_score = rec["base_score"] * 0.55 + tier_boost + ev_boost + q_score + richness_boost
        scored.append((total_score, q_score, rec))

    if not scored:
        return []

    # When BOTH `event_type` and `query` are specified, prefer conjunctive matches (`q_score > 0`)
    # whenever at least one `event_type` hit matched the text query (gracefully retaining `event_type`
    # hits only when open-world labels were generic like `hand_manipulated_object`).
    if ev_tokens and q_clean and any(qs > 0.0 for _, qs, _ in scored):
        scored = [item for item in scored if item[1] > 0.0]

    scored.sort(
        key=lambda item: (
            -item[0],
            0 if item[2]["source_tier"] == "tier2_verified" else 1,
            item[2]["start_sec"],
        )
    )

    # Suppress redundant unverified `tier1_hotspot` candidates that overlap (`IoU >= 0.50`)
    # with any matched `tier2_verified` candidate so already-verified windows are never duplicated.
    verified_matched = [rec for _, _, rec in scored if rec["source_tier"] == "tier2_verified"]
    if verified_matched:
        deduped_scored: list[tuple[float, float, dict[str, Any]]] = []
        for tot_sc, qs, rec in scored:
            if rec["source_tier"] == "tier1_hotspot" and any(
                _temporal_iou_1d(rec["start_sec"], rec["end_sec"], v["start_sec"], v["end_sec"]) >= 0.50
                for v in verified_matched
            ):
                continue
            deduped_scored.append((tot_sc, qs, rec))
        scored = deduped_scored

    candidates: list[TimeWindowCandidate] = []
    for rank, (tot_sc, _, rec) in enumerate(scored[:k_limit], start=1):
        # Map total_score cleanly into calibrated_conf [0.45, 0.98]
        conf_floor = 0.62 if rec["source_tier"] == "tier2_verified" else 0.45
        cal_conf = max(conf_floor, min(0.98, 0.35 + 0.52 * tot_sc))
        candidates.append(
            TimeWindowCandidate(
                start_sec=rec["start_sec"],
                end_sec=rec["end_sec"],
                anchor_t=rec["peak_sec"],
                modality="l3_action",
                rank=rank,
                raw_score=float(round(tot_sc, 4)),
                calibrated_conf=float(round(cal_conf, 4)),
                evidence=_build_action_evidence(rec),
                bbox=rec["bbox"],
                extra={
                    "kind": rec["kind"],
                    "source_tier": rec["source_tier"],
                    "camera_mode": rec["camera_mode"],
                    "recommended_zoom_timestamps": rec["recommended_zoom_timestamps"],
                    "recommended_zoom_mode": rec["recommended_zoom_mode"],
                    "entities": rec["entities"],
                    "hoi_interactions": rec["hoi_interactions"],
                    "cross_cut_reid_count": rec["cross_cut_reid_count"],
                    "occlusion_count": rec["occlusion_count"],
                },
            )
        )

    return candidates
