"""Dynamic attention module: surprise scoring, attention hints, and interleaved audio-visual rendering."""

from __future__ import annotations

import re
from typing import Any

from utils import format_timestamp

_WHY_BOILERPLATE_RE = re.compile(
    r'(?:zoom_mode\s*=\s*"[^"]*"|\b(?:zoom_mode|zoom_timestamps|l3_track|l3_bundle|panorama)\b)',
    re.IGNORECASE,
)
_ASCII_GOAL_TOK_RE = re.compile(r"^[a-z0-9_-]+$")
_GOAL_STOPWORDS = {
    "the", "and", "for", "with", "from", "into", "over", "under", "some", "this", "that",
    "here", "there", "about", "have", "has", "are", "was", "were", "zoom", "mode",
    "zoom_mode", "zoom_timestamps", "l3_track", "l3_bundle", "panorama",
}


def _goal_term_matches_why(term: str, why_clean: str) -> bool:
    if _ASCII_GOAL_TOK_RE.fullmatch(term):
        if len(term) < 2 or term in _GOAL_STOPWORDS:
            return False
        return bool(re.search(rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])", why_clean))
    return term in why_clean


def _fmt_sec(sec: float) -> str:
    return format_timestamp(max(0.0, sec))


def _fmt_zoom_span(st: float, et: float) -> str:
    s0 = max(0.0, float(st))
    e0 = max(s0, float(et))
    if int(e0) >= 3600 or int(s0) >= 3600:
        def _hms(v: float) -> str:
            tot = max(0, int(v))
            h, rem = divmod(tot, 3600)
            m, s = divmod(rem, 60)
            return f"{h:02d}:{m:02d}:{s:02d}"

        return f"{_hms(s0)}-{_hms(e0)}"
    return f"{_fmt_sec(s0)}-{_fmt_sec(e0)}"


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _has_keyframe_near(keyframes: list[dict[str, Any]], start: float, end: float, pad: float = 1.5) -> bool:
    for kf in keyframes:
        ts = float(kf.get("timestamp", -999.0))
        if start - pad <= ts <= end + pad:
            return True
    return False


def _overlapping_events(events: list[dict[str, Any]], start: float, end: float) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for ev in events:
        st = float(ev.get("start", ev.get("t", -999.0)))
        et = float(ev.get("end", st))
        if st <= end and et >= start:
            hits.append(ev)
    return hits


def recommended_attention_budget(total_duration: float) -> int:
    """Scales Attention Hints budget smoothly with video duration to prevent long-video late-half amnesia."""
    dur = max(0.0, float(total_duration or 0.0))
    if dur <= 1200.0:
        return 8
    if dur <= 2700.0:
        return 12
    return 16


def build_attention_hints(
    audio_anchors: list[dict[str, Any]],
    visual_events: list[dict[str, Any]] | None = None,
    keyframes: list[dict[str, Any]] | None = None,
    total_duration: float = 0.0,
    max_hints: int = 8,
    goal: str = "",
    cognitive_hints: list[dict[str, Any]] | None = None,
    l3_hotspots: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Generates top-K ranked inspection hints with ready-to-paste `zoom_timestamps` specs.

    Works in text-only mode (P1: audio anchors + existing keyframes) and automatically enriches
    signals when `visual_events` are available (P2/P3) or L3 dynamic `l3_hotspots` exist.
    """
    anchors = audio_anchors or []
    events = visual_events or []
    kfs = keyframes or []
    hotspots_l3 = l3_hotspots or []
    dur = float(total_duration or 0.0)
    if dur <= 0.0:
        max_a = max((float(a.get("end", a.get("t", 0.0))) for a in anchors), default=0.0)
        max_e = max((float(e.get("end", e.get("t", 0.0))) for e in events), default=0.0)
        max_k = max((float(k.get("timestamp", 0.0)) for k in kfs), default=0.0)
        max_l3 = max((float(h.get("end_sec", h.get("end", h.get("start_sec", 0.0)))) for h in hotspots_l3), default=0.0)
        dur = max(max_a, max_e, max_k, max_l3, 1.0)

    candidates: list[dict[str, Any]] = []

    # 1. Visual-first high-value events (when visual_events are present)
    for ev in events:
        etype = ev.get("type", "")
        st = float(ev.get("start", ev.get("t", 0.0)))
        et = float(ev.get("end", st))
        span = max(0.0, et - st)
        loc = ev.get("loc") or ""
        loc_note = f"（{loc}）" if loc else ""

        if etype == "uncovered_screen":
            nov = float(ev.get("novelty", 25.0))
            new_e = int(ev.get("new_edges", 0))
            if nov < 40.0 or new_e < 200:
                continue
            t_best = float(ev.get("t", et))
            if span <= 1.5:
                z, z_st, z_en = _fmt_sec(t_best), t_best, t_best
            elif span <= 5.0:
                z = f"{_fmt_sec(st)}, {_fmt_sec(t_best)}" if _fmt_sec(st) != _fmt_sec(t_best) else _fmt_sec(t_best)
                z_st, z_en = st, t_best
            else:
                z_st, z_en = st, min(dur, st + min(span, 8.0))
                z = f"{_fmt_sec(z_st)}-{_fmt_sec(z_en)}@2"
            candidates.append(
                {
                    "start": round(st, 2),
                    "end": round(max(et, t_best), 2),
                    "z_st": round(z_st, 2),
                    "z_en": round(z_en, 2),
                    "score": round(min(0.90, 0.78 + min(0.12, (nov - 40.0) / 150.0)), 3),
                    "kind": "uncovered_screen",
                    "family": "uncovered_screen",
                    "why": f"关键帧空窗内的独立清晰画面（停留约 {max(1.0, span):.0f}s，差异度 {nov:.0f}），可能为闪现页/弹窗/板书",
                    "zoom": z,
                }
            )
        elif etype == "silent_active":
            step = 0.5 if span <= 12.0 else (1.0 if span <= 30.0 else 2.0)
            z_end = min(dur, st + min(span, step * 16.0))
            candidates.append(
                {
                    "start": round(st, 2),
                    "end": round(et, 2),
                    "z_st": round(st, 2),
                    "z_en": round(z_end, 2),
                    "score": round(min(1.0, 0.85 + min(0.15, span / 60.0)), 3),
                    "kind": "silent_active",
                    "family": "silent_active",
                    "why": f"无讲解连续操作 {span:.0f}s{loc_note}，画面持续变化但无语音解说",
                    "zoom": f"{_fmt_sec(st)}-{_fmt_sec(z_end)}@{step:g}",
                }
            )
        elif etype == "continuous_motion":
            step = 0.25 if span <= 6.0 else 0.5
            z_end = min(dur, st + min(span, step * 18.0))
            candidates.append(
                {
                    "start": round(st, 2),
                    "end": round(et, 2),
                    "z_st": round(st, 2),
                    "z_en": round(z_end, 2),
                    "score": round(min(0.95, 0.72 + min(0.18, span / 30.0)), 3),
                    "kind": "continuous_motion",
                    "family": "continuous_motion",
                    "why": f"连续动态演示 {span:.1f}s{loc_note}，建议连拍审看动作过程",
                    "zoom": f"{_fmt_sec(st)}-{_fmt_sec(z_end)}@{step:g}",
                }
            )
        elif etype == "scroll":
            if span < 1.5:
                continue  # Ignore 1-second micro-scroll twitches in Top-K Attention Hints
            step = 0.5 if span <= 6.0 else (1.0 if span <= 18.0 else 2.0)
            z_st = max(0.0, st - 0.5)
            z_end = min(dur, z_st + min(span + 1.0, step * 16.0))
            direction = "向下" if ev.get("dir") == "down" else ("向上" if ev.get("dir") == "up" else "")
            candidates.append(
                {
                    "start": round(st, 2),
                    "end": round(et, 2),
                    "z_st": round(z_st, 2),
                    "z_en": round(z_end, 2),
                    "score": round(min(0.90, 0.74 + min(0.16, span / 35.0)), 3),
                    "kind": "scroll",
                    "family": "scroll",
                    "why": f"{direction}滚动浏览 {span:.0f}s{loc_note}，可用 `zoom_mode=\"panorama\"` 拼成完整长图",
                    "zoom": f"{_fmt_sec(z_st)}-{_fmt_sec(z_end)}@{step:g}",
                }
            )

    # 2. Audio anchors (fused with visual events when available, or standalone in P1)
    for anc in anchors:
        atype = anc.get("type", "")
        t = float(anc.get("t", anc.get("start", 0.0)))
        matched = anc.get("matched") or ""
        snippet = (anc.get("text") or "").strip()
        if len(snippet) > 36:
            snippet = snippet[:35] + "…"

        if atype == "correction":
            nearby_revisit = [
                e for e in _overlapping_events(events, max(0.0, t - 3.0), min(dur, t + 8.0)) if e.get("type") == "revisit"
            ]
            before_t = _clamp(t - 2.0, 0.0, dur)
            after_t = _clamp(t + 4.0, 0.0, dur)
            if nearby_revisit:
                rev = nearby_revisit[0]
                rev_ref = rev.get("revisit_of_index")
                ref_note = f"并回到 #{rev_ref:02d} 画面" if rev_ref else "并回退至先前画面"
                z_en = max(after_t, float(rev.get("t", after_t)))
                candidates.append(
                    {
                        "start": round(before_t, 2),
                        "end": round(z_en, 2),
                        "z_st": round(before_t, 2),
                        "z_en": round(z_en, 2),
                        "score": 0.94,
                        "kind": "counterexample_undo",
                        "family": "correction",
                        "why": f"自我纠正「{matched}」（{snippet}）{ref_note} → 疑似反例/撤销区间",
                        "zoom": f"{_fmt_sec(before_t)}, {_fmt_sec(z_en)}",
                    }
                )
            else:
                uncovered_bonus = 0.08 if not _has_keyframe_near(kfs, before_t, after_t, pad=1.0) else 0.0
                candidates.append(
                    {
                        "start": round(before_t, 2),
                        "end": round(after_t, 2),
                        "z_st": round(before_t, 2),
                        "z_en": round(after_t, 2),
                        "score": round(0.78 + uncovered_bonus, 3),
                        "kind": "correction",
                        "family": "correction",
                        "why": f"纠正/反例提示「{matched}」（{snippet}）→ 建议核对前后正反例画面",
                        "zoom": f"{_fmt_sec(before_t)}, {_fmt_sec(after_t)}",
                    }
                )

        elif atype == "deictic":
            target_t = _clamp(t + 1.0, 0.0, dur)
            has_kf = _has_keyframe_near(kfs, t - 1.0, t + 3.0, pad=0.5)
            nearby_vis = [
                e
                for e in _overlapping_events(events, max(0.0, t - 4.0), min(dur, t + 4.0))
                if e.get("type") not in ("static", "")
            ]
            if events and not nearby_vis:
                # Deictic cue with static screen: speaker is pointing to something already on screen
                candidates.append(
                    {
                        "start": round(t, 2),
                        "end": round(target_t, 2),
                        "z_st": round(t, 2),
                        "z_en": round(target_t, 2),
                        "score": round(0.80 if not has_kf else 0.68, 3),
                        "kind": "deictic_static",
                        "family": "deictic",
                        "why": f"指示词「{matched}」（{snippet}），附近画面无突变 → 讲者指向已有画面细节",
                        "zoom": _fmt_sec(target_t),
                    }
                )
            elif not has_kf:
                candidates.append(
                    {
                        "start": round(t, 2),
                        "end": round(target_t, 2),
                        "z_st": round(t, 2),
                        "z_en": round(target_t, 2),
                        "score": 0.76,
                        "kind": "deictic_blindspot",
                        "family": "deictic",
                        "why": f"指示词「{matched}」（{snippet}），当前关键帧未覆盖该时刻",
                        "zoom": _fmt_sec(target_t),
                    }
                )

        elif atype == "emphasis":
            target_t = _clamp(t + 1.0, 0.0, dur)
            if not _has_keyframe_near(kfs, t - 1.0, t + 4.0, pad=0.5):
                candidates.append(
                    {
                        "start": round(t, 2),
                        "end": round(target_t, 2),
                        "z_st": round(t, 2),
                        "z_en": round(target_t, 2),
                        "score": 0.62,
                        "kind": "emphasis_blindspot",
                        "family": "emphasis",
                        "why": f"强调提示「{matched}」（{snippet}），附近无关键帧",
                        "zoom": _fmt_sec(target_t),
                    }
                )

        elif atype == "silence_gap" and not events:
            # In text-only mode (before visual_events exist), flag long silent spans lacking keyframes
            st = float(anc.get("start", t))
            et = float(anc.get("end", t))
            span = et - st
            if span >= 5.0 and not _has_keyframe_near(kfs, st, et, pad=0.0):
                mid = _clamp((st + et) / 2.0, 0.0, dur)
                z_en = min(dur, st + min(span, 12.0)) if span >= 6.0 else mid
                z_st = st if span >= 6.0 else mid
                candidates.append(
                    {
                        "start": round(st, 2),
                        "end": round(et, 2),
                        "z_st": round(z_st, 2),
                        "z_en": round(z_en, 2),
                        "score": round(min(0.82, 0.65 + min(0.17, span / 40.0)), 3),
                        "kind": "silent_blindspot",
                        "family": "silent_active",
                        "why": f"无语音停顿 {span:.0f}s 且无关键帧覆盖，可能包含无解说实操",
                        "zoom": f"{_fmt_sec(st)}-{_fmt_sec(z_en)}@2" if span >= 6.0 else _fmt_sec(mid),
                    }
                )

    # Optional v2.2 cognitive conflict candidates (AV contradictions, silent counterexamples, undo, erased elements)
    for ch in cognitive_hints or []:
        c_copy = dict(ch)
        c_copy.setdefault("z_st", float(c_copy.get("start", 0.0)))
        c_copy.setdefault("z_en", float(c_copy.get("end", c_copy["z_st"])))
        c_copy.setdefault("family", "cognitive_conflict")
        c_copy.setdefault("why", str(c_copy.get("reason") or ""))
        c_copy.setdefault("zoom", str(c_copy.get("zoom_timestamps") or _fmt_sec(float(c_copy.get("start", 0.0)))))
        candidates.append(c_copy)

    # Optional v2.5 L3 Tier-1 Dynamic Foveation Hotspots (3D viewport orbit, AV impact, cross-cut action)
    for hs in hotspots_l3:
        if not isinstance(hs, dict):
            continue
        st = max(0.0, float(hs.get("start_sec", hs.get("start", 0.0))))
        et = max(st, float(hs.get("end_sec", hs.get("end", st))))
        hs_kind = str(hs.get("kind") or "l3_dynamic_action")
        hs_fam = (
            "l3_3d_orbit"
            if hs_kind == "l3_3d_orbit"
            else ("l3_av_impact" if hs_kind == "l3_av_impact" else "l3_dynamic")
        )
        hs_score = round(_clamp(float(hs.get("score", 0.88)), 0.70, 0.97), 3)
        hs_why = str(hs.get("why_zh") or hs.get("why") or "L3 动态焦点区间")
        hs_zoom = str(hs.get("recommended_zoom_timestamps") or _fmt_zoom_span(st, et))
        hs_mode = str(hs.get("recommended_zoom_mode") or "l3_track")
        candidates.append(
            {
                "start": round(st, 2),
                "end": round(et, 2),
                "z_st": round(st, 2),
                "z_en": round(et, 2),
                "score": hs_score,
                "kind": hs_kind,
                "family": hs_fam,
                "why": hs_why,
                "zoom": hs_zoom,
                "zoom_mode": hs_mode,
            }
        )

    # Goal-driven attention re-weighting (v2.2 / v2.5): adjust priorities based on user's stated learning goal
    goal_low = (goal or "").strip().lower()
    if goal_low:
        is_code_goal = any(k in goal_low for k in ("reproduce", "code", "debug", "复现", "代码", "实操", "报错", "调试", "改错"))
        is_exam_goal = any(k in goal_low for k in ("exam", "formula", "concept", "theory", "考试", "备考", "公式", "原理", "面试"))
        is_overview_goal = any(k in goal_low for k in ("overview", "evaluate", "compare", "选型", "概览", "速览", "评估"))
        is_dynamic_goal = any(
            k in goal_low
            for k in (
                "action",
                "motion",
                "track",
                "hand",
                "3d",
                "orbit",
                "blender",
                "动作",
                "手势",
                "手物",
                "追踪",
                "运镜",
                "建模",
                "视口",
                "实拍",
            )
        )
        goal_clean_for_terms = _WHY_BOILERPLATE_RE.sub(" ", goal_low)
        goal_terms = [
            t.strip("`'\"()[]{}:;.")
            for t in goal_clean_for_terms.replace(",", " ").split()
        ]
        goal_terms = [t for t in goal_terms if len(t) >= 2 and t not in _GOAL_STOPWORDS]
        for cand in candidates:
            fam = str(cand.get("family") or "")
            knd = str(cand.get("kind") or "")
            why_clean = _WHY_BOILERPLATE_RE.sub(" ", str(cand.get("why") or "").lower())
            boost = 0.0
            if is_code_goal and (fam in ("cognitive_conflict", "correction", "scroll", "silent_active") or "local" in knd):
                boost += 0.12
            if is_exam_goal and fam in ("emphasis", "uncovered_screen", "deictic", "cognitive_conflict"):
                boost += 0.12
            if is_overview_goal and fam in ("cognitive_conflict", "uncovered_screen", "emphasis"):
                boost += 0.08
            if is_dynamic_goal and fam.startswith("l3_"):
                boost += 0.12
            if any(_goal_term_matches_why(term, why_clean) for term in goal_terms):
                boost += 0.10
            if boost > 0.0:
                cand["score"] = round(min(0.99, float(cand.get("score", 0.5)) + boost), 3)

    # Zoom-window Temporal NMS + two-pass family diversity selection:
    # - Uses each hint's ACTUAL zoom range [z_st, z_en] for conflict detection so a 90s continuous_motion
    #   whose zoom only covers its first 9s NEVER silences corrections/deictics/blindspots later in that span.
    # - Pass 1 guarantees top-1 from each available high-signal family (cognitive_conflict, correction,
    #   silent_active, scroll, uncovered_screen, deictic, continuous_motion) so no single category can monopolize Top-K.
    # - Pass 2 fills remaining slots by score (hard-capping uncovered_screen at 1 in Top-K).
    candidates.sort(key=lambda c: (-c["score"], c["start"]))
    limit = max(1, int(max_hints))
    kept: list[dict[str, Any]] = []
    fam_counts: dict[str, int] = {}

    def _conflicts(cand: dict[str, Any]) -> bool:
        c_mid = 0.5 * (cand["z_st"] + cand["z_en"])
        for prev in kept:
            p_mid = 0.5 * (prev["z_st"] + prev["z_en"])
            if abs(c_mid - p_mid) < 6.0 or (cand["z_st"] <= prev["z_en"] and cand["z_en"] >= prev["z_st"]):
                return True
        return False

    priority_families = (
        "cognitive_conflict",
        "correction",
        "l3_3d_orbit",
        "l3_av_impact",
        "l3_dynamic",
        "silent_active",
        "scroll",
        "uncovered_screen",
        "deictic",
        "continuous_motion",
    )
    for fam in priority_families:
        if len(kept) >= limit:
            break
        for cand in candidates:
            if cand["family"] != fam or _conflicts(cand):
                continue
            kept.append(cand)
            fam_counts[fam] = fam_counts.get(fam, 0) + 1
            break

    hard_cap = {"uncovered_screen": 1 if limit <= 8 else max(2, limit // 4)}
    for cand in candidates:
        if len(kept) >= limit:
            break
        if cand in kept or _conflicts(cand):
            continue
        fam = cand["family"]
        if fam in hard_cap and fam_counts.get(fam, 0) >= hard_cap[fam]:
            continue
        kept.append(cand)
        fam_counts[fam] = fam_counts.get(fam, 0) + 1

    return [
        {k: v for k, v in c.items() if k not in ("family", "z_st", "z_en")}
        for c in sorted(kept, key=lambda x: (-x["score"], x["start"]))
    ]


def format_attention_hints_markdown(hints: list[dict[str, Any]]) -> str:
    """Formats attention hints into an actionable Markdown section for `prepare_full_video`."""
    if not hints:
        return ""
    lines = [
        "## 建议重点审看（Attention Hints，按意外度排序）",
        "> 请在精读过程中逐条处理以下重点时刻：用 `read_video_segment(..., zoom_timestamps=...)` 放大/连拍查看，或在笔记中说明跳过理由。",
    ]
    for idx, h in enumerate(hints, start=1):
        st_lbl = _fmt_sec(h["start"])
        et_lbl = _fmt_sec(h["end"])
        span_lbl = st_lbl if st_lbl == et_lbl else f"{st_lbl}-{et_lbl}"
        z_mode = str(h.get("zoom_mode") or "").strip()
        if z_mode:
            mode_extra = f', zoom_mode="{z_mode}"'
        elif h.get("kind") == "scroll":
            mode_extra = ', zoom_mode="panorama"'
        else:
            mode_extra = ""
        lines.append(
            f"{idx}. **[`{span_lbl}`]** (`{h['kind']}`, score={h['score']:.2f}) {h['why']}\n"
            f"   → `zoom_timestamps=\"{h['zoom']}\"{mode_extra}`"
        )
    return "\n".join(lines)


_SPARK_BLOCKS = "▁▂▃▄▅▆▇█"


def build_activity_sparkline(
    visual_timeline: dict[str, Any] | None,
    start: float,
    end: float,
    bin_sec: float = 15.0,
) -> str:
    """Renders a compact Unicode sparkline of visual activity across `[start, end]`."""
    tl = visual_timeline or {}
    ts: list[float] = tl.get("t") or []
    if not ts or end <= start:
        return ""
    g: list[float] = tl.get("g") or []
    l: list[float] = tl.get("l") or []
    m8: list[float] = tl.get("m8") or []
    n_bins = max(8, min(32, int(round((end - start) / max(1.0, bin_sec)))))
    width = (end - start) / n_bins
    buckets = [0.0] * n_bins

    for idx, t in enumerate(ts):
        if t < start or t > end:
            continue
        b = min(n_bins - 1, max(0, int((t - start) / width)))
        gv = float(g[idx]) / 15.0 if idx < len(g) else 0.0
        lv = float(l[idx]) / 25.0 if idx < len(l) else 0.0
        mv = float(m8[idx]) / 30.0 if idx < len(m8) else 0.0
        act = min(1.0, max(gv, lv, mv))
        if act > buckets[b]:
            buckets[b] = act

    return "".join(_SPARK_BLOCKS[min(len(_SPARK_BLOCKS) - 1, int(round(v * (len(_SPARK_BLOCKS) - 1))))] for v in buckets)


_EVENT_PRIORITY = {
    "silent_active": 6,
    "uncovered_screen": 5,
    "revisit": 5,
    "scroll": 4,
    "continuous_motion": 4,
    "scene_cut": 3,
    "local_change": 2,
}

_ANCHOR_BADGE = {
    "deictic": "〔指示〕",
    "correction": "〔纠正〕",
    "emphasis": "〔重点〕",
}


def _format_event_line(ev: dict[str, Any], correction_times: list[float]) -> str:
    etype = ev.get("type", "")
    st = float(ev.get("start", ev.get("t", 0.0)))
    et = float(ev.get("end", st))
    span = max(0.0, et - st)
    st_lbl = _fmt_sec(st)
    et_lbl = _fmt_sec(et)
    ts_part = f"[{st_lbl}]" if span < 1.5 or st_lbl == et_lbl else f"[{st_lbl}-{et_lbl}]"
    loc = ev.get("loc") or ""
    loc_tag = f"（{loc}）" if loc and loc != "全屏" else ""

    if etype == "scene_cut":
        return f"{ts_part} 〔视觉〕全屏切换"
    if etype == "revisit":
        ref_t = ev.get("revisit_of_t")
        ref_idx = ev.get("revisit_of_index")
        if ref_idx:
            ref_str = f"#{int(ref_idx):02d} [{_fmt_sec(float(ref_t or 0.0))}]"
        elif ref_t is not None:
            ref_str = f"[{_fmt_sec(float(ref_t))}]"
        else:
            ref_str = "先前"
        near_corr = any(-6.0 <= (st - ct) <= 4.0 for ct in correction_times)
        extra = " → ⚠️ 疑似反例/撤销区间" if near_corr else ""
        return f"{ts_part} 〔视觉〕回到 {ref_str} 画面状态{extra}"
    if etype == "scroll":
        d_txt = "向下" if ev.get("dir") == "down" else ("向上" if ev.get("dir") == "up" else "")
        step = 0.5 if span <= 6.0 else (1.0 if span <= 18.0 else 2.0)
        z_st = max(0.0, st - 0.5)
        z_et = z_st + min(span + 1.0, step * 16.0)
        return f'{ts_part} 〔视觉〕{d_txt}滚动{loc_tag} · {span:.0f}s → 建议全景拼接 "{_fmt_sec(z_st)}-{_fmt_sec(z_et)}@{step:g}" (zoom_mode="panorama")'
    if etype == "continuous_motion":
        step = 0.25 if span <= 6.0 else 0.5
        z_et = st + min(span, step * 16.0)
        return f'{ts_part} 〔视觉〕连续动作{loc_tag} · {span:.0f}s → 建议连拍 "{_fmt_sec(st)}-{_fmt_sec(z_et)}@{step:g}"'
    if etype == "local_change":
        return f"{ts_part} 〔视觉〕局部变化{loc_tag} · {span:.0f}s"
    if etype == "uncovered_screen":
        t_best = float(ev.get("t", et))
        z = _fmt_sec(t_best) if span <= 1.5 else f"{st_lbl}, {_fmt_sec(t_best)}"
        nov = ev.get("novelty", 0)
        return f'{ts_part} 〔视觉〕⚠️ 关键帧空窗清晰画面（差异度 {nov}）→ 建议 zoom "{z}"'
    if etype == "silent_active":
        step = 0.5 if span <= 12.0 else 1.0
        z_et = st + min(span, step * 14.0)
        return f'{ts_part} 〔视觉〕⚠️ 无讲解连续操作{loc_tag} · {span:.0f}s → 建议 zoom "{_fmt_sec(st)}-{_fmt_sec(z_et)}@{step:g}"'
    return f"{ts_part} 〔视觉〕{etype}{loc_tag}"


def render_interleaved_segment(
    segment: dict[str, Any],
    cues: list[dict[str, Any]],
    visual_events: list[dict[str, Any]] | None = None,
    audio_anchors: list[dict[str, Any]] | None = None,
    keyframes: list[dict[str, Any]] | None = None,
    include_keyframes: bool = True,
    max_events: int = 40,
) -> str:
    """Interleaves spoken transcript cues, visual dynamic events, and keyframes chronologically."""
    st = float(segment.get("start_time") or 0.0)
    et = float(segment.get("end_time") or 0.0)
    seg_idx = int(segment.get("segment_index") or 1)

    # Filter cues for this segment
    seg_cues = [
        c
        for c in (cues or [])
        if (float(c.get("start", 0.0)) >= st and float(c.get("start", 0.0)) < et)
        or (seg_idx == 1 and float(c.get("start", 0.0)) < st)
    ]

    # Map spoken anchors to cues by cue start time
    anchors = audio_anchors or []
    badges_by_cue: dict[tuple[float, str], list[str]] = {}
    correction_times: list[float] = []
    for anc in anchors:
        atype = anc.get("type", "")
        if atype == "correction":
            correction_times.append(float(anc.get("t", anc.get("start", 0.0))))
        badge = _ANCHOR_BADGE.get(atype)
        if badge:
            key = (round(float(anc.get("start", 0.0)), 2), str(anc.get("text") or "").strip())
            badges_by_cue.setdefault(key, [])
            if badge not in badges_by_cue[key]:
                badges_by_cue[key].append(badge)

    # Filter visual events overlapping this segment and cap to `max_events`
    seg_events = [
        ev
        for ev in (visual_events or [])
        if float(ev.get("end", ev.get("t", 0.0))) >= st and float(ev.get("start", ev.get("t", 0.0))) < et
    ]
    if len(seg_events) > max_events:
        ranked = sorted(
            seg_events,
            key=lambda ev: (-_EVENT_PRIORITY.get(ev.get("type", ""), 1), -float(ev.get("confidence", 0.5))),
        )[:max_events]
        seg_events = sorted(ranked, key=lambda ev: float(ev.get("start", ev.get("t", 0.0))))

    items: list[tuple[float, int, str]] = []
    for ev in seg_events:
        ev_t = float(ev.get("start", ev.get("t", 0.0)))
        items.append((ev_t, 0, _format_event_line(ev, correction_times)))

    for c in seg_cues:
        c_st = float(c.get("start", 0.0))
        c_txt = str(c.get("text") or "").strip()
        if not c_txt:
            continue
        badges = badges_by_cue.get((round(c_st, 2), c_txt)) or []
        suffix = (" " + "".join(badges)) if badges else ""
        items.append((c_st, 1, f"[{_fmt_sec(c_st)}] 讲：{c_txt}{suffix}"))

    if include_keyframes:
        for kf in keyframes or []:
            kf_t = float(kf.get("timestamp", 0.0))
            idx_n = int(kf.get("index") or 0)
            reason = kf.get("reason") or "frame"
            state_id = kf.get("state_id") or ""
            prog_lbl = kf.get("progressive_from_label") or ""
            state_tag = f" {state_id}" if state_id else ""
            prog_tag = f" 渐进终态 {prog_lbl}→{_fmt_sec(kf_t)}" if prog_lbl else ""
            summary = kf.get("change_summary") or ""
            delta_part = f" Δ {summary}" if summary else ""
            path = kf.get("delta_path") or kf.get("path") or ""
            items.append((kf_t, 2, f"[{_fmt_sec(kf_t)}] 〔帧 #{idx_n:02d}{state_tag} {reason}{prog_tag}〕{delta_part} → `{path}`"))

    if not items:
        return "（本段无语音对白与显著视觉事件）"

    items.sort(key=lambda x: (x[0], x[1]))
    return "\n".join(line for _, _, line in items)
