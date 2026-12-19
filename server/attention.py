"""Dynamic attention module: surprise scoring, attention hints, and interleaved audio-visual rendering."""

from __future__ import annotations

from typing import Any

from utils import format_timestamp


def _fmt_sec(sec: float) -> str:
    return format_timestamp(max(0.0, sec))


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


def build_attention_hints(
    audio_anchors: list[dict[str, Any]],
    visual_events: list[dict[str, Any]] | None = None,
    keyframes: list[dict[str, Any]] | None = None,
    total_duration: float = 0.0,
    max_hints: int = 8,
) -> list[dict[str, Any]]:
    """Generates top-K ranked inspection hints with ready-to-paste `zoom_timestamps` specs.

    Works in text-only mode (P1: audio anchors + existing keyframes) and automatically enriches
    signals when `visual_events` are available (P2/P3).
    """
    anchors = audio_anchors or []
    events = visual_events or []
    kfs = keyframes or []
    dur = float(total_duration or 0.0)
    if dur <= 0.0:
        max_a = max((float(a.get("end", a.get("t", 0.0))) for a in anchors), default=0.0)
        max_e = max((float(e.get("end", e.get("t", 0.0))) for e in events), default=0.0)
        max_k = max((float(k.get("timestamp", 0.0)) for k in kfs), default=0.0)
        dur = max(max_a, max_e, max_k, 1.0)

    candidates: list[dict[str, Any]] = []

    # 1. Visual-first high-value events (when visual_events are present)
    for ev in events:
        etype = ev.get("type", "")
        st = float(ev.get("start", ev.get("t", 0.0)))
        et = float(ev.get("end", st))
        span = max(0.0, et - st)
        loc = ev.get("loc") or ""
        loc_note = f"（{loc}）" if loc else ""

        if etype == "silent_active":
            step = 0.5 if span <= 12.0 else (1.0 if span <= 30.0 else 2.0)
            z_end = min(dur, st + min(span, step * 16.0))
            candidates.append(
                {
                    "start": round(st, 2),
                    "end": round(et, 2),
                    "score": round(min(1.0, 0.85 + min(0.15, span / 60.0)), 3),
                    "kind": "silent_active",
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
                    "score": round(min(0.95, 0.72 + min(0.18, span / 30.0)), 3),
                    "kind": "continuous_motion",
                    "why": f"连续动态演示 {span:.1f}s{loc_note}，建议连拍审看动作过程",
                    "zoom": f"{_fmt_sec(st)}-{_fmt_sec(z_end)}@{step:g}",
                }
            )
        elif etype == "scroll":
            step = 1.0 if span <= 18.0 else 2.0
            z_end = min(dur, st + min(span, step * 12.0))
            direction = "向下" if ev.get("dir") == "down" else ("向上" if ev.get("dir") == "up" else "")
            candidates.append(
                {
                    "start": round(st, 2),
                    "end": round(et, 2),
                    "score": round(min(0.9, 0.68 + min(0.15, span / 40.0)), 3),
                    "kind": "scroll",
                    "why": f"{direction}滚动浏览 {span:.0f}s{loc_note}，可能含长代码或文档细节",
                    "zoom": f"{_fmt_sec(st)}-{_fmt_sec(z_end)}@{step:g}",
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
                candidates.append(
                    {
                        "start": round(before_t, 2),
                        "end": round(max(after_t, float(rev.get("t", after_t))), 2),
                        "score": 0.94,
                        "kind": "counterexample_undo",
                        "why": f"自我纠正「{matched}」（{snippet}）{ref_note} → 疑似反例/撤销区间",
                        "zoom": f"{_fmt_sec(before_t)}, {_fmt_sec(max(after_t, float(rev.get('t', after_t))))}",
                    }
                )
            else:
                uncovered_bonus = 0.08 if not _has_keyframe_near(kfs, before_t, after_t, pad=1.0) else 0.0
                candidates.append(
                    {
                        "start": round(before_t, 2),
                        "end": round(after_t, 2),
                        "score": round(0.76 + uncovered_bonus, 3),
                        "kind": "correction",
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
                        "score": round(0.80 if not has_kf else 0.66, 3),
                        "kind": "deictic_static",
                        "why": f"指示词「{matched}」（{snippet}），附近画面无突变 → 讲者指向已有画面细节",
                        "zoom": _fmt_sec(target_t),
                    }
                )
            elif not has_kf:
                candidates.append(
                    {
                        "start": round(t, 2),
                        "end": round(target_t, 2),
                        "score": 0.74,
                        "kind": "deictic_blindspot",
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
                        "score": 0.62,
                        "kind": "emphasis_blindspot",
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
                candidates.append(
                    {
                        "start": round(st, 2),
                        "end": round(et, 2),
                        "score": round(min(0.82, 0.65 + min(0.17, span / 40.0)), 3),
                        "kind": "silent_blindspot",
                        "why": f"无语音停顿 {span:.0f}s 且无关键帧覆盖，可能包含无解说实操",
                        "zoom": f"{_fmt_sec(st)}-{_fmt_sec(min(dur, st + min(span, 12.0)))}@2" if span >= 6.0 else _fmt_sec(mid),
                    }
                )

    # Temporal NMS: keep highest-scoring non-overlapping hints (at least 6s separation between centers)
    candidates.sort(key=lambda c: (-c["score"], c["start"]))
    kept: list[dict[str, Any]] = []
    for cand in candidates:
        c_mid = 0.5 * (cand["start"] + cand["end"])
        too_close = False
        for prev in kept:
            p_mid = 0.5 * (prev["start"] + prev["end"])
            if abs(c_mid - p_mid) < 6.0 or (cand["start"] <= prev["end"] and cand["end"] >= prev["start"]):
                too_close = True
                break
        if not too_close:
            kept.append(cand)
        if len(kept) >= max(1, int(max_hints)):
            break

    # Present in chronological order after top-K selection (or score order — design doc says score order)
    return kept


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
        lines.append(
            f"{idx}. **[`{span_lbl}`]** (`{h['kind']}`, score={h['score']:.2f}) {h['why']}\n"
            f"   → `zoom_timestamps=\"{h['zoom']}\"`"
        )
    return "\n".join(lines)
