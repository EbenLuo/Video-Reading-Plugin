"""Cognitive State & Evolution Analyzer (v2.2, pure CPU, millisecond-latency).

Turns chronologically ordered full-keyframe layout OCR + transcript cues into a persistent
semantic world model over the video:
1. `analyze_code_evolution`: Variable/parameter git-log timelines, frame-to-frame code commits,
   and hesitation/undo (`reverted_edits`) detection.
2. `detect_av_contradictions`: Cross-modal speech-vs-screen numeric mismatch detector and
   silent counterexample detector (reassuring narration overlapping on-screen error tokens).
3. `build_ui_and_whiteboard_timeline`: Chronological UI state-flip action log (`OFF->ON`,
   `JSON->CSV`), element appearance/drawing order, and same-canvas erased-element detection.
"""

from __future__ import annotations

import difflib
import re
from typing import Any

from utils import ResolvedVideoTarget, build_timestamp_url, format_timestamp

# General assignment pattern across Python/JS/C/Config (handles OCR missing spaces around `=`)
_ASSIGN_RE = re.compile(
    r"(?:^|[\s|,;])([A-Za-z_][A-Za-z0-9_]{1,32})\s*=\s*"
    r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|True|False|None|true|false|null|'[^'\n]{1,28}'|\"[^\"\n]{1,28}\")"
    r"(?=$|[\s|,;)\]}])"
)

# Spoken parameter-value patterns (English & Chinese)
_SPOKEN_ASSIGN_EN_RE = re.compile(
    r"\b(?:set|change|changing|make|use|using|put|keep|with|assign)?\s*"
    r"([a-zA-Z_][a-zA-Z0-9_]*(?:\s+[a-zA-Z][a-zA-Z0-9_]*){0,2})\s+"
    r"(?:to|is|at|as|equals?|=)\s+"
    r"([-+]?\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_SPOKEN_ASSIGN_ZH_RE = re.compile(
    r"(?:把|将|设置|设为|改成|调成|令)?\s*([a-zA-Z_][a-zA-Z0-9_]{1,28})\s*"
    r"(?:设为|改成|调成|等于|为|是|=)\s*([-+]?\d+(?:\.\d+)?)"
)

_SPOKEN_STOPWORDS = {
    "it", "this", "that", "which", "what", "there", "here", "one", "two", "step",
    "line", "part", "frame", "second", "minute", "number", "value", "equal", "back",
    "we", "you", "they", "from", "up", "down", "in", "on", "of", "the", "a", "an",
    "and", "or", "for", "then", "now", "here we", "we set", "i set", "let us",
}

_POSITIVE_SPEECH_RE = re.compile(
    r"(?:\b(?:healthy|looks?\s+(?:good|great|fine|clean|healthy|ok)|everything\s+(?:is|looks?)\s+(?:fine|good|ok|healthy|working)|"
    r"works?\s+(?:fine|great|cleanly|properly)|no\s+errors?|all\s+(?:good|clear|passed))\b|"
    r"没问题|一切正常|看起来很正常|运行正常|跑通了|没有报错|完全正常)",
    re.IGNORECASE,
)

_SPEECH_ERROR_MENTION_RE = re.compile(
    r"(?:\b(?:error|crash|crashes|fail|failed|bug|exception|oom|wrong|broken|warning)\b|"
    r"报错|出错|崩溃|异常|失败|错误|警告)",
    re.IGNORECASE,
)

_SCREEN_ERROR_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9_]*Error|OOM_ERROR|Exception|Traceback|FAILED|FATAL|SEGFAULT|panic)\b"
)

_KEY_VAL_UI_RE = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9 _\-/]{1,28}?)\s*:\s*([A-Za-z0-9_.\-/ ]{1,24}?)\s*$"
)

_UI_NOISE_RE = re.compile(
    r"^(?:\d{1,3}|[|/\-=+*.,:;!?()\[\]{}]+|https?://\S+|\d{1,2}:\d{2}(?::\d{2})?)$"
)


def _split_ocr_segments(item: dict[str, Any]) -> list[str]:
    """Extracts clean reading-order text lines/blocks from an OCR index item."""
    raw_segs: list[str] = []
    blocks = item.get("blocks")
    if isinstance(blocks, list) and blocks:
        for b in blocks:
            t = str(b.get("text") or "").strip()
            if t:
                raw_segs.append(t)
    else:
        txt = str(item.get("text") or "")
        for part in re.split(r"\s*\|\s*|\n+", txt):
            p = part.strip()
            if p:
                raw_segs.append(p)
    return raw_segs


def _norm_var_key(name: str) -> str:
    return re.sub(r"[\s_\-]+", "", (name or "").strip().lower())


def _parse_float(val: str) -> float | None:
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _values_equal(a: str, b: str) -> bool:
    sa, sb = a.strip(), b.strip()
    if sa == sb:
        return True
    fa, fb = _parse_float(sa), _parse_float(sb)
    if fa is not None and fb is not None:
        return abs(fa - fb) <= 1e-9
    return False


def analyze_code_evolution(
    ocr_items: list[dict[str, Any]],
    audio_anchors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Reconstructs chronological variable/parameter value timelines, code commits, and hesitation/undo edits."""
    ordered = sorted(ocr_items or [], key=lambda it: float(it.get("timestamp", 0.0)))
    corr_times = [
        float(a.get("t", a.get("start", 0.0)))
        for a in (audio_anchors or [])
        if str(a.get("type") or "") == "correction"
    ]

    per_frame_assigns: list[tuple[float, dict[str, str]]] = []
    var_history: dict[str, list[dict[str, Any]]] = {}

    for it in ordered:
        t = round(float(it.get("timestamp", 0.0)), 2)
        frame_map: dict[str, str] = {}
        for seg in _split_ocr_segments(it):
            for m in _ASSIGN_RE.finditer(seg):
                vname, vval = m.group(1), m.group(2).strip()
                # Skip common non-variable keywords or OCR line-number prefixes
                if vname.lower() in ("if", "for", "while", "return", "import", "from", "def", "class", "file", "line"):
                    continue
                frame_map[vname] = vval
        per_frame_assigns.append((t, frame_map))
        for vname, vval in frame_map.items():
            hist = var_history.setdefault(vname, [])
            if not hist or not _values_equal(hist[-1]["value"], vval):
                hist.append({"t": t, "value": vval})

    # Build structured git-log style variable timelines (variables that changed >= 1 time)
    variable_timelines: list[dict[str, Any]] = []
    reverted_edits: list[dict[str, Any]] = []

    for vname, hist in sorted(var_history.items()):
        if len(hist) < 2:
            continue
        seq = [h["value"] for h in hist]
        variable_timelines.append(
            {
                "variable": vname,
                "values": seq,
                "history": hist,
                "change_count": len(hist) - 1,
            }
        )

        # Detect hesitation/undo edits:
        # Case 1: Round-trip rollback (final value matches an earlier value after an intermediate try)
        # Case 2: Intermediate value replaced right near a spoken `correction` anchor ("wait, no / undo")
        final_val = hist[-1]["value"]
        earlier_matches_final = any(_values_equal(h["value"], final_val) for h in hist[:-1])
        for k in range(1, len(hist) - 1):
            mid = hist[k]
            nxt = hist[k + 1]
            if _values_equal(mid["value"], final_val):
                continue
            t_mid = float(mid["t"])
            t_nxt = float(nxt["t"])
            near_corr = any((t_mid - 3.0) <= ct <= (t_nxt + 2.5) for ct in corr_times)
            is_rollback_last = earlier_matches_final and (k == len(hist) - 2)
            if near_corr or is_rollback_last:
                reason = (
                    "rollback_near_correction_anchor"
                    if (near_corr and earlier_matches_final)
                    else ("rollback_to_prior_value" if is_rollback_last else "replaced_near_correction_anchor")
                )
                reverted_edits.append(
                    {
                        "variable": vname,
                        "reverted_value": mid["value"],
                        "final_value": final_val,
                        "t": t_mid,
                        "replaced_at": t_nxt,
                        "reason": reason,
                    }
                )

    # Build concise frame-to-frame parameter commits
    code_commits: list[dict[str, Any]] = []
    prev_t: float | None = None
    prev_map: dict[str, str] = {}
    for t, fmap in per_frame_assigns:
        if not fmap:
            continue
        if prev_t is None:
            code_commits.append({"t": t, "kind": "initial", "changes": [f"{k}={v}" for k, v in sorted(fmap.items())]})
            prev_t = t
            prev_map = dict(fmap)
            continue
        diffs: list[str] = []
        for k, v in sorted(fmap.items()):
            if k not in prev_map:
                diffs.append(f"+ {k}={v}")
            elif not _values_equal(prev_map[k], v):
                diffs.append(f"{k}: {prev_map[k]} -> {v}")
        if diffs:
            code_commits.append({"t": t, "prev_t": prev_t, "kind": "edit", "changes": diffs})
            prev_t = t
            prev_map.update(fmap)

    return {
        "variable_timelines": variable_timelines,
        "reverted_edits": reverted_edits,
        "code_commits": code_commits,
        "tracked_variables": len(var_history),
    }


def detect_av_contradictions(
    ocr_items: list[dict[str, Any]],
    cues: list[dict[str, Any]],
) -> dict[str, Any]:
    """Detects speech-vs-screen numeric contradictions and silent counterexamples (reassuring speech vs error screen)."""
    ordered_ocr = sorted(ocr_items or [], key=lambda it: float(it.get("timestamp", 0.0)))
    ordered_cues = sorted(cues or [], key=lambda c: float(c.get("start", 0.0)))

    # Pre-extract per-frame OCR assignments & error tokens
    ocr_facts: list[dict[str, Any]] = []
    for it in ordered_ocr:
        t = round(float(it.get("timestamp", 0.0)), 2)
        assigns: dict[str, tuple[str, str]] = {}  # norm_key -> (orig_name, val)
        err_tokens: list[str] = []
        full_txt = " ".join(_split_ocr_segments(it))
        for seg in _split_ocr_segments(it):
            for m in _ASSIGN_RE.finditer(seg):
                vname, vval = m.group(1), m.group(2).strip()
                if _parse_float(vval) is not None:
                    assigns[_norm_var_key(vname)] = (vname, vval)
        # Skip benign "0 errors" / "no error" text
        if not re.search(r"\b(?:0|no|zero)\s+errors?\b", full_txt, re.IGNORECASE):
            for em in _SCREEN_ERROR_RE.finditer(full_txt):
                tok = em.group(1)
                if tok not in err_tokens:
                    err_tokens.append(tok)
        ocr_facts.append({"t": t, "assigns": assigns, "errors": err_tokens})

    numeric_contradictions: list[dict[str, Any]] = []
    seen_num_keys: set[tuple[str, str, str]] = set()
    silent_counterexamples: list[dict[str, Any]] = []
    seen_ce_windows: set[tuple[float, str]] = set()

    for cue in ordered_cues:
        c_st = float(cue.get("start") or 0.0)
        c_en = float(cue.get("end") or (c_st + 2.0))
        txt = str(cue.get("text") or "").strip()
        if not txt:
            continue

        # Overlapping OCR frames within [c_st - 2.5, c_en + 2.5]
        ov_frames = [f for f in ocr_facts if (c_st - 2.5) <= f["t"] <= (c_en + 2.5)]
        if not ov_frames:
            continue

        # 1. Numeric/parameter contradiction check
        spoken_pairs: list[tuple[str, str]] = []
        for pat in (_SPOKEN_ASSIGN_EN_RE, _SPOKEN_ASSIGN_ZH_RE):
            for m in pat.finditer(txt):
                raw_var = m.group(1).strip()
                num_str = m.group(2).strip()
                # Strip leading helper words ("we set batch_size" -> "batch_size")
                toks = raw_var.split()
                while len(toks) > 1 and toks[0].lower() in _SPOKEN_STOPWORDS:
                    toks.pop(0)
                cand_var = " ".join(toks).strip()
                if not cand_var or cand_var.lower() in _SPOKEN_STOPWORDS:
                    continue
                spoken_pairs.append((cand_var, num_str))

        for sp_var, sp_num in spoken_pairs:
            sp_key = _norm_var_key(sp_var)
            sp_f = _parse_float(sp_num)
            if not sp_key or sp_f is None:
                continue
            for fr in ov_frames:
                match = fr["assigns"].get(sp_key)
                if match is None:
                    # Also try matching last token of multi-word phrase (e.g. "the dropout" -> "dropout")
                    last_k = _norm_var_key(sp_var.split()[-1])
                    match = fr["assigns"].get(last_k)
                if match is None:
                    continue
                scr_var, scr_num = match
                scr_f = _parse_float(scr_num)
                if scr_f is not None and abs(sp_f - scr_f) > 1e-6:
                    dedup_k = (scr_var, sp_num, scr_num)
                    if dedup_k not in seen_num_keys:
                        seen_num_keys.add(dedup_k)
                        numeric_contradictions.append(
                            {
                                "kind": "av_numeric_contradiction",
                                "t": fr["t"],
                                "cue_window": [round(c_st, 2), round(c_en, 2)],
                                "variable": scr_var,
                                "spoken_value": sp_num,
                                "screen_value": scr_num,
                                "cue_text": txt[:120],
                            }
                        )

        # 2. Silent counterexample check (reassuring speech overlapping on-screen error tokens!)
        if _POSITIVE_SPEECH_RE.search(txt) and not _SPEECH_ERROR_MENTION_RE.search(txt):
            for fr in ov_frames:
                if fr["errors"]:
                    sig = (round(c_st, 1), fr["errors"][0])
                    if sig not in seen_ce_windows:
                        seen_ce_windows.add(sig)
                        silent_counterexamples.append(
                            {
                                "kind": "silent_counterexample",
                                "t": fr["t"],
                                "cue_window": [round(c_st, 2), round(c_en, 2)],
                                "error_tokens": list(fr["errors"]),
                                "cue_text": txt[:120],
                            }
                        )

    return {
        "numeric_contradictions": numeric_contradictions,
        "silent_counterexamples": silent_counterexamples,
        "total_conflicts": len(numeric_contradictions) + len(silent_counterexamples),
    }


def _clean_ui_token(seg: str) -> str:
    s = re.sub(r"\s+", " ", seg).strip()
    if len(s) < 2 or len(s) > 48:
        return ""
    if _UI_NOISE_RE.match(s):
        return ""
    return s


def _find_fuzzy_ctrl_key(ctrl_k: str, kv_state: dict[str, tuple[str, str]]) -> str | None:
    """Matches UI control labels across 1-2 char OCR noise or missing spaces (`EnableCaEhe` <-> `Enable Cache`)."""
    if ctrl_k in kv_state:
        return ctrl_k
    norm_q = re.sub(r"\s+", "", ctrl_k)
    best_k: str | None = None
    best_r = 0.0
    for k in kv_state:
        norm_k = re.sub(r"\s+", "", k)
        if norm_q == norm_k:
            return k
        r = difflib.SequenceMatcher(None, norm_q, norm_k).ratio()
        if r >= 0.78 and r > best_r:
            best_r = r
            best_k = k
    return best_k


def build_ui_and_whiteboard_timeline(ocr_items: list[dict[str, Any]]) -> dict[str, Any]:
    """Tracks chronological UI state flips (`OFF->ON`, `JSON->CSV`), element drawing/appearance order,
    and same-canvas erased/retracted elements."""
    ordered = sorted(ocr_items or [], key=lambda it: float(it.get("timestamp", 0.0)))
    if not ordered:
        return {"state_changes": [], "appearance_order": [], "erased_elements": []}

    state_changes: list[dict[str, Any]] = []
    appearance_order: list[dict[str, Any]] = []
    erased_elements: list[dict[str, Any]] = []

    kv_state: dict[str, tuple[str, str]] = {}  # norm_ctrl -> (orig_ctrl, last_val)
    first_seen: dict[str, tuple[float, str, set[str]]] = {}  # norm_tok -> (t, orig_tok, sibling_tokens_at_appear)
    frame_token_sets: list[tuple[float, set[str], dict[str, str]]] = []

    for fi, it in enumerate(ordered):
        t = round(float(it.get("timestamp", 0.0)), 2)
        segs = _split_ocr_segments(it)
        toks_norm: set[str] = set()
        toks_orig: dict[str, str] = {}

        for seg in segs:
            cleaned = _clean_ui_token(seg)
            if not cleaned:
                continue
            nt = cleaned.lower()
            toks_norm.add(nt)
            toks_orig[nt] = cleaned

            # Detect structured `Control: Value` state flips (e.g. `Enable Cache: OFF -> ON`, `Format: JSON -> CSV`)
            km = _KEY_VAL_UI_RE.match(cleaned)
            if km:
                ctrl_orig = km.group(1).strip()
                val_orig = km.group(2).strip()
                ctrl_k = ctrl_orig.lower()
                matched_k = _find_fuzzy_ctrl_key(ctrl_k, kv_state)
                if matched_k is not None:
                    prev_ctrl, prev_val = kv_state[matched_k]
                    # Prefer cleaner spaced label when updating canonical display name
                    best_lbl = ctrl_orig if (len(ctrl_orig) >= len(prev_ctrl) and " " in ctrl_orig) else (prev_ctrl if " " in prev_ctrl else ctrl_orig)
                    if prev_val.lower() != val_orig.lower():
                        state_changes.append(
                            {
                                "t": t,
                                "kind": "state_flip",
                                "control": best_lbl,
                                "before": prev_val,
                                "after": val_orig,
                                "text": f"{best_lbl}: {prev_val} -> {val_orig}",
                            }
                        )
                        kv_state[matched_k] = (best_lbl, val_orig)
                    else:
                        kv_state[matched_k] = (best_lbl, prev_val)
                else:
                    kv_state[ctrl_k] = (ctrl_orig, val_orig)
                    if fi > 0:
                        state_changes.append(
                            {
                                "t": t,
                                "kind": "appear",
                                "control": ctrl_orig,
                                "after": val_orig,
                                "text": f"{ctrl_orig}: {val_orig}",
                            }
                        )

        frame_token_sets.append((t, toks_norm, toks_orig))

        for nt in sorted(toks_norm):
            if nt not in first_seen:
                siblings = toks_norm - {nt}
                first_seen[nt] = (t, toks_orig[nt], siblings)
                appearance_order.append({"t": t, "token": toks_orig[nt], "is_opening": fi == 0})
                if fi > 0 and not _KEY_VAL_UI_RE.match(toks_orig[nt]):
                    state_changes.append(
                        {
                            "t": t,
                            "kind": "appear",
                            "control": toks_orig[nt],
                            "after": toks_orig[nt],
                            "text": toks_orig[nt],
                        }
                    )

    # Detect erased / retracted elements:
    # A token that appeared AFTER frame 0 (or in a progressive build) and later vanishes at `t_gone`
    # while >= 40% of its sibling context tokens remain on screen (proving same canvas, NOT scene cut!).
    seen_erased: set[str] = set()
    for fi in range(1, len(frame_token_sets)):
        t_cur, cur_toks, _ = frame_token_sets[fi]
        t_prev, prev_toks, prev_orig = frame_token_sets[fi - 1]
        vanished = prev_toks - cur_toks
        if not vanished:
            continue
        retained = prev_toks & cur_toks
        # Require >= 2 retained context tokens AND >= 40% retention to confirm same canvas/whiteboard
        if len(retained) < 2 or (len(retained) / max(1, len(prev_toks))) < 0.40:
            continue
        for nt in sorted(vanished):
            if nt in seen_erased:
                continue
            orig = prev_orig.get(nt, nt)
            # Ignore control state flips (already captured as `state_flip`, not an erasure!)
            km = _KEY_VAL_UI_RE.match(orig)
            if km and any(
                (_KEY_VAL_UI_RE.match(cur_s) and _KEY_VAL_UI_RE.match(cur_s).group(1).strip().lower() == km.group(1).strip().lower())
                for cur_s in cur_toks
            ):
                continue
            # Ignore code assignment edits (already captured in code_evolution)
            if _ASSIGN_RE.search(orig):
                continue
            # Ignore OCR spelling/punctuation jitter when a high-similarity replacement token exists in `cur_toks`
            norm_nt_compact = re.sub(r"\s+", "", nt)
            if len(norm_nt_compact) >= 6 and any(
                difflib.SequenceMatcher(None, norm_nt_compact, re.sub(r"\s+", "", cur_s)).ratio() >= 0.65
                for cur_s in cur_toks
            ):
                continue
            t_app = first_seen[nt][0] if nt in first_seen else t_prev
            # Also confirm it doesn't just flicker back on the very next frame
            reappears_next = (fi + 1 < len(frame_token_sets)) and (nt in frame_token_sets[fi + 1][1])
            if reappears_next:
                continue
            seen_erased.add(nt)
            erased_elements.append(
                {
                    "token": orig,
                    "appeared_t": t_app,
                    "erased_t": t_cur,
                    "retained_context_ratio": round(len(retained) / max(1, len(prev_toks)), 2),
                }
            )
            state_changes.append(
                {
                    "t": t_cur,
                    "kind": "erased",
                    "control": orig,
                    "before": orig,
                    "after": "",
                    "text": f"ERASED: {orig}",
                }
            )

    state_changes.sort(key=lambda x: (float(x.get("t", 0.0)), str(x.get("kind", ""))))
    return {
        "state_changes": state_changes,
        "appearance_order": appearance_order,
        "erased_elements": erased_elements,
    }


def build_cognitive_summary(session: dict[str, Any]) -> dict[str, Any]:
    """Builds the unified v2.2 cognitive state & evolution summary from an indexed session."""
    ocr_items = ((session.get("ocr_index") or {}).get("items")) or []
    cues = session.get("cues") or []
    anchors = session.get("audio_anchors") or []

    code_evo = analyze_code_evolution(ocr_items, audio_anchors=anchors)
    av_conf = detect_av_contradictions(ocr_items, cues)
    ui_tl = build_ui_and_whiteboard_timeline(ocr_items)

    return {
        "schema_version": "2.2-cognitive",
        "code_evolution": code_evo,
        "av_contradictions": av_conf,
        "ui_timeline": ui_tl,
    }


def build_cognitive_attention_hints(cognitive: dict[str, Any]) -> list[dict[str, Any]]:
    """Converts high-value cognitive conflicts (AV contradictions, silent counterexamples, reverted edits,
    erased elements) into `attention.py`-compatible Attention Hint candidates."""
    out: list[dict[str, Any]] = []
    av = cognitive.get("av_contradictions") or {}
    for c in av.get("numeric_contradictions") or []:
        t = float(c["t"])
        st = round(max(0.0, t - 1.0), 2)
        en = round(t + 1.0, 2)
        why = (
            f"音画数值矛盾（反例风险）：口述 `{c['variable']}={c['spoken_value']}`，"
            f"但画面实际为 `{c['variable']}={c['screen_value']}`"
        )
        out.append(
            {
                "start": st,
                "end": en,
                "z_st": st,
                "z_en": en,
                "score": 0.96,
                "kind": "av_contradiction",
                "family": "cognitive_conflict",
                "why": why,
                "zoom": format_timestamp(t),
            }
        )
    for ce in av.get("silent_counterexamples") or []:
        t = float(ce["t"])
        errs = ", ".join(ce.get("error_tokens") or [])
        st = round(float(ce["cue_window"][0]), 2)
        en = round(float(ce["cue_window"][1]), 2)
        why = f"静默反例/音画冲突：口述称一切正常，但画面出现报错 `{errs}`"
        out.append(
            {
                "start": st,
                "end": en,
                "z_st": round(max(0.0, t - 1.0), 2),
                "z_en": round(t + 1.0, 2),
                "score": 0.97,
                "kind": "silent_counterexample",
                "family": "cognitive_conflict",
                "why": why,
                "zoom": format_timestamp(t),
            }
        )
    code_evo = cognitive.get("code_evolution") or {}
    for rev in code_evo.get("reverted_edits") or []:
        t = float(rev["t"])
        t2 = float(rev.get("replaced_at", t + 2.0))
        why = (
            f"犹豫/撤销修改：`{rev['variable']}={rev['reverted_value']}` "
            f"被临时尝试后回退/改为 `{rev['final_value']}`"
        )
        out.append(
            {
                "start": round(t, 2),
                "end": round(t2, 2),
                "z_st": round(t, 2),
                "z_en": round(t2, 2),
                "score": 0.89,
                "kind": "hesitation_undo",
                "family": "correction",
                "why": why,
                "zoom": f"{format_timestamp(t)}, {format_timestamp(t2)}",
            }
        )
    ui_tl = cognitive.get("ui_timeline") or {}
    for er in (ui_tl.get("erased_elements") or [])[:4]:
        t_app = float(er["appeared_t"])
        t_er = float(er["erased_t"])
        why = f"画布元素被擦除/撤回：`{er['token']}`（出现于 {format_timestamp(t_app)}，消失于 {format_timestamp(t_er)}）"
        out.append(
            {
                "start": round(t_app, 2),
                "end": round(t_er, 2),
                "z_st": round(t_app, 2),
                "z_en": round(t_er, 2),
                "score": 0.87,
                "kind": "erased_element",
                "family": "cognitive_conflict",
                "why": why,
                "zoom": f"{format_timestamp(t_app)}, {format_timestamp(t_er)}",
            }
        )
    return out


def format_cognitive_summary_markdown(
    cognitive: dict[str, Any],
    target: ResolvedVideoTarget,
) -> str:
    """Formats structured cognitive evolution (code git-log, AV contradictions, UI/whiteboard timeline) to Markdown."""
    code_evo = cognitive.get("code_evolution") or {}
    av = cognitive.get("av_contradictions") or {}
    ui_tl = cognitive.get("ui_timeline") or {}

    v_tls = code_evo.get("variable_timelines") or []
    revs = code_evo.get("reverted_edits") or []
    n_confs = av.get("numeric_contradictions") or []
    s_ces = av.get("silent_counterexamples") or []
    flips = [x for x in (ui_tl.get("state_changes") or []) if x.get("kind") == "state_flip"]
    erased = ui_tl.get("erased_elements") or []

    if not (v_tls or revs or n_confs or s_ces or flips or erased):
        return ""

    lines = ["\n## 认知演化与音画一致性分析（v2.2 Persistent Video World）"]
    if n_confs:
        lines.append("- **音画数值矛盾（请优先以画面核实）**:")
        for c in n_confs[:6]:
            lk = build_timestamp_url(target, float(c["t"]))
            lines.append(
                f"  - [`{format_timestamp(float(c['t']))}`]({lk}) `{c['variable']}`：口述 `{c['spoken_value']}` ≠ 画面 `{c['screen_value']}`"
            )
    if s_ces:
        lines.append("- **静默反例 / 音画情绪冲突**:")
        for ce in s_ces[:6]:
            lk = build_timestamp_url(target, float(ce["t"]))
            lines.append(
                f"  - [`{format_timestamp(float(ce['t']))}`]({lk}) 画面报错 `{', '.join(ce['error_tokens'])}`（口述：“{ce['cue_text'][:60]}”）"
            )
    if v_tls:
        lines.append("- **代码/参数演进时间轴（Git-Log 视图）**:")
        for vt in v_tls[:8]:
            path_str = " → ".join(
                f"`{h['value']}`([{format_timestamp(float(h['t']))}]({build_timestamp_url(target, float(h['t']))}))"
                for h in vt["history"]
            )
            lines.append(f"  - `{vt['variable']}`: {path_str}")
    if revs:
        lines.append("- **犹豫 / 撤销改动（Hesitation & Undo）**:")
        for r in revs[:6]:
            lk = build_timestamp_url(target, float(r["t"]))
            lines.append(
                f"  - [`{format_timestamp(float(r['t']))}`]({lk}) `{r['variable']}={r['reverted_value']}` → 后被撤回/改为 `{r['final_value']}`"
            )
    if flips:
        lines.append("- **GUI 控件状态翻转顺序**:")
        for fl in flips[:10]:
            lk = build_timestamp_url(target, float(fl["t"]))
            lines.append(f"  - [`{format_timestamp(float(fl['t']))}`]({lk}) `{fl['control']}`: `{fl['before']}` → `{fl['after']}`")
    if erased:
        lines.append("- **画布/白板被擦除元素**:")
        for er in erased[:6]:
            lk = build_timestamp_url(target, float(er["appeared_t"]))
            lines.append(
                f"  - [`{format_timestamp(float(er['appeared_t']))}→{format_timestamp(float(er['erased_t']))}`]({lk}) 出现后被擦除：`{er['token']}`"
            )
    return "\n".join(lines)
