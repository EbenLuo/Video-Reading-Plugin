"""Screen World Model (v1.7): persistent screen state clustering, state transition graph,
and path-monotonic progressive final-state deduplication for PPT/whiteboard/code builds.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from utils import format_timestamp


def compute_active_canvas_mask(stack: np.ndarray) -> np.ndarray:
    """Identifies pixels that vary across the video (excludes static IDE/Blender/Krita toolbars & watermarks).

    Combines a baseline 95-5 percentile range (robust to full-screen intro/outro cards) with a
    workspace-conditioned transient rescue pass so localized `<5%`-duration popups, error dialogs,
    or architecture overlays are never permanently masked out of Sobel edge analysis.
    """
    n = stack.shape[0]
    if n == 0:
        return np.ones((1, 1), dtype=bool)
    step = max(1, n // 120)
    sub = stack[::step]
    p95 = np.percentile(sub, 95, axis=0)
    p05 = np.percentile(sub, 5, axis=0)
    base_active = (p95 - p05) >= 16.0

    # Rescue localized transient panels/popups (<5% duration) without letting full-screen
    # intro/outro/cutaway cards contaminate the static-chrome mask.
    if n >= 6:
        med = np.median(sub, axis=0).astype(np.int16)
        bg = ~base_active
        if float(np.mean(bg)) >= 0.05:
            h, w = stack.shape[1], stack.shape[2]
            bg_med = med[bg]
            transient_hits = np.zeros((h, w), dtype=np.int32)
            for st in range(0, n, 256):
                blk = stack[st : st + 256].astype(np.int16)
                bg_diff = np.abs(blk[:, bg] - bg_med[None, :])
                in_workspace = np.mean(bg_diff <= 14, axis=1) >= 0.75
                if np.any(in_workspace):
                    ws_blk = blk[in_workspace]
                    transient_hits += np.sum(np.abs(ws_blk - med[None, :, :]) >= 32, axis=0)
            min_frames = min(8, max(3, int(n * 0.005)))
            active = base_active | (transient_hits >= min_frames)
        else:
            active = base_active
    else:
        active = base_active

    if float(np.mean(active)) < 0.015:
        return np.ones(stack.shape[1:], dtype=bool)
    # Dilate by 1px so thin whiteboard/diagram strokes keep their full Sobel neighborhood
    active = cv2.dilate(active.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
    return active


def compute_masked_sobel_edges(
    stack: np.ndarray,
    active: np.ndarray,
    thr: float = 22.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes Sobel edge masks and 1px-dilated tolerance masks restricted to `active` canvas pixels."""
    n, h, w = stack.shape
    edges = np.empty((n, h, w), dtype=bool)
    edges_dil = np.empty((n, h, w), dtype=bool)
    kernel = np.ones((3, 3), dtype=np.uint8)
    thr_sq = thr * thr
    for i in range(n):
        gx = cv2.Sobel(stack[i], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(stack[i], cv2.CV_32F, 0, 1, ksize=3)
        e = ((gx * gx + gy * gy) >= thr_sq) & active
        edges[i] = e
        edges_dil[i] = (cv2.dilate(e.astype(np.uint8), kernel) > 0) & active
    return edges, edges_dil


def _is_additive_pair(
    a_u8: np.ndarray,
    b_u8: np.ndarray,
    ea: np.ndarray,
    eb: np.ndarray,
    ea_dil: np.ndarray,
    eb_dil: np.ndarray,
    active: np.ndarray,
    *,
    for_collapse: bool = False,
) -> tuple[bool, int]:
    """Returns (is_additive_superset, added_edge_px) when B strictly adds content onto A's active canvas.

    Supports two physically distinct regimes:
    1. General progressive build (with stricter retention & added/removed ratio when DELETING a keyframe via collapse,
       so opening a new IDE/Blender panel that occludes part of an existing canvas never deletes the earlier frame).
    2. Strictly lossless overlay on an already-dense canvas (e.g. adding the final bullet/label/formula onto a rich
       diagram or dense blackboard where `added` is 4%-13% of total edges while >=97.5% of prior edges stay intact).
    """
    cnt_a = int(np.count_nonzero(ea))
    cnt_b = int(np.count_nonzero(eb))
    if cnt_a < 20:
        return False, 0
    diff = np.abs(b_u8.astype(np.int16) - a_u8.astype(np.int16))
    unchanged = float(np.mean(diff[active] <= 8))
    if unchanged < 0.50:
        return False, 0
    retention = float(np.count_nonzero(ea & eb_dil)) / cnt_a
    added = int(np.count_nonzero(eb & (~ea_dil)))
    removed = int(np.count_nonzero(ea & (~eb_dil)))

    # Regime 1: General additive progressive build
    min_ret = 0.94 if for_collapse else 0.88
    min_ratio = 5.0 if for_collapse else 3.0
    if (
        cnt_b >= int(cnt_a * 1.10)
        and retention >= min_ret
        and added >= 30
        and added >= 0.14 * cnt_a
        and added >= min_ratio * max(1, removed)
    ):
        return True, added

    # Regime 2: Strictly lossless additive overlay on a dense canvas (snap-only: never delete an earlier
    # contrasting keyframe in Step-2 collapse when a localized pane/terminal update adds 4%-13% edges).
    if (
        (not for_collapse)
        and cnt_b >= int(cnt_a * 1.03)
        and retention >= 0.975
        and unchanged >= 0.80
        and added >= 80
        and added >= 0.04 * cnt_a
        and added >= 12.0 * max(1, removed)
    ):
        return True, added

    return False, 0


def _find_monotonic_build_end(
    ia: int,
    max_ib: int,
    stack: np.ndarray,
    edges: np.ndarray,
    edges_dil: np.ndarray,
    active: np.ndarray,
    crisp: np.ndarray,
) -> int:
    """Walks forward from `ia` while `edges[ia]` remains >=88% intact on EVERY intermediate frame.

    Path-monotonicity stops immediately at soft slide transitions, erasures, scrolls, or 3D camera moves.
    Returns the latest crisp frame `ib` inside that monotonic span with maximal strict additive content, or -1.
    """
    ea = edges[ia]
    ea_dil = edges_dil[ia]
    cnt_a = int(np.count_nonzero(ea))
    if cnt_a < 20:
        return -1

    best_j = -1
    best_added = 0
    for j in range(ia + 1, max_ib + 1):
        ret_j = float(np.count_nonzero(ea & edges_dil[j])) / cnt_a
        if ret_j < 0.88:
            break  # Existing content vanished or moved -> end of monotonic build
        if not crisp[j]:
            continue
        ok, added = _is_additive_pair(stack[ia], stack[j], ea, edges[j], ea_dil, edges_dil[j], active)
        if ok and added >= best_added:
            best_j = j
            best_added = added
    return best_j


def refine_progressive_keyframes(
    picks: list[dict[str, Any]],
    scan_result: dict[str, Any],
    audio_anchors: list[dict[str, Any]] | None = None,
    max_snap_sec: float = 20.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Refines selected keyframes using path-monotonic progressive-build final-state promotion & dedup.

    1. Snaps non-protected partial-build picks forward to their crisp pre-cut completed state (`ia -> ib`).
    2. Collapses adjacent path-monotonic subset pairs (`pick[k] subset pick[k+1]`) into the final frame
       (recording `progressive_from`) and backfills freed slots with highest-novelty uncovered frames.

    Returns (refined_picks, context_dict) where context_dict caches `stack`, `active`, `edges`, `edges_dil`,
    `snapped_count`, and `collapsed_count` for reuse by `build_screen_world_model`.
    """
    from visual_engine import _tile_max_mad_batch, dhash_distance

    tl = scan_result.get("timeline") or {}
    mem = scan_result.get("_internal") or {}
    ts: list[float] = tl.get("t") or []
    small_frames: list[np.ndarray] = mem.get("small_frames") or []
    dhashes: list[int] = mem.get("dhashes") or []
    n = len(ts)

    if n == 0 or not small_frames:
        return picks, {
            "stack": np.zeros((0, 1, 1), dtype=np.uint8),
            "active": np.ones((1, 1), dtype=bool),
            "edges": np.zeros((0, 1, 1), dtype=bool),
            "edges_dil": np.zeros((0, 1, 1), dtype=bool),
            "snapped_count": 0,
            "collapsed_count": 0,
        }

    raw_stack = np.stack(small_frames, axis=0)
    sub_band = bool(tl.get("subtitle_band_detected"))
    stack = raw_stack[:, : max(8, int(round(raw_stack.shape[1] * 0.78))), :] if sub_band else raw_stack

    active = compute_active_canvas_mask(stack)
    edges, edges_dil = compute_masked_sobel_edges(stack, active)

    if len(picks) < 2 or n < 4:
        return picks, {
            "stack": stack,
            "active": active,
            "edges": edges,
            "edges_dil": edges_dil,
            "snapped_count": 0,
            "collapsed_count": 0,
        }

    g = np.asarray(tl["g"], dtype=np.float32)
    bright = np.asarray(tl["brightness"], dtype=np.float32)
    next_g = np.empty(n, dtype=np.float32)
    next_g[:-1], next_g[-1] = g[1:], 0.0
    # Crisp non-fading frame: intentionally does NOT require next_g < 4.0 because a slide's
    # true completed final_state sits right BEFORE the outgoing slide transition!
    crisp = (g < 8.0) & (bright >= 10.0) & ~((g >= 13.0) & (next_g >= 10.0))

    corr_ts = [float(a.get("t", a.get("start", 0.0))) for a in (audio_anchors or []) if a.get("type") == "correction"]
    protected_reasons = {"correction", "transient", "continuous_motion", "micro_ui_change"}

    def _near_corr(ta: float) -> bool:
        return any(abs(ta - c) <= 5.0 for c in corr_ts)

    # Step 1: Path-monotonic snap-to-final (purely local; never disturbs other picks)
    refined = [dict(p) for p in picks]
    snapped = 0
    for k, p in enumerate(refined):
        if p.get("reason") in protected_reasons:
            continue
        ia = int(p["timeline_index"])
        if ia < 0 or ia >= n - 1:
            continue
        ta = ts[ia]
        if _near_corr(ta):
            continue
        next_idx = int(refined[k + 1]["timeline_index"]) - 1 if k + 1 < len(refined) else n - 1
        max_ib = ia
        while max_ib + 1 <= next_idx and ts[max_ib + 1] - ta <= max_snap_sec:
            max_ib += 1
        if max_ib <= ia + 1:
            continue
        best_j = _find_monotonic_build_end(ia, max_ib, stack, edges, edges_dil, active, crisp)
        if best_j >= 0 and (k + 1 >= len(refined) or ts[int(refined[k + 1]["timeline_index"])] - ts[best_j] >= 3.0):
            p["progressive_from"] = round(ta, 2)
            p["timeline_index"] = best_j
            p["timestamp"] = ts[best_j]
            if p.get("reason") in ("coverage", "local_change"):
                p["reason"] = "final_state"
            snapped += 1

    # Step 2: Collapse adjacent path-monotonic subset pairs (pick[k] subset pick[k+1])
    kept: list[dict[str, Any]] = []
    collapsed = 0
    for k, p in enumerate(refined):
        if k + 1 < len(refined) and p.get("reason") not in protected_reasons:
            ia = int(p["timeline_index"])
            ib = int(refined[k + 1]["timeline_index"])
            ta, tb = ts[ia], ts[ib]
            if 2.0 <= tb - ta <= 35.0 and not _near_corr(ta):
                ea = edges[ia]
                cnt_a = int(np.count_nonzero(ea))
                if cnt_a >= 20:
                    mono_ok = all(float(np.count_nonzero(ea & edges_dil[j])) / cnt_a >= 0.94 for j in range(ia + 1, ib + 1))
                    if mono_ok:
                        ok, _ = _is_additive_pair(
                            stack[ia], stack[ib], ea, edges[ib], edges_dil[ia], edges_dil[ib], active, for_collapse=True
                        )
                        if ok:
                            prev_from = float(p.get("progressive_from", round(ta, 2)))
                            cur_from = refined[k + 1].get("progressive_from")
                            refined[k + 1]["progressive_from"] = round(min(prev_from, float(cur_from)) if cur_from is not None else prev_from, 2)
                            if refined[k + 1].get("reason") in ("coverage", "local_change"):
                                refined[k + 1]["reason"] = "final_state"
                            collapsed += 1
                            continue
        kept.append(p)

    # Step 3: Backfill freed slots with highest-novelty uncovered crisp frames
    if collapsed > 0:
        t_arr = np.asarray(ts, dtype=np.float32)
        dur = max(1.0, float(ts[-1]))
        min_gap = max(2.0, min(14.0, (dur / max(1, len(picks))) * 0.32))
        min_dist = np.full(n, 255.0, dtype=np.float32)
        min_hdist = np.full(n, 64, dtype=np.int32)
        dt_near = np.full(n, dur, dtype=np.float32)
        blocked = ~(bright >= 10.0)
        for p in kept:
            idx = int(p["timeline_index"])
            min_dist = np.minimum(min_dist, _tile_max_mad_batch(stack[idx], stack))
            if dhashes:
                h0 = dhashes[idx]
                min_hdist = np.minimum(
                    min_hdist, np.fromiter((dhash_distance(h0, h) for h in dhashes), dtype=np.int32, count=n)
                )
            dt_near = np.minimum(dt_near, np.abs(t_arr - t_arr[idx]))
            blocked |= np.abs(t_arr - t_arr[idx]) < min_gap
            pf = p.get("progressive_from")
            if pf is not None:
                blocked |= (t_arr >= float(pf) - 1.0) & (t_arr <= float(p["timestamp"]))

        for _ in range(collapsed):
            valid = (~blocked) & (min_dist >= 8.0) & ~((min_hdist <= 3) & (min_dist < 10.0))
            if not valid.any():
                break
            sc = (
                np.clip(min_dist / 40.0, 0.0, 1.0)
                + 0.35 * crisp.astype(np.float32)
                + 0.45 * np.clip(dt_near / max(10.0, dur / 30.0), 0.0, 1.5)
            )
            best = int(np.argmax(np.where(valid, sc, -1e9)))
            if sc[best] <= 0.0:
                break
            max_ib = best
            while max_ib + 1 < n and ts[max_ib + 1] - ts[best] <= 15.0:
                max_ib += 1
            snap_b = _find_monotonic_build_end(best, max_ib, stack, edges, edges_dil, active, crisp)
            pf_b: float | None = None
            if snap_b >= 0 and not blocked[snap_b]:
                pf_b = round(ts[best], 2)
                best = snap_b
            new_pick: dict[str, Any] = {
                "timeline_index": best,
                "timestamp": ts[best],
                "reason": "final_state" if crisp[best] else "coverage",
                "surprise": 0.6,
            }
            if pf_b is not None:
                new_pick["progressive_from"] = pf_b
            kept.append(new_pick)
            min_dist = np.minimum(min_dist, _tile_max_mad_batch(stack[best], stack))
            if dhashes:
                bh = dhashes[best]
                min_hdist = np.minimum(
                    min_hdist, np.fromiter((dhash_distance(bh, h) for h in dhashes), dtype=np.int32, count=n)
                )
            dt_near = np.minimum(dt_near, np.abs(t_arr - t_arr[best]))
            blocked |= np.abs(t_arr - t_arr[best]) < min_gap
        kept.sort(key=lambda item: float(item["timestamp"]))

    return kept, {
        "stack": stack,
        "active": active,
        "edges": edges,
        "edges_dil": edges_dil,
        "snapped_count": snapped,
        "collapsed_count": collapsed,
    }


def _same_screen_state(
    ia: int,
    ib: int,
    stack: np.ndarray,
    edges: np.ndarray,
    edges_dil: np.ndarray,
    active: np.ndarray,
    dhashes: list[int],
    ts: list[float],
) -> bool:
    """Active-canvas edge-aware screen state equivalence.

    Separates distinct slides/drawings sharing the same background template (requiring high symmetric edge
    similarity + low dHash distance for non-adjacent revisits, and strict path-monotonicity for nearby
    progressive builds so distinct slides across a cut never chain-merge).
    """
    from visual_engine import dhash_distance

    a_u8, b_u8 = stack[ia], stack[ib]
    ea, eb = edges[ia], edges[ib]
    ea_dil, eb_dil = edges_dil[ia], edges_dil[ib]
    diff = np.abs(a_u8.astype(np.float32) - b_u8.astype(np.float32))
    active_mad = float(diff[active].mean())
    active_unchanged = float(np.mean(diff[active] <= 8.0))
    cnt_a = int(np.count_nonzero(ea))
    cnt_b = int(np.count_nonzero(eb))
    ha = dhashes[ia] if ia < len(dhashes) else 0
    hb = dhashes[ib] if ib < len(dhashes) else 0
    hdist = dhash_distance(ha, hb)
    dt_sec = abs(float(ts[ib]) - float(ts[ia]))

    if min(cnt_a, cnt_b) >= 15:
        ov_ab = float(np.count_nonzero(ea & eb_dil)) / max(1, cnt_a)
        ov_ba = float(np.count_nonzero(eb & ea_dil)) / max(1, cnt_b)
        sym_sim = min(ov_ab, ov_ba)
    else:
        sym_sim = 1.0 if max(cnt_a, cnt_b) < 15 else 0.0

    # 1. Exact revisit or persistent software workspace (must agree on both pixel/dHash layout and edges)
    if (active_mad <= 7.5 or (hdist <= 5 and active_mad <= 10.5)) and sym_sim >= 0.78:
        return True
    if active_unchanged >= 0.80 and active_mad <= 11.5 and hdist <= 10 and sym_sim >= 0.78:
        return True

    # 2. Nearby path-monotonic progressive build on the SAME slide/canvas (never crosses a slide cut!)
    if dt_sec <= 45.0 and active_unchanged >= 0.60 and active_mad <= 13.0:
        lo, hi = (ia, ib) if ia <= ib else (ib, ia)
        e_lo = edges[lo]
        c_lo = int(np.count_nonzero(e_lo))
        if c_lo >= 20:
            mono = all(float(np.count_nonzero(e_lo & edges_dil[j])) / c_lo >= 0.90 for j in range(lo + 1, hi + 1))
            if mono:
                ok, _ = _is_additive_pair(
                    stack[lo], stack[hi], e_lo, edges[hi], edges_dil[lo], edges_dil[hi], active, for_collapse=False
                )
                if ok or sym_sim >= 0.80:
                    return True
    return False


def build_screen_world_model(
    scan_result: dict[str, Any],
    keyframes: list[dict[str, Any]],
    picks: list[dict[str, Any]],
    world_ctx: dict[str, Any],
) -> dict[str, Any]:
    """Builds persistent screen states, state transition timeline, and clean final-state deck.

    Mutates each keyframe dict in `keyframes` to add `state_id`, `is_final_state`, and optional `progressive_from`.
    """
    tl = scan_result.get("timeline") or {}
    mem = scan_result.get("_internal") or {}
    ts: list[float] = tl.get("t") or []
    dhashes: list[int] = mem.get("dhashes") or []
    stack: np.ndarray = world_ctx["stack"]
    active: np.ndarray = world_ctx["active"]
    edges: np.ndarray = world_ctx["edges"]
    edges_dil: np.ndarray = world_ctx["edges_dil"]
    n = len(ts)

    if not keyframes or n == 0 or stack.shape[0] != n:
        return {
            "states": [],
            "transitions": [],
            "clean_deck_indices": [],
            "summary": {
                "state_count": 0,
                "clean_deck_count": 0,
                "progressive_snapped": 0,
                "progressive_collapsed": 0,
                "active_canvas_pct": 0.0,
            },
        }

    t_arr = np.asarray(ts, dtype=np.float32)
    dur = max(1.0, float(ts[-1]))

    # Map each saved keyframe to its timeline index & any progressive_from metadata from `picks`
    kf_tidx: list[int] = []
    for kf in keyframes:
        kt = float(kf["timestamp"])
        tidx = int(np.argmin(np.abs(t_arr - kt)))
        kf_tidx.append(tidx)
        if picks:
            match = min(picks, key=lambda p: abs(float(p["timestamp"]) - kt))
            if abs(float(match["timestamp"]) - kt) <= 2.5 and match.get("progressive_from") is not None:
                pf = round(float(match["progressive_from"]), 2)
                if kt - pf >= 2.0:
                    kf["progressive_from"] = pf
                    kf["progressive_from_label"] = format_timestamp(pf)

    # 1. Cluster keyframes into persistent Screen States (S1..SK) with anti-chaining anchor guard
    raw_states: list[dict[str, Any]] = []
    kf_state_num: list[int] = []
    for pos, (kf, tidx) in enumerate(zip(keyframes, kf_tidx)):
        matched_st: dict[str, Any] | None = None
        for st in raw_states:
            rep = int(st["rep_tidx"])
            anc = int(st["anchor_tidx"])
            if _same_screen_state(rep, tidx, stack, edges, edges_dil, active, dhashes, ts) and (
                anc == rep or _same_screen_state(anc, tidx, stack, edges, edges_dil, active, dhashes, ts)
            ):
                matched_st = st
                break
        if matched_st is None:
            st_num = len(raw_states) + 1
            raw_states.append(
                {"num": st_num, "anchor_tidx": tidx, "rep_tidx": tidx, "kf_positions": [pos], "tidxs": [tidx]}
            )
            kf_state_num.append(st_num)
        else:
            matched_st["kf_positions"].append(pos)
            matched_st["tidxs"].append(tidx)
            # Keep the highest-edge (most complete) frame as state representative
            if int(np.count_nonzero(edges[tidx])) >= int(np.count_nonzero(edges[int(matched_st["rep_tidx"])])):
                matched_st["rep_tidx"] = tidx
            kf_state_num.append(int(matched_st["num"]))

    # 2. Assign every 1fps timeline sample to its closest state representative (for duration & visit tracking)
    rep_tidxs = [int(st["rep_tidx"]) for st in raw_states]
    rep_stack = stack[rep_tidxs][:, active].astype(np.float32)  # (K, P_active)
    tl_state = np.zeros(n, dtype=np.int32)  # 1..K, or 0 if transitional/unmatched
    act_stack = stack[:, active].astype(np.float32)
    # Chunked L1 distance against K state representatives (K <= 30 -> ~5ms for 2000 frames!)
    for st_i in range(0, n, 256):
        en_i = min(n, st_i + 256)
        chunk = act_stack[st_i:en_i]  # (B, P)
        dists = np.abs(chunk[:, None, :] - rep_stack[None, :, :]).mean(axis=2)  # (B, K)
        best_k = np.argmin(dists, axis=1)
        best_d = dists[np.arange(en_i - st_i), best_k]
        tl_state[st_i:en_i] = np.where(best_d <= 15.0, best_k + 1, 0)

    # Smooth 1-second isolated state flickers
    for i in range(1, n - 1):
        if tl_state[i] != tl_state[i - 1] and tl_state[i - 1] == tl_state[i + 1] and tl_state[i - 1] > 0:
            tl_state[i] = tl_state[i - 1]

    # Build run-length visits & transition list
    runs: list[tuple[int, float, float]] = []
    cur_s = int(tl_state[0])
    run_st = ts[0]
    for i in range(1, n):
        sv = int(tl_state[i])
        if sv != cur_s:
            if cur_s > 0 and (ts[i - 1] - run_st) >= 1.5:
                if runs and runs[-1][0] == cur_s and run_st - runs[-1][2] <= 3.0:
                    runs[-1] = (cur_s, runs[-1][1], ts[i - 1])
                else:
                    runs.append((cur_s, run_st, ts[i - 1]))
            cur_s = sv
            run_st = ts[i]
    if cur_s > 0 and (ts[-1] - run_st) >= 1.5:
        if runs and runs[-1][0] == cur_s and run_st - runs[-1][2] <= 3.0:
            runs[-1] = (cur_s, runs[-1][1], ts[-1])
        else:
            runs.append((cur_s, run_st, ts[-1]))

    visits_by_state: dict[int, list[list[float]]] = {st["num"]: [] for st in raw_states}
    seen_states: set[int] = set()
    transitions: list[dict[str, Any]] = []
    for s_num, r_st, r_en in runs:
        sid = f"S{s_num}"
        # Never emit redundant self-transitions (e.g. "S4 -> 回到 S4") across brief unmatched gaps
        if transitions and transitions[-1]["state_id"] == sid:
            transitions[-1]["end"] = round(r_en, 1)
            transitions[-1]["end_label"] = format_timestamp(r_en)
            if visits_by_state[s_num]:
                visits_by_state[s_num][-1][1] = round(r_en, 1)
            continue
        visits_by_state[s_num].append([round(r_st, 1), round(r_en, 1)])
        is_rev = s_num in seen_states
        seen_states.add(s_num)
        transitions.append(
            {
                "state_id": sid,
                "start": round(r_st, 1),
                "end": round(r_en, 1),
                "start_label": format_timestamp(r_st),
                "end_label": format_timestamp(r_en),
                "is_revisit": is_rev,
            }
        )

    # 3. Assemble clean state catalog, mark `state_id` & `is_final_state` on every keyframe
    states_out: list[dict[str, Any]] = []
    clean_deck_indices: list[int] = []
    for st in raw_states:
        s_num = int(st["num"])
        sid = f"S{s_num}"
        kf_positions = st["kf_positions"]
        # Pick final representative keyframe: prefer highest edge count (ties broken by latest timestamp)
        best_pos = max(kf_positions, key=lambda pos: (int(np.count_nonzero(edges[kf_tidx[pos]])), pos))
        final_kf = keyframes[best_pos]
        final_idx = int(final_kf["index"])
        clean_deck_indices.append(final_idx)

        # Annotate keyframes belonging to this state; only derive progressive_from strictly earlier than final_kf
        final_ts = float(final_kf["timestamp"])
        prog_start: float | None = None
        for pos in kf_positions:
            kf = keyframes[pos]
            kf["state_id"] = sid
            kf["is_final_state"] = (pos == best_pos)
        if final_kf.get("progressive_from") is not None and float(final_kf["progressive_from"]) < final_ts - 1.5:
            prog_start = float(final_kf["progressive_from"])
        elif len(kf_positions) >= 2:
            # Check if an earlier nearby member (<=45s before final_kf) is an additive subset of final_kf
            for pos in kf_positions:
                if pos == best_pos:
                    continue
                t_cand = float(keyframes[pos]["timestamp"])
                if 2.0 <= final_ts - t_cand <= 45.0:
                    ia, ib = kf_tidx[pos], kf_tidx[best_pos]
                    ok, _ = _is_additive_pair(stack[ia], stack[ib], edges[ia], edges[ib], edges_dil[ia], edges_dil[ib], active)
                    if ok:
                        prog_start = round(t_cand, 2) if prog_start is None else min(prog_start, round(t_cand, 2))
            if prog_start is not None and final_kf.get("progressive_from") is None:
                final_kf["progressive_from"] = prog_start
                final_kf["progressive_from_label"] = format_timestamp(prog_start)

        st_visits = visits_by_state.get(s_num) or []
        total_sec = round(sum(max(1.0, v[1] - v[0]) for v in st_visits), 1)
        if total_sec <= 0.0:
            total_sec = round(float(max(2.0, len(kf_positions) * 3.0)), 1)
        share_pct = round(min(100.0, (total_sec / dur) * 100.0), 1)
        v_cnt = max(1, len(st_visits))
        has_prog = prog_start is not None

        if has_prog:
            kind, kind_zh = "progressive_page", "渐进演示页"
        elif share_pct >= 12.0 and (len(kf_positions) >= 3 or v_cnt >= 2):
            kind, kind_zh = "persistent_workspace", "持久工作区"
        elif v_cnt >= 2:
            kind, kind_zh = "revisited_screen", "复现画面"
        else:
            kind, kind_zh = "single_screen", "独立画面"

        st_entry: dict[str, Any] = {
            "state_id": sid,
            "kind": kind,
            "kind_zh": kind_zh,
            "keyframe_indices": [int(keyframes[pos]["index"]) for pos in kf_positions],
            "final_keyframe_index": final_idx,
            "final_timestamp": float(final_kf["timestamp"]),
            "final_timestamp_label": str(final_kf["timestamp_label"]),
            "total_sec": total_sec,
            "time_share_pct": share_pct,
            "visit_count": v_cnt,
            "visits": st_visits[:20],
        }
        if prog_start is not None:
            st_entry["progressive_span"] = [round(prog_start, 1), round(final_ts, 1)]
            st_entry["progressive_label"] = f"{format_timestamp(prog_start)}→{final_kf['timestamp_label']}"
        states_out.append(st_entry)

    clean_deck_indices.sort()
    return {
        "states": states_out,
        "transitions": transitions[:96],
        "clean_deck_indices": clean_deck_indices,
        "summary": {
            "state_count": len(states_out),
            "clean_deck_count": len(clean_deck_indices),
            "progressive_snapped": int(world_ctx.get("snapped_count", 0)),
            "progressive_collapsed": int(world_ctx.get("collapsed_count", 0)),
            "active_canvas_pct": round(float(np.mean(active)) * 100.0, 1),
        },
    }


def format_world_model_markdown(
    world_model: dict[str, Any] | None,
    keyframes: list[dict[str, Any]] | None = None,
) -> str:
    """Renders a concise, high-signal Screen World Model overview for `prepare_full_video`."""
    wm = world_model or {}
    states: list[dict[str, Any]] = wm.get("states") or []
    if not states:
        return ""

    summ = wm.get("summary") or {}
    deck: list[int] = wm.get("clean_deck_indices") or []
    transitions: list[dict[str, Any]] = wm.get("transitions") or []
    snapped = int(summ.get("progressive_snapped") or 0)
    collapsed = int(summ.get("progressive_collapsed") or 0)
    prog_note = (
        f"；已自动识别并推进/折叠 `{snapped + collapsed}` 处渐进半成品帧"
        if (snapped + collapsed) > 0
        else ""
    )

    lines = [
        "## 屏幕世界模型（Screen States & Clean Final-State Deck）",
        f"> 全片聚合为 `{len(states)}` 个持久屏幕状态，洁净终态代表帧 `{len(deck)}` 张（动态画布占比 `{summ.get('active_canvas_pct', 0)}%`{prog_note}）。",
    ]

    # Show top notable states (all progressive/workspace/revisited states, up to 10 lines)
    notable = sorted(
        states,
        key=lambda s: (
            0 if s["kind"] in ("persistent_workspace", "progressive_page", "revisited_screen") else 1,
            -float(s.get("time_share_pct") or 0.0),
            -len(s.get("keyframe_indices") or []),
        ),
    )[:10]
    notable.sort(key=lambda s: float(s.get("final_timestamp") or 0.0))

    for st in notable:
        k_list = ", ".join(f"#{i:02d}" for i in st["keyframe_indices"][:6])
        if len(st["keyframe_indices"]) > 6:
            k_list += f"…共{len(st['keyframe_indices'])}帧"
        prog_txt = f" | 渐进构建 `{st['progressive_label']}`" if st.get("progressive_label") else ""
        lines.append(
            f"- **{st['state_id']}**（{st['kind_zh']}，占比 `{st['time_share_pct']}%`，访问 `{st['visit_count']}` 次）"
            f"→ 终态 **#{st['final_keyframe_index']:02d}** [`{st['final_timestamp_label']}`]{prog_txt}（含 {k_list}）"
        )

    if transitions:
        parts: list[str] = []
        for tr in transitions[:16]:
            tag = f"回到 {tr['state_id']}" if tr.get("is_revisit") else tr["state_id"]
            parts.append(f"`{tr['start_label']}` {tag}")
        suffix = f" …（共 {len(transitions)} 次切换）" if len(transitions) > 16 else ""
        lines.append(f"- **状态切换脉络**: " + " → ".join(parts) + suffix)

    if deck and keyframes:
        kf_by_idx = {int(k["index"]): k for k in keyframes}
        deck_tags = [
            f"#{i:02d}[{kf_by_idx[i]['timestamp_label']}]"
            for i in deck[:24]
            if i in kf_by_idx
        ]
        if len(deck) > 24:
            deck_tags.append(f"…共{len(deck)}张")
        lines.append(f"- **洁净终态页集（优先精读）**: " + ", ".join(deck_tags))

    return "\n".join(lines)


def build_hierarchical_chapter_index(
    segments: list[dict[str, Any]],
    world_model: dict[str, Any] | None = None,
    visual_events: list[dict[str, Any]] | None = None,
    attention_hints: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Builds a 3-level spatiotemporal hierarchy (Chapter/Segment -> Screen States -> Events & Local Hints)
    so 30-120 minute videos preserve full late-video structural awareness without truncation amnesia."""
    wm = world_model or {}
    deck_set = set(wm.get("clean_deck_indices") or [])
    events = visual_events or []
    hints = attention_hints or []

    hierarchy: list[dict[str, Any]] = []
    for seg in segments:
        st = float(seg.get("start_time") or 0.0)
        en = float(seg.get("end_time") or st)
        kfs = seg.get("keyframes") or []

        state_order: list[str] = []
        clean_cnt = 0
        for kf in kfs:
            sid = str(kf.get("state_id") or "")
            if sid and sid not in state_order:
                state_order.append(sid)
            if (not deck_set) or (int(kf.get("index") or 0) in deck_set):
                clean_cnt += 1

        ev_counts: dict[str, int] = {}
        for ev in events:
            et_s = float(ev.get("start", ev.get("t", 0.0)))
            et_e = float(ev.get("end", et_s))
            if et_e >= st and et_s < en:
                kind = str(ev.get("type") or "")
                if kind in ("continuous_motion", "scroll", "silent_active", "uncovered_screen", "revisit"):
                    ev_counts[kind] = ev_counts.get(kind, 0) + 1

        seg_hints: list[dict[str, Any]] = []
        for h in hints:
            ht = float(h.get("start", 0.0))
            if st <= ht < en or (ht >= en and seg is segments[-1]):
                h_item: dict[str, Any] = {
                    "start": ht,
                    "end": float(h.get("end", ht)),
                    "kind": str(h.get("kind") or ""),
                    "score": float(h.get("score") or 0.0),
                    "why": str(h.get("why") or ""),
                    "zoom": str(h.get("zoom") or ""),
                }
                if h.get("zoom_mode"):
                    h_item["zoom_mode"] = str(h["zoom_mode"])
                seg_hints.append(h_item)

        hierarchy.append(
            {
                "segment_index": int(seg.get("segment_index") or 0),
                "title": str(seg.get("title") or ""),
                "start_label": str(seg.get("start_label") or format_timestamp(st)),
                "end_label": str(seg.get("end_label") or format_timestamp(en)),
                "char_count": int(seg.get("char_count") or 0),
                "keyframe_count": len(kfs),
                "clean_deck_count": clean_cnt,
                "state_ids": state_order,
                "event_counts": ev_counts,
                "local_hints": seg_hints,
            }
        )
    return hierarchy


def format_hierarchical_index_markdown(hierarchy: list[dict[str, Any]]) -> str:
    """Formats the hierarchical spatiotemporal index cleanly for `prepare_full_video` navigation."""
    if not hierarchy:
        return ""
    total = len(hierarchy)
    lines = [
        f"## 分层时空导航（Chapter → States → Events，共 {total} 段 —— 请完整阅读 1..{total} 段，切勿跳读）"
    ]
    for node in hierarchy:
        st_str = f"状态 `{'/'.join(node['state_ids'][:6])}`" if node.get("state_ids") else "无状态"
        if len(node.get("state_ids") or []) > 6:
            st_str += f"+{len(node['state_ids']) - 6}"
        ev_map = node.get("event_counts") or {}
        ev_bits = ", ".join(f"{k}:{v}" for k, v in ev_map.items())
        ev_note = f" | 动态({ev_bits})" if ev_bits else ""
        h_cnt = len(node.get("local_hints") or [])
        h_note = f" | 重点审看 `{h_cnt}` 处" if h_cnt > 0 else ""
        lines.append(
            f"- **Segment {node['segment_index']}/{total}** [`{node['start_label']} - {node['end_label']}`] "
            f"**{node['title']}** — {node['char_count']} 字, {node['keyframe_count']} 帧, {st_str}{ev_note}{h_note}"
        )
    return "\n".join(lines)


def detect_uncovered_screens(
    scan_result: dict[str, Any],
    picks: list[dict[str, Any]],
    world_ctx: dict[str, Any],
    max_spots: int = 4,
) -> list[dict[str, Any]]:
    """Finds crisp, settled screens NOT covered by any selected keyframe (e.g. 1.5-5s transient slides or UI popups).

    Strictly rejects intro/outro frames and progressive half-built intermediates by verifying each candidate
    lies outside `[progressive_from, final_ts]` and carries >=55 brand-new edges absent from BOTH adjacent
    bracketing keyframes (`kf_prev` and `kf_next`).
    """
    from visual_engine import _tile_max_mad_batch, dhash_distance

    tl = scan_result.get("timeline") or {}
    mem = scan_result.get("_internal") or {}
    ts: list[float] = tl.get("t") or []
    dhashes: list[int] = mem.get("dhashes") or []
    stack: np.ndarray = world_ctx["stack"]
    edges: np.ndarray = world_ctx["edges"]
    edges_dil: np.ndarray = world_ctx["edges_dil"]
    n = len(ts)
    if n < 8 or stack.shape[0] != n or not picks:
        return []

    t_arr = np.asarray(ts, dtype=np.float32)
    dur = float(ts[-1])
    g = np.asarray(tl["g"], dtype=np.float32)
    m8 = np.asarray(tl["m8"], dtype=np.float32)
    bright = np.asarray(tl["brightness"], dtype=np.float32)

    settled = (g < 4.0) & (m8 < 9.0) & (bright >= 14.0) & (t_arr >= 4.0) & (t_arr <= max(4.0, dur - 2.0))

    min_dist = np.full(n, 255.0, dtype=np.float32)
    min_hdist = np.full(n, 64, dtype=np.int32)
    dt_near = np.full(n, 9999.0, dtype=np.float32)
    prog_blocked = np.zeros(n, dtype=bool)
    kf_idxs = sorted({int(p["timeline_index"]) for p in picks if 0 <= int(p["timeline_index"]) < n})

    for p in picks:
        ki = int(p["timeline_index"])
        if 0 <= ki < n:
            min_dist = np.minimum(min_dist, _tile_max_mad_batch(stack[ki], stack))
            if dhashes:
                h0 = dhashes[ki]
                min_hdist = np.minimum(
                    min_hdist, np.fromiter((dhash_distance(h0, h) for h in dhashes), dtype=np.int32, count=n)
                )
            dt_near = np.minimum(dt_near, np.abs(t_arr - t_arr[ki]))
            pf = p.get("progressive_from")
            if pf is not None:
                prog_blocked |= (t_arr >= float(pf) - 2.0) & (t_arr <= float(p["timestamp"]) + 1.0)

    cand_mask = (
        settled
        & (~prog_blocked)
        & (min_dist >= 24.0)
        & (dt_near >= 7.0)
        & ~((min_hdist <= 3) & (min_dist < 30.0))
    )
    if not cand_mask.any():
        return []

    idxs = np.where(cand_mask)[0]
    spans: list[list[int]] = []
    cur = [int(idxs[0])]
    for idx_val in idxs[1:]:
        idx_int = int(idx_val)
        if ts[idx_int] - ts[cur[-1]] <= 2.5:
            cur.append(idx_int)
        else:
            spans.append(cur)
            cur = [idx_int]
    spans.append(cur)

    spots: list[dict[str, Any]] = []
    for sp in spans:
        peak_nov = float(max(min_dist[i] for i in sp))
        best_i = max(sp, key=lambda i: (min_dist[i] >= peak_nov * 0.85, i))
        ei = edges[best_i]
        cnt_i = int(np.count_nonzero(ei))
        if cnt_i < 35:
            continue
        prev_kfs = [ki for ki in kf_idxs if ki < best_i]
        next_kfs = [ki for ki in kf_idxs if ki > best_i]
        bracket = ([prev_kfs[-1]] if prev_kfs else []) + ([next_kfs[0]] if next_kfs else [])
        # Reject additive subsets of an adjacent keyframe (half-built progressive intermediates)
        if any(float(np.count_nonzero(ei & edges_dil[bk])) / cnt_i >= 0.92 for bk in bracket):
            continue
        new_vs_bracket = min(int(np.count_nonzero(ei & (~edges_dil[bk]))) for bk in bracket) if bracket else cnt_i
        if new_vs_bracket < 55:
            continue
        st_t, en_t = float(ts[sp[0]]), float(ts[sp[-1]])
        spots.append(
            {
                "type": "uncovered_screen",
                "t": round(float(ts[best_i]), 2),
                "start": round(st_t, 2),
                "end": round(en_t, 2),
                "duration": round(max(1.0, en_t - st_t + 1.0), 1),
                "novelty": round(float(min_dist[best_i]), 1),
                "new_edges": new_vs_bracket,
                "dt_nearest_kf": round(float(dt_near[best_i]), 1),
                "loc": "全屏",
                "confidence": round(min(0.95, 0.75 + min(0.20, (float(min_dist[best_i]) - 22.0) / 90.0)), 3),
            }
        )

    spots.sort(key=lambda s: (-(s["novelty"] * min(2.0, s["new_edges"] / 150.0)), -s["dt_nearest_kf"]))
    kept: list[dict[str, Any]] = []
    kept_idxs: list[int] = []
    for sp in spots:
        si = int(np.argmin(np.abs(t_arr - sp["t"])))
        if any(abs(sp["t"] - prev["t"]) < 15.0 for prev in kept):
            continue
        if kept_idxs:
            d_prev = min(float(_tile_max_mad_batch(stack[si], stack[ki : ki + 1])[0]) for ki in kept_idxs)
            if d_prev < 18.0:
                continue
        kept.append(sp)
        kept_idxs.append(si)
        if len(kept) >= max(1, int(max_spots)):
            break

    kept.sort(key=lambda s: s["t"])
    return kept
