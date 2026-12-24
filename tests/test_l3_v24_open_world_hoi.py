"""Unit tests for v2.4: 4,585-Class Open-World PF Discovery, Dual-Regime Real-Video HOI & Dynamic Polish."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "server"))

from l3.auto_reid import (  # noqa: E402
    _TrackletAppearance,
    _compute_appearance_similarity,
    _deduplicate_shot_propagated_tracks,
    annotate_hand_object_interactions,
    track_entities_auto_reid,
)
from l3.entity_tracker import _is_pf_scene_or_verb_label, detect_entities_yoloe_pf  # noqa: E402
from l3.flow_tracker import track_points_cotracker3  # noqa: E402
from l3.hoi_detector import (  # noqa: E402
    _build_hand_contact_mask,
    _prepare_sam2_rescue_hand,
    detect_hands_and_poses,
    is_candidate_person,
    is_candidate_wear_or_anatomy,
)


def test_pf_scene_head_noun_filter_no_collateral_deletion() -> None:
    # Unambiguous background scenes & abstract verbs MUST be filtered
    for bg_lbl in (
        "sky",
        "desert road",
        "asphalt road",
        "mountain landscape",
        "rodeo arena",
        "pine forest",
        "city street",
        "remove",
        "compete",
        "laugh",
    ):
        assert _is_pf_scene_or_verb_label(bg_lbl) is True, f"Should filter scene/verb tag: {bg_lbl}"

    # Real foreground open-world objects (including former collateral-damage nouns!) MUST NEVER be filtered
    for fg_lbl in (
        "drone",
        "camel",
        "koala",
        "flamingo",
        "rhino",
        "tractor",
        "paraglider",
        "baby carriage",
        "hockey stick",
        "tennis racket",
        "surfboard",
        "camera",
        "cardboard box",
        "kitten",
        "suv",
        "piggy bank",
        "power bank",
        "drinking water",
        "bird house",
        "car door",
        "space station",
        "picture frame",
        "bottle cap",
        "pocket watch",
        "ring",
        "mask",
        "mouse pad",
    ):
        assert _is_pf_scene_or_verb_label(fg_lbl) is False, f"Falsely filtered foreground object: {fg_lbl}"

    # When `-pf.pt` weights are missing, detect_entities_yoloe_pf degrades cleanly
    dummy_frames = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(4)]
    with mock.patch("l3.entity_tracker._find_yoloe_pf_weights", return_value=None):
        dets, meta = detect_entities_yoloe_pf(dummy_frames, use_gpu=False)
        assert dets == []
        assert meta["backend"] == "yoloe_pf_unavailable"
    print("PASS test_pf_scene_head_noun_filter_no_collateral_deletion")


def test_wear_anatomy_and_pose_person_keypoint_bounds() -> None:
    # Unambiguous garments & anatomy (including hyphenated compounds!)
    for wear_lbl in (
        "lace dress",
        "denim jacket",
        "leather boot",
        "paisley bandanna",
        "floral shirt",
        "sun-glasses",
        "lipstick",
        "hairstyle",
        "leotard",
        "knee pad",
    ):
        assert is_candidate_wear_or_anatomy({"label": wear_lbl}) is True, f"Missed wear/anatomy: {wear_lbl}"

    # Standalone objects (including former false-filtered nouns like bottle cap, pocket watch, mouse pad, ring, mask)
    for obj_lbl in (
        "kitten",
        "cardboard box",
        "baby carriage",
        "hockey stick",
        "tennis racket",
        "camera",
        "bicycle",
        "bottle cap",
        "pocket watch",
        "mouse pad",
        "ring",
        "mask",
        "shower head",
    ):
        assert is_candidate_wear_or_anatomy({"label": obj_lbl}) is False, f"Falsely flagged object as wear: {obj_lbl}"

    # 1. Universal person alias -> True even without pose
    assert is_candidate_person({"label": "woman", "bbox_norm": [0.1, 0.1, 0.5, 0.9]}, None) is True

    # 2. Geometric pose-aligned mask (unlisted RAM++ role like "folk rock artist") -> True via pixel-exact keypoints
    h, w = 240, 320
    person_mask = np.zeros((h, w), dtype=bool)
    person_mask[40:200, 100:180] = True
    kpts_xy = np.array([[140, 60 + i * 8] for i in range(17)], dtype=np.float32)
    kpts_cf = np.full((17,), 0.85, dtype=np.float32)
    pose_d = {
        "bbox_norm": [100 / w, 40 / h, 180 / w, 200 / h],
        "keypoints_xy": kpts_xy,
        "keypoints_conf": kpts_cf,
    }
    assert (
        is_candidate_person(
            {"label": "folk rock artist", "bbox_norm": [98 / w, 38 / h, 182 / w, 202 / h], "_mask": person_mask},
            [pose_d],
        )
        is True
    )

    # 3. Giant enclosing SUV containing driver's keypoints MUST NOT be `is_person=True`!
    suv_mask = np.zeros((h, w), dtype=bool)
    suv_mask[20:220, 20:300] = True
    driver_kpts = np.array([[140, 70 + i * 5] for i in range(17)], dtype=np.float32)
    driver_pose = {"bbox_norm": [110 / w, 60 / h, 170 / w, 150 / h], "keypoints_xy": driver_kpts, "keypoints_conf": kpts_cf}
    assert (
        is_candidate_person(
            {"label": "suv", "bbox_norm": [20 / w, 20 / h, 300 / w, 220 / h], "_mask": suv_mask},
            [driver_pose],
        )
        is False
    )

    # 4. Held bicycle/stroller overlapping person bbox at IoU >= 0.48 with 0 body keypoints inside its mask MUST NOT be `is_person=True`!
    bike_mask = np.zeros((h, w), dtype=bool)
    bike_mask[40:200, 100:120] = True  # frame edges around person bbox, zero keypoints at x=140!
    bike_mask[180:200, 100:180] = True
    assert (
        is_candidate_person(
            {"label": "bicycle", "bbox_norm": [100 / w, 40 / h, 180 / w, 200 / h], "_mask": bike_mask},
            [pose_d],
        )
        is False
    ), "Held/ridden object with 0 body keypoints inside its pixel mask must NOT be misclassified as is_person!"
    print("PASS test_wear_anatomy_and_pose_person_keypoint_bounds")


def test_pixel_mask_hoi_breakdance_subpart_and_tiny_held_object() -> None:
    """Verifies pixel-mask HOI inside person bbox, tiny gripped objects, backdrop rejection, & breakdance limb absorption."""
    h, w = 240, 320
    frames = [np.full((h, w, 3), 60, dtype=np.uint8) for _ in range(4)]

    person_mask = np.zeros((h, w), dtype=bool)
    person_mask[20:230, 60:260] = True
    person_mask[90:150, 120:190] = False

    obj_mask = np.zeros((h, w), dtype=bool)
    obj_mask[90:150, 120:190] = True

    hand_self_mask = np.zeros((h, w), dtype=bool)
    hand_self_mask[110:145, 100:130] = True

    # Tiny held object (< 30% of hand core) sitting directly inside the hand — e.g. coin/key!
    coin_mask = np.zeros((h, w), dtype=bool)
    coin_mask[122:132, 110:120] = True  # 100 px vs ~1200 px hand core!

    cands = [
        {
            "seed_frame_idx": 1,
            "label": "woman",
            "is_person": True,
            "conf": 0.90,
            "bbox_norm": [60 / w, 20 / h, 260 / w, 230 / h],
            "_mask": person_mask,
            "discovery_source": "yoloe_generic",
        },
        {
            "seed_frame_idx": 1,
            "label": "kitten",
            "is_person": False,
            "conf": 0.82,
            "bbox_norm": [120 / w, 90 / h, 190 / w, 150 / h],
            "_mask": obj_mask,
            "discovery_source": "yoloe_generic",
        },
        {
            "seed_frame_idx": 1,
            "label": "claw",
            "is_person": False,
            "conf": 0.65,
            "bbox_norm": [100 / w, 110 / h, 130 / w, 145 / h],
            "_mask": hand_self_mask,
            "discovery_source": "yoloe_generic",
        },
        {
            "seed_frame_idx": 1,
            "label": "coin",
            "is_person": False,
            "conf": 0.78,
            "bbox_norm": [110 / w, 122 / h, 120 / w, 132 / h],
            "_mask": coin_mask,
            "discovery_source": "yoloe_generic",
        },
    ]
    hand_dets = [
        {
            "seed_frame_idx": 1,
            "label": "hand",
            "source": "mediapipe_full",
            "conf": 0.92,
            "bbox_norm": [100 / w, 110 / h, 130 / w, 145 / h],
            "bbox_px": [100.0, 110.0, 130.0, 145.0],
        }
    ]

    out = annotate_hand_object_interactions(frames, cands, hand_dets, use_gpu=False)
    by_lbl = {c["label"]: c for c in out}
    assert by_lbl["kitten"].get("hand_touched") is True
    assert by_lbl["coin"].get("hand_touched") is True, "Tiny held object (<0.30*hand_core) must keep label & HOI!"
    assert by_lbl["woman"].get("hand_touched") is not True
    assert "claw" not in by_lbl

    # Giant >28% wall/shelf backdrop MUST NOT be tagged hand_touched (both mask and box-only!)
    wall_mask = np.zeros((h, w), dtype=bool)
    wall_mask[10:230, 10:220] = True
    out_wall = annotate_hand_object_interactions(
        frames,
        [
            {
                "seed_frame_idx": 1,
                "label": "bookshelf",
                "is_person": False,
                "conf": 0.90,
                "bbox_norm": [10 / w, 10 / h, 220 / w, 230 / h],
                "area_norm": 0.60,
                "_mask": wall_mask,
                "discovery_source": "yoloe_generic",
            },
            {
                "seed_frame_idx": 1,
                "label": "moving_object",
                "is_person": False,
                "conf": 0.70,
                "bbox_norm": [10 / w, 10 / h, 220 / w, 230 / h],
                "area_norm": 0.60,
                "discovery_source": "motion_salient",
            },
        ],
        hand_dets,
        use_gpu=False,
    )
    assert all(c.get("hand_touched") is not True for c in out_wall), "Giant >28% slab must NEVER get hand_touched!"

    # Breakdance regression guard: box-only `moving_object` torso clone contained inside semantic entity (`joker`)
    # MUST NOT get `hand_touched=True` AND `_deduplicate_shot_propagated_tracks` absorbs contained moving_object subparts!
    dancer_mask = np.zeros((h, w), dtype=bool)
    dancer_mask[40:200, 90:210] = True
    torso_mask = np.zeros((h, w), dtype=bool)
    torso_mask[60:140, 110:190] = True
    prop = {
        "entities": [
            {"obj_id": 1, "label": "joker", "visible_frames": 4, "seed_conf": 0.85},
            {"obj_id": 2, "label": "moving_object", "visible_frames": 4, "seed_conf": 0.70},
        ],
        "masks_by_frame": {fi: {1: dancer_mask.copy(), 2: torso_mask.copy()} for fi in range(4)},
    }
    seed_map = {
        1: {"label": "joker", "is_person": False, "hand_touched": False, "discovery_source": "yoloe_generic"},
        2: {"label": "moving_object", "is_person": False, "hand_touched": True, "discovery_source": "motion_salient+hand_interaction"},
    }
    _deduplicate_shot_propagated_tracks(prop, seed_map)
    assert len(prop["entities"]) == 1 and prop["entities"][0]["obj_id"] == 1
    assert seed_map[1]["hand_touched"] is False, "Absorbed moving_object body-part subpart must NOT taint parent with hand_touched!"
    print("PASS test_pixel_mask_hoi_breakdance_subpart_and_tiny_held_object")


def test_nan_tiny_frame_and_post_sam2_caller_hand_resilience() -> None:
    # NaN/Inf/malformed inputs MUST NEVER crash _build_hand_contact_mask, is_candidate_person, or _prepare_sam2_rescue_hand
    bad_hand = {
        "seed_frame_idx": 0,
        "bbox_norm": [0.1, 0.1, 0.3, 0.3],
        "bbox_px": [float("nan"), 0.0, float("inf"), 10.0],
        "landmarks_px": [[float("nan"), 1.0]] * 6,
        "palm_px": [float("nan"), 2.0],
        "wrist_px": [float("inf"), 2.0],
        "direction_vec": [float("nan"), 0.0],
        "conf": float("nan"),
        "source": "pose_wrist",
    }
    m_ok = _build_hand_contact_mask(bad_hand, 120, 160)
    assert m_ok.shape == (120, 160) and bool(m_ok.any())  # fell back cleanly to valid bbox_norm!
    assert _prepare_sam2_rescue_hand(bad_hand, 3, 3, None, None) is None  # tiny 3x3 frame safely skipped!
    bad_pose = {
        "bbox_norm": [0.1, 0.1, 0.5, 0.8],
        "keypoints_xy": np.array([[float("nan"), float("inf")]] * 17, dtype=np.float32),
        "keypoints_conf": np.array([0.9] * 10, dtype=np.float32),  # mismatched shorter length!
    }
    assert is_candidate_person({"label": "unknown", "bbox_norm": [0.1, 0.1, 0.5, 0.8], "_mask": np.ones((120, 160), dtype=bool)}, [bad_pose]) is True

    # Caller `hand_boxes_by_frame` at frame 4 MUST trigger post-SAM2 multi-frame HOI on an object seeded at frame 0!
    h, w = 180, 240
    bg = np.full((h, w, 3), 40, dtype=np.uint8)
    tex = np.zeros((50, 50, 3), dtype=np.uint8)
    for r in range(50):
        for c in range(50):
            tex[r, c] = (230, 80, 30) if ((r // 7 + c // 7) % 2 == 0) else (40, 210, 240)
    frames, ts = [], []
    for i in range(6):
        f = bg.copy()
        f[60:110, 90:140] = tex
        frames.append(f)
        ts.append(round(i * 0.2, 3))
    res = track_entities_auto_reid(
        frames,
        ts,
        prompts=None,
        hand_boxes_by_frame={4: [[65 / w, 65 / h, 95 / w, 105 / h]]},
        seed_overrides_by_shot={
            0: [{"seed_frame_idx": 0, "label": "box", "conf": 0.9, "bbox_norm": [90 / w, 60 / h, 140 / w, 110 / h]}]
        },
        use_gpu=False,
    )
    assert res["entity_count"] == 1
    assert res["entities"][0]["hand_touched"] is True, f"Post-SAM2 caller-hand multi-frame HOI missed: {res['entities']}"
    assert res["entities"][0].get("hand_contact_source") == "caller_override"
    print("PASS test_nan_tiny_frame_and_post_sam2_caller_hand_resilience")


def test_pf_macro_reid_and_4shot_cotracker3_support_grid() -> None:
    def _dummy_app(label: str, *, is_person: bool, pf: bool = True) -> _TrackletAppearance:
        emb = np.zeros(16, dtype=np.float32)
        emb[0] = 1.0
        toks = np.tile(emb[None, :], (12, 1))
        h1 = np.zeros(16, dtype=np.float32)
        h1[2] = 1.0
        return _TrackletAppearance(
            shot_id=0,
            local_oid=1,
            label=label,
            conf=0.85,
            discovery_source="motion+yoloe",
            hand_touched=False,
            crops_rgb=[],
            hs_hist=h1,
            ab_hist=h1,
            l_hist=h1,
            split_ab_hist=h1,
            split_l_hist=h1,
            hog_hist=h1,
            chroma_ratio=0.5,
            mean_l_norm=0.5,
            mean_area_pct=8.0,
            sem_emb=emb,
            fg_sem_emb=emb,
            fg_patch_tokens=toks,
            open_vocab_pf=pf,
            is_person=is_person,
        )

    a_veh = _dummy_app("vehicle", is_person=False, pf=True)
    b_suv = _dummy_app("suv", is_person=False, pf=True)
    s_same, _, _ = _compute_appearance_similarity(a_veh, b_suv)
    assert s_same >= 0.90
    a_pers = _dummy_app("woman", is_person=True, pf=True)
    s_cross, _, _ = _compute_appearance_similarity(a_pers, b_suv)
    assert s_cross <= s_same - 0.22

    # 4-shot video (tests Shot 3 beyond old [:3] cap!) with textured moving patch in Shot 3
    h, w = 180, 240
    rng = np.random.default_rng(7)
    bgs = [rng.integers(20 + s * 25, 55 + s * 25, size=(h, w, 3), dtype=np.uint8) for s in range(4)]
    patch = np.zeros((36, 36, 3), dtype=np.uint8)
    for r in range(36):
        for c in range(36):
            patch[r, c] = (250, 90, 20) if ((r // 6 + c // 6) % 2 == 0) else (20, 40, 240)
    frames, ts = [], []
    for i in range(20):
        s_idx = i // 5
        f = bgs[s_idx].copy()
        if s_idx == 3:
            x0 = 40 + (i - 15) * 9
            f[70:106, x0 : x0 + 36] = patch
        frames.append(f)
        ts.append(round(i * 0.2, 3))

    res = track_points_cotracker3(
        frames,
        ts,
        query_points_norm=[
            (0, 0.5, 0.5),
            (5, 0.5, 0.5),
            (10, 0.5, 0.5),
            (15, (40 + 18) / w, (70 + 18) / h),
        ],
        cut_timestamps=[0.9, 1.9, 2.9],
        use_gpu=False,
    ).to_dict()
    assert res["track_count"] == 4
    assert res["dominant_direction"] == "right", f"Shot 3 query failed camera-compensated tracking: {res}"
    assert res["mean_compensated_disp_norm"] >= 0.10

    # Blank/noise frames MUST produce 0 false hands
    hands, poses, _ = detect_hands_and_poses([bgs[0].copy() for _ in range(4)], anchor_indices=[0, 2], use_gpu=False)
    assert hands == []
    assert sum(len(v) for v in poses.values()) == 0
    print("PASS test_pf_macro_reid_and_4shot_cotracker3_support_grid")


def test_swarm_round2_p0_p1_regressions() -> None:
    """Locks in every P0/P1 regression caught by the 4-agent Round-2 adversarial swarm audit on e5f4ccd."""
    import tempfile
    from l3.weights_fetch import main as weights_fetch_main

    h, w = 240, 320
    frames = [np.full((h, w, 3), 50, dtype=np.uint8) for _ in range(4)]

    # 1. RT2 P0-1: Rescued `hand_manipulated_object` held against a person's chest (>=78% inside person mask)
    #    MUST NEVER be absorbed and deleted by `_deduplicate_shot_propagated_tracks`!
    p_m = np.zeros((h, w), dtype=bool)
    p_m[20:220, 60:240] = True
    held_m = np.zeros((h, w), dtype=bool)
    held_m[90:140, 120:180] = True  # 100% contained inside person mask!
    prop_h = {
        "entities": [
            {"obj_id": 1, "label": "woman", "visible_frames": 4, "seed_conf": 0.90},
            {"obj_id": 2, "label": "hand_manipulated_object", "visible_frames": 4, "seed_conf": 0.85},
        ],
        "masks_by_frame": {fi: {1: p_m.copy(), 2: held_m.copy()} for fi in range(4)},
    }
    smap_h = {
        1: {"label": "woman", "is_person": True, "hand_touched": False, "discovery_source": "yoloe_generic"},
        2: {
            "label": "hand_manipulated_object",
            "is_person": False,
            "hand_touched": True,
            "hand_contact_source": "mediapipe_full",
            "discovery_source": "hand_contact_sam2",
        },
    }
    _deduplicate_shot_propagated_tracks(prop_h, smap_h)
    assert len(prop_h["entities"]) == 2, f"Rescued held object was wrongly absorbed into person: {prop_h['entities']}"

    # 2. RT3 P0-2: Border-anchored (>=2 borders, >=10% area) wall/ground slabs AND low-conf (<0.32) RAM++ labels
    #    MUST be rejected even for MediaPipe hands!
    wall_m = np.zeros((h, w), dtype=bool)
    wall_m[120:240, 140:320] = True  # bottom + right edges (b_sides=2), area=28% -> clamp to 15%
    wall_m = np.zeros((h, w), dtype=bool)
    wall_m[160:240, 140:320] = True  # 80x180 = 14400 px = 18.75%, b_sides=2 (bottom+right)
    low_m = np.zeros((h, w), dtype=bool)
    low_m[140:180, 150:200] = True
    mp_hand = [
        {
            "seed_frame_idx": 1,
            "label": "hand",
            "source": "mediapipe_wrist_crop",
            "conf": 0.90,
            "bbox_norm": [155 / w, 155 / h, 185 / w, 185 / h],
            "bbox_px": [155.0, 155.0, 185.0, 185.0],
        }
    ]
    out_slab = annotate_hand_object_interactions(
        frames,
        [
            {
                "seed_frame_idx": 1,
                "label": "caribbean",
                "conf": 0.85,
                "bbox_norm": [140 / w, 160 / h, 1.0, 1.0],
                "border_sides": 2,
                "_mask": wall_m,
                "discovery_source": "motion+yoloe",
            },
            {
                "seed_frame_idx": 1,
                "label": "blessing",
                "conf": 0.197,
                "bbox_norm": [150 / w, 140 / h, 200 / w, 180 / h],
                "border_sides": 0,
                "_mask": low_m,
                "discovery_source": "yoloe_generic",
            },
        ],
        mp_hand,
        use_gpu=False,
    )
    assert all(not c.get("hand_touched") for c in out_slab), f"Wall slab / low-conf hallucination got HOI: {out_slab}"

    # 3. RT3 P0-3: Coarse `pose_wrist` on large (>12% / >=50% span) object:
    #    - 1 single passing wrist -> REJECTED (rollerblade bench)
    #    - 2 wrists gripping (handlebars) with conf>=0.55 -> ACCEPTED (motocross-jump motorcycle!)
    bike_m = np.zeros((h, w), dtype=bool)
    bike_m[40:180, 100:200] = True  # 18.2% area (>12%, <=28%), bh=0.58 (>=0.50), interior (b_sides=0)
    pw_one = [
        {
            "seed_frame_idx": 1,
            "label": "hand",
            "source": "pose_wrist",
            "conf": 0.85,
            "pose_conf": 0.90,
            "bbox_norm": [110 / w, 60 / h, 140 / w, 90 / h],
            "bbox_px": [110.0, 60.0, 140.0, 90.0],
        }
    ]
    pw_two = pw_one + [
        {
            "seed_frame_idx": 1,
            "label": "hand",
            "source": "pose_wrist",
            "conf": 0.82,
            "pose_conf": 0.90,
            "bbox_norm": [160 / w, 60 / h, 190 / w, 90 / h],
            "bbox_px": [160.0, 60.0, 190.0, 90.0],
        }
    ]
    cand_bike_1 = [{"seed_frame_idx": 1, "label": "motorcycle", "conf": 0.70, "bbox_norm": [100 / w, 40 / h, 200 / w, 180 / h], "border_sides": 0, "_mask": bike_m, "discovery_source": "yoloe_generic"}]
    cand_bike_2 = [{"seed_frame_idx": 1, "label": "motorcycle", "conf": 0.70, "bbox_norm": [100 / w, 40 / h, 200 / w, 180 / h], "border_sides": 0, "_mask": bike_m, "discovery_source": "yoloe_generic"}]
    assert annotate_hand_object_interactions(frames, cand_bike_1, pw_one, use_gpu=False)[0].get("hand_touched") is not True
    assert annotate_hand_object_interactions(frames, cand_bike_2, pw_two, use_gpu=False)[0].get("hand_touched") is True

    # 4. RT2 P1-6: Compound person nouns vs non-human modifiers + Python list `keypoints_xy` safety
    assert is_candidate_person({"label": "hockey player"}, None) is True
    assert is_candidate_person({"label": "ballet-dancer"}, None) is True
    assert is_candidate_person({"label": "toy soldier"}, None) is False
    assert is_candidate_person({"label": "snow man"}, None) is False
    list_pose = {
        "bbox_norm": [0.2, 0.1, 0.7, 0.9],
        "keypoints_xy": [[140.0, 80.0], [145.0, 90.0], [150.0, 100.0], [155.0, 110.0], [160.0, 120.0], [165.0, 130.0]],
        "keypoints_conf": [0.9] * 6,
    }
    assert is_candidate_person({"label": "unknown", "bbox_norm": [0.2, 0.1, 0.7, 0.9], "_mask": p_m}, [list_pose], frame_hw=(h, w)) is True

    # 5. RT1 P0-2: Cross-shot user-query visibility isolation (static Shot 0 query MUST NOT leak into Shot 1 moving patch!)
    rng = np.random.default_rng(11)
    bg0 = rng.integers(30, 70, size=(120, 160, 3), dtype=np.uint8)
    patch = np.zeros((28, 28, 3), dtype=np.uint8)
    for r in range(28):
        for c in range(28):
            patch[r, c] = (240, 220, 30) if ((r // 5 + c // 5) % 2 == 0) else (30, 50, 230)
    f_iso, ts_iso = [], []
    for i in range(10):
        fr = bg0.copy()
        x0 = 40 if i < 5 else (40 + (i - 5) * 14)  # 100% static in Shot 0 (f0..f4), moves RIGHT in Shot 1 (f5..f9)!
        fr[46:74, x0 : x0 + 28] = patch
        f_iso.append(fr)
        ts_iso.append(round(i * 0.2, 3))
    res_iso = track_points_cotracker3(
        f_iso,
        ts_iso,
        query_points_norm=[(0, (40 + 14) / 160, (46 + 14) / 120)],
        cut_timestamps=[0.9],
        use_gpu=False,
    ).to_dict()
    assert res_iso["active_track_count"] == 0 and res_iso["mean_compensated_disp_norm"] < 0.02, (
        f"Shot 0 static query leaked across cut into Shot 1: {res_iso}"
    )

    # 6. RT2 P2-5: Early empty return includes v2.4 backend & telemetry keys
    empty_r = track_entities_auto_reid([], [], use_gpu=False)
    assert empty_r["detector_backend"] == "none" and empty_r["hoi_backend"] == "none"
    assert "stage_vram_telemetry" in empty_r["detection_meta"]

    # 7. RT4 P1-4: `weights_fetch --check` does NOT download anything and exits 1 with `--strict` on empty dir
    with tempfile.TemporaryDirectory() as td:
        rc_non_strict = weights_fetch_main(["--check", "--weights-dir", td])
        rc_strict = weights_fetch_main(["--check", "--strict", "--weights-dir", td])
        assert rc_non_strict == 0 and rc_strict == 1
        assert list(Path(td).iterdir()) == [], "weights_fetch --check must NEVER create or download files!"

    # 8. RT3 P2-2: `"shop window"` and `"face close-up"` filtered by updated `_PF_SCENE_HEAD_NOUNS`
    assert _is_pf_scene_or_verb_label("shop window") is True
    assert _is_pf_scene_or_verb_label("face close-up") is True
    assert _is_pf_scene_or_verb_label("aqueduct") is True

    # 9. Scene-parallax moving_object guard via `scene_masks_by_frame` + uniform-grid CoTracker3 cross-cut isolation
    sc_mask = np.zeros((h, w), dtype=bool)
    sc_mask[100:220, 120:260] = True
    mo_box = {
        "seed_frame_idx": 1,
        "label": "moving_object",
        "conf": 0.90,
        "bbox_norm": [130 / w, 120 / h, 240 / w, 200 / h],
        "area_norm": 0.09,
        "motion_frames": 3,
        "discovery_source": "motion_salient",
    }
    out_sc = annotate_hand_object_interactions(
        frames, [mo_box], mp_hand, use_gpu=False, scene_masks_by_frame={1: sc_mask}
    )
    assert out_sc[0].get("hand_touched") is not True, "Scene-parallax moving_object overlapping scene mask must NOT get HOI!"

    res_ugrid = track_points_cotracker3(
        f_iso, ts_iso, grid_size=6, query_points_norm=None, cut_timestamps=[0.9], use_gpu=False
    ).to_dict()
    assert res_ugrid["track_count"] >= 8

    # 10. Cycle-1: Per-hand 2D occlusion disambiguation (dynamic foreground object beats static wall behind same hand!)
    dyn_m = np.zeros((h, w), dtype=bool)
    dyn_m[120:200, 140:220] = True
    wall_cab_m = np.zeros((h, w), dtype=bool)
    wall_cab_m[110:168, 120:170] = True  # grazed on upper-left edge by same hand at [155..185, 155..185]
    out_comp = annotate_hand_object_interactions(
        frames,
        [
            {
                "seed_frame_idx": 1,
                "label": "bicycle",
                "conf": 0.80,
                "bbox_norm": [140 / w, 120 / h, 220 / w, 200 / h],
                "border_sides": 0,
                "_mask": dyn_m,
                "motion_px": 5.0,
                "discovery_source": "motion+yoloe",
            },
            {
                "seed_frame_idx": 1,
                "label": "cabinet",
                "conf": 0.65,
                "bbox_norm": [120 / w, 110 / h, 170 / w, 168 / h],
                "border_sides": 0,
                "_mask": wall_cab_m,
                "motion_px": 0.0,
                "discovery_source": "yoloe_generic",
            },
        ],
        mp_hand,
        use_gpu=False,
    )
    assert out_comp[0].get("hand_touched") is True and out_comp[1].get("hand_touched") is not True, (
        f"Static background cabinet behind moving bicycle must lose per-hand competition: {out_comp}"
    )

    # 11. Cycle-1: Generic `moving_object` rider torso subpart inside pose box with >=4 keypoints -> `is_person=True`
    torso_m = np.zeros((h, w), dtype=bool)
    torso_m[40:120, 100:190] = True  # smaller than 0.45 * full pose box, yet 5 keypoints sit inside!
    torso_pose = {
        "bbox_norm": [80 / w, 20 / h, 220 / w, 230 / h],
        "keypoints_xy": [[140.0, 55.0], [125.0, 70.0], [160.0, 70.0], [120.0, 95.0], [165.0, 95.0], [130.0, 190.0]],
        "keypoints_conf": [0.95] * 6,
    }
    assert is_candidate_person(
        {"label": "moving_object", "bbox_norm": [100 / w, 40 / h, 190 / w, 120 / h], "_mask": torso_m},
        [torso_pose],
        frame_hw=(h, w),
    ) is True

    # 12. Cycle-1: Open-world synonym duplicate tracks (`bungee` vs `air line`) merge when `open_vocab_pf=True`
    m_line_a = np.zeros((60, 80), dtype=bool)
    m_line_a[10:40, 10:40] = True
    m_line_b = np.zeros((60, 80), dtype=bool)
    m_line_b[12:40, 12:38] = True  # IoU ~ 0.81 / containment ~ 1.0 under different open-vocab synonyms
    prop_syn = {
        "entities": [
            {"obj_id": 1, "label": "bungee", "visible_frames": 4, "seed_conf": 0.82},
            {"obj_id": 2, "label": "air line", "visible_frames": 4, "seed_conf": 0.78},
        ],
        "entity_count": 2,
        "masks_by_frame": {fi_s: {1: m_line_a.copy(), 2: m_line_b.copy()} for fi_s in range(4)},
    }
    smap_syn = {
        1: {"label": "bungee", "conf": 0.82, "open_vocab_pf": True, "is_person": False, "hand_touched": True},
        2: {"label": "air line", "conf": 0.78, "open_vocab_pf": True, "is_person": False, "hand_touched": True},
    }
    _deduplicate_shot_propagated_tracks(prop_syn, smap_syn)
    assert len(prop_syn["entities"]) == 1, f"Expected synonym open-vocab duplicates to merge: {prop_syn['entities']}"
    print("PASS test_swarm_round2_p0_p1_regressions")


if __name__ == "__main__":
    test_pf_scene_head_noun_filter_no_collateral_deletion()
    test_wear_anatomy_and_pose_person_keypoint_bounds()
    test_pixel_mask_hoi_breakdance_subpart_and_tiny_held_object()
    test_nan_tiny_frame_and_post_sam2_caller_hand_resilience()
    test_pf_macro_reid_and_4shot_cotracker3_support_grid()
    test_swarm_round2_p0_p1_regressions()
    print("ALL_L3_V24_OPEN_WORLD_HOI_TESTS_PASSED")
