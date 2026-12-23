"""Unit tests for v2.4: 4,585-Class Open-World PF Discovery, Dual-Regime Real-Video HOI & Dynamic Polish."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "server"))

from l3.auto_reid import (  # noqa: E402
    _TrackletAppearance,
    _compute_appearance_similarity,
    annotate_hand_object_interactions,
    discover_shot_entities,
)
from l3.entity_tracker import _is_pf_scene_or_verb_label, detect_entities_yoloe_pf  # noqa: E402
from l3.flow_tracker import track_points_cotracker3  # noqa: E402
from l3.hoi_detector import (  # noqa: E402
    _build_hand_contact_mask,
    detect_hands_and_poses,
    is_candidate_person,
    is_candidate_wear_or_anatomy,
)


def test_pf_scene_head_noun_filter_and_offline_fallback() -> None:
    # Background scenes, compound terrain/architecture phrases, and abstract verbs MUST be filtered
    for bg_lbl in (
        "sky",
        "desert road",
        "asphalt road",
        "mountain landscape",
        "rodeo arena",
        "hill station",
        "office cubicle",
        "pine grove",
        "seawall",
        "television studio",
        "airport runway",
        "remove",
        "caribbean",
        "fern",
    ):
        assert _is_pf_scene_or_verb_label(bg_lbl) is True, f"Should filter scene/verb tag: {bg_lbl}"

    # Real foreground open-world objects (including compound names) MUST NEVER be filtered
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
        "airplane",
        "cabin car",
        "hoverboard",
    ):
        assert _is_pf_scene_or_verb_label(fg_lbl) is False, f"Falsely filtered foreground object: {fg_lbl}"

    # When `-pf.pt` weights are missing, detect_entities_yoloe_pf returns cleanly with yoloe_pf_unavailable
    dummy_frames = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(4)]
    with mock.patch("l3.entity_tracker._find_yoloe_pf_weights", return_value=None):
        dets, meta = detect_entities_yoloe_pf(dummy_frames, use_gpu=False)
        assert dets == []
        assert meta["backend"] == "yoloe_pf_unavailable"
    print("PASS test_pf_scene_head_noun_filter_and_offline_fallback")


def test_wear_anatomy_head_nouns_and_pose_person_bounds() -> None:
    # Worn apparel & body anatomy (single & compound RAM++ phrases) MUST be rejected as HOI held targets
    for wear_lbl in (
        "lace dress",
        "denim jacket",
        "leather boot",
        "baseball cap",
        "paisley bandanna",
        "floral shirt",
        "lipstick",
        "hairstyle",
        "armband",
        "sunglasses",
        "pain",
    ):
        assert is_candidate_wear_or_anatomy({"label": wear_lbl}) is True, f"Missed wear/anatomy: {wear_lbl}"

    for obj_lbl in ("kitten", "cardboard box", "baby carriage", "hockey stick", "tennis racket", "camera", "bicycle"):
        assert is_candidate_wear_or_anatomy({"label": obj_lbl}) is False, f"Falsely flagged object as wear: {obj_lbl}"

    # 1. Person alias labels -> True even without pose
    assert is_candidate_person({"label": "folk rock artist", "bbox_norm": [0.1, 0.1, 0.5, 0.9]}, None) is True
    assert is_candidate_person({"label": "duchess", "bbox_norm": [0.1, 0.1, 0.5, 0.9]}, None) is True

    # 2. Geometric pose-aligned mask (unlisted RAM++ role like "performer") -> True
    h, w = 240, 320
    person_mask = np.zeros((h, w), dtype=bool)
    person_mask[40:200, 100:180] = True
    kpts_xy = np.array([[140, 60 + i * 10] for i in range(17)], dtype=np.float32)
    kpts_cf = np.full((17,), 0.85, dtype=np.float32)
    pose_d = {
        "bbox_norm": [100 / w, 40 / h, 180 / w, 200 / h],
        "keypoints_xy": kpts_xy,
        "keypoints_conf": kpts_cf,
    }
    assert (
        is_candidate_person(
            {"label": "stage performer", "bbox_norm": [98 / w, 38 / h, 182 / w, 202 / h], "_mask": person_mask},
            [pose_d],
        )
        is True
    )

    # 3. CRITICAL REGRESSION GUARD: Giant enclosing SUV containing a driver's 6+ keypoints MUST NOT be `is_person=True`!
    suv_mask = np.zeros((h, w), dtype=bool)
    suv_mask[20:220, 20:300] = True  # giant SUV bbox (area ~0.73) enclosing small driver pose (area ~0.16)!
    driver_kpts = np.array([[140, 70 + i * 5] for i in range(17)], dtype=np.float32)
    driver_pose = {
        "bbox_norm": [110 / w, 60 / h, 170 / w, 150 / h],
        "keypoints_xy": driver_kpts,
        "keypoints_conf": kpts_cf,
    }
    assert (
        is_candidate_person(
            {"label": "suv", "bbox_norm": [20 / w, 20 / h, 300 / w, 220 / h], "_mask": suv_mask},
            [driver_pose],
        )
        is False
    ), "Giant SUV enclosing a small driver MUST NOT be misclassified as is_person=True!"
    print("PASS test_wear_anatomy_head_nouns_and_pose_person_bounds")


def test_pixel_mask_hoi_inside_person_bbox_and_hand_self_rejection() -> None:
    """Verifies pixel-mask HOI catches a held object 100% INSIDE a person bbox while rejecting the hand itself & person."""
    h, w = 240, 320
    frames = [np.full((h, w, 3), 60, dtype=np.uint8) for _ in range(4)]

    # Person spans [60..260, 20..230]; held object spans [120..190, 90..150] (100% inside person bbox!)
    person_mask = np.zeros((h, w), dtype=bool)
    person_mask[20:230, 60:260] = True
    person_mask[90:150, 120:190] = False  # held object occludes person torso

    obj_mask = np.zeros((h, w), dtype=bool)
    obj_mask[90:150, 120:190] = True

    # Hand immediately gripping bottom-left edge of held object: [100..130, 110..145]
    hand_self_mask = np.zeros((h, w), dtype=bool)
    hand_self_mask[110:145, 100:130] = True

    cands = [
        {
            "seed_frame_idx": 1,
            "label": "folk rock artist",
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
            "label": "claw",  # bogus RAM++ synonym sitting directly on the hand itself!
            "is_person": False,
            "conf": 0.65,
            "bbox_norm": [100 / w, 110 / h, 130 / w, 145 / h],
            "_mask": hand_self_mask,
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
    assert by_lbl["kitten"].get("hand_touched") is True, f"Held kitten inside person bbox missed HOI tag: {out}"
    assert by_lbl["folk rock artist"].get("hand_touched") is not True, "Person must NEVER be tagged hand_touched!"
    assert "claw" not in by_lbl, f"Hand-self mask should be relabeled as 'hand', not kept as 'claw': {out}"
    assert by_lbl["hand"].get("hand_touched") is not True

    # Giant >28% wall/shelf backdrop mask touching a hand MUST NOT be tagged as a held object!
    wall_mask = np.zeros((h, w), dtype=bool)
    wall_mask[10:230, 10:220] = True  # ~60% of frame!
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
            }
        ],
        hand_dets,
        use_gpu=False,
    )
    assert out_wall[0].get("hand_touched") is not True, "Giant >28% backdrop slab must NEVER be tagged hand_touched!"
    print("PASS test_pixel_mask_hoi_inside_person_bbox_and_hand_self_rejection")


def test_pf_macro_reid_label_safety_and_pose_turn() -> None:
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

    # 1. Fine-grained 4,585-class PF synonyms (e.g. "vehicle" vs "suv", "swan" vs "goose") MUST NOT take -0.25 penalty
    a_veh = _dummy_app("vehicle", is_person=False, pf=True)
    b_suv = _dummy_app("suv", is_person=False, pf=True)
    s_same, _, _ = _compute_appearance_similarity(a_veh, b_suv)
    assert s_same >= 0.90, f"PF fine-grained synonym unfairly penalized: {s_same}"

    # 2. Macro person vs non-person MUST take -0.25 penalty even if embeddings are identical!
    a_pers = _dummy_app("folk rock artist", is_person=True, pf=True)
    s_cross, _, _ = _compute_appearance_similarity(a_pers, b_suv)
    assert s_cross <= s_same - 0.22, f"Macro person-vs-non-person gate failed: cross={s_cross} vs same={s_same}"
    print("PASS test_pf_macro_reid_label_safety_and_pose_turn")


def test_cotracker3_per_shot_support_grid_and_blank_hand_gate() -> None:
    # Synthetic 2-shot video with a hard cut between frame 4 and frame 5:
    # Shot 0 is dark blue; Shot 1 is textured green with a bright orange moving square!
    h, w = 180, 240
    rng = np.random.default_rng(7)
    bg0 = rng.integers(15, 45, size=(h, w, 3), dtype=np.uint8)
    bg1 = rng.integers(60, 120, size=(h, w, 3), dtype=np.uint8)
    patch = np.zeros((36, 36, 3), dtype=np.uint8)
    for r in range(36):
        for c in range(36):
            patch[r, c] = (250, 90, 20) if ((r // 6 + c // 6) % 2 == 0) else (20, 40, 240)
    frames, ts = [], []
    for i in range(10):
        f = (bg0 if i < 5 else bg1).copy()
        if i >= 5:
            x0 = 40 + (i - 5) * 9
            f[70:106, x0 : x0 + 36] = patch
        frames.append(f)
        ts.append(round(i * 0.2, 3))

    res = track_points_cotracker3(
        frames,
        ts,
        query_points_norm=[(5, (40 + 18) / w, (70 + 18) / h)],
        cut_timestamps=[0.9],
        use_gpu=False,
    ).to_dict()
    assert res["track_count"] == 1
    assert res["dominant_direction"] == "right", f"Expected rightward motion in Shot 1: {res}"
    assert res["mean_compensated_disp_norm"] >= 0.10, f"Expected strong compensated displacement in Shot 1: {res}"

    # Blank/synthetic texture frames MUST produce 0 false hands from detect_hands_and_poses (CPU/offline safe)
    blank_frames = [bg0.copy() for _ in range(4)]
    hands, poses, meta = detect_hands_and_poses(blank_frames, anchor_indices=[0, 2], use_gpu=False)
    assert hands == [], f"Blank/noise frames hallucinated hands: {hands}"
    assert sum(len(v) for v in poses.values()) == 0
    print("PASS test_cotracker3_per_shot_support_grid_and_blank_hand_gate")


if __name__ == "__main__":
    test_pf_scene_head_noun_filter_and_offline_fallback()
    test_wear_anatomy_head_nouns_and_pose_person_bounds()
    test_pixel_mask_hoi_inside_person_bbox_and_hand_self_rejection()
    test_pf_macro_reid_label_safety_and_pose_turn()
    test_cotracker3_per_shot_support_grid_and_blank_hand_gate()
    print("ALL_L3_V24_OPEN_WORLD_HOI_TESTS_PASSED")
