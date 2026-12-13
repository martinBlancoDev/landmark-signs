"""Tests for landmark_signs.mp_extract: hand assignment, resampling and the contract output format.

Synthetic inputs only, except the tests marked `data` (need a real video under C:/data and the .task models).
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from landmark_signs import mp_extract as mpx

# ------------------------------------------------------------------------------------------------- helpers (no model)
POSE_LW = np.array([0.65, 0.60])  # signer's left wrist (pose 15) appears on the image right (non-mirrored video)
POSE_RW = np.array([0.35, 0.60])  # signer's right wrist (pose 16) appears on the image left
POSE_WRISTS = np.stack([POSE_LW, POSE_RW])


def _lm(x, y, z=0.0, visibility=None):
    return SimpleNamespace(x=x, y=y, z=z, visibility=visibility)


def _hand_landmarks(wx, wy, spread=0.05):
    """21 landmarks of a fake hand whose wrist (landmark 0) is at (wx, wy)."""
    pts = [_lm(wx, wy)]
    for i in range(1, 21):
        a = 2 * np.pi * i / 20
        pts.append(_lm(wx + spread * np.cos(a), wy - spread * (1 + np.sin(a)), 0.01 * i))
    return pts


def _pose_result(lw=POSE_LW, rw=POSE_RW):
    pts = [_lm(0.5, 0.3, -0.1, 0.99) for _ in range(33)]
    pts[15] = _lm(*lw, -0.2, 0.9)
    pts[16] = _lm(*rw, -0.2, 0.8)
    return SimpleNamespace(pose_landmarks=[pts])


def _hand_result(hands):
    """hands: list of (wrist_x, wrist_y, label, score)."""
    return SimpleNamespace(
        hand_landmarks=[_hand_landmarks(x, y) for x, y, _, _ in hands],
        handedness=[[SimpleNamespace(category_name=lab, score=s)] for _, _, lab, s in hands],
    )


# ---------------------------------------------------------------------------------------------------- assign_hands
def test_two_hands_assigned_to_nearest_pose_wrists():
    hands = np.array([[0.36, 0.58], [0.66, 0.62]])  # hand 0 near right wrist, hand 1 near left wrist
    mapping, method = mpx.assign_hands(hands, ["Left", "Left"], [0.9, 0.9], POSE_WRISTS)
    assert method == "pose"
    assert mapping == {"right": 0, "left": 1}  # labels ignored when the pose is available


def test_crossed_hands_follow_pose_not_image_side():
    lw, rw = np.array([0.40, 0.5]), np.array([0.60, 0.5])  # arms crossed: left wrist now on image left
    hands = np.array([[0.41, 0.5], [0.59, 0.5]])
    mapping, _ = mpx.assign_hands(hands, ["Right", "Left"], [0.9, 0.9], np.stack([lw, rw]))
    assert mapping == {"left": 0, "right": 1}


def test_two_hands_never_share_a_side():
    # both hands are closer to the left wrist; optimal one-to-one assignment must still split them
    hands = np.array([[0.62, 0.60], [0.55, 0.60]])
    mapping, _ = mpx.assign_hands(hands, ["Left", "Left"], [0.9, 0.9], POSE_WRISTS)
    assert sorted(mapping) == ["left", "right"]
    assert mapping["left"] == 0 and mapping["right"] == 1  # 0.03 + 0.20 < 0.10 + 0.27


def test_single_hand_goes_to_nearest_wrist():
    mapping, method = mpx.assign_hands(np.array([[0.30, 0.65]]), ["Left"], [0.9], POSE_WRISTS)
    assert (mapping, method) == ({"right": 0}, "pose")


def test_distance_is_aspect_corrected():
    # normalized units say the left wrist is nearer (0.10 < 0.15), pixels on 1920x1080 say the right one (162 < 192)
    hand = np.array([[0.5, 0.5]])
    wrists = np.array([[0.6, 0.5], [0.5, 0.65]])
    assert mpx.assign_hands(hand, ["x"], [1.0], wrists, image_wh=(1.0, 1.0))[0] == {"left": 0}
    assert mpx.assign_hands(hand, ["x"], [1.0], wrists, image_wh=(1920, 1080))[0] == {"right": 0}


def test_no_hands():
    assert mpx.assign_hands(np.zeros((0, 2)), [], [], POSE_WRISTS) == ({}, "none")


def test_more_than_two_hands_rejected():
    with pytest.raises(ValueError):
        mpx.assign_hands(np.zeros((3, 2)), ["Left"] * 3, [1.0] * 3, POSE_WRISTS)


@pytest.mark.parametrize("conv,expected", [("as_is", {"left": 0, "right": 1}), ("mirrored", {"right": 0, "left": 1})])
def test_fallback_to_handedness_label_without_pose(conv, expected):
    hands = np.array([[0.7, 0.5], [0.3, 0.5]])
    mapping, method = mpx.assign_hands(hands, ["Left", "Right"], [0.9, 0.8], None, label_convention=conv)
    assert method == "handedness"
    assert mapping == expected


def test_fallback_label_collision_keeps_higher_score():
    mapping, _ = mpx.assign_hands(np.array([[0.7, 0.5], [0.3, 0.5]]), ["Left", "Left"], [0.6, 0.95], None)
    assert mapping == {"left": 1, "right": 0}


def test_label_side_conventions():
    assert mpx.label_side("Left") == "left" and mpx.label_side("Right") == "right"
    assert mpx.label_side("Left", "mirrored") == "right" and mpx.label_side("Right", "mirrored") == "left"
    with pytest.raises(ValueError):
        mpx.label_side("Left", "selfie")


# ---------------------------------------------------------------------------------------------------- dedupe_hands
def test_dedupe_drops_near_identical_hand_keeps_higher_score():
    a = np.array([[p.x, p.y, p.z] for p in _hand_landmarks(0.4, 0.5)])
    b = a + 0.002
    assert mpx.dedupe_hands(np.stack([a, b]), [0.7, 0.9]) == [1]


def test_dedupe_keeps_distinct_hands():
    a = np.array([[p.x, p.y, p.z] for p in _hand_landmarks(0.3, 0.5)])
    b = np.array([[p.x, p.y, p.z] for p in _hand_landmarks(0.7, 0.5)])
    assert mpx.dedupe_hands(np.stack([a, b]), [0.7, 0.9]) == [0, 1]


# ---------------------------------------------------------------------------------------------- frame_from_results
def test_frame_from_results_assigns_and_fills_arrays():
    hr = _hand_result([(0.36, 0.60, "Right", 0.97), (0.64, 0.61, "Left", 0.95)])
    fr = mpx.frame_from_results(_pose_result(), hr, (960, 540))
    assert fr["pose_ok"] and fr["left_ok"] and fr["right_ok"] and fr["assign"] == "pose" and fr["n_hands"] == 2
    assert fr["pose"].shape == (33, 4) and fr["pose"].dtype == np.float32
    assert fr["left"].shape == (21, 3) and fr["right"].shape == (21, 3)
    np.testing.assert_allclose(fr["right"][0, :2], [0.36, 0.60], atol=1e-6)
    np.testing.assert_allclose(fr["left"][0, :2], [0.64, 0.61], atol=1e-6)
    np.testing.assert_allclose(fr["pose"][15], [0.65, 0.60, -0.2, 0.9], atol=1e-6)
    assert (fr["label_agree"], fr["label_n"]) == (2, 2)


def test_frame_from_results_without_pose_uses_labels():
    fr = mpx.frame_from_results(SimpleNamespace(pose_landmarks=[]), _hand_result([(0.36, 0.6, "Right", 0.9)]),
                                (960, 540))
    assert not fr["pose_ok"] and fr["right_ok"] and not fr["left_ok"] and fr["assign"] == "handedness"
    assert not fr["pose"].any()


def test_frame_from_results_nothing_detected():
    fr = mpx.frame_from_results(SimpleNamespace(pose_landmarks=[]),
                                SimpleNamespace(hand_landmarks=[], handedness=[]), (960, 540))
    assert not (fr["pose_ok"] or fr["left_ok"] or fr["right_ok"]) and fr["assign"] == "none"


def test_pose_visibility_defaults_to_one_when_missing():
    pr = _pose_result()
    pr.pose_landmarks[0][0] = _lm(0.5, 0.2, 0.0, None)
    fr = mpx.frame_from_results(pr, None, (100, 100))
    assert fr["pose"][0, 3] == 1.0


# --------------------------------------------------------------------------------------------- resampling + format
@pytest.mark.parametrize("src,tgt,n,expected_len", [(60, 25, 120, 50), (59.94, 25, 600, 251), (25, 25, 125, 125),
                                                    (30, 25, 300, 250), (15, 25, 45, 45)])
def test_select_frame_indices(src, tgt, n, expected_len):
    idx = mpx.select_frame_indices(n, src, tgt)
    assert len(idx) == expected_len
    assert idx[0] == 0 and np.all(np.diff(idx) >= 1) and idx[-1] < n
    if src > tgt:  # every kept frame is the nearest source frame to its target timestamp
        k = np.arange(len(idx))
        assert np.all(np.abs(idx / src - k / tgt) <= 0.5 / src + 1e-9)


def test_select_60_to_25_spacing():
    d = np.diff(mpx.select_frame_indices(600, 60, 25))
    assert set(d.tolist()) <= {2, 3} and abs(d.mean() - 2.4) < 0.01


def _fake_frames(t, missing_left=()):
    frames = []
    for i in range(t):
        fr = mpx.empty_frame()
        fr.update(pose=np.full((33, 4), 0.5, np.float32), pose_ok=True, right=np.full((21, 3), 0.25, np.float32),
                  right_ok=True)
        if i not in missing_left:
            fr.update(left=np.full((21, 3), 0.75, np.float32), left_ok=True)
        frames.append(fr)
    return frames


def test_stack_frames_contract_shapes_and_dtypes():
    out = mpx.stack_frames(_fake_frames(7, missing_left=(2, 5)))
    assert out["pose"].shape == (7, 33, 4) and out["left"].shape == (7, 21, 3) and out["right"].shape == (7, 21, 3)
    assert out["face"].shape == (7, 0, 3)
    for k in ("pose", "left", "right", "face"):
        assert out[k].dtype == np.float32
    for k in ("pose_mask", "left_mask", "right_mask", "face_mask"):
        assert out[k].dtype == bool and out[k].shape == (7,)
    assert out["left_mask"].tolist() == [True, True, False, True, True, False, True]
    assert not out["left"][[2, 5]].any()  # missing -> zeros, never NaN
    assert not out["face_mask"].any()


def test_stack_frames_empty_video():
    out = mpx.stack_frames([])
    assert out["pose"].shape == (0, 33, 4) and out["face"].shape == (0, 0, 3)


def test_save_and_load_roundtrip(tmp_path: Path):
    res = mpx.stack_frames(_fake_frames(4, missing_left=(1,)))
    meta = {"dataset": "LSA64", "task": "LSA64", "signer": 1, "label": 1, "label_idx": 0, "repetition": 1,
            "camera": 0, "fps": 25.0, "image_wh": [1920, 1080], "source": "mediapipe-tasks-x", "n_frames": 4}
    res["meta"] = json.dumps(meta)
    out = mpx.save_npz(res, tmp_path / "sub" / "LSA64_S01_001_r1.npz")
    assert out.exists() and not list(out.parent.glob("*.part"))
    with np.load(out, allow_pickle=False) as z:
        assert set(z.files) == set(mpx.CONTRACT_KEYS)
        assert z["meta"].shape == () and z["meta"].dtype.kind == "U"
        assert z["pose"].dtype == np.float32 and z["left_mask"].dtype == bool
    back = mpx.load_npz(out)
    assert back["meta"] == meta
    np.testing.assert_array_equal(back["left_mask"], res["left_mask"])


def test_detection_rates():
    res = mpx.stack_frames(_fake_frames(4, missing_left=(1,)))
    r = mpx.detection_rates(res)
    assert r == {"pose": 1.0, "left": 0.75, "right": 1.0, "both": 0.75, "any_hand": 1.0}


def test_to_model_input_rgb_and_gray():
    bgr = np.zeros((4, 6, 3), np.uint8)
    bgr[..., 0], bgr[..., 1], bgr[..., 2] = 10, 200, 30  # B, G, R
    rgb = mpx.to_model_input(bgr, "rgb")
    assert rgb.shape == (4, 6, 3) and rgb.dtype == np.uint8 and rgb.flags["C_CONTIGUOUS"]
    assert rgb[0, 0].tolist() == [30, 200, 10]
    gray = mpx.to_model_input(bgr, "gray")
    assert gray.shape == (4, 6, 3) and (gray[..., 0] == gray[..., 1]).all() and (gray[..., 1] == gray[..., 2]).all()
    with pytest.raises(ValueError):
        mpx.to_model_input(bgr, "hsv")


def test_ensure_models_rejects_unknown_variant(tmp_path):
    with pytest.raises(ValueError):
        mpx.ensure_models("medium", tmp_path)


# ----------------------------------------------------------------------------------------------------- real data
LSU_VIDEO = Path("C:/data/LSU-DS/LSU-DS_T2/S01/sign_01/rep1/mp4/T2_S01_sign01_r1_cam0.mp4")
LSA64_VIDEO = Path("C:/data/LSA64/raw/all_cut/001_001_001.mp4")


@pytest.mark.data
@pytest.mark.parametrize("video", [LSA64_VIDEO, LSU_VIDEO], ids=["lsa64", "lsu"])
def test_extract_real_video(video: Path, tmp_path: Path):
    if not video.exists():
        pytest.skip(f"{video} not available")
    res = mpx.extract_video(video, target_fps=25.0, max_width=960, cpu_num_threads=2, meta={"dataset": "test"})
    meta = json.loads(res["meta"])
    t = meta["n_frames"]
    assert t > 10 and res["pose"].shape == (t, 33, 4) and res["left"].shape == (t, 21, 3)
    assert res["face"].shape == (t, 0, 3) and meta["fps"] == 25.0
    assert meta["source"] == mpx.source_tag() and meta["extractor"]["proc_wh"][0] <= 960
    assert res["pose_mask"].mean() > 0.9 and (res["left_mask"] | res["right_mask"]).mean() > 0.5
    assert np.isfinite(res["pose"]).all() and not res["left"][~res["left_mask"]].any()
    mpx.save_npz(res, tmp_path / "x.npz")
