import numpy as np
from conftest import contract_seq

from landmark_signs.augment import (
    AugmentConfig,
    augment_sequence,
    degrade,
    dropout_mask,
    drop_fps,
    hand_dropout_frames,
    jitter,
    landmark_dropout,
    mirror,
    rotate,
    scale_xy,
    temporal_speed,
)
from landmark_signs.features import FeatureConfig, compute_features

KEYS = ("pose", "left", "right", "face")


def assert_missing_zero(seq):
    for p in KEYS:
        if seq[p].shape[1]:
            assert np.all(seq[p][~seq[f"{p}_mask"]] == 0)


def test_rotation_removed_by_alignment_and_scale_by_normalization():
    seq = contract_seq(2, 1, p_miss=0.05)
    on = FeatureConfig(align_rotation=True)
    r = rotate(seq, 12.0)
    np.testing.assert_allclose(compute_features(seq, on)[0], compute_features(r, on)[0], atol=1e-4)
    off = FeatureConfig()
    assert np.abs(compute_features(seq, off)[0] - compute_features(r, off)[0]).max() > 0.05
    iso = scale_xy(seq, 1.1, 1.1)
    np.testing.assert_allclose(compute_features(seq, off)[0], compute_features(iso, off)[0], atol=1e-4)
    aniso = scale_xy(seq, 1.1, 0.9)
    assert np.abs(compute_features(seq, off)[0] - compute_features(aniso, off)[0]).max() > 0.01
    assert_missing_zero(r)
    assert_missing_zero(aniso)


def test_temporal_speed_changes_length_within_bounds():
    seq = contract_seq(p_miss=0.1)
    n = seq["pose"].shape[0]
    for s in range(10):
        out = temporal_speed(seq, np.random.default_rng(s), 0.8, 1.2)
        m = out["pose"].shape[0]
        assert n / 1.2 - 2 <= m <= n / 0.8 + 2
        assert all(out[k].shape[0] == m for k in KEYS) and out["meta"]["n_frames"] == m
        assert_missing_zero(out)


def test_dropout_and_jitter():
    seq = contract_seq()
    gone = landmark_dropout(seq, np.random.default_rng(0), p_hand=1.0)
    assert not gone["left_mask"].any() and not gone["right_mask"].any()
    assert np.all(gone["left"] == 0)
    n = seq["pose"].shape[0]
    d = hand_dropout_frames(seq, np.random.default_rng(0), 0.3)
    assert (~d["left_mask"]).sum() == round(0.3 * n) and (~d["right_mask"]).sum() == round(0.3 * n)
    assert_missing_zero(d)
    j = jitter(seq, np.random.default_rng(0), 0.02)
    w, h = seq["meta"]["image_wh"]
    dx = (j["left"][..., 0] - seq["left"][..., 0]).ravel()
    pose = seq["pose"]
    width = np.median(np.linalg.norm((pose[:, 11, :2] - pose[:, 12, :2]) * np.array([1, h / w]), axis=-1))
    assert 0.8 < dx.std() / (0.02 * width) < 1.2


def test_burst_dropout_mask():
    rng = np.random.default_rng(0)
    m1 = dropout_mask(rng, 20000, 0.5, burst=1)
    m5 = dropout_mask(rng, 20000, 0.5, burst=5)
    for m in (m1, m5):
        assert 0.45 < m.mean() < 0.55

    def mean_run(m):
        edges = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
        return np.mean(edges[1::2] - edges[::2])

    assert mean_run(m1) < 2.5 and 4.0 < mean_run(m5) < 6.0
    assert not dropout_mask(rng, 10, 0.0, 5).any()
    # burst = 1 consumes the generator exactly like the original Bernoulli dropout
    a = dropout_mask(np.random.default_rng(3), 50, 0.3)
    b = np.random.default_rng(3).random(50) < 0.3
    np.testing.assert_array_equal(a, b)


def test_mirror_swaps_hands_and_is_an_involution():
    seq = contract_seq(1, 1, with_face=True)
    m = mirror(seq)
    np.testing.assert_allclose(m["left"][..., 0], 1 - seq["right"][..., 0], atol=1e-6)
    np.testing.assert_array_equal(m["left_mask"], seq["right_mask"])
    np.testing.assert_allclose(m["pose"][:, 11, 0], 1 - seq["pose"][:, 12, 0], atol=1e-6)
    mm = mirror(m)
    for k in KEYS:
        np.testing.assert_allclose(mm[k], seq[k], atol=1e-6)


def test_fps_dropping():
    seq = contract_seq()
    n = seq["pose"].shape[0]
    for fps in (15, 10):
        out = drop_fps(seq, fps)
        m = out["pose"].shape[0]
        assert abs(m - n * fps / 25) <= 1.5 and out["meta"]["fps"] == fps
    assert drop_fps(seq, 25)["pose"].shape[0] == n


def test_augment_chain_deterministic_and_valid():
    seq = contract_seq(p_miss=0.05, with_face=True)
    cfg = AugmentConfig(mirror_p=0.5)
    a = augment_sequence(seq, np.random.default_rng(3), cfg)
    b = augment_sequence(seq, np.random.default_rng(3), cfg)
    for k in KEYS:
        np.testing.assert_array_equal(a[k], b[k])
    assert_missing_zero(a)
    X, _ = compute_features(a, FeatureConfig(use_face=True))
    assert np.isfinite(X).all()
    off = augment_sequence(seq, np.random.default_rng(3), AugmentConfig(enabled=False))
    for k in KEYS:
        np.testing.assert_array_equal(off[k], seq[k])
    deg = degrade(seq, np.random.default_rng(0), fps=10, hand_dropout=0.3, jitter_rel=0.02)
    assert deg["pose"].shape[0] < seq["pose"].shape[0]
    assert_missing_zero(deg)
