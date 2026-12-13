import numpy as np
import pytest
from conftest import contract_seq

from landmark_signs.features import (
    FACE_SUBSET_IDX,
    FeatureConfig,
    Standardizer,
    compute_features,
    copy_sequence,
    feature_layout,
    fill_gaps,
    make_sequence,
    resample_masked,
    sliding_window_features,
    velocities,
    slice_sequence,
    window_features,
)

PARTS = ("pose", "left", "right", "face")


def transform_xy(seq, fn, z_scale=1.0):
    """Apply fn to the aspect-corrected x, y of every detected point (z scaled by z_scale)."""
    out = copy_sequence(seq)
    w, h = out["meta"]["image_wh"]
    ar = h / w
    for p in PARTS:
        a = out[p]
        if a.shape[1] == 0:
            continue
        m = out[f"{p}_mask"]
        xy = a[m, :, :2].astype(np.float64)
        xy[..., 1] *= ar
        xy = fn(xy)
        xy[..., 1] /= ar
        a[m, :, :2] = xy
        a[m, :, 2] *= z_scale
    return out


def rot(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


CFGS = [FeatureConfig(), FeatureConfig(use_face=True, use_z=True), FeatureConfig(palm_scale="frame"),
        FeatureConfig(use_pose=False, velocities=False)]


@pytest.mark.parametrize("cfg", CFGS)
def test_translation_invariance(cfg):
    seq = contract_seq(2, 3, with_face=True, p_miss=0.05)
    X0, M0 = compute_features(seq, cfg)
    X1, M1 = compute_features(transform_xy(seq, lambda p: p + np.array([0.07, -0.03])), cfg)
    np.testing.assert_allclose(X0, X1, atol=1e-4)
    assert (M0 == M1).all()


@pytest.mark.parametrize("cfg", CFGS)
def test_scale_invariance(cfg):
    seq = contract_seq(3, 1, with_face=True, p_miss=0.05)
    c = np.array([0.3, 0.4])
    X0, _ = compute_features(seq, cfg)
    X1, _ = compute_features(transform_xy(seq, lambda p: (p - c) * 1.7 + c, z_scale=1.7), cfg)
    np.testing.assert_allclose(X0, X1, atol=1e-4)


def test_rotation_invariance_only_with_alignment():
    seq = contract_seq(1, 2, with_face=True, p_miss=0.05)
    c = np.array([0.5, 0.4])
    rotated = transform_xy(seq, lambda p: (p - c) @ rot(20).T + c)
    on = FeatureConfig(align_rotation=True, use_face=True)
    np.testing.assert_allclose(compute_features(seq, on)[0], compute_features(rotated, on)[0], atol=1e-4)
    off = FeatureConfig(align_rotation=False)
    assert np.abs(compute_features(seq, off)[0] - compute_features(rotated, off)[0]).max() > 0.05


def test_shapes_layout_and_names():
    seq = contract_seq()
    for cfg in CFGS + [FeatureConfig(normalize=False, hand_local=False), FeatureConfig(T=17)]:
        X, M = compute_features(seq, cfg)
        lay = feature_layout(cfg)
        assert X.shape == (cfg.T, lay.dim) and M.shape == (cfg.T,)
        assert X.dtype == np.float32 and np.isfinite(X).all()
        assert len(set(lay.names)) == lay.dim
    lay = feature_layout(FeatureConfig())
    # 2 hands x (20 local + wrist) x 2 coords + 13 pose x 2 = 110 positions, + 110 velocities + 3 masks
    assert lay.dim == 223 and len(lay.groups["hands"]) == 84 and len(lay.groups["mask"]) == 3


def test_missing_parts_are_zero_with_mask_channel():
    seq = contract_seq()
    seq["left"][:] = 0
    seq["left_mask"][:] = False
    cfg = FeatureConfig()
    X, M = compute_features(seq, cfg)
    lay = feature_layout(cfg)
    left = np.flatnonzero(lay.parts == 0)
    assert np.all(X[:, left] == 0)
    assert np.all(X[:, lay.mask_channels["left"]] == 0)
    assert np.all(X[:, lay.mask_channels["right"]] == 1)
    assert M.all()  # the right hand and the pose are still there


def test_partial_missing_frames_resampled_mask():
    seq = contract_seq()
    n = seq["pose"].shape[0]
    gap = slice(n // 3, n // 3 + 12)
    seq["right"][gap] = 0
    seq["right_mask"][gap] = False
    cfg = FeatureConfig()
    X, _ = compute_features(seq, cfg)
    lay = feature_layout(cfg)
    rm = X[:, lay.mask_channels["right"]]
    assert 0 < rm.sum() < cfg.T
    right_ch = [c for c in range(lay.dim) if lay.parts[c] == 1 and c != lay.mask_channels["right"]]
    assert np.all(X[rm == 0][:, right_ch] == 0)


def test_no_face_source_gives_zero_face_channels():
    seq = contract_seq(with_face=False)
    cfg = FeatureConfig(use_face=True)
    X, _ = compute_features(seq, cfg)
    lay = feature_layout(cfg)
    assert np.all(X[:, lay.parts == 3] == 0)
    seq_f = contract_seq(with_face=True)
    assert seq_f["face"].shape[1] == 478
    Xf, _ = compute_features(seq_f, cfg)
    assert Xf[:, lay.mask_channels["face"]].all()
    # a pre-reduced face subset gives the same features as the full mesh
    reduced = copy_sequence(seq_f)
    reduced["face"] = seq_f["face"][:, list(FACE_SUBSET_IDX)]
    np.testing.assert_allclose(compute_features(reduced, cfg)[0], Xf, atol=1e-6)


def test_no_pose_uses_fallback():
    seq = contract_seq()
    seq["pose"][:] = 0
    seq["pose_mask"][:] = False
    X, M = compute_features(seq, FeatureConfig())
    assert np.isfinite(X).all() and M.all()


def test_resampling_linear_and_mask_aware():
    v = np.arange(40, dtype=np.float64)[:, None]
    out, m = resample_masked(v, np.ones(40, bool), 32)
    np.testing.assert_allclose(out[:, 0], np.linspace(0, 39, 32))
    assert m.all()
    mask = np.ones(40, bool)
    mask[10:20] = False
    out, m = resample_masked(v * mask[:, None], mask, 79)  # step 0.5 frames
    t = np.linspace(0, 39, 79)
    inside = (t >= 10) & (t < 19)  # both neighbours missing
    assert not m[inside].any() and np.all(out[inside] == 0)
    assert m[~inside].all()
    # one valid neighbour -> its value (t = 9.5 -> frame 9)
    np.testing.assert_allclose(out[np.isclose(t, 9.5), 0], 9.0)
    # upsampling a single frame / empty input
    o1, m1 = resample_masked(np.ones((1, 3)), np.ones(1, bool), 5)
    assert o1.shape == (5, 3) and m1.all()
    o0, m0 = resample_masked(np.zeros((0, 3)), np.zeros(0, bool), 5)
    assert o0.shape == (5, 3) and not m0.any()


def test_fill_gaps():
    v = np.arange(10, dtype=np.float64)[:, None]
    mask = np.ones(10, bool)
    mask[3:5] = False
    vv = v * mask[:, None]
    filled, m = fill_gaps(vv, mask, 2)
    assert m.all()
    np.testing.assert_allclose(filled[:, 0], np.arange(10))
    _, m3 = fill_gaps(vv, mask, 1)
    assert not m3[3:5].any()


def test_velocities_first_differences_mask_aware():
    P = np.arange(10, dtype=np.float64)[:, None] * np.array([[1.0, -2.0]])
    mask = np.ones(10, bool)
    mask[5] = False
    V = velocities(P * mask[:, None], mask)
    assert np.all(V[0] == 0)
    assert np.all(V[5] == 0) and np.all(V[6] == 0)  # missing at t or t-1
    ok = [1, 2, 3, 4, 7, 8, 9]
    np.testing.assert_allclose(V[ok], np.tile([1.0, -2.0], (len(ok), 1)))
    # in the features: velocity channels are the differences of the position channels
    cfg = FeatureConfig()
    lay = feature_layout(cfg)
    X, _ = compute_features(contract_seq(p_miss=0.0), cfg)
    i, j = lay.names.index("right_wrist_x"), lay.names.index("d_right_wrist_x")
    np.testing.assert_allclose(X[1:, j], np.diff(X[:, i]), atol=1e-6)


def test_window_and_sliding_window():
    seq = contract_seq()
    n = seq["pose"].shape[0]
    cfg = FeatureConfig()
    Xw, _ = window_features(seq, cfg, length=30)
    Xl, _ = compute_features(slice_sequence(seq, n - 30, n), cfg)
    np.testing.assert_allclose(Xw, Xl)
    Xs, Ms, starts = sliding_window_features(seq, cfg, length=30, stride=5)
    assert Xs.shape == (len(starts), cfg.T, feature_layout(cfg).dim) and Ms.shape == (len(starts), cfg.T)
    assert len(starts) == (n - 30) // 5 + 1
    np.testing.assert_allclose(Xs[0], compute_features(slice_sequence(seq, 0, 30), cfg)[0])


def test_make_sequence_from_live_arrays():
    n = 20
    pose = np.random.default_rng(0).uniform(0.2, 0.8, (n, 33, 3))
    right = np.random.default_rng(1).uniform(0.2, 0.8, (n, 21, 3))
    seq = make_sequence(pose=pose, right=right, image_wh=(640, 480), fps=30)
    assert seq["pose"].shape == (n, 33, 4) and seq["left"].shape == (n, 21, 3) and seq["face"].shape == (n, 0, 3)
    assert seq["right_mask"].all() and not seq["left_mask"].any() and not seq["face_mask"].any()
    X, M = compute_features(seq, FeatureConfig(use_face=True))
    assert np.isfinite(X).all() and M.all()


def test_standardizer_keeps_missing_zero_and_roundtrips():
    cfg = FeatureConfig()
    lay = feature_layout(cfg)
    seqs = [contract_seq(s, c, p_miss=0.1) for s in (1, 2) for c in range(4)]
    X = np.stack([compute_features(s, cfg)[0] for s in seqs])
    std = Standardizer.fit(X, lay)
    Z = std.transform(X)
    gate = lay.channel_mask_index()
    for ch in range(lay.dim):
        if gate[ch] >= 0:
            assert np.all(Z[..., ch][X[..., gate[ch]] < 0.5] == 0)
    mc = list(lay.mask_channels.values())
    np.testing.assert_array_equal(Z[..., mc], X[..., mc])
    np.testing.assert_allclose(Standardizer.from_dict(std.to_dict()).transform(X), Z)


def test_config_hash_and_validation():
    assert FeatureConfig().hash() == FeatureConfig().hash()
    assert FeatureConfig().hash() != FeatureConfig(use_face=True).hash()
    with pytest.raises(ValueError):
        FeatureConfig.from_dict({"use_hands": True})
    with pytest.raises(ValueError):
        compute_features(contract_seq(), FeatureConfig(palm_scale="nope"))
