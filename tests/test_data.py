import numpy as np
import pandas as pd
import pytest

from landmark_signs.data import (
    feature_tensor,
    filter_index,
    load_index,
    load_labels,
    load_raw_dataset,
    load_sequence,
    n_classes_for,
)
from landmark_signs.features import FeatureConfig, compute_features


def test_index_and_single_file(synth_root):
    df = load_index(synth_root)
    assert len(df) == 4 * 4 * 2 * 3
    sub = filter_index(df, "T2", cameras=[0], signers=[1, 2])
    assert len(sub) == 2 * 4 * 2 and set(sub["camera"]) == {0}
    seq = load_sequence(synth_root / sub["path"].iloc[0])
    n = seq["pose"].shape[0]
    assert seq["left"].shape == (n, 21, 3) and seq["face"].shape == (n, 0, 3)
    assert seq["meta"]["image_wh"] == [1280, 1024] and seq["left_mask"].dtype == bool


def test_labels():
    assert len(load_labels("T2")) == 23 and len(load_labels("T1")) == 28
    assert n_classes_for("T2") == 23
    assert load_labels("NO_SUCH_TASK") is None
    assert n_classes_for("NO_SUCH_TASK", pd.DataFrame({"label_idx": [0, 63]})) == 64


def test_raw_cache_roundtrip_and_feature_cache(synth_root, tmp_path):
    raw1 = load_raw_dataset(synth_root, "T2", cameras=[0, 1], cache_root=tmp_path)
    cache_files = list((tmp_path / "raw").glob("*.npz"))
    assert len(cache_files) == 1 and len(raw1) == 4 * 4 * 2 * 2
    raw2 = load_raw_dataset(synth_root, "T2", cameras=[0, 1], cache_root=tmp_path)
    assert raw2.key == raw1.key and list(raw2.df["path"]) == list(raw1.df["path"])
    direct = load_sequence(synth_root / raw1.df["path"].iloc[5])
    for k in ("pose", "left", "right", "left_mask", "right_mask"):
        np.testing.assert_array_equal(raw2.sequences[5][k], direct[k])
    assert raw2.sequences[5]["meta"] == direct["meta"]
    idx = raw2.select(signers=[3], cameras=[1])
    assert len(idx) == 8 and set(raw2.df["signer"].iloc[idx]) == {3}
    cfg = FeatureConfig()
    X, M = feature_tensor(raw2, cfg, cache_root=tmp_path)
    assert X.shape == (len(raw2), cfg.T, 223) and len(list((tmp_path / "features").glob("*.npz"))) == 1
    X2, _ = feature_tensor(raw2, cfg, cache_root=tmp_path)
    np.testing.assert_array_equal(X, X2)
    np.testing.assert_allclose(X[5], compute_features(direct, cfg)[0], atol=1e-6)


def test_touching_a_file_invalidates_the_raw_cache(tmp_path, synth_root):
    import os
    import shutil

    root = tmp_path / "copy"
    shutil.copytree(synth_root, root)
    raw1 = load_raw_dataset(root, "T2", cameras=[0], cache_root=tmp_path / "c")
    assert {"file_size", "file_mtime_ns"} <= set(raw1.df.columns)
    assert load_raw_dataset(root, "T2", cameras=[0], cache_root=tmp_path / "c").key == raw1.key
    f = root / raw1.df["path"].iloc[0]
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))  # "re-extracted"
    assert load_raw_dataset(root, "T2", cameras=[0], cache_root=tmp_path / "c").key != raw1.key


def test_missing_file_is_an_error(tmp_path, synth_root):
    import shutil

    root = tmp_path / "copy"
    shutil.copytree(synth_root, root)
    df = load_index(root)
    (root / df["path"].iloc[0]).unlink()
    with pytest.raises(FileNotFoundError):
        load_raw_dataset(root, "T2", cameras=[0], cache_root=tmp_path / "c", use_cache=False)
