"""Tests for landmark_signs.lsu_loader: synthetic frames in the LSU-DS Holistic text format (generated here, not
copied from the dataset) and one real-data check (skipped when C:/data/LSU-DS is missing)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from landmark_signs import lsu_loader as L
from landmark_signs.paths import get_path


def _landmarks(arr: np.ndarray, fields: tuple[str, ...]) -> str:
    out = []
    for row in arr:
        out.append("landmark {\n" + "".join(f"  {f}: {float(v)!r}\n" for f, v in zip(fields, row)) + "}\n")
    return "".join(out)


def make_frame_text(rng, pose=True, face=True, right=True, left=True) -> tuple[str, dict]:
    """Synthetic frame text in the provided format; missing blocks are the literal 'None' without newline."""
    vals = {
        "pose": rng.random((33, 4)).astype(np.float32),
        "face": rng.random((468, 3)).astype(np.float32),
        "right": rng.random((21, 3)).astype(np.float32),
        "left": rng.random((21, 3)).astype(np.float32),
    }
    vals["pose"][0, 2] = np.float32(-1.3747573575528804e-05)  # exponent notation, as in the real files
    present = {"pose": pose, "face": face, "right": right, "left": left}
    txt = ""
    for header, part in (("BODY POSE", "pose"), ("FACE", "face"), ("RIGHT HAND", "right"), ("LEFT HAND", "left")):
        txt += f"{header} landmarks\n"
        fields = ("x", "y", "z", "visibility") if part == "pose" else ("x", "y", "z")
        txt += _landmarks(vals[part], fields) if present[part] else "None"
    return txt, {k: (v if present[k] else None) for k, v in vals.items()}


def test_parse_full_frame_exact():
    rng = np.random.default_rng(0)
    txt, ref = make_frame_text(rng)
    out = L.parse_frame_text(txt)
    for k in ("pose", "face", "left", "right"):
        assert out[k].dtype == np.float32
        np.testing.assert_array_equal(out[k], ref[k])
    assert out["pose"].shape == (33, 4) and out["face"].shape == (468, 3) and out["left"].shape == (21, 3)


@pytest.mark.parametrize("missing", [("right",), ("left",), ("right", "left"), ("pose", "face", "right", "left")])
def test_parse_missing_blocks(missing):
    rng = np.random.default_rng(1)
    txt, ref = make_frame_text(rng, **{m: False for m in missing})
    if "right" in missing and "left" not in missing:
        assert "NoneLEFT HAND landmarks" in txt  # the real files' quirk: no newline after None
    out = L.parse_frame_text(txt)
    for k in ("pose", "face", "left", "right"):
        if k in missing:
            assert out[k] is None
        else:
            np.testing.assert_array_equal(out[k], ref[k])


def test_parse_rejects_bad_structure():
    rng = np.random.default_rng(2)
    txt, _ = make_frame_text(rng)
    with pytest.raises(L.LSUParseError):  # one hand landmark removed
        L.parse_frame_text(txt[: txt.rfind("landmark {")])
    with pytest.raises(L.LSUParseError):  # blocks out of order
        L.parse_frame_text(txt.replace("RIGHT HAND", "TMP").replace("LEFT HAND", "RIGHT HAND").replace("TMP", "LEFT HAND"))
    with pytest.raises(L.LSUParseError):  # non-numeric value
        L.parse_frame_text(txt.replace("  x: ", "  x: abc", 1))


def test_frame_name():
    info = L.parse_frame_name("T1_S05_Ñ_r3_cam2_fr017.txt")
    assert info == {"task": "T1", "signer": 5, "token": "Ñ", "repetition": 3, "camera": 2, "frame": 17}
    assert L.parse_frame_name("T2_S01_calibration_matrices.txt") is None
    assert L.npz_relpath("T1", 2, 5, "NY", 3) == "T1/cam2/T1_S05_NY_r3_cam2.npz"


def test_sequence_roundtrip(tmp_path):
    """Synthetic sequence folder -> convert_record -> contract .npz with masks, meta and index row."""
    rng = np.random.default_rng(3)
    root = tmp_path / "LSU-DS"
    txt_dir = root / "LSU-DS_T1" / "S05" / "letter_Ñ" / "rep2" / "txt" / "cam1"
    txt_dir.mkdir(parents=True)
    refs = []
    for t in range(6):
        txt, ref = make_frame_text(rng, left=(t % 2 == 0), right=(t != 3))
        (txt_dir / f"T1_S05_Ñ_r2_cam1_fr{t:03d}.txt").write_text(txt, encoding="utf-8")
        refs.append(ref)
    recs, problems = L.discover(root, tasks=("T1",))
    assert problems == [] and len(recs) == 1
    rec = recs[0]
    assert (rec.task, rec.signer, rec.label, rec.token, rec.repetition, rec.camera, rec.n_txt) == \
        ("T1", 5, "letter_Ñ", "NY", 2, 1, 6)
    assert rec.label_idx == 15
    out_root = tmp_path / "npz"
    row = L.convert_record(rec, out_root, root)
    p = out_root / "T1" / "cam1" / "T1_S05_NY_r2_cam1.npz"
    assert p.exists() and row["path"] == "T1/cam1/T1_S05_NY_r2_cam1.npz"
    with np.load(p, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    meta = json.loads(str(d["meta"].item()))
    assert meta["source"] == "lsu-provided-mediapipe" and meta["fps"] == 25.0 and meta["n_frames"] == 6
    assert meta["label"] == "letter_Ñ" and meta["label_idx"] == 15 and meta["signer"] == 5
    assert meta["repetition"] == 2 and meta["camera"] == 1 and meta["image_wh"] == [1280, 1024]  # no video: default
    assert d["pose"].shape == (6, 33, 4) and d["face"].shape == (6, 468, 3) and d["left"].dtype == np.float32
    np.testing.assert_array_equal(d["left_mask"], [True, False, True, False, True, False])
    np.testing.assert_array_equal(d["right_mask"], [True, True, True, False, True, True])
    for t in range(6):
        np.testing.assert_array_equal(d["pose"][t], refs[t]["pose"])
        if refs[t]["left"] is None:
            assert not d["left"][t].any()
        else:
            np.testing.assert_array_equal(d["left"][t], refs[t]["left"])
    assert not np.isnan(d["left"]).any()
    # both hands at t = 0, 2, 4; none at t = 3; one hand at t = 1, 5
    assert row["pct_hands2"] == pytest.approx(50.0) and row["pct_hands0"] == pytest.approx(100 / 6, abs=1e-2)
    assert row["pct_hands1"] == pytest.approx(100 * 2 / 6, abs=1e-2)
    assert L.index_row_from_npz(p, out_root) == row


def test_frame_gaps_inserted_as_missing(tmp_path):
    rng = np.random.default_rng(4)
    d = tmp_path / "cam0"
    d.mkdir()
    for t in (0, 1, 3):
        (d / f"T2_S01_sign01_r1_cam0_fr{t:03d}.txt").write_text(make_frame_text(rng)[0], encoding="utf-8")
    seq = L.load_txt_sequence(d)
    assert seq["frame_gaps"] == [2] and seq["pose"].shape[0] == 4
    np.testing.assert_array_equal(seq["pose_mask"], [True, True, False, True])


@pytest.mark.data
def test_real_sequence():
    root = get_path("lsu_ds_root")
    seq_dir = root / "LSU-DS_T2" / "S01" / "sign_01" / "rep1" / "txt" / "cam0"
    if not seq_dir.is_dir():
        pytest.skip(f"LSU-DS not found at {root}")
    seq = L.load_txt_sequence(seq_dir)
    T = seq["pose"].shape[0]
    files, gaps = L.list_frames(seq_dir)
    assert T == len(files) and gaps == []
    assert seq["pose"].shape == (T, 33, 4) and seq["face"].shape == (T, 468, 3)
    assert seq["pose_mask"].mean() > 0.9
    xy = seq["pose"][seq["pose_mask"]][:, :, :2]
    assert 0.0 < np.median(xy) < 1.0  # normalized coordinates, not pixels
    # handedness: the LEFT HAND block's wrist is nearer to pose 15 (left wrist) than to pose 16
    m = seq["pose_mask"] & seq["left_mask"]
    if m.any():
        w = seq["left"][m, 0, :2]
        d15 = np.linalg.norm(w - seq["pose"][m, 15, :2], axis=1)
        d16 = np.linalg.norm(w - seq["pose"][m, 16, :2], axis=1)
        assert (d15 < d16).mean() > 0.9
    vid = root / "LSU-DS_T2" / "S01" / "sign_01" / "rep1" / "mp4" / "T2_S01_sign01_r1_cam0.mp4"
    if vid.exists():
        pv = L.probe_video(vid)
        assert pv is not None and (pv["w"], pv["h"]) == (1280, 1024) and pv["n_frames"] == T
