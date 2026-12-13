"""Tests for scripts/extract_lsu_tasks.py: matching videos to the provided index and the index.csv format."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from landmark_signs import mp_extract as mpx
from landmark_signs.paths import REPO_ROOT

_spec = importlib.util.spec_from_file_location("extract_lsu_tasks", REPO_ROOT / "scripts" / "extract_lsu_tasks.py")
elt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(elt)

PROVIDED_COLS = ["path", "dataset", "task", "signer", "label", "label_idx", "repetition", "camera", "n_frames",
                 "pct_pose", "pct_left", "pct_right", "pct_face", "source", "pct_hands0", "pct_hands1", "pct_hands2",
                 "video_n_frames"]


def _write_provided(path: Path, rows: list[tuple]) -> Path:
    """rows: (rel_path, task, signer, label, label_idx, repetition, camera)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(PROVIDED_COLS)
        for rel, task, s, lab, idx, rep, cam in rows:
            w.writerow([rel, "LSU-DS", task, s, lab, idx, rep, cam, 100, 100.0, 90.0, 95.0, 100.0,
                        "lsu-provided-mediapipe", 0.0, 10.0, 90.0, 100])
    return path


def _video(signer: int, sign: int, rep: int, cam: int = 0, task: str = "T2") -> Path:
    return Path(f"C:/x/LSU-DS_{task}/S{signer:02d}/sign_{sign:02d}/rep{rep}/mp4/"
                f"{task}_S{signer:02d}_sign{sign:02d}_r{rep}_cam{cam}.mp4")


@pytest.fixture
def provided(tmp_path):
    return _write_provided(tmp_path / "index.csv", [
        ("T2/cam0/T2_S01_sign01_r1_cam0.npz", "T2", 1, "sign_01", 0, 1, 0),
        ("T2/cam0/T2_S01_sign02_r1_cam0.npz", "T2", 1, "sign_02", 1, 1, 0),
        ("T2/cam0/T2_S02_sign01_r2_cam0.npz", "T2", 2, "sign_01", 0, 2, 0),
        ("T2/cam0/T2_S03_sign05_r1_cam0.npz", "T2", 7, "sign_05", 4, 1, 0),   # signer disagrees with file name
        ("T2/cam0/T2_S04_sign01_r1_cam0.npz", "T2", 4, "sign_01", 0, 1, 0),   # no video
        ("T2/cam1/T2_S01_sign01_r1_cam1.npz", "T2", 1, "sign_01", 0, 1, 1),   # other camera
        ("T1/cam0/T1_S01_A_r1_cam0.npz", "T1", 1, "letter_A", 0, 1, 0),       # other task
    ])


def test_load_provided_index_filters_and_types(provided):
    rows = elt.load_provided_index(provided, "T2", 0)
    assert sorted(rows) == ["T2_S01_sign01_r1_cam0.npz", "T2_S01_sign02_r1_cam0.npz", "T2_S02_sign01_r2_cam0.npz",
                            "T2_S03_sign05_r1_cam0.npz", "T2_S04_sign01_r1_cam0.npz"]
    r = rows["T2_S02_sign01_r2_cam0.npz"]
    assert r == {"dataset": "LSU-DS", "task": "T2", "signer": 2, "label": "sign_01", "label_idx": 0,
                 "repetition": 2, "camera": 0}


def test_match_videos_by_file_name(provided):
    rows = elt.load_provided_index(provided, "T2", 0)
    videos = [_video(1, 1, 1), _video(1, 2, 1), _video(2, 1, 2), _video(3, 5, 1), _video(9, 9, 3)]
    items, problems, missing = elt.match_videos(videos, rows, "T2", 0)
    assert [it["rel"] for it in items] == ["T2/cam0/T2_S01_sign01_r1_cam0.npz", "T2/cam0/T2_S01_sign02_r1_cam0.npz",
                                           "T2/cam0/T2_S02_sign01_r2_cam0.npz"]
    m = items[2]["meta"]
    assert (m["signer"], m["label"], m["label_idx"], m["repetition"], m["camera"]) == (2, "sign_01", 0, 2, 0)
    assert m["token"] == "sign01" and m["video"] == "T2_S02_sign01_r2_cam0.mp4"
    assert len(problems) == 2
    assert any("T2_S03_sign05" in p and "disagrees" in p for p in problems)
    assert any("T2_S09_sign09" in p and "no row" in p for p in problems)
    assert missing == ["T2_S04_sign01_r1_cam0.npz"]


def test_match_videos_rejects_other_camera(provided):
    rows = elt.load_provided_index(provided, "T2", 0)
    items, problems, _ = elt.match_videos([_video(1, 1, 1, cam=1)], rows, "T2", 0)
    assert items == [] and len(problems) == 1


def test_index_row_percentages_and_columns():
    masks = {"pose_mask": np.array([1, 1, 1, 1], bool), "left_mask": np.array([1, 0, 1, 0], bool),
             "right_mask": np.array([1, 1, 0, 0], bool), "face_mask": np.zeros(4, bool)}
    meta = {"dataset": "LSU-DS", "task": "T2", "signer": 3, "label": "sign_07", "label_idx": 6, "repetition": 2,
            "camera": 0, "n_frames": 4, "source": "mediapipe-tasks-x", "video_n_frames": 4}
    row = elt.index_row("T2/cam0/T2_S03_sign07_r2_cam0.npz", meta, masks)
    assert list(row) == PROVIDED_COLS == elt.INDEX_COLS
    assert (row["pct_pose"], row["pct_left"], row["pct_right"], row["pct_face"]) == (100.0, 50.0, 50.0, 0.0)
    assert (row["pct_hands0"], row["pct_hands1"], row["pct_hands2"]) == (25.0, 50.0, 25.0)
    assert (row["signer"], row["label"], row["label_idx"], row["video_n_frames"]) == (3, "sign_07", 6, 4)


def test_build_index_roundtrip_matches_provided_labels(tmp_path, provided, caplog):
    out_root = tmp_path / "tasks"
    rows = elt.load_provided_index(provided, "T2", 0)
    items, _, _ = elt.match_videos([_video(1, 2, 1), _video(2, 1, 2)], rows, "T2", 0)
    for it in items:
        frames = []
        for i in range(5):
            fr = mpx.empty_frame()
            fr.update(pose_ok=True, right_ok=i < 4, left_ok=i < 2)
            frames.append(fr)
        res = mpx.stack_frames(frames)
        res["meta"] = json.dumps({**it["meta"], "n_frames": 5, "source": "mediapipe-tasks-x", "video_n_frames": 5})
        mpx.save_npz(res, out_root / it["rel"])
    built = elt.build_index(out_root)
    with open(out_root / "index.csv", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == PROVIDED_COLS
        csv_rows = list(reader)
    assert [r["path"] for r in csv_rows] == ["T2/cam0/T2_S01_sign02_r1_cam0.npz", "T2/cam0/T2_S02_sign01_r2_cam0.npz"]
    assert csv_rows[0]["label"] == "sign_02" and csv_rows[0]["label_idx"] == "1" and csv_rows[0]["pct_right"] == "80.0"
    caplog.set_level("INFO", logger="extract_lsu_tasks")
    # paths in the provided index are relative to its own root: same relative layout -> 0 mismatches
    elt.compare_with_provided(built, provided)
    assert "0 with label fields differing" in caplog.text


def test_spread_sample_covers_signers_without_duplicates(provided):
    items = [{"rel": f"T2/cam0/T2_S{s:02d}_sign{g:02d}_r1_cam0.npz", "meta": {"signer": s}}
             for s in (1, 2, 3) for g in range(1, 24)]
    pick = elt.spread_sample(items, 6)
    assert len(pick) == 6 and len({p["rel"] for p in pick}) == 6
    assert sorted({p["meta"]["signer"] for p in pick}) == [1, 2, 3]
    assert len({p["rel"].split("_")[2] for p in pick}) > 1  # not always the same sign


@pytest.mark.data
def test_provided_index_columns_match():
    path = Path("C:/data/lsu_npz/index.csv")
    if not path.exists():
        pytest.skip("provided LSU-DS index not available")
    with open(path, newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == elt.INDEX_COLS
