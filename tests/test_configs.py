"""Every experiment config loads, validates and expands to the planned number of jobs for 10 signers."""
import pytest

from landmark_signs.augment import AugmentConfig
from landmark_signs.features import FeatureConfig
from landmark_signs.models import build_model, model_spec
from landmark_signs.paths import REPO_ROOT
from landmark_signs.train import (
    Condition,
    build_jobs,
    expand_conditions,
    load_config,
    row_config_hash,
    set_by_path,
    variant_configs,
)

# experiment configs only (final_*.yaml are training configs of scripts/train_final.py)
CONFIGS = sorted(p for p in (REPO_ROOT / "configs").glob("*.yaml")
                 if p.name not in ("paths.yaml", "base.yaml") and not p.name.startswith(("labels_", "final_")))
SIGNERS = list(range(1, 11))
# (variants, jobs, conditions per job)
EXPECTED = {
    "baseline_logreg": (1, 30, 1), "baseline_dtw": (1, 30, 1),
    "e1_gru": (1, 30, 1), "e1_transformer": (1, 30, 1), "e1_sensitivity_clean": (2, 60, 1),
    "e2_learning_curve": (2, 2 * 6 * 5 * 2, 1),
    "e3_robustness": (2, 60, 2 + 3 * 4 * 3), "e4_viewpoint": (2, 60, 3), "e5_ablations": (8, 240, 3),
    "e6_alphabet": (2, 60, 1), "e7_lsa64_pretrain": (4, 4 * 3 * 5 * 2, 1),
}


def test_all_experiments_have_a_config():
    assert {p.stem for p in CONFIGS} == set(EXPECTED)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_config_expands(path):
    cfg = load_config(path)
    assert cfg["experiment"] == path.stem
    variants = variant_configs(cfg)
    for _, v in variants:
        FeatureConfig.from_dict(v["features"])
        AugmentConfig.from_dict(v["augment"])
        expand_conditions(v["eval"])
        if v["model"]["type"] in ("gru", "transformer"):
            build_model(model_spec(v["model"]), 223, 23, v["features"]["T"])
    jobs = build_jobs(cfg, SIGNERS)
    n_var, n_jobs, n_cond = EXPECTED[path.stem]
    assert len(variants) == n_var and len(jobs) == n_jobs
    assert all(len(j.conditions) == n_cond for j in jobs)


def test_e1_and_downstream_share_training_setup():
    """E3/E4/E5 reuse E1 checkpoints only if their training sections are identical to E1's."""
    e1 = load_config(REPO_ROOT / "configs" / "e1_gru.yaml")
    keys = ("features", "augment", "train", "seeds", "protocol")
    for name, variant in (("e3_robustness", "gru"), ("e4_viewpoint", "train_cam0"), ("e5_ablations", "hands_pose")):
        v = dict(variant_configs(load_config(REPO_ROOT / "configs" / f"{name}.yaml")))[variant]
        for k in keys:
            assert v[k] == e1[k], (name, k)
        assert model_spec(v["model"]) == model_spec(e1["model"])
        assert v["data"]["train_cameras"] == e1["data"]["train_cameras"]


def test_e7_scratch_variants_share_the_e2_training_setup():
    """E7 without pretraining must have the E2 training key (reuses E2 checkpoints, curves directly comparable)."""
    e2 = dict(variant_configs(load_config(REPO_ROOT / "configs" / "e2_learning_curve.yaml")))
    e7 = dict(variant_configs(load_config(REPO_ROOT / "configs" / "e7_lsa64_pretrain.yaml")))
    for reps in ("reps_all", "reps_1"):
        a, b = e2[reps], e7[f"scratch_{reps}"]
        for k in ("features", "augment", "train", "seeds"):
            assert a[k] == b[k], k
        assert a["data"] == b["data"] and model_spec(a["model"]) == model_spec(b["model"])
        pa, pb = dict(a["protocol"]), dict(b["protocol"])
        assert pa.pop("ks")[:3] == pb.pop("ks") and pa == pb
        assert not b["pretrain"]["enabled"] and e7[f"lsa64_{reps}"]["pretrain"]["enabled"]


def test_row_config_hash_tracks_results_not_bookkeeping():
    cfg = load_config(REPO_ROOT / "configs" / "e1_gru.yaml")
    v = dict(variant_configs(cfg))["default"]
    h = row_config_hash(v, Condition())
    for key, val, changes in [("train.epochs", 2, True), ("model.type", "transformer", True),
                              ("features.use_face", True, True), ("data.exclude", [{"signer": 9}], True),
                              ("output.results_dir", "x", False), ("threads", 3, False), ("seeds", [0], False),
                              ("data.root", "C:/elsewhere", False), ("protocol.test_signers", [1], False),
                              ("model.transformer.d", 64, False)]:
        w = load_config(REPO_ROOT / "configs" / "e1_gru.yaml")
        set_by_path(w, key, val)
        wv = dict(variant_configs(w))["default"]
        assert (row_config_hash(wv, Condition()) != h) == changes, key
    assert row_config_hash(v, Condition(name="clean", fps=10)) != h


def test_overrides():
    cfg = load_config(REPO_ROOT / "configs" / "e1_gru.yaml", ["train.epochs=3", "seeds=[5]", "data.reps=1"])
    assert cfg["train"]["epochs"] == 3 and cfg["seeds"] == [5] and cfg["data"]["reps"] == 1
