"""Every experiment config loads, validates and expands to the planned number of jobs for 10 signers."""
import pytest

from landmark_signs.augment import AugmentConfig
from landmark_signs.features import FeatureConfig
from landmark_signs.models import build_model, model_spec
from landmark_signs.paths import REPO_ROOT
from landmark_signs.train import build_jobs, expand_conditions, load_config, variant_configs

CONFIGS = sorted(p for p in (REPO_ROOT / "configs").glob("*.yaml")
                 if p.name not in ("paths.yaml", "base.yaml") and not p.name.startswith("labels_"))
SIGNERS = list(range(1, 11))
# (variants, jobs, conditions per job)
EXPECTED = {
    "baseline_logreg": (1, 10, 1), "baseline_dtw": (1, 10, 1),
    "e1_gru": (1, 30, 1), "e1_transformer": (1, 30, 1),
    "e2_learning_curve": (2, 2 * 6 * 5 * 2, 1),
    "e3_robustness": (2, 60, 27), "e4_viewpoint": (2, 60, 3), "e5_ablations": (7, 210, 1),
    "e6_alphabet": (2, 60, 1),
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


def test_overrides():
    cfg = load_config(REPO_ROOT / "configs" / "e1_gru.yaml", ["train.epochs=3", "seeds=[5]", "data.reps=1"])
    assert cfg["train"]["epochs"] == 3 and cfg["seeds"] == [5] and cfg["data"]["reps"] == 1
