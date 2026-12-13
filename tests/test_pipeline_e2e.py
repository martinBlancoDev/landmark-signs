"""End-to-end: synthetic contract dataset -> features -> LOSO / learning curve / E3 / E4 -> results CSV, resumable."""
import importlib.util

import numpy as np
import pandas as pd

from landmark_signs.paths import REPO_ROOT
from landmark_signs.data import load_sequence
from landmark_signs.train import RESULT_COLUMNS, load_checkpoint, predict_sequence, run_experiment


def read(cfg):
    return pd.read_csv(f"{cfg['output']['results_dir']}/{cfg['experiment']}.csv")


def test_loso_gru_rows_and_resume(make_cfg, tmp_path):
    cfg = make_cfg("e1_gru.yaml", {"protocol.test_signers": [1, 2]})
    new = run_experiment(cfg)
    assert len(new) == 2
    df = read(cfg)
    assert list(df.columns) == RESULT_COLUMNS and len(df) == 2
    assert set(df["fold"]) == {"S01", "S02"} and (df["condition"] == "clean").all()
    assert df["top1"].between(0, 1).all() and df["top5"].ge(df["top1"]).all()
    assert (df["n_params"] < 1_000_000).all() and (df["infer_ms_per_seq"] > 0).all()
    assert (df["n_train"] == 2 * 4 * 2).all() and (df["n_test"] == 4 * 2).all()  # 2 train signers, 1 val signer
    assert (tmp_path / "logs" / "e1_gru.log").read_text(encoding="utf-8").count("ETA") == 2
    cm = pd.read_csv(df["confusion_file"].iloc[0], index_col=0)
    assert cm.shape == (23, 23) and cm.to_numpy().sum() == 8
    assert len(list((tmp_path / "raw" / "e1_gru").glob("*.npz"))) == 2
    ckpts = sorted((tmp_path / "ckpt").glob("gru_*.pt"))
    assert len(ckpts) == 2
    model, fcfg, std, meta = load_checkpoint(ckpts[0])
    assert meta["n_classes"] == 23 and fcfg.T == 32 and len(std.mean) == meta["in_dim"]
    seq = load_sequence(f"{cfg['data']['root']}/T2/cam0/T2_S01_sign02_r1_cam0.npz")
    p = predict_sequence(model, fcfg, std, seq)  # the demo's inference path
    assert p.shape == (23,) and np.isclose(p.sum(), 1.0, atol=1e-5)
    # resume: nothing new is run, nothing is appended
    assert len(run_experiment(cfg)) == 0
    assert len(read(cfg)) == 2
    # a new fold is added without touching the old rows
    cfg["protocol"]["test_signers"] = [1, 2, 3]
    assert len(run_experiment(cfg)) == 1 and len(read(cfg)) == 3


def _cli_main():
    spec = importlib.util.spec_from_file_location("run_experiment", REPO_ROOT / "scripts" / "run_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main


def test_cli_logreg_baseline(synth_root, tmp_path):
    """scripts/run_experiment.py main() in-process (a subprocess would re-import torch: ~20 s on this laptop)."""
    out = tmp_path / "cli"
    sets = [
        f"data.root={synth_root.as_posix()}", f"output.results_dir={(out / 'results').as_posix()}",
        f"output.confusion_dir={(out / 'confusion').as_posix()}", f"output.logs_dir={(out / 'logs').as_posix()}",
        f"output.results_raw={(out / 'raw').as_posix()}", f"output.cache_root={(out / 'cache').as_posix()}",
        f"output.checkpoints_root={(out / 'ckpt').as_posix()}",
    ]
    sets += ["model.logreg.C=[1.0]", "data.exclude=[{signer: 1, label_idx: 0}]"]
    argv = ["--config", str(REPO_ROOT / "configs" / "baseline_logreg.yaml")]
    for s in sets:
        argv += ["--set", s]
    main = _cli_main()
    assert main(argv + ["--dry-run"]) == 0 and not (out / "results" / "baseline_logreg.csv").exists()
    assert main(argv) == 0
    df = pd.read_csv(out / "results" / "baseline_logreg.csv")
    assert len(df) == 4 and (df["model"] == "logreg").all()
    assert df["top1"].mean() > 0.5  # the synthetic classes are easy
    n_test = df.set_index("fold")["n_test"]
    assert n_test["S01"] == 6 and n_test["S02"] == 8  # the excluded (signer 1, sign 0) rows are gone
    assert main(argv) == 0 and len(pd.read_csv(out / "results" / "baseline_logreg.csv")) == 4  # resumed
    assert "ETA" in (out / "logs" / "baseline_logreg.log").read_text(encoding="utf-8")


def test_learning_curve_protocol(make_cfg):
    cfg = make_cfg("e2_learning_curve.yaml", {
        "model.type": "logreg", "model.logreg.C": [1.0], "protocol.ks": [1, 3], "protocol.n_draws": 1,
        "protocol.n_test_signers": 2})
    run_experiment(cfg)
    df = read(cfg)
    assert len(df) == 2 * 2 * 1 * 2  # variants x test signers x draws x ks
    assert set(df["variant"]) == {"reps_all", "reps_1"} and set(df["k"]) == {1, 3}
    n = df.set_index(["variant", "fold"])["n_train"]
    for fold in df["fold"].unique():
        assert n[("reps_1", fold)] * 2 == n[("reps_all", fold)]  # 2 repetitions -> 1
    k3 = df[df["k"] == 3]
    assert (k3["val_signer"].isna()).all()  # k = all other signers -> no validation signer


def test_degradations_and_cameras_reuse_checkpoints(make_cfg, tmp_path):
    common = {"protocol.test_signers": [4], "train.epochs": 1}
    run_experiment(make_cfg("e1_gru.yaml", common))
    cfg = make_cfg("e3_robustness.yaml", {
        **common, "variants": [{"name": "gru", "model": {"type": "gru"}}],
        "eval.conditions": [{"name": "clean"}, {"name": "test_cam1", "camera": 1}],
        "eval.grid": {"fps": [25, 10], "hand_dropout": [0.0, 0.3], "jitter": [0.02]}})
    run_experiment(cfg)
    df = read(cfg)
    assert len(df) == 2 + 4
    assert (df["checkpoint_reused"] == 1).all()  # same training setup as the E1 run -> no retraining
    e1 = pd.read_csv(tmp_path / "results" / "e1_gru.csv")
    assert df["train_key"].nunique() == 1 and df["train_key"].iloc[0] == e1["train_key"].iloc[0]
    clean = df.set_index("condition")
    assert np.isclose(clean.loc["clean", "top1"], e1["top1"].iloc[0])
    assert clean.loc["test_cam1", "test_cameras"] == 1


def test_transformer_and_dtw_quick(make_cfg):
    cfg = make_cfg("e1_transformer.yaml", {"protocol.test_signers": [1], "train.epochs": 1})
    assert len(run_experiment(cfg)) == 1
    cfg = make_cfg("baseline_dtw.yaml", {"protocol.test_signers": [1, 2], "model.dtw.max_test": 5})
    run_experiment(cfg)
    df = read(cfg)
    assert len(df) == 2 and (df["n_test"] == 5).all() and df["top1"].mean() > 0.5
