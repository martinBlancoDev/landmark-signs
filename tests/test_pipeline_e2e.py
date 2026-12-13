"""End-to-end: synthetic contract dataset -> features -> LOSO / learning curve / E3 / E4 -> results CSV, resumable."""
import importlib.util

import numpy as np
import pandas as pd
import pytest

import torch
from synthetic import make_dataset

import landmark_signs.train as train_mod
from landmark_signs.aggregate import aggregate, load_results
from landmark_signs.data import load_sequence
from landmark_signs.paths import REPO_ROOT
from landmark_signs.train import (
    RESULT_COLUMNS,
    ResultsLock,
    load_checkpoint,
    predict_sequence,
    run_experiment,
    train_neural,
)


def read(cfg):
    return pd.read_csv(f"{cfg['output']['results_dir']}/{cfg['experiment']}.csv",
                       dtype={"config_hash": str, "init_key": str})


@pytest.fixture(scope="module")
def tasks_root(tmp_path_factory):
    """A second extraction of the same recordings (other noise), signer 4 not extracted."""
    root = tmp_path_factory.mktemp("tasks")
    make_dataset(root, n_classes=4, n_reps=2, cameras=(0,), seed=1, signers=(1, 2, 3))
    return root


@pytest.fixture(scope="module")
def lsa64_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("lsa64")
    make_dataset(root, n_signers=3, n_classes=6, n_reps=2, task="LSA64", seed=2)
    return root


def test_loso_gru_rows_resume_and_aggregate(make_cfg, tmp_path):
    cfg = make_cfg("e1_gru.yaml", {"protocol.test_signers": [1, 2]})
    new = run_experiment(cfg)
    assert len(new) == 2
    df = read(cfg)
    assert list(df.columns) == RESULT_COLUMNS and len(df) == 2 and (df["status"] == "ok").all()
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
    assert len(run_experiment(cfg)) == 0 and len(read(cfg)) == 2
    # a changed setting is NOT mistaken for a finished row: new config_hash -> the jobs run again
    cfg["train"]["epochs"] = 1
    assert len(run_experiment(cfg)) == 2
    df = read(cfg)
    assert len(df) == 4 and df["config_hash"].nunique() == 2
    # aggregation keeps only the rows of the current config (epochs=1)
    rows = load_results(tmp_path / "results" / "e1_gru.csv", cfg)
    assert len(rows) == 2 and (rows["epochs_run"] == 1).all()
    s = aggregate(tmp_path / "results" / "e1_gru.csv")  # without a config: latest hash per (variant, condition)
    assert len(s) == 1 and s["n_folds"].iloc[0] == 2 and s["n_seeds"].iloc[0] == 1


def _cli_main():
    spec = importlib.util.spec_from_file_location("run_experiment", REPO_ROOT / "scripts" / "run_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main


def test_cli_scratch_vs_canonical(synth_root, tmp_path):
    """scripts/run_experiment.py main() in-process (a subprocess would re-import torch: ~20 s on this laptop)."""
    out = tmp_path / "cli"
    sets = [
        f"data.root={synth_root.as_posix()}", f"output.results_dir={(out / 'results').as_posix()}",
        f"output.confusion_dir={(out / 'confusion').as_posix()}", f"output.logs_dir={(out / 'logs').as_posix()}",
        f"output.results_raw={(out / 'raw').as_posix()}", f"output.cache_root={(out / 'cache').as_posix()}",
        f"output.checkpoints_root={(out / 'ckpt').as_posix()}", "seeds=[0]",
        "model.logreg.C=[1.0]", "data.exclude=[{signer: 1, label_idx: 0}]",
    ]
    argv = ["--config", str(REPO_ROOT / "configs" / "baseline_logreg.yaml")]
    for s in sets:
        argv += ["--set", s]
    main = _cli_main()
    canonical = out / "results" / "baseline_logreg.csv"
    # --set without --canonical -> scratch file only
    assert main(argv) == 0
    scratch = list((out / "results" / "scratch").glob("baseline_logreg__*.csv"))
    assert len(scratch) == 1 and not canonical.exists()
    assert list((out / "logs" / "scratch").glob("baseline_logreg__*.log"))
    # --canonical -> the canonical file
    assert main(argv + ["--canonical", "--dry-run"]) == 0 and not canonical.exists()
    assert main(argv + ["--canonical"]) == 0
    df = pd.read_csv(canonical)
    assert len(df) == 4 and (df["model"] == "logreg").all()
    assert df["top1"].mean() > 0.5  # the synthetic classes are easy
    n_test = df.set_index("fold")["n_test"]
    assert n_test["S01"] == 6 and n_test["S02"] == 8  # the excluded (signer 1, sign 0) rows are gone
    assert main(argv + ["--canonical"]) == 0 and len(pd.read_csv(canonical)) == 4  # resumed


def test_empty_test_fold_is_recorded_and_lock_blocks_second_run(make_cfg):
    cfg = make_cfg("baseline_logreg.yaml", {"protocol.test_signers": [1, 2], "model.logreg.C": [1.0],
                                            "data.exclude": [{"signer": 1}]})
    run_experiment(cfg)
    df = read(cfg).set_index("fold")
    assert df.loc["S01", "status"] == "no_test_data" and np.isnan(df.loc["S01", "top1"])
    assert df.loc["S02", "status"] == "ok"
    assert len(run_experiment(cfg)) == 0  # not retried
    cfg["protocol"]["test_signers"] = [1, 2, 3]  # a new fold is added without touching the old rows
    assert len(run_experiment(cfg)) == 1 and len(read(cfg)) == 3
    csv = f"{cfg['output']['results_dir']}/{cfg['experiment']}.csv"
    from pathlib import Path

    with ResultsLock(Path(csv + ".lock")):
        with pytest.raises(RuntimeError, match="another process"):
            run_experiment(cfg)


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


def test_exact_step_budget_and_constant_batch():
    rng = np.random.default_rng(0)
    n, B, T, D = 5, 2, 8, 6
    X = rng.normal(size=(n, B, T, D)).astype(np.float16)
    M = np.ones((n, B, T), bool)
    y = np.arange(n) % 3
    model_cfg = {"type": "gru", "d": 16, "gru_hidden": 8, "gru_layers": 1, "pool": 2}
    tcfg = {"epochs": 99, "steps_budget": 7, "batch_size": 4, "lr": 1e-3, "weight_decay": 0.0, "warmup_steps": 2,
            "early_stopping": {"enabled": False}}
    _, info = train_neural(X, M, y, None, None, None, model_cfg, tcfg, 3, seed=0)
    assert info["steps_run"] == 7  # exactly the budget (not rounded up to whole epochs)
    _, info = train_neural(X, M, y, None, None, None, model_cfg, {**tcfg, "steps_budget": None, "epochs": 2}, 3, 0)
    assert info["steps_run"] == 2 * 2 and info["epochs_run"] == 2  # ceil(5 / 4) = 2 steps per epoch


def test_degradations_cameras_and_checkpoint_reuse(make_cfg, tmp_path, monkeypatch):
    common = {"protocol.test_signers": [4], "train.epochs": 1}
    run_experiment(make_cfg("e1_gru.yaml", common))
    cfg = make_cfg("e3_robustness.yaml", {
        **common, "variants": [{"name": "gru", "model": {"type": "gru"}}],
        "eval.conditions": [{"name": "clean"}, {"name": "test_cam1", "camera": 1}],
        "eval.grid": {"fps": [25, 10], "hand_dropout": [0.0, 0.3], "jitter": [0.02]}})
    run_experiment(cfg, dry_run=True)  # the dry-run already knows the E1 checkpoint will be reused
    assert "dry-run summary: 1 pending jobs: {'reuse': 1}" in (tmp_path / "logs" / "e3_robustness.log").read_text(
        encoding="utf-8")
    run_experiment(cfg)
    df = read(cfg)
    assert len(df) == 2 + 4
    assert (df["checkpoint_reused"] == 1).all()  # same training setup as the E1 run -> no retraining
    e1 = pd.read_csv(tmp_path / "results" / "e1_gru.csv")
    assert df["train_key"].nunique() == 1 and df["train_key"].iloc[0] == e1["train_key"].iloc[0]
    clean = df.set_index("condition")
    assert np.isclose(clean.loc["clean", "top1"], e1["top1"].iloc[0])
    assert clean.loc["test_cam1", "test_cameras"] == 1
    # different code -> different training key -> the E1 checkpoint is NOT reused
    monkeypatch.setattr(train_mod, "code_fingerprint", lambda: "changed-code")
    cfg2 = make_cfg("e3_robustness.yaml", {**common, "experiment": "e3_other_code",
                                           "variants": [{"name": "gru", "model": {"type": "gru"}}],
                                           "eval.conditions": [{"name": "clean"}], "eval.grid": None})
    run_experiment(cfg2)
    df2 = read(cfg2)
    assert (df2["checkpoint_reused"] == 0).all() and df2["train_key"].iloc[0] != e1["train_key"].iloc[0]


def test_extractor_shift_conditions(make_cfg, tasks_root, tmp_path):
    cfg = make_cfg("e5_ablations.yaml", {"protocol.test_signers": [1, 4], "train.epochs": 1,
                                         "variants": [{"name": "hands_pose"}],
                                         "data.sources.tasks": str(tasks_root)})
    run_experiment(cfg)
    df = read(cfg).set_index(["fold", "condition"])
    assert len(df) == 2 * 3
    for c in ("clean", "provided_matched", "tasks_clean"):
        assert df.loc[("S01", c), "status"] == "ok" and df.loc[("S01", c), "n_test"] == 8
    assert df.loc[("S04", "clean"), "status"] == "ok"  # signer 4 has no Tasks extraction:
    for c in ("provided_matched", "tasks_clean"):
        assert df.loc[("S04", c), "status"] == "no_test_data" and np.isnan(df.loc[("S04", c), "top1"])
    preds = np.load(next((tmp_path / "raw" / "e5_ablations").glob("*S01*tasks_clean.npz")))
    assert all("S01" in str(x) for x in preds["path"])  # read from the Tasks root
    # no Tasks root at all -> no_test_data rows, the run does not fail
    cfg2 = make_cfg("e5_ablations.yaml", {"experiment": "e5_no_tasks", "protocol.test_signers": [1],
                                          "model.type": "logreg", "model.logreg.C": [1.0],
                                          "variants": [{"name": "hands_pose"}],
                                          "data.sources.tasks": str(tmp_path / "missing")})
    run_experiment(cfg2)
    st = read(cfg2).set_index("condition")["status"]
    assert st["clean"] == "ok" and st["tasks_clean"] == "no_test_data" and st["provided_matched"] == "no_test_data"


def test_e7_pretrain_finetune_and_reuse(make_cfg, lsa64_root, tmp_path):
    lc = {"augment.bank_size": 2, "train.steps_budget": 4, "train.warmup_steps": 1, "protocol.ks": [1],
          "protocol.n_draws": 1, "protocol.n_test_signers": 1}
    pre = {"pretrain.data.root": str(lsa64_root), "pretrain.train.epochs": 2, "pretrain.augment.bank_size": 2}
    cfg = make_cfg("e7_lsa64_pretrain.yaml", {**lc, **pre})
    run_experiment(cfg)
    df = read(cfg)
    assert len(df) == 4 and (df["status"] == "ok").all()
    pt, sc = df[df["variant"].str.startswith("lsa64")], df[df["variant"].str.startswith("scratch")]
    assert sc["init_key"].isna().all() and pt["init_key"].nunique() == 1  # one pretraining, shared
    ck_path = tmp_path / "ckpt" / f"pretrain_gru_{pt['init_key'].iloc[0]}.pt"
    ck = torch.load(ck_path, weights_only=True)
    assert ck["n_classes"] == 64 and ck["kind"] == "pretrain" and ck["task"] == "LSA64"
    assert (pt["n_params"] == sc["n_params"].iloc[0]).all()  # same architecture, 23-class head
    # E2 with the same settings has the same training keys as the scratch variants -> reuses those checkpoints
    e2 = make_cfg("e2_learning_curve.yaml", lc)
    run_experiment(e2)
    d2 = read(e2)
    assert (d2["checkpoint_reused"] == 1).all() and set(d2["train_key"]) == set(sc["train_key"])
    # another E7 run finds every checkpoint by key, including the pretrained one (dry-run says so)
    cfg3 = make_cfg("e7_lsa64_pretrain.yaml", {**lc, **pre, "experiment": "e7_again"})
    run_experiment(cfg3, dry_run=True)
    logtxt = (tmp_path / "logs" / "e7_again.log").read_text(encoding="utf-8")
    assert "{'reuse': 2, 'reuse + pretrained reuse': 2}" in logtxt
    mtime = ck_path.stat().st_mtime_ns
    run_experiment(cfg3)
    assert (read(cfg3)["checkpoint_reused"] == 1).all() and ck_path.stat().st_mtime_ns == mtime
    # a new fine-tuning setting (other step budget) trains new fine-tuned models from the SAME pretrained checkpoint
    cfg4 = make_cfg("e7_lsa64_pretrain.yaml", {**lc, **pre, "experiment": "e7_budget3", "train.steps_budget": 3,
                                               "variants": [{"name": "lsa64_reps_all", "pretrain": {"enabled": True}}]})
    run_experiment(cfg4)
    d4 = read(cfg4)
    assert (d4["checkpoint_reused"] == 0).all() and (d4["init_key"] == pt["init_key"].iloc[0]).all()
    assert "pretrained checkpoint found by key" in (tmp_path / "logs" / "e7_budget3.log").read_text(encoding="utf-8")
    assert ck_path.stat().st_mtime_ns == mtime


def test_transformer_and_dtw_quick(make_cfg):
    cfg = make_cfg("e1_transformer.yaml", {"protocol.test_signers": [1], "train.epochs": 1})
    assert len(run_experiment(cfg)) == 1
    cfg = make_cfg("baseline_dtw.yaml", {"protocol.test_signers": [1, 2], "model.dtw.max_test": 5})
    run_experiment(cfg)
    df = read(cfg)
    assert len(df) == 2 and (df["n_test"] == 5).all() and df["top1"].mean() > 0.5
