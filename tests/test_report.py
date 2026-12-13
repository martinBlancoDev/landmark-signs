"""Tests for landmark_signs.report on small synthetic results CSVs (no real data needed).

Rows of experiments aggregated by config hash get the hash the current repo config expects
(train.expected_config_hashes), so the tests also check that stale rows are dropped.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from landmark_signs import report as R
from landmark_signs.paths import REPO_ROOT

CONFIGS = REPO_ROOT / "configs"


def expected_hash(exp: str, variant: str = "default", condition: str = "clean") -> str:
    from landmark_signs.train import expected_config_hashes, load_config

    return expected_config_hashes(load_config(CONFIGS / f"{exp}.yaml"))[(variant, condition)]


def make_rows(exp: str, folds: dict[str, float], seeds=(0, 1, 2), variant: str = "default",
              condition: str = "clean", config_hash: str | None = None, k: int | None = None,
              seed_noise: float = 0.0, confusion_dir: Path | None = None) -> list[dict]:
    """One row per (fold, seed); top1 = folds[fold] + seed_noise * (seed - 1)."""
    h = config_hash if config_hash is not None else expected_hash(exp, variant, condition)
    rows = []
    for i, (fold, acc) in enumerate(folds.items()):
        signer = int(re.match(r"S(\d+)", fold).group(1))
        for s in seeds:
            a = acc + seed_noise * (s - 1)
            cm_file = ""
            if confusion_dir is not None:
                confusion_dir.mkdir(parents=True, exist_ok=True)
                cm = np.diag([4, 4, 4]) + np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]])
                f = confusion_dir / f"{variant}__{fold}__s{s}__{condition}.csv"
                pd.DataFrame(cm, index=["A", "B", "C"], columns=["A", "B", "C"]).to_csv(f)
                cm_file = f.relative_to(confusion_dir.parents[2]).as_posix()
            rows.append({
                "experiment": exp, "variant": variant, "fold": fold, "seed": s, "condition": condition,
                "config_hash": h, "status": "ok", "test_signer": signer, "k": "" if k is None else k,
                "draw": "" if k is None else int(fold.endswith("d1")), "top1": a, "top5": min(1.0, a + 0.05),
                "macro_f1": a - 0.01, "n_params": 700695, "infer_ms_per_seq": 5.0, "feat_ms_per_seq": 2.0,
                "train_time_s": 120.0, "timestamp": f"2026-12-13T10:{i:02d}:{s:02d}", "confusion_file": cm_file})
    return rows


def write_csv(results: Path, exp: str, rows: list[dict]) -> Path:
    results.mkdir(parents=True, exist_ok=True)
    p = results / f"{exp}.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


FOLDS10 = {f"S{s:02d}": 0.80 + 0.015 * s for s in range(1, 11)}   # 0.815 ... 0.95


@pytest.fixture(scope="module")
def empty_report(tmp_path_factory):
    return R.load_report(tmp_path_factory.mktemp("results_empty"), CONFIGS)


# ------------------------------------------------------------------------------------------------- names
def test_num_word_and_camel():
    assert R.num_word(0) == "Zero" and R.num_word(25) == "TwentyFive" and R.num_word(50) == "Fifty"
    assert R.camel("fps25_hd10_j0") == "FpsTwentyFiveHdTenJZero"
    assert R.camel("test_cam1") == "TestCamOne"
    assert R.camel("lsa64_reps_1") == "LsaRepsOne"
    assert R.camel("gru") == "GRU"
    with pytest.raises(ValueError):
        R.check_macro_name("E1GRU")


def test_formatting():
    assert R.fmt_num(0.93434) == "93.4"
    assert R.fmt_num(-0.0001) == "0.0"
    assert R.fmt_num(float("nan")) == R.NA
    assert R.fmt_signed(0.023) == "+2.3" and R.fmt_signed(-0.023) == "-2.3"


# ------------------------------------------------------------------------------------- missing experiments
def test_missing_experiments_give_tbd(empty_report):
    M = R.build_macros(empty_report)
    assert M.value("EoneGRUTopOne") == R.TBD
    assert M.value("EtwoRepsAllKThreeTopOne") == R.TBD
    assert M.value("EthreeGRUFpsTenHdZeroJZeroTopOne") == R.TBD
    assert M.value("EthreeGRUCleanTopOne") == R.TBD
    assert M.value("EfiveHandsOnlyCleanDeltaTopOne") == R.TBD
    assert M.value("EsevenGainRepsAllKOneTopOne") == R.TBD
    assert M.value("EtwoKatNinety") == R.TBD
    # the only non-CSV numbers: the published, cited VTN-PF results
    non_tbd = {n for n, (v, _) in M.items.items() if R.TBD not in v}
    assert non_tbd == {"PublishedVTNPFTopOne", "PublishedVTNPFTopFive"}
    assert any("no results yet" in w for w in empty_report.warnings)


def test_numbers_tex_is_valid(empty_report):
    tex = R.render_numbers_tex(R.build_macros(empty_report))
    names = re.findall(r"^\\newcommand\{\\([^}]*)\}", tex, flags=re.M)
    assert len(names) == len(set(names)) > 1000
    assert all(re.fullmatch(r"[A-Za-z]+", n) for n in names)
    # every macro listed in the contract README exists
    readme = (REPO_ROOT / "paper" / "generated" / "README.md").read_text(encoding="utf-8")
    for n in ("EoneBestModel", "EtwoKatNinety", "PublishedVTNPFTopOne", "DetCorrSignerPearson",
              "EoneCleanGRUDeltaTopOne", "EoneGRUMinusTransformerTopOne", "EoneBestMinusPublishedTopOne"):
        assert n in names and n in readme
    # names documented as patterns in the README
    for n in ("EoneGRUTopOne", "BaselineLogregTopOneCILo", "EthreeGRUExtractorGapTopOne", "EfourTrainAllTestCamTwoTopOne",
              "EfiveHandDropoutStrongTasksCleanTopOne", "EsixTransformerMacroFOne", "EsevenLsaRepsOneKThreeTopOne",
              "EtwoRepsOneKNineTopOneStd", "DetTTwoCamZeroTwoHands", "EoneGRUSignerNineTopOne", "EoneGRUInferMs"):
        assert n in names
    # braces balanced on every line
    for line in tex.splitlines():
        if line.startswith("\\newcommand"):
            body = line.split("%")[0]
            assert body.count("{") == body.count("}"), line


# ---------------------------------------------------------------------------------------- real values
def test_macros_match_independent_computation(tmp_path):
    res = tmp_path / "results"
    write_csv(res, "e1_gru", make_rows("e1_gru", FOLDS10, seed_noise=0.01))
    rep = R.load_report(res, CONFIGS)
    g = rep.group("e1_gru")
    assert g.status == "complete" and g.n_done == 30
    M = R.build_macros(rep)
    vals = np.array(list(FOLDS10.values()))           # seed noise averages out within a fold
    hw = stats.t.ppf(0.975, 9) * vals.std(ddof=1) / np.sqrt(10)
    assert M.value("EoneGRUTopOne") == f"{vals.mean() * 100:.1f}"
    assert M.value("EoneGRUTopOneStd") == f"{vals.std(ddof=1) * 100:.1f}"
    assert M.value("EoneGRUTopOneCILo") == f"{(vals.mean() - hw) * 100:.1f}"
    assert M.value("EoneGRUTopOneCIHi") == f"{(vals.mean() + hw) * 100:.1f}"
    assert M.value("EoneGRUNFolds") == "10" and M.value("EoneGRUNSeeds") == "3"
    assert M.value("EoneGRUWorstSigner") == "S01" and M.value("EoneGRUBestSigner") == "S10"
    assert M.value("EoneGRUSignerTenTopOne") == "95.0"
    assert M.value("EoneGRUParamsM") == "0.70"
    assert M.value("EoneBestModel").startswith("GRU")      # Transformer missing -> GRU is best, marked partial
    assert M.value("EoneBestModel").endswith(R.PARTIAL)
    assert M.value("EoneBestMinusPublishedTopOne").startswith(f"{(vals.mean() - 0.9343) * 100:+.1f}"[:3])


def test_partial_and_stale_rows(tmp_path):
    res = tmp_path / "results"
    rows = make_rows("e1_gru", {"S01": 0.9, "S02": 0.8}, seeds=(0,))
    rows += make_rows("e1_gru", {"S03": 0.1}, seeds=(0,), config_hash="stale0000000")  # old config: ignored
    write_csv(res, "e1_gru", rows)
    rep = R.load_report(res, CONFIGS)
    g = rep.group("e1_gru")
    assert g.status == "partial" and g.n_done == 2
    M = R.build_macros(rep)
    assert M.value("EoneGRUTopOne") == "85.0" + R.PARTIAL
    assert any("partial" in w for w in rep.warnings)


def test_baselines_aggregated_by_their_own_hash(tmp_path):
    res = tmp_path / "results"
    old = make_rows("baseline_logreg", {"S01": 0.5}, seeds=(0,), config_hash="old111111111")
    new = make_rows("baseline_logreg", FOLDS10, seeds=(0, 1, 2), config_hash="old222222222")
    for r in new:  # the latest hash wins
        r["timestamp"] = r["timestamp"].replace("T10", "T11")
    write_csv(res, "baseline_logreg", old + new)
    rep = R.load_report(res, CONFIGS)
    g = rep.group("baseline_logreg")
    assert g.status == "complete"
    assert R.build_macros(rep).value("BaselineLogregTopOne") == f"{np.mean(list(FOLDS10.values())) * 100:.1f}"
    assert "own latest config_hash" in rep.experiments["baseline_logreg"].note


def test_learning_curve_macros(tmp_path):
    res = tmp_path / "results"
    rows = []
    accs = {1: 0.5, 2: 0.7, 3: 0.82, 5: 0.88, 7: 0.91, 9: 0.93}
    for k, a in accs.items():
        folds = {f"S{t:02d}_k{k}_d{d}": a + 0.01 * d for t in (1, 3, 5, 7, 9) for d in (0, 1)}
        rows += make_rows("e2_learning_curve", folds, seeds=(0,), variant="reps_all", k=k)
        rows += make_rows("e2_learning_curve", folds, seeds=(0,), variant="reps_1", k=k)
    write_csv(res, "e2_learning_curve", rows)
    rep = R.load_report(res, CONFIGS)
    assert rep.experiments["e2_learning_curve"].status == "complete"
    M = R.build_macros(rep)
    assert M.value("EtwoRepsAllKOneTopOne") == "50.5"
    assert M.value("EtwoKatNinety") == "7" and M.value("EtwoRepsAllKatEighty") == "3"
    assert M.value("EtwoNTestSigners") == "5" and M.value("EtwoNDraws") == "2"
    assert M.value("EtwoRepsAllMinusRepsOneKThreeTopOne") == "0.0"
    curve = R.learning_curve(rep, "e2_learning_curve", "reps_all")
    assert list(curve["k"]) == [1, 2, 3, 5, 7, 9]


# --------------------------------------------------------------------------------------------- helpers
def test_paired_diff_and_k_at():
    a = R.Group("x", "default", "clean", None, "A", 2, pd.DataFrame({"fold": ["S01", "S02"], "top1": [0.9, 0.8]}))
    b = R.Group("x", "default", "clean", None, "B", 2, pd.DataFrame({"fold": ["S01", "S02"], "top1": [0.7, 0.7]}))
    d = R.paired_diff(a, b)
    assert d["n"] == 2 and d["mean"] == pytest.approx(0.15)
    assert R.k_at(pd.Series({1: 0.5, 3: 0.91, 5: 0.89}), 0.9) == 3
    assert R.k_at(pd.Series({1: 0.5}), 0.9) is None


def test_top_confusions():
    cm = np.array([[8, 2, 0], [0, 10, 0], [1, 0, 9]])
    top = R.top_confusions(cm, ["A", "B", "C"], n=5)
    assert list(zip(top["true"], top["pred"])) == [("A", "B"), ("C", "A")]
    assert top.loc[0, "rate"] == pytest.approx(0.2)
    pairs = R.top_confused_pairs(cm, ["A", "B", "C"])
    assert pairs.loc[0, "count"] == 2


# ---------------------------------------------------------------------------------------------- tables
def _check_tabular(tex: str) -> None:
    assert "\\begin{tabular}" in tex and "\\toprule" in tex and "\\bottomrule" in tex and "\\end{tabular}" in tex
    colspec = re.search(r"\\begin\{tabular\}\{([^}]*)\}", tex).group(1)
    ncols = len(re.findall(r"[lcrp]", colspec))
    body = tex.split("\\toprule", 1)[1].split("\\bottomrule", 1)[0]
    for line in body.splitlines():
        line = line.strip()
        if line.endswith("\\\\"):
            assert line.count(" & ") == ncols - 1, line


def test_tables_render_with_missing_experiments(empty_report):
    tables = R.build_tables(empty_report)
    assert set(tables) == {"tab_main", "tab_robustness", "tab_viewpoint", "tab_ablations", "tab_alphabet",
                           "tab_sensitivity", "tab_learning_curve"}
    for t in tables.values():
        tex = t.to_latex()
        _check_tabular(tex)
        assert R.TBD in tex
    main = tables["tab_main"].to_latex()
    assert "93.43" in main and "\\cite{stassi2022lsuds}" in main and "Reported in" in main


def test_tables_render_with_values(tmp_path):
    res = tmp_path / "results"
    write_csv(res, "e1_gru", make_rows("e1_gru", FOLDS10))
    rep = R.load_report(res, CONFIGS)
    t = R.table_main(rep)
    tex = t.to_latex()
    _check_tabular(tex)
    mean = np.mean(list(FOLDS10.values())) * 100
    assert f"{mean:.1f} $\\pm$" in tex
    assert "0.70M" in tex
    assert t.frame.shape[1] == 8 and "[TBD]" in t.frame.to_string()


# ------------------------------------------------------------------------------------------- write_all
def test_write_all_is_idempotent(tmp_path):
    res = tmp_path / "results"
    write_csv(res, "e1_gru", make_rows("e1_gru", FOLDS10, confusion_dir=res / "confusion" / "e1_gru"))
    out = R.OutputPaths(numbers=tmp_path / "gen" / "numbers.tex", tables=tmp_path / "tables",
                        figures_pdf=tmp_path / "figs", figures_png=tmp_path / "png", summary=tmp_path / "summary.md")
    rep = R.load_report(res, CONFIGS)
    R.write_all(rep, out, figures=False)
    first = {p: p.read_bytes() for p in [out.numbers, out.summary, *out.tables.glob("*.tex")]}
    R.write_all(R.load_report(res, CONFIGS), out, figures=False)
    second = {p: p.read_bytes() for p in first}
    assert first == second
    assert "E1 LOSO" in out.summary.read_text(encoding="utf-8")


def test_figures_written_with_partial_results(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    res = tmp_path / "results"
    write_csv(res, "e1_gru", make_rows("e1_gru", {"S01": 0.9, "S02": 0.8},
                                       confusion_dir=res / "confusion" / "e1_gru"))
    out = R.OutputPaths(numbers=tmp_path / "gen" / "numbers.tex", tables=tmp_path / "tables",
                        figures_pdf=tmp_path / "figs", figures_png=tmp_path / "png", summary=tmp_path / "summary.md")
    rep = R.load_report(res, CONFIGS)
    written = R.write_all(rep, out, figures=True)
    names = {p.stem for p in written["figures"]}
    assert names == set(R.FIGURE_BUILDERS)
    assert all(p.stat().st_size > 1000 for p in written["figures"])
    assert not any("failed" in w for w in rep.warnings), rep.warnings
