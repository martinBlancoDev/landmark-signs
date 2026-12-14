"""Paper/report generation from results/*.csv (Sprint 3 analysis, item 3).

Every number produced here comes from results/*.csv through `landmark_signs.aggregate` (fold-level mean, std and
95% t-interval over folds; seed-level std). The only external numbers are the published VTN-PF results of
Stassi et al. 2022 (Sec. 9; docs/lsu_paper_facts.md), used once, in the clearly marked row of tab_main.

    rep = load_report()                     # read every experiment CSV that exists (partial results are fine)
    write_all(rep)                          # numbers.tex, tables, figures, docs/results_summary.md

Used by scripts/make_report.py (CLI) and analysis/results.ipynb (same functions, no duplicated logic).

Conventions
- A *group* is one (experiment, variant, condition[, k]) cell; it is `missing` (no ok rows), `partial` (fewer
  finished rows than the config expects) or `complete`. Missing -> \\textbf{[TBD]}; partial -> value + \\PartialMark.
- Rows are filtered to the current config_hash (computed from configs/<experiment>.yaml), except the baselines,
  whose rows carry an older config_hash (written before a config refactor): they are aggregated by their own most
  recent hash (aggregate.load_results without a config), see EXPERIMENTS below.
- LaTeX macro names contain letters only; digits are spelled out (k=3 -> KThree, cam0 -> CamZero).
"""
from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd
import yaml

from landmark_signs.aggregate import METRICS, ci95_halfwidth, load_results, summarize
from landmark_signs.paths import REPO_ROOT

log = logging.getLogger("landmark_signs.report")

# ============================================================================================== constants ==
N_LSU_SIGNERS = 10            # LSU-DS has 10 signers (S01-S10); LOSO "all" -> 10 folds
PUBLISHED_VTNPF = {"top1": 0.9343, "top5": 0.9958}   # Stassi et al. 2022, Sec. 9 (docs/lsu_paper_facts.md)
TBD = r"\textbf{[TBD]}"
PARTIAL = r"\PartialMark"
NA = "--"
MIDRULE = "\\midrule"
METRIC_TOKENS = {"top1": "TopOne", "top5": "TopFive", "macro_f1": "MacroFOne"}
METRIC_NAMES = {"top1": "top-1", "top5": "top-5", "macro_f1": "macro-F1"}
STAT_TOKENS = {"mean": "", "std_folds": "Std", "std_seeds": "StdSeeds", "ci95_lo": "CILo", "ci95_hi": "CIHi"}
STAT_NAMES = {"mean": "mean over folds (%)", "std_folds": "std over folds (pp)",
              "std_seeds": "std over seeds of the fold-averaged value (pp)", "ci95_lo": "95% CI lower bound (%)",
              "ci95_hi": "95% CI upper bound (%)"}

# LSU-DS T2 sign categories, Table 1 / Sec. 4.2 of Stassi et al. 2022 (docs/lsu_paper_facts.md).
T2_CATEGORY = {**{i: "a" for i in range(0, 3)}, **{i: "b" for i in range(3, 8)}, **{i: "c" for i in range(8, 13)},
               **{i: "d" for i in range(13, 18)}, **{i: "e" for i in range(18, 23)}}
CATEGORY_NAMES = {"a": "unimanual, no movement", "b": "unimanual, one movement",
                  "c": "unimanual, several movements", "d": "symmetric bimanual", "e": "asymmetric bimanual"}

# Figure style: reference palette of the dataviz skill (first three categorical slots validate all-pairs for
# colour-vision deficiencies; checked with validate_palette.js --pairs all). Colour follows the entity.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, BASELINE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SEQ_RAMP = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
MODEL_STYLE = {  # entity -> (colour, marker, label)
    "gru": (BLUE, "o", "1D-CNN + BiGRU"),
    "transformer": (ORANGE, "s", "Transformer"),
    "logreg": (AQUA, "D", "LogReg (summary stats)"),
    "dtw": (MUTED, "^", "1-NN DTW (hands)"),
}
SHORT_NAME = {"gru": "GRU", "transformer": "Transformer", "logreg": "LogReg", "dtw": "DTW"}
COL_W = 3.4   # inches, one IEEE/CVPR column
FULL_W = 7.0


@dataclass(frozen=True)
class ExpSpec:
    name: str                       # results/<name>.csv, configs/<name>.yaml
    prefix: str                     # LaTeX macro prefix
    title: str
    use_config_hash: bool = True    # False: aggregate by the CSV's own most recent config_hash
    variant_tokens: dict = field(default_factory=dict)
    model: str | None = None        # entity for colours (gru / transformer / logreg / dtw)


EXPERIMENTS: tuple[ExpSpec, ...] = (
    # The baseline rows carry an older config_hash than the current configs would give (written before a config
    # refactor that did not change the baselines): aggregate them by their own latest hash, without --config.
    ExpSpec("baseline_logreg", "BaselineLogreg", "Baseline: logistic regression on summary statistics",
            use_config_hash=False, model="logreg"),
    ExpSpec("baseline_dtw", "BaselineDTW", "Baseline: 1-NN DTW on hand features", use_config_hash=False,
            model="dtw"),
    ExpSpec("e1_gru", "EoneGRU", "E1 LOSO main result, 1D-CNN + BiGRU", model="gru"),
    ExpSpec("e1_transformer", "EoneTransformer", "E1 LOSO main result, Transformer", model="transformer"),
    ExpSpec("e1_sensitivity_clean", "EoneClean", "E1 sensitivity: S09 sign_12 (label noise) dropped",
            variant_tokens={"gru_clean": "GRU", "transformer_clean": "Transformer"}),
    ExpSpec("e2_learning_curve", "Etwo", "E2 learning curve (k training signers x repetitions)"),
    ExpSpec("e3_robustness", "Ethree", "E3 test-time robustness (fps, hand dropout, jitter, extractor shift)"),
    ExpSpec("e4_viewpoint", "Efour", "E4 viewpoint (train camera 0 / all, test camera 0/1/2)"),
    ExpSpec("e5_ablations", "Efive", "E5 ablations (inputs, normalization, mirroring, hand dropout)"),
    ExpSpec("e6_alphabet", "Esix", "E6 LSU-DS alphabet (T1, 28 letters)"),
    ExpSpec("e7_lsa64_pretrain", "Eseven", "E7 LSA64 pretraining vs scratch, k <= 3"),
)
SPEC = {s.name: s for s in EXPERIMENTS}


# ================================================================================================= names ==
_ONES = ("Zero One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve Thirteen Fourteen Fifteen Sixteen "
         "Seventeen Eighteen Nineteen").split()
_TENS = {2: "Twenty", 3: "Thirty", 4: "Forty", 5: "Fifty", 6: "Sixty", 7: "Seventy", 8: "Eighty", 9: "Ninety"}
_SPECIAL = {"gru": "GRU", "dtw": "DTW", "lsa64": "Lsa", "logreg": "Logreg"}


def num_word(n: int) -> str:
    """0 -> Zero, 25 -> TwentyFive, 100 -> OneHundred (macro names cannot contain digits)."""
    n = int(n)
    if n < 0:
        return "Minus" + num_word(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + (_ONES[n % 10] if n % 10 else "")
    return num_word(n // 100) + "Hundred" + (num_word(n % 100) if n % 100 else "")


def camel(name: str) -> str:
    """'test_cam1' -> 'TestCamOne', 'fps25_hd10_j0' -> 'FpsTwentyFiveHdTenJZero', 'lsa64_reps_1' -> 'LsaRepsOne'."""
    out = []
    for part in re.split(r"[_\-\s]+", str(name)):
        if not part:
            continue
        if part.lower() in _SPECIAL:
            out.append(_SPECIAL[part.lower()])
            continue
        for m in re.finditer(r"[A-Za-z]+|\d+", part):
            t = m.group()
            out.append(num_word(int(t)) if t.isdigit() else t[0].upper() + t[1:].lower())
    return "".join(out)


def check_macro_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(f"invalid LaTeX macro name {name!r} (letters only)")
    return name


# ============================================================================================ formatting ==
def _finite(x: Any) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def fmt_num(x: Any, decimals: int = 1, scale: float = 100.0) -> str:
    """Fraction -> percent string with `decimals` decimals ('-0.0' -> '0.0'); NA if undefined."""
    if not _finite(x):
        return NA
    s = f"{float(x) * scale:.{decimals}f}"
    return s[1:] if re.fullmatch(r"-0\.?0*", s) else s


def fmt_signed(x: Any, decimals: int = 1, scale: float = 100.0) -> str:
    s = fmt_num(x, decimals, scale)
    return s if s == NA or s.startswith("-") or float(s) == 0 else "+" + s


def tex_escape(s: str) -> str:
    return re.sub(r"([&%$#_{}])", r"\\\1", str(s))


# ================================================================================================ loading ==
@dataclass
class Group:
    exp: str
    variant: str
    condition: str
    k: int | None
    prefix: str
    n_expected: int
    rows: pd.DataFrame                     # ok rows of the current config_hash
    n_done: int = 0                        # finished (fold, seed) keys incl. status != ok (e.g. no_test_data)
    stats: dict = field(default_factory=dict)

    @property
    def status(self) -> str:
        if len(self.rows) == 0:
            return "missing"
        return "complete" if self.n_done >= self.n_expected else "partial"

    @property
    def label(self) -> str:
        k = f" k={self.k}" if self.k is not None else ""
        return f"{self.exp}/{self.variant}/{self.condition}{k}"

    def get(self, metric: str = "top1", stat: str = "mean") -> float:
        """A summary statistic (fraction). CI bounds of these bounded metrics are clipped to [0, 1]: with few folds
        the t-interval can cross 100%, which is reported as 100%."""
        v = float(self.stats.get(f"{metric}_{stat}", float("nan")))
        if stat in ("ci95_lo", "ci95_hi") and _finite(v):
            v = min(max(v, 0.0), 1.0)
        return v

    def fold_values(self, metric: str = "top1") -> pd.Series:
        """Seed-averaged value per fold unit (LOSO: test signer; learning curve: (test signer, draw) run)."""
        if len(self.rows) == 0:
            return pd.Series(dtype=float)
        return self.rows.groupby("fold")[metric].mean()

    def per_signer(self, metric: str = "top1") -> pd.DataFrame:
        """Per test signer: mean / min / max over seeds (and draws) of the fold value."""
        if len(self.rows) == 0:
            return pd.DataFrame(columns=["mean", "min", "max", "n"])
        g = self.rows.groupby("test_signer")[metric]
        return pd.DataFrame({"mean": g.mean(), "min": g.min(), "max": g.max(), "n": g.size()}).sort_index()


@dataclass
class Experiment:
    spec: ExpSpec
    csv: Path
    cfg: dict | None
    rows: pd.DataFrame
    groups: list[Group]
    exists: bool
    note: str = ""

    @property
    def status(self) -> str:
        st = {g.status for g in self.groups}
        if not self.groups or st == {"missing"}:
            return "missing"
        return "complete" if st == {"complete"} else "partial"


@dataclass
class Report:
    results_dir: Path
    configs_dir: Path
    experiments: dict[str, Experiment]
    detection: pd.DataFrame | None
    labels: dict[str, list[dict]]
    warnings: list[str] = field(default_factory=list)

    def group(self, exp: str, variant: str = "default", condition: str = "clean", k: int | None = None) -> Group:
        e = self.experiments[exp]
        for g in e.groups:
            if g.variant == variant and g.condition == condition and g.k == k:
                return g
        raise KeyError(f"no group {exp}/{variant}/{condition}/k={k}")

    def warn(self, msg: str) -> None:
        if msg not in self.warnings:
            self.warnings.append(msg)
            log.warning(msg)

    # -- E1 helpers ------------------------------------------------------------------------------------------
    def e1_groups(self) -> dict[str, Group]:
        return {"gru": self.group("e1_gru"), "transformer": self.group("e1_transformer")}

    def best_e1(self) -> tuple[str | None, Group | None]:
        """The E1 model with the higher mean top-1 (None if neither has results)."""
        cands = [(m, g) for m, g in self.e1_groups().items() if g.status != "missing"]
        if not cands:
            return None, None
        return max(cands, key=lambda mg: mg[1].get("top1"))


def _read_yaml(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_labels(configs_dir: Path) -> dict[str, list[dict]]:
    out = {}
    for task in ("T2", "T1", "LSA64"):
        p = configs_dir / f"labels_{task}.yaml"
        if p.exists():
            out[task] = sorted(_read_yaml(p)["labels"], key=lambda d: d["idx"])
    return out


def _expected_layout(cfg: dict) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    """[(variant, condition)] from the config (via train.expected_config_hashes) and the protocol layout."""
    from landmark_signs.train import expected_config_hashes, variant_configs  # lazy: imports torch

    hashes = expected_config_hashes(cfg)
    vcfgs = dict(variant_configs(cfg))
    layout = {}
    for vname, vcfg in vcfgs.items():
        p = vcfg.get("protocol", {})
        n_seeds = len(vcfg.get("seeds") or [0])
        if p.get("name", "loso") == "learning_curve":
            ts = p.get("test_signers", "auto")
            n_test = int(p.get("n_test_signers", 5)) if ts == "auto" else len(ts)
            layout[vname] = {"ks": [int(k) for k in p["ks"]], "per_group": n_test * int(p.get("n_draws", 2)) * n_seeds}
        else:
            ts = p.get("test_signers", "all")
            n_test = N_LSU_SIGNERS if ts == "all" else len(ts)
            layout[vname] = {"ks": [None], "per_group": n_test * n_seeds}
    return list(hashes.items()), layout


def _read_csv_retry(path: Path, reader: Callable[[], pd.DataFrame], tries: int = 3) -> pd.DataFrame:
    """CSVs of running experiments are appended to while we read them: retry a failed parse."""
    for i in range(tries):
        try:
            return reader()
        except Exception as e:  # noqa: BLE001 - a half-written last line can raise several pandas errors
            if i == tries - 1:
                raise
            log.info("retrying %s after %s", path.name, type(e).__name__)
            time.sleep(1.0)
    raise RuntimeError("unreachable")


def _group_prefix(spec: ExpSpec, variant: str, condition: str, k: int | None, multi_cond: bool) -> str:
    p = spec.prefix
    if variant != "default":
        p += spec.variant_tokens.get(variant, camel(variant))
    if multi_cond:
        p += camel(condition)
    if k is not None:
        p += "K" + num_word(k)
    return check_macro_name(p)


def load_experiment(spec: ExpSpec, results_dir: Path, configs_dir: Path, rep_warn: Callable[[str], None]
                    ) -> Experiment:
    csv = results_dir / f"{spec.name}.csv"
    cfg_path = configs_dir / f"{spec.name}.yaml"
    cfg = None
    if cfg_path.exists():
        from landmark_signs.train import load_config  # lazy: imports torch

        cfg = load_config(cfg_path)
    else:
        rep_warn(f"{spec.name}: config {cfg_path} not found; expected row counts unknown")

    # Expected groups (from the config: also defines the placeholders of experiments that have not run).
    expected: list[tuple[str, str, int | None, int]] = []
    if cfg is not None:
        pairs, layout = _expected_layout(cfg)
        for (variant, condition), _h in pairs:
            for k in layout[variant]["ks"]:
                expected.append((variant, condition, k, layout[variant]["per_group"]))

    rows = pd.DataFrame()
    note = ""
    if csv.exists():
        use_cfg = cfg if (spec.use_config_hash and cfg is not None) else None
        try:
            rows = _read_csv_retry(csv, lambda: load_results(csv, use_cfg))
        except Exception as e:  # noqa: BLE001
            rep_warn(f"{spec.name}: could not read {csv.name} ({type(e).__name__}: {e}); treated as missing")
            rows = pd.DataFrame()
        if len(rows):
            rows = rows[np.isfinite(rows["top1"].astype(float))].copy()
            rows["k"] = pd.to_numeric(rows["k"], errors="coerce")
            rows["test_signer"] = pd.to_numeric(rows["test_signer"], errors="coerce").astype("Int64")
        if not spec.use_config_hash:
            note = "aggregated by the CSV's own latest config_hash (rows predate the current config)"
            if cfg is not None and len(rows):
                from landmark_signs.train import expected_config_hashes

                cur = set(expected_config_hashes(cfg).values())
                if not set(rows["config_hash"]).issubset(cur):
                    note += f"; row hash {', '.join(sorted(set(rows['config_hash'])))} != current config"
        if use_cfg is None and spec.use_config_hash:
            note = "no config: aggregated by the CSV's latest config_hash"
    done = _done_keys(csv, rows) if csv.exists() else pd.DataFrame(columns=["variant", "condition", "k"])

    # Groups found in the CSV but not expected by the config (e.g. config edited) are kept, flagged.
    seen = set()
    if len(rows):
        for (v, c, k), _ in rows.groupby(["variant", "condition", rows["k"].fillna(-1)], dropna=False):
            seen.add((str(v), str(c), None if k == -1 else int(k)))
    exp_keys = {(v, c, k) for v, c, k, _ in expected}
    for v, c, k in sorted(seen - exp_keys, key=str):
        rep_warn(f"{spec.name}: group {v}/{c}/k={k} in the CSV is not in the config; kept, expected count unknown")
        expected.append((v, c, k, 0))

    conditions = {c for _, c, _, _ in expected}
    multi_cond = len(conditions) > 1
    groups = []
    for v, c, k, n_exp in expected:
        if len(rows):
            m = (rows["variant"] == v) & (rows["condition"] == c)
            m &= rows["k"].isna() if k is None else (rows["k"] == k)
            g_rows = rows[m].copy()
        else:
            g_rows = pd.DataFrame(columns=list(rows.columns) or ["fold", "seed", "test_signer", *METRICS])
        if len(done):
            dm = (done["variant"] == v) & (done["condition"] == c)
            dm &= done["k"].isna() if k is None else (done["k"] == k)
            n_done = int(dm.sum())
        else:
            n_done = 0
        g = Group(spec.name, v, c, k, _group_prefix(spec, v, c, k, multi_cond), n_exp or max(n_done, 1), g_rows,
                  n_done=n_done)
        if len(g_rows):
            g.stats = summarize(g_rows, by=["experiment"]).iloc[0].to_dict()
        groups.append(g)
    prefixes = [g.prefix for g in groups]
    if len(set(prefixes)) != len(prefixes):
        raise ValueError(f"{spec.name}: duplicate macro prefixes {prefixes}")
    return Experiment(spec, csv, cfg, rows, groups, csv.exists(), note)


def _done_keys(csv: Path, ok_rows: pd.DataFrame) -> pd.DataFrame:
    """Distinct (variant, condition, k, fold, seed) keys finished under the current hash, any status."""
    raw = _read_csv_retry(csv, lambda: pd.read_csv(csv, dtype={"config_hash": str, "fold": str, "variant": str,
                                                                "condition": str}))
    if len(ok_rows) == 0 or len(raw) == 0:
        return raw.iloc[:0][["variant", "condition", "k"]] if len(raw.columns) else pd.DataFrame(
            columns=["variant", "condition", "k"])
    allowed = ok_rows.groupby(["variant", "condition"])["config_hash"].agg(set).to_dict()
    mask = [h in allowed.get((v, c), ()) for v, c, h in zip(raw["variant"], raw["condition"], raw["config_hash"])]
    cur = raw[np.asarray(mask, dtype=bool)].copy()
    cur["k"] = pd.to_numeric(cur["k"], errors="coerce")
    return cur.drop_duplicates(["variant", "condition", "k", "fold", "seed"])


def load_detection(results_dir: Path) -> pd.DataFrame | None:
    p = results_dir / "lsu_detection_report.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, dtype={"camera": str, "group": str})
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return (df.sort_values("timestamp").drop_duplicates(["task", "camera", "group_by", "group"], keep="last")
            .reset_index(drop=True))


def load_report(results_dir: str | Path | None = None, configs_dir: str | Path | None = None,
                experiments: Iterable[ExpSpec] = EXPERIMENTS) -> Report:
    results_dir = Path(results_dir or REPO_ROOT / "results")
    configs_dir = Path(configs_dir or REPO_ROOT / "configs")
    rep = Report(results_dir, configs_dir, {}, load_detection(results_dir), load_labels(configs_dir))
    for spec in experiments:
        e = load_experiment(spec, results_dir, configs_dir, rep.warn)
        rep.experiments[spec.name] = e
        if e.status == "missing":
            rep.warn(f"{spec.name}: no results yet ({e.csv.name} {'empty/stale' if e.exists else 'missing'}) "
                     f"-> [TBD] placeholders")
        elif e.status == "partial":
            n_done = sum(g.n_done for g in e.groups)
            n_exp = sum(g.n_expected for g in e.groups)
            rep.warn(f"{spec.name}: partial ({n_done}/{n_exp} rows) -> values marked [partial]")
    if rep.detection is None:
        rep.warn("results/lsu_detection_report.csv not found: detection macros/figure are placeholders")
    _apply_inference_benchmark(rep)
    return rep


TIMING_COLS = ("infer_ms_per_seq", "feat_ms_per_seq")


def _load_inference_benchmark(results_dir: Path, threads: int = 1) -> dict[str, dict[str, float]]:
    """Latest idle-machine timings per experiment from results/inference_benchmark.csv
    (written by scripts/benchmark_inference.py), as {experiment: {infer_ms_per_seq, feat_ms_per_seq}}."""
    p = results_dir / "inference_benchmark.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    df = df[df["threads"] == threads].sort_values("timestamp").drop_duplicates("experiment", keep="last")
    return {r.experiment: {"infer_ms_per_seq": float(r.infer_ms_median), "feat_ms_per_seq": float(r.feat_ms_median)}
            for r in df.itertuples()}


def _apply_inference_benchmark(rep: Report) -> None:
    """The per-run timings in results/<exp>.csv were measured while several experiments shared the CPU. When an
    idle-machine benchmark exists, its 1-thread timings replace them for every group of that experiment, so the
    macros and tab_main report the benchmark."""
    bench = _load_inference_benchmark(rep.results_dir)
    for name, vals in bench.items():
        e = rep.experiments.get(name)
        if e is None:
            continue
        for g in e.groups:
            if len(g.rows):
                g.rows = g.rows.assign(**{c: vals[c] for c in TIMING_COLS})
        rep.warn(f"{name}: CPU timings taken from results/inference_benchmark.csv (idle machine, 1 thread)")


# ============================================================================================ statistics ==
def paired_diff(a: Group, b: Group, metric: str = "top1") -> dict:
    """a - b over the folds both have (seed-averaged per fold): mean, 95% t-CI, n. Fractions."""
    fa, fb = a.fold_values(metric), b.fold_values(metric)
    common = fa.index.intersection(fb.index)
    d = (fa[common] - fb[common]).to_numpy(float)
    if len(d) == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    hw = ci95_halfwidth(d)
    return {"mean": float(d.mean()), "lo": float(d.mean() - hw), "hi": float(d.mean() + hw), "n": len(d)}


def merge_status(*groups: Group) -> str:
    st = [g.status for g in groups]
    if "missing" in st:
        return "missing"
    return "partial" if "partial" in st else "complete"


def detection_by_signer(rep: Report, task: str = "T2", camera: str = "0") -> pd.DataFrame | None:
    """Per-signer detection rates (% of frames) from results/lsu_detection_report.csv, index = signer number."""
    d = rep.detection
    if d is None:
        return None
    s = d[(d["task"] == task) & (d["camera"] == camera) & (d["group_by"] == "signer")].copy()
    if s.empty:
        return None
    s["signer"] = s["group"].str.extract(r"(\d+)").astype(int)[0]
    return s.set_index("signer").sort_index()


def signer_detection_correlation(rep: Report, column: str = "pct_hands2", metric: str = "top1") -> dict:
    """Pearson / Spearman correlation over signers between best-E1 per-signer accuracy and a detection rate."""
    from scipy import stats

    model, g = rep.best_e1()
    det = detection_by_signer(rep)
    out = {"model": model, "n": 0, "pearson": float("nan"), "pearson_p": float("nan"),
           "spearman": float("nan"), "spearman_p": float("nan"), "status": "missing"}
    if g is None or det is None:
        return out
    ps = g.per_signer(metric)["mean"]
    common = ps.index.intersection(det.index)
    out.update(n=len(common), status=g.status)
    if len(common) >= 3:
        x, y = det.loc[common, column].to_numpy(float), ps.loc[common].to_numpy(float)
        if np.std(x) > 0 and np.std(y) > 0:
            r, p = stats.pearsonr(x, y)
            rho, p2 = stats.spearmanr(x, y)
            out.update(pearson=float(r), pearson_p=float(p), spearman=float(rho), spearman_p=float(p2))
    return out


def confusion_sum(rep: Report, group: Group) -> np.ndarray | None:
    """Sum of the per-(fold, seed) confusion matrices of the group's current rows (rows = true, cols = predicted)."""
    files = [f for f in group.rows.get("confusion_file", pd.Series(dtype=str)).dropna() if str(f)]
    base = rep.results_dir.parent
    total = None
    for f in files:
        p = Path(f) if Path(f).is_absolute() else base / f
        if not p.exists():
            rep.warn(f"{group.label}: confusion file {f} missing")
            continue
        cm = pd.read_csv(p, index_col=0).to_numpy(np.int64)
        total = cm if total is None else total + cm
    return total


def class_labels(rep: Report, task: str = "T2", style: str = "both") -> list[str]:
    labs = rep.labels.get(task, [])
    out = []
    for d in labs:
        g, en = d.get("gloss") or d.get("token") or d["label"], d.get("gloss_en")
        en = re.sub(r"\s*\([^)]*\)", "", en).strip() if en else en   # "excuse me (permission)" -> "excuse me"
        if style == "both" and en and en.lower() != str(g).lower():
            out.append(f"{g} ({en})")
        else:
            out.append(str(g))
    return out


def labels_for(rep: Report, cm: np.ndarray, task: str = "T2") -> list[str]:
    """Gloss labels for a confusion matrix; generic names if the label file does not match its size."""
    labs = class_labels(rep, task)
    return labs if len(labs) == cm.shape[0] else [f"class {i + 1}" for i in range(cm.shape[0])]


def top_confusions(cm: np.ndarray, labels: Sequence[str], n: int = 10) -> pd.DataFrame:
    """Directed confusions true -> predicted, ranked by the share of the true class's predictions."""
    rows = []
    tot = cm.sum(axis=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                rows.append({"true_idx": i, "pred_idx": j, "true": labels[i], "pred": labels[j],
                             "count": int(cm[i, j]), "n_true": int(tot[i]), "rate": cm[i, j] / max(tot[i], 1),
                             "cat_true": T2_CATEGORY.get(i, ""), "cat_pred": T2_CATEGORY.get(j, "")})
    df = pd.DataFrame(rows, columns=["true_idx", "pred_idx", "true", "pred", "count", "n_true", "rate", "cat_true",
                                     "cat_pred"])
    return df.sort_values(["rate", "count", "true_idx"], ascending=[False, False, True]).head(n).reset_index(drop=True)


def top_confused_pairs(cm: np.ndarray, labels: Sequence[str], n: int = 10) -> pd.DataFrame:
    """Undirected pairs a <-> b ranked by the summed confusion count in both directions."""
    rows = []
    for i in range(cm.shape[0]):
        for j in range(i + 1, cm.shape[1]):
            c = int(cm[i, j] + cm[j, i])
            if c > 0:
                rows.append({"a": labels[i], "b": labels[j], "a_to_b": int(cm[i, j]), "b_to_a": int(cm[j, i]),
                             "count": c, "cat_a": T2_CATEGORY.get(i, ""), "cat_b": T2_CATEGORY.get(j, "")})
    df = pd.DataFrame(rows, columns=["a", "b", "a_to_b", "b_to_a", "count", "cat_a", "cat_b"])
    return df.sort_values(["count", "a"], ascending=[False, True]).head(n).reset_index(drop=True)


def per_class_recall(cm: np.ndarray, labels: Sequence[str]) -> pd.DataFrame:
    tot = cm.sum(axis=1)
    return pd.DataFrame({"sign": labels, "category": [T2_CATEGORY.get(i, "") for i in range(len(labels))],
                         "n": tot, "recall": np.where(tot > 0, np.diag(cm) / np.maximum(tot, 1), np.nan)}
                        ).sort_values("recall").reset_index(drop=True)


def k_at(curve: pd.Series, threshold: float) -> int | None:
    """Smallest k whose mean reaches the threshold (curve: index k -> mean), None if never."""
    for k, v in curve.sort_index().items():
        if _finite(v) and v >= threshold:
            return int(k)
    return None


def learning_curve(rep: Report, exp: str, variant: str, metric: str = "top1") -> pd.DataFrame:
    """k -> mean, ci95 lo/hi, n_folds, status for the groups of one learning-curve variant."""
    e = rep.experiments[exp]
    rows = []
    for g in e.groups:
        if g.variant == variant and g.k is not None and g.status != "missing":
            rows.append({"k": g.k, "mean": g.get(metric), "lo": g.get(metric, "ci95_lo"),
                         "hi": g.get(metric, "ci95_hi"), "n_folds": g.stats.get("n_folds", 0), "status": g.status})
    return pd.DataFrame(rows, columns=["k", "mean", "lo", "hi", "n_folds", "status"]).sort_values("k")


# ================================================================================================ macros ==
class Macros:
    def __init__(self) -> None:
        self.items: dict[str, tuple[str, str]] = {}

    def add(self, name: str, value: str, desc: str) -> None:
        check_macro_name(name)
        if name in self.items:
            raise ValueError(f"duplicate macro {name}")
        self.items[name] = (value, desc)

    def value(self, name: str) -> str:
        return self.items[name][0]


def _mark(value: str, status: str) -> str:
    if status == "missing":
        return TBD
    return value + (PARTIAL if status == "partial" else "")


def _add_group_macros(M: Macros, g: Group, desc: str) -> None:
    for metric in METRICS:
        for stat, tok in STAT_TOKENS.items():
            M.add(g.prefix + METRIC_TOKENS[metric] + tok, _mark(fmt_num(g.get(metric, stat)), g.status),
                  f"{desc}: {METRIC_NAMES[metric]} {STAT_NAMES[stat]}")
    M.add(g.prefix + "NFolds", _mark(str(int(g.stats.get("n_folds", 0))), g.status), f"{desc}: number of folds")
    M.add(g.prefix + "NSeeds", _mark(str(int(g.stats.get("n_seeds", 0))), g.status), f"{desc}: number of seeds")


def _add_diff(M: Macros, name: str, a: Group, b: Group, desc: str, ci: bool = True, metric: str = "top1") -> None:
    st = merge_status(a, b)
    d = paired_diff(a, b, metric)
    M.add(name, _mark(fmt_signed(d["mean"]), st), f"{desc} (pp, paired over {d['n']} folds)")
    if ci:
        M.add(name + "CILo", _mark(fmt_signed(d["lo"]), st), f"{desc}: 95% CI lower bound (pp)")
        M.add(name + "CIHi", _mark(fmt_signed(d["hi"]), st), f"{desc}: 95% CI upper bound (pp)")


def _group_desc(g: Group) -> str:
    bits = [g.exp]
    if g.variant != "default":
        bits.append(g.variant)
    bits.append(g.condition)
    if g.k is not None:
        bits.append(f"k={g.k}")
    return " / ".join(bits)


def build_macros(rep: Report) -> Macros:
    M = Macros()
    # 1. every group: mean/std/CI per metric + n folds/seeds
    for e in rep.experiments.values():
        for g in e.groups:
            _add_group_macros(M, g, _group_desc(g))
        # E3 alias: Clean = fps25_hd0_j0
        if e.spec.name == "e3_robustness":
            for g in e.groups:
                if g.condition == "fps25_hd0_j0":
                    alias = g.prefix.replace(camel("fps25_hd0_j0"), "Clean")
                    for metric in METRICS:
                        for stat, tok in STAT_TOKENS.items():
                            M.add(alias + METRIC_TOKENS[metric] + tok, M.value(g.prefix + METRIC_TOKENS[metric] + tok),
                                  f"alias of {g.prefix}{METRIC_TOKENS[metric]}{tok} (clean test data)")

    # 2. compute / params / timing
    for name in ("baseline_logreg", "baseline_dtw", "e1_gru", "e1_transformer", "e6_alphabet"):
        e = rep.experiments.get(name)
        if e is None:
            continue
        for g in e.groups:
            r = g.rows
            med = (lambda c: float(pd.to_numeric(r[c], errors="coerce").median()) if len(r) and c in r else float("nan"))
            d = _group_desc(g)
            if name != "baseline_dtw":
                M.add(g.prefix + "ParamsM", _mark(fmt_num(med("n_params"), 2, 1e-6), g.status),
                      f"{d}: parameters (millions)")
                M.add(g.prefix + "ParamsK", _mark(fmt_num(med("n_params"), 0, 1e-3), g.status),
                      f"{d}: parameters (thousands)")
            if name != "e6_alphabet":
                M.add(g.prefix + "InferMs", _mark(fmt_num(med("infer_ms_per_seq"), 1, 1.0), g.status),
                      f"{d}: median CPU model time per sequence (ms)")
                M.add(g.prefix + "FeatMs", _mark(fmt_num(med("feat_ms_per_seq"), 1, 1.0), g.status),
                      f"{d}: median feature computation time per sequence (ms)")
                M.add(g.prefix + "TrainMin", _mark(fmt_num(med("train_time_s"), 1, 1 / 60), g.status),
                      f"{d}: median training time per run (min)")

    # 3. per-signer values, best / worst signer (LOSO groups)
    for name in ("baseline_logreg", "baseline_dtw", "e1_gru", "e1_transformer", "e1_sensitivity_clean"):
        for g in rep.experiments[name].groups:
            ps = g.per_signer("top1")
            d = _group_desc(g)
            for s in range(1, N_LSU_SIGNERS + 1):
                v = ps["mean"].get(s, float("nan")) if len(ps) else float("nan")
                st = g.status if _finite(v) else "missing"
                M.add(f"{g.prefix}Signer{num_word(s)}TopOne", _mark(fmt_num(v), st),
                      f"{d}: top-1 of test signer S{s:02d} (mean over seeds, %)")
            ok = len(ps) > 0
            worst = ps["mean"].idxmin() if ok else None
            best = ps["mean"].idxmax() if ok else None
            M.add(g.prefix + "WorstSigner", _mark(f"S{worst:02d}" if ok else "", g.status), f"{d}: hardest test signer")
            M.add(g.prefix + "WorstSignerTopOne", _mark(fmt_num(ps["mean"].min() if ok else None), g.status),
                  f"{d}: top-1 of the hardest test signer (%)")
            M.add(g.prefix + "BestSigner", _mark(f"S{best:02d}" if ok else "", g.status), f"{d}: easiest test signer")
            M.add(g.prefix + "BestSignerTopOne", _mark(fmt_num(ps["mean"].max() if ok else None), g.status),
                  f"{d}: top-1 of the easiest test signer (%)")

    # 4. E1 comparisons
    e1 = rep.e1_groups()
    best_model, best = rep.best_e1()
    e1_st = "missing" if best is None else ("complete" if all(g.status == "complete" for g in e1.values())
                                             else "partial")
    M.add("EoneBestModel", _mark(SHORT_NAME.get(best_model or "", ""), e1_st),
          "E1 model with the higher mean top-1 (text)")
    for metric in METRICS:
        for stat, tok in STAT_TOKENS.items():
            v = TBD if best is None else _mark(fmt_num(best.get(metric, stat)), best.status)
            M.add("EoneBest" + METRIC_TOKENS[metric] + tok, v, f"best E1 model: {METRIC_NAMES[metric]} {STAT_NAMES[stat]}")
    _add_diff(M, "EoneGRUMinusTransformerTopOne", e1["gru"], e1["transformer"], "E1 top-1 GRU - Transformer")
    for bname, bpre in (("baseline_logreg", "BaselineLogreg"), ("baseline_dtw", "BaselineDTW")):
        bg = rep.group(bname)
        if best is None:
            for suf in ("", "CILo", "CIHi"):
                M.add(f"EoneBestMinus{bpre}TopOne{suf}", TBD, f"best E1 model - {bname} top-1 (pp)")
        else:
            _add_diff(M, f"EoneBestMinus{bpre}TopOne", best, bg, f"best E1 model - {bname} top-1")
    M.add("EoneBestMinusPublishedTopOne",
          TBD if best is None else _mark(fmt_signed(best.get("top1") - PUBLISHED_VTNPF["top1"]), best.status),
          "best E1 mean top-1 - published VTN-PF 93.43 (pp; different input)")
    for v, mdl in (("gru_clean", "gru"), ("transformer_clean", "transformer")):
        _add_diff(M, f"EoneClean{SHORT_NAME[mdl]}DeltaTopOne", rep.group("e1_sensitivity_clean", v), e1[mdl],
                  f"E1 {mdl}: clean labels - as provided top-1", ci=False)

    # 5. E2 learning curve
    e2 = rep.experiments["e2_learning_curve"]
    for v in sorted({g.variant for g in e2.groups}):
        curve = learning_curve(rep, "e2_learning_curve", v)
        st = merge_status(*[g for g in e2.groups if g.variant == v])
        for thr, tok in ((0.9, "Ninety"), (0.8, "Eighty")):
            if curve.empty:
                val = TBD
            else:
                k = k_at(curve.set_index("k")["mean"], thr)
                kmax = max(g.k for g in e2.groups if g.variant == v)
                val = _mark(str(k) if k is not None else f"$>{kmax}$", st)
            M.add(f"Etwo{camel(v)}Kat{tok}", val, f"E2 {v}: smallest k with mean top-1 >= {int(thr * 100)}%")
    for tok in ("Ninety", "Eighty"):
        M.add(f"EtwoKat{tok}", M.value(f"EtwoRepsAllKat{tok}") if f"EtwoRepsAllKat{tok}" in M.items else TBD,
              f"alias of EtwoRepsAllKat{tok}")
    e2rows = e2.rows
    st2 = e2.status
    if len(e2rows):
        signers = sorted(int(s) for s in e2rows["test_signer"].dropna().unique())
        draws = sorted(int(d) for d in pd.to_numeric(e2rows["draw"], errors="coerce").dropna().unique())
        M.add("EtwoNTestSigners", _mark(str(len(signers)), st2), "E2: number of held-out test signers")
        M.add("EtwoNDraws", _mark(str(len(draws)), st2), "E2: random signer draws per (test signer, k)")
        M.add("EtwoTestSigners", _mark(", ".join(f"S{s:02d}" for s in signers), st2), "E2: test signers (text)")
    else:
        for n, d in (("EtwoNTestSigners", "number of test signers"), ("EtwoNDraws", "draws"),
                     ("EtwoTestSigners", "test signers (text)")):
            M.add(n, TBD, f"E2: {d}")
    ks = sorted({g.k for g in e2.groups if g.k is not None})
    for k in ks:
        try:
            a, b = rep.group("e2_learning_curve", "reps_all", "clean", k), rep.group("e2_learning_curve", "reps_1",
                                                                                     "clean", k)
        except KeyError:
            continue
        _add_diff(M, f"EtwoRepsAllMinusRepsOneK{num_word(k)}TopOne", a, b, f"E2 k={k}: reps all - reps 1 top-1",
                  ci=False)

    # 6. E3 extractor gap
    for v in ("gru", "transformer"):
        try:
            a = rep.group("e3_robustness", v, "provided_matched")
            b = rep.group("e3_robustness", v, "tasks_clean")
        except KeyError:
            continue
        _add_diff(M, f"Ethree{camel(v)}ExtractorGapTopOne", a, b, f"E3 {v}: provided_matched - tasks_clean top-1")

    # 7. E4 deltas vs camera 0
    for v in sorted({g.variant for g in rep.experiments["e4_viewpoint"].groups}):
        for c in ("test_cam1", "test_cam2"):
            try:
                a, b = rep.group("e4_viewpoint", v, c), rep.group("e4_viewpoint", v, "test_cam0")
            except KeyError:
                continue
            _add_diff(M, f"Efour{camel(v)}{camel(c)}DeltaTopOne", a, b, f"E4 {v}: {c} - test_cam0 top-1", ci=False)

    # 8. E5 deltas vs hands_pose and extractor gaps
    e5 = rep.experiments["e5_ablations"]
    for v in sorted({g.variant for g in e5.groups}):
        try:
            ref = rep.group("e5_ablations", "hands_pose", "clean")
            if v != "hands_pose":
                _add_diff(M, f"Efive{camel(v)}CleanDeltaTopOne", rep.group("e5_ablations", v, "clean"), ref,
                          f"E5 {v} - hands_pose, clean top-1", ci=False)
            _add_diff(M, f"Efive{camel(v)}ExtractorGapTopOne", rep.group("e5_ablations", v, "provided_matched"),
                      rep.group("e5_ablations", v, "tasks_clean"), f"E5 {v}: provided_matched - tasks_clean top-1",
                      ci=False)
        except KeyError:
            continue

    # 9. E7 gains
    e7 = rep.experiments["e7_lsa64_pretrain"]
    for k in sorted({g.k for g in e7.groups if g.k is not None}):
        for reps in ("reps_all", "reps_1"):
            try:
                a = rep.group("e7_lsa64_pretrain", f"lsa64_{reps}", "clean", k)
                b = rep.group("e7_lsa64_pretrain", f"scratch_{reps}", "clean", k)
            except KeyError:
                continue
            _add_diff(M, f"EsevenGain{camel(reps)}K{num_word(k)}TopOne", a, b,
                      f"E7 k={k} {reps}: LSA64-pretrained - scratch top-1")

    # 10. detection rates and correlation with per-signer accuracy
    d = rep.detection
    for cam in ("0", "1", "2"):
        row = None
        if d is not None:
            r = d[(d["task"] == "T2") & (d["camera"] == cam) & (d["group_by"] == "camera")]
            row = r.iloc[0] if len(r) else None
        for col, tok, what in (("pct_hands0", "NoHand", "no hand"), ("pct_hands1", "OneHand", "exactly one hand"),
                               ("pct_hands2", "TwoHands", "both hands")):
            v = TBD if row is None else fmt_num(row[col], 1, 1.0)
            M.add(f"DetTTwoCam{num_word(int(cam))}{tok}", v,
                  f"T2 camera {cam}: % frames with {what} detected (provided landmarks, lsu_detection_report.csv)")
    c = signer_detection_correlation(rep)
    st = c["status"] if c["n"] >= 3 else "missing"
    M.add("DetCorrSignerPearson", _mark(fmt_num(c["pearson"], 2, 1.0), st),
          "Pearson r over signers: best-E1 per-signer top-1 vs % frames with 2 hands (T2 cam0)")
    M.add("DetCorrSignerPearsonP", _mark(_fmt_p(c["pearson_p"]), st), "p-value of DetCorrSignerPearson")
    M.add("DetCorrSignerSpearman", _mark(fmt_num(c["spearman"], 2, 1.0), st),
          "Spearman rho over signers: best-E1 per-signer top-1 vs % frames with 2 hands (T2 cam0)")
    M.add("DetCorrSignerSpearmanP", _mark(_fmt_p(c["spearman_p"]), st), "p-value of DetCorrSignerSpearman")

    # 11. published reference (NOT from our CSVs)
    M.add("PublishedVTNPFTopOne", "93.43", "REPORTED by Stassi et al. 2022 (Sec. 9), VTN-PF, video + OpenPose")
    M.add("PublishedVTNPFTopFive", "99.58", "REPORTED by Stassi et al. 2022 (Sec. 9), VTN-PF, video + OpenPose")
    return M


def _fmt_p(p: float) -> str:
    if not _finite(p):
        return NA
    return f"{p:.2g}" if p >= 0.001 else "<0.001"


NUMBERS_HEADER = r"""% numbers.tex -- GENERATED by `uv run python scripts/make_report.py` from results/*.csv. DO NOT EDIT.
% Contract: paper/generated/README.md. Every value comes from results/*.csv through landmark_signs.aggregate,
% except \PublishedVTNPF* (reported by Stassi et al. 2022, Sec. 9; cite \cite{stassi2022lsuds}).
%
% Name pattern: \<Prefix><Metric><Stat>
%   Metric: TopOne | TopFive | MacroFOne
%   Stat:   (none) mean over folds (%) | Std std over folds (pp) | StdSeeds std over seeds (pp)
%           | CILo, CIHi 95% t-interval over folds (%)
%   + <Prefix>NFolds, <Prefix>NSeeds
%   Prefixes: BaselineLogreg, BaselineDTW, EoneGRU, EoneTransformer, EoneClean{GRU,Transformer},
%     Etwo{RepsAll,RepsOne}K{One..Nine}, Ethree{GRU,Transformer}{Fps<f>Hd<h>J<j>,ProvidedMatched,TasksClean,Clean},
%     Efour{TrainCamZero,TrainAll}TestCam{Zero,One,Two}, Efive<Variant>{Clean,ProvidedMatched,TasksClean},
%     Esix{GRU,Transformer}, Eseven{Scratch,Lsa}{RepsAll,RepsOne}K{One,Two,Three}
%   Derived: *Minus*, *Delta*, *Gap*, *Gain* = paired differences in pp; *Kat{Ninety,Eighty}; *Signer<s>TopOne;
%     *{Worst,Best}Signer[TopOne]; *Params{M,K}; *InferMs; *FeatMs; *TrainMin; DetTTwoCam*; DetCorrSigner*.
% Percentages have no % sign. Missing experiment -> \TBD; running experiment -> value\PartialMark.
% Every \newcommand below carries its own one-line description.
\providecommand{\TBD}{\textbf{[TBD]}}
\providecommand{\PartialMark}{\textsuperscript{\textbf{[partial]}}}
"""


def render_numbers_tex(M: Macros) -> str:
    lines = [NUMBERS_HEADER]
    for name, (value, desc) in M.items.items():
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}% {desc}")
    return "\n".join(lines) + "\n"


# ================================================================================================ tables ==
TABLE_HEAD = ("% GENERATED by scripts/make_report.py from results/*.csv -- do not edit. Contract: "
              "paper/generated/README.md\n% {desc}\n\\providecommand{{\\PartialMark}}"
              "{{\\textsuperscript{{\\textbf{{[partial]}}}}}}\n")


@dataclass
class Table:
    name: str
    desc: str
    colspec: str
    header: list[str]
    rows: list[list[str] | str]           # a row of LaTeX cells, or MIDRULE
    footer: list[str] = field(default_factory=list)   # LaTeX lines after \bottomrule (inside the tabular)
    frame: pd.DataFrame | None = None     # plain-text version (notebook / markdown)

    def to_latex(self) -> str:
        out = [TABLE_HEAD.format(desc=self.desc), f"\\begin{{tabular}}{{{self.colspec}}}", "\\toprule",
               " & ".join(self.header) + r" \\", "\\midrule"]
        for r in self.rows:
            out.append(r if isinstance(r, str) else " & ".join(r) + r" \\")
        out.append("\\bottomrule")
        out.extend(self.footer)
        out.append("\\end{tabular}")
        return "\n".join(out) + "\n"


def _plain(s: str) -> str:
    """LaTeX cell -> plain text (for markdown / notebook)."""
    s = s.replace(TBD, "[TBD]").replace(PARTIAL, " [partial]").replace(r"$\pm$", "±").replace("$", "")
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\cite\{[^}]*\}", "[Stassi et al. 2022]", s)
    s = s.replace(r"^\dagger", "†").replace("\\%", "%").replace("\\_", "_").replace("~", " ").replace("\\", "")
    return s


def _frame(t: Table) -> pd.DataFrame:
    body = [[_plain(c) for c in r] for r in t.rows if not isinstance(r, str)]
    return pd.DataFrame(body, columns=[_plain(h) for h in t.header])


def cell_pm(g: Group, metric: str = "top1") -> str:
    if g.status == "missing":
        return TBD
    std = g.get(metric, "std_folds")
    s = fmt_num(g.get(metric)) + (f" $\\pm$ {fmt_num(std)}" if _finite(std) else "")
    return _mark(s, g.status)


def cell_ci(g: Group, metric: str = "top1") -> str:
    if g.status == "missing":
        return TBD
    lo, hi = g.get(metric, "ci95_lo"), g.get(metric, "ci95_hi")
    return _mark(f"[{fmt_num(lo)}, {fmt_num(hi)}]" if _finite(lo) else NA, g.status)


def cell_mean_hw(g: Group, metric: str = "top1") -> str:
    if g.status == "missing":
        return TBD
    m, lo = g.get(metric), g.get(metric, "ci95_lo")
    return _mark(fmt_num(m) + (f" $\\pm$ {fmt_num(m - lo)}" if _finite(lo) else ""), g.status)


def cell_diff(a: Group, b: Group, metric: str = "top1") -> str:
    st = merge_status(a, b)
    return _mark(fmt_signed(paired_diff(a, b, metric)["mean"]), st)


def _median_col(g: Group, col: str) -> float:
    if g.status == "missing" or col not in g.rows:
        return float("nan")
    return float(pd.to_numeric(g.rows[col], errors="coerce").median())


def _params_cell(g: Group) -> str:
    n = _median_col(g, "n_params")
    if g.status == "missing":
        return TBD
    if not _finite(n) or n <= 0:
        return NA
    return f"{n / 1e6:.2f}M" if n >= 1e5 else f"{n / 1e3:.0f}k"


def table_main(rep: Report) -> Table:
    e1 = rep.e1_groups()
    rows: list[list[str] | str] = [[
        r"VTN-PF~\cite{stassi2022lsuds}$^\dagger$", r"RGB video + OpenPose", NA, "93.43", NA, "99.58", NA, NA],
        MIDRULE]
    entries = [("LogReg (summary statistics)", "landmarks: hands + pose", rep.group("baseline_logreg")),
               ("1-NN DTW", "landmarks: hands", rep.group("baseline_dtw")),
               (r"1D-CNN + BiGRU (ours)", "landmarks: hands + pose", e1["gru"]),
               (r"Transformer (ours)", "landmarks: hands + pose", e1["transformer"])]
    for name, inp, g in entries:
        ms = _median_col(g, "infer_ms_per_seq")
        rows.append([name, inp, _params_cell(g), cell_pm(g, "top1"), cell_ci(g, "top1"), cell_pm(g, "top5"),
                     cell_pm(g, "macro_f1"), TBD if g.status == "missing" else fmt_num(ms, 1, 1.0)])
    t = Table("tab_main", "E1 + baselines (LOSO, LSU-DS T2, camera 0); VTN-PF row reported in Stassi et al. 2022",
              "llrccccr",
              ["Method", "Input", "Params", "Top-1 (\\%)", "95\\% CI", "Top-5 (\\%)", "Macro-F1 (\\%)", "CPU ms"],
              rows,
              footer=[r"\multicolumn{8}{l}{\footnotesize $^\dagger$Reported in~\cite{stassi2022lsuds} (front-camera "
                      r"video + OpenPose, signer-independent 10-fold CV, no std); not re-run by us.}"])
    t.frame = _frame(t)
    return t


ROBUSTNESS_ROWS = [  # (condition, label)
    ("fps25_hd0_j0", "Clean (25 fps)"), ("fps15_hd0_j0", "15 fps"), ("fps10_hd0_j0", "10 fps"),
    ("fps25_hd10_j0", "Hand dropout 10\\%"), ("fps25_hd30_j0", "Hand dropout 30\\%"),
    ("fps25_hd50_j0", "Hand dropout 50\\%"), ("fps25_hd0_j1", "Jitter $\\sigma$=1\\% SW"),
    ("fps25_hd0_j2", "Jitter $\\sigma$=2\\% SW"), ("fps10_hd50_j2", "10 fps + 50\\% + 2\\% SW"),
]


def table_robustness(rep: Report) -> Table:
    rows: list[list[str] | str] = []
    models = ("gru", "transformer")

    def row(label: str, cond: str, ref: str) -> list[str]:
        cells = [label]
        for m in models:
            g, r = rep.group("e3_robustness", m, cond), rep.group("e3_robustness", m, ref)
            cells += [cell_pm(g), NA if cond == ref else cell_diff(g, r)]
        return cells

    for cond, label in ROBUSTNESS_ROWS:
        rows.append(row(label, cond, "fps25_hd0_j0"))
    rows.append(MIDRULE)
    rows.append(row("Provided landmarks (matched seq.)", "provided_matched", "provided_matched"))
    rows.append(row("MediaPipe Tasks landmarks", "tasks_clean", "provided_matched"))
    t = Table("tab_robustness", "E3 test-time robustness: top-1 mean +- std over folds; Delta = paired difference "
              "vs clean (or vs provided_matched for the extractor rows), pp", "lrrrr",
              ["Test condition", "GRU top-1", "$\\Delta$", "Transformer top-1", "$\\Delta$"], rows)
    t.frame = _frame(t)
    return t


def table_viewpoint(rep: Report) -> Table:
    rows = []
    for v, label in (("train_cam0", "Camera 0 (front)"), ("train_all", "Cameras 0+1+2")):
        rows.append([label] + [cell_pm(rep.group("e4_viewpoint", v, f"test_cam{c}")) for c in (0, 1, 2)])
    t = Table("tab_viewpoint", "E4 viewpoint: top-1 mean +- std over folds (GRU, LOSO)", "lccc",
              ["Train $\\downarrow$ / test $\\rightarrow$", "Cam 0 (front)", "Cam 1 (side)", "Cam 2 (side)"], rows)
    t.frame = _frame(t)
    return t


ABLATION_LABELS = {
    "hands_only": "Hands only", "hands_pose": "Hands + pose (default)", "hands_pose_face": "Hands + pose + face",
    "no_global_norm": "No global normalization", "no_norm": "No normalization (image coords)",
    "align_rotation": "+ shoulder rotation alignment", "mirror_aug": "+ mirroring augmentation",
    "hand_dropout_strong": "+ strong hand dropout (train)",
}


def table_ablations(rep: Report) -> Table:
    e5 = rep.experiments["e5_ablations"]
    variants = [v for v in ABLATION_LABELS if any(g.variant == v for g in e5.groups)]
    variants += sorted({g.variant for g in e5.groups} - set(variants))
    rows = []
    ref = rep.group("e5_ablations", "hands_pose", "clean")
    for v in variants:
        c = rep.group("e5_ablations", v, "clean")
        pm, tc = rep.group("e5_ablations", v, "provided_matched"), rep.group("e5_ablations", v, "tasks_clean")
        rows.append([tex_escape(ABLATION_LABELS.get(v, v)), cell_pm(c), NA if v == "hands_pose" else cell_diff(c, ref),
                     cell_pm(c, "macro_f1"), cell_pm(pm), cell_pm(tc), cell_diff(pm, tc)])
    t = Table("tab_ablations", "E5 ablations (GRU, LOSO): clean top-1 / macro-F1 mean +- std; Delta vs hands+pose "
              "(paired, pp); extractor shift: provided landmarks of the matched sequences vs MediaPipe Tasks "
              "landmarks, Gap = provided - Tasks (pp)", "lrrrrrr",
              ["Variant", "Top-1", "$\\Delta$", "Macro-F1", "Provided (matched)", "Tasks", "Gap"], rows)
    t.frame = _frame(t)
    return t


def table_alphabet(rep: Report) -> Table:
    rows = []
    for v, label in (("gru", "1D-CNN + BiGRU"), ("transformer", "Transformer")):
        g = rep.group("e6_alphabet", v, "clean")
        rows.append([label, cell_pm(g), cell_ci(g), cell_pm(g, "top5"), cell_pm(g, "macro_f1")])
    t = Table("tab_alphabet", "E6 LSU-DS alphabet (T1, 28 classes, LOSO, camera 0): mean +- std over folds", "lcccc",
              ["Model", "Top-1 (\\%)", "95\\% CI", "Top-5 (\\%)", "Macro-F1 (\\%)"], rows)
    t.frame = _frame(t)
    return t


def table_sensitivity(rep: Report) -> Table:
    rows = []
    e1 = rep.e1_groups()
    for v, mdl, label in (("gru_clean", "gru", "1D-CNN + BiGRU"), ("transformer_clean", "transformer", "Transformer")):
        noisy, clean = e1[mdl], rep.group("e1_sensitivity_clean", v)

        def s9(g: Group) -> str:
            ps = g.per_signer("top1")
            if g.status == "missing":
                return TBD
            return _mark(fmt_num(ps["mean"].get(9, float("nan"))), g.status) if 9 in ps.index else TBD

        rows.append([label, cell_pm(noisy), cell_pm(clean), cell_diff(clean, noisy), s9(noisy), s9(clean)])
    t = Table("tab_sensitivity", "E1 label-noise sensitivity: data as provided vs S09 sign_12 rows dropped "
              "(train, val and test); top-1 mean +- std over folds; S09 = fold of signer 9 alone", "lccrcc",
              ["Model", "As provided", "Clean labels", "$\\Delta$", "S09 as provided", "S09 clean"], rows)
    t.frame = _frame(t)
    return t


def table_learning_curve(rep: Report) -> Table:
    e2, e7 = rep.experiments["e2_learning_curve"], rep.experiments["e7_lsa64_pretrain"]
    ks = sorted({g.k for g in e2.groups if g.k is not None} | {g.k for g in e7.groups if g.k is not None})
    cols = [("e2_learning_curve", "reps_all"), ("e2_learning_curve", "reps_1"),
            ("e7_lsa64_pretrain", "lsa64_reps_all"), ("e7_lsa64_pretrain", "lsa64_reps_1")]
    rows = []
    for k in ks:
        r = [str(k)]
        for exp, v in cols:
            try:
                r.append(cell_mean_hw(rep.group(exp, v, "clean", k)))
            except KeyError:
                r.append(NA)
        rows.append(r)
    t = Table("tab_learning_curve", "E2/E7 learning curve: top-1 mean +- 95% CI half-width over (test signer, "
              "draw) runs; E7 scratch equals E2 (same checkpoints)", "rcccc",
              ["$k$", "All reps", "1 rep", "All reps + LSA64", "1 rep + LSA64"], rows)
    t.frame = _frame(t)
    return t


TABLE_BUILDERS: dict[str, Callable[[Report], Table]] = {
    "tab_main": table_main, "tab_robustness": table_robustness, "tab_viewpoint": table_viewpoint,
    "tab_ablations": table_ablations, "tab_alphabet": table_alphabet, "tab_sensitivity": table_sensitivity,
    "tab_learning_curve": table_learning_curve,
}


def build_tables(rep: Report) -> dict[str, Table]:
    return {name: f(rep) for name, f in TABLE_BUILDERS.items()}


# =============================================================================================== figures ==
def setup_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 6.8, "axes.edgecolor": BASELINE, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "lines.linewidth": 1.4, "lines.markersize": 4.5, "legend.frameon": False, "figure.dpi": 100,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
    })


def placeholder_figure(title: str, message: str, width: float = COL_W, height: float = 1.6):
    import matplotlib.pyplot as plt

    setup_style()
    fig, ax = plt.subplots(figsize=(width, height))
    ax.axis("off")
    ax.text(0.5, 0.58, "[TBD]", ha="center", va="center", fontsize=14, weight="bold", color=INK2)
    ax.text(0.5, 0.3, f"{title}\n{message}", ha="center", va="center", fontsize=7, color=MUTED)
    return fig


def _partial_note(ax, status: str) -> None:
    if status == "partial":
        ax.text(1.0, 1.0, "[partial results]", transform=ax.transAxes, ha="right", va="bottom", fontsize=6,
                color=ORANGE, weight="bold")


def _style_of(model: str | None) -> tuple[str, str, str]:
    return MODEL_STYLE.get(model or "", (INK2, "o", str(model)))


def fig_per_signer(rep: Report):
    import matplotlib.pyplot as plt

    model, best = rep.best_e1()
    series = [(model, best)] if best is not None else []
    for name, mdl in (("baseline_logreg", "logreg"), ("baseline_dtw", "dtw")):
        g = rep.group(name)
        if g.status != "missing":
            series.append((mdl, g))
    if not series:
        return placeholder_figure("fig_per_signer", "E1 and baselines not run yet")
    setup_style()
    fig, ax = plt.subplots(figsize=(COL_W, 1.9), layout="constrained")
    offsets = np.linspace(-0.22, 0.22, len(series)) if len(series) > 1 else [0.0]
    for (mdl, g), off in zip(series, offsets):
        ps = g.per_signer("top1")
        c, mk, lab = _style_of(mdl)
        x = ps.index.to_numpy(float) + off
        ax.vlines(x, ps["min"] * 100, ps["max"] * 100, color=c, lw=1.0, alpha=0.8)
        suffix = " [partial]" if g.status == "partial" else ""
        ax.plot(x, ps["mean"] * 100, mk, color=c, mec="white", mew=0.6, ms=4.8, label=lab + suffix, ls="none")
    ax.set_xticks(range(1, N_LSU_SIGNERS + 1), [f"S{s:02d}" for s in range(1, N_LSU_SIGNERS + 1)])
    ax.set_xlim(0.5, N_LSU_SIGNERS + 0.5)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Test signer (LOSO fold)")
    ax.set_ylabel("Top-1 accuracy (%)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=len(series), handletextpad=0.3,
               columnspacing=1.0)
    return fig


def fig_learning_curve(rep: Report):
    import matplotlib.pyplot as plt

    e2_model = (rep.experiments["e2_learning_curve"].cfg or {}).get("model", {}).get("type", "gru")
    curves = []  # (df, colour, marker, label, filled, offset)
    for v, c, mk, lab in (("reps_all", BLUE, "o", "all repetitions"), ("reps_1", ORANGE, "s", "1 repetition")):
        df = learning_curve(rep, "e2_learning_curve", v)
        if df.empty:  # fall back to E7's scratch runs (same training key as E2)
            df = learning_curve(rep, "e7_lsa64_pretrain", f"scratch_{v}")
        if not df.empty:
            curves.append((df, c, mk, lab, True, 0.0))
    for v, c, mk, lab in (("lsa64_reps_all", BLUE, "o", "all reps, LSA64-pretrained"),
                          ("lsa64_reps_1", ORANGE, "s", "1 rep, LSA64-pretrained")):
        df = learning_curve(rep, "e7_lsa64_pretrain", v)
        if not df.empty:
            curves.append((df, c, mk, lab, False, 0.15))
    if not curves:
        return placeholder_figure("fig_learning_curve", "E2 / E7 not run yet")
    setup_style()
    fig, ax = plt.subplots(figsize=(COL_W, 2.2), layout="constrained")
    for df, c, mk, lab, filled, off in curves:
        partial = " [partial]" if (df["status"] == "partial").any() else ""
        x = df["k"].to_numpy(float) + off
        y, lo, hi = df["mean"] * 100, df["lo"] * 100, df["hi"] * 100
        if filled:
            ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
            ax.plot(x, y, "-", marker=mk, color=c, mec="white", mew=0.6, label=lab + partial)
        else:
            ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="--", marker=mk, color=c, mfc="white", mec=c, mew=1.0,
                        capsize=2, elinewidth=0.8, label=lab + partial)
    e1 = rep.e1_groups().get(e2_model)
    if e1 is not None and e1.status != "missing":
        ax.axhline(e1.get("top1") * 100, color=MUTED, lw=0.9, ls=":")
        ax.text(1.0, e1.get("top1") * 100 + 1.0, f"E1 LOSO {MODEL_STYLE[e2_model][2]} (8 train signers)",
                fontsize=6.3, color=INK2, va="bottom")
    ks = sorted(set(np.concatenate([d["k"].to_numpy() for d, *_ in curves]).astype(int)))
    ax.set_xticks(ks)
    ax.set_xlabel("Number of training signers $k$")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_ylim(0, 102)
    ax.legend(loc="lower right", ncol=1, handlelength=2.2)
    return fig


def fig_robustness(rep: Report):
    import matplotlib.pyplot as plt

    panels = [("Frame rate\n(fps)", [(25, "fps25_hd0_j0"), (15, "fps15_hd0_j0"), (10, "fps10_hd0_j0")]),
              ("Hand dropout\n(% of frames)", [(0, "fps25_hd0_j0"), (10, "fps25_hd10_j0"), (30, "fps25_hd30_j0"),
                                               (50, "fps25_hd50_j0")]),
              ("Jitter $\\sigma$\n(% shoulder width)", [(0, "fps25_hd0_j0"), (1, "fps25_hd0_j1"),
                                                        (2, "fps25_hd0_j2")])]
    e3 = rep.experiments["e3_robustness"]
    if e3.status == "missing":
        return placeholder_figure("fig_robustness", "E3 not run yet")
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(COL_W, 1.9), sharey=True, layout="constrained")
    y_min = 100.0
    for ax, (xlabel, pts) in zip(axes, panels):
        for m in ("gru", "transformer"):
            c, mk, lab = _style_of(m)
            gs = [rep.group("e3_robustness", m, cond) for _, cond in pts]
            ok = [(i, g) for i, g in enumerate(gs) if g.status != "missing"]
            if not ok:
                continue
            x = np.array([i for i, _ in ok], float)
            y = np.array([g.get("top1") for _, g in ok]) * 100
            lo = np.array([g.get("top1", "ci95_lo") for _, g in ok]) * 100
            hi = np.array([g.get("top1", "ci95_hi") for _, g in ok]) * 100
            ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
            part = " [partial]" if any(g.status == "partial" for _, g in ok) else ""
            ax.plot(x, y, "-", marker=mk, color=c, mec="white", mew=0.6, ms=4, label=lab + part)
            y_min = min(y_min, float(np.nanmin(np.where(np.isfinite(lo), lo, y))))
        ax.set_xticks(range(len(pts)), [str(v) for v, _ in pts])
        ax.set_xlim(-0.3, len(pts) - 0.7)
        ax.set_xlabel(xlabel, fontsize=6.5)
    axes[0].set_ylabel("Top-1 accuracy (%)")
    axes[0].set_ylim(max(0.0, np.floor((y_min - 5) / 10) * 10), 101)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=2)
    return fig


def fig_confusion(rep: Report, n: int = 10):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    model, best = rep.best_e1()
    cm = confusion_sum(rep, best) if best is not None else None
    if cm is None:
        return placeholder_figure("fig_confusion", "E1 not run yet")
    labs = labels_for(rep, cm)
    top = top_confusions(cm, labs, n)
    if top.empty:
        return placeholder_figure("fig_confusion", "no confusions")
    setup_style()
    c, _, mlab = _style_of(model)
    fig, ax = plt.subplots(figsize=(COL_W, 0.2 * len(top) + 0.6), layout="constrained")
    y = np.arange(len(top))[::-1]
    ax.barh(y, top["rate"] * 100, color=c, height=0.62)
    for yi, (_, r) in zip(y, top.iterrows()):
        ax.text(r["rate"] * 100 + 0.6, yi, f"{r['rate'] * 100:.0f}% ({r['count']}/{r['n_true']})", va="center",
                fontsize=6.2, color=INK2)
    ax.set_yticks(y, [f"{r['true']} $\\rightarrow$ {r['pred']}" for _, r in top.iterrows()], fontsize=6.3)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"% of the true sign's predictions ({SHORT_NAME.get(model, mlab)}, folds x seeds)", fontsize=6.5)
    ax.set_xlim(0, max(top["rate"].max() * 100 * 1.45, 5))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    _partial_note(ax, best.status)
    return fig


def fig_confusion_full(rep: Report):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    model, best = rep.best_e1()
    cm = confusion_sum(rep, best) if best is not None else None
    if cm is None:
        return placeholder_figure("fig_confusion_full", "E1 not run yet", width=FULL_W)
    labs = labels_for(rep, cm)
    pct = 100 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    setup_style()
    fig, ax = plt.subplots(figsize=(FULL_W, 6.2))
    cmap = LinearSegmentedColormap.from_list("seqblue", SEQ_RAMP)
    im = ax.imshow(pct, cmap=cmap, vmin=0, vmax=100)
    for i in range(pct.shape[0]):
        for j in range(pct.shape[1]):
            if pct[i, j] >= 1:
                ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center", fontsize=5.2,
                        color="white" if pct[i, j] > 55 else INK)
    ax.set_xticks(range(len(labs)), labs, rotation=60, ha="right", fontsize=6)
    ax.set_yticks(range(len(labs)), labs, fontsize=6)
    ax.set_xlabel("Predicted sign")
    ax.set_ylabel("True sign")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("% of the true sign's predictions", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    ax.tick_params(length=0)
    ax.set_title(f"{_style_of(model)[2]}, LOSO, summed over folds and seeds (row-normalized %)", fontsize=7,
                 loc="left")
    _partial_note(ax, best.status)
    return fig


def fig_signer_detection(rep: Report, column: str = "pct_hands2"):
    import matplotlib.pyplot as plt

    model, best = rep.best_e1()
    det = detection_by_signer(rep)
    if best is None or det is None:
        return placeholder_figure("fig_signer_detection", "E1 or detection report missing")
    ps = best.per_signer("top1")
    common = ps.index.intersection(det.index)
    if len(common) == 0:
        return placeholder_figure("fig_signer_detection", "no common signers")
    setup_style()
    c, mk, lab = _style_of(model)
    fig, ax = plt.subplots(figsize=(COL_W, 2.0), layout="constrained")
    x, y = det.loc[common, column].to_numpy(float), ps.loc[common, "mean"].to_numpy(float) * 100
    ax.plot(x, y, mk, color=c, mec="white", mew=0.6, ms=5.5, ls="none")
    for s, xi, yi in zip(common, x, y):
        ax.annotate(f"S{s:02d}", (xi, yi), xytext=(3, 2), textcoords="offset points", fontsize=6, color=INK2)
    corr = signer_detection_correlation(rep, column)
    if corr["n"] >= 3 and _finite(corr["pearson"]):
        ax.set_title(f"Pearson r = {corr['pearson']:.2f} (p = {_fmt_p(corr['pearson_p'])}), Spearman $\\rho$ = "
                     f"{corr['spearman']:.2f}, n = {corr['n']}" + (" [partial]" if best.status == "partial" else ""),
                     fontsize=6.5, loc="left", color=INK2)
    ax.set_xlabel("Frames with both hands detected (%, T2, camera 0)")
    ax.set_ylabel(f"Top-1, {SHORT_NAME.get(model, lab)} (%)")
    ax.grid(axis="x", visible=True)
    ax.margins(x=0.12, y=0.12)
    return fig


FIGURE_BUILDERS: dict[str, Callable[[Report], Any]] = {
    "fig_learning_curve": fig_learning_curve, "fig_robustness": fig_robustness, "fig_confusion": fig_confusion,
    "fig_confusion_full": fig_confusion_full, "fig_per_signer": fig_per_signer,
    "fig_signer_detection": fig_signer_detection,
}


def save_figure(fig, name: str, pdf_dir: Path, png_dir: Path | None, dpi: int = 150) -> list[Path]:
    import matplotlib.pyplot as plt

    pdf_dir.mkdir(parents=True, exist_ok=True)
    out = [pdf_dir / f"{name}.pdf"]
    fig.savefig(out[0], metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None})
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)
        out.append(png_dir / f"{name}.png")
        fig.savefig(out[1], dpi=dpi, metadata={"Software": None})
    plt.close(fig)
    return out


# =============================================================================================== summary ==
def md_table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_(no rows)_\n"
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(v).replace("|", "/") for v in r.to_numpy()) + " |")
    return "\n".join(out) + "\n"


def status_frame(rep: Report) -> pd.DataFrame:
    rows = []
    for e in rep.experiments.values():
        n_done = sum(g.n_done for g in e.groups)
        n_exp = sum(g.n_expected for g in e.groups)
        latest = e.rows["timestamp"].max() if len(e.rows) else None
        rows.append({"experiment": e.spec.name, "status": e.status, "groups": len(e.groups),
                     "rows done / expected": f"{n_done} / {n_exp}",
                     "latest row": "" if latest is None or pd.isna(latest) else str(latest),
                     "note": e.note})
    return pd.DataFrame(rows)


def group_frame(rep: Report, exp: str) -> pd.DataFrame:
    """One line per group: mean ± std (fold), 95% CI, std over seeds, n folds / seeds, status (plain text, %)."""
    rows = []
    for g in rep.experiments[exp].groups:
        r: dict[str, Any] = {"variant": g.variant, "condition": g.condition}
        if g.k is not None:
            r["k"] = g.k
        if g.status == "missing":
            r.update({"top-1": "[TBD]", "95% CI": "", "top-5": "", "macro-F1": "", "std seeds": "", "folds x seeds": "",
                      "status": "missing"})
        else:
            r.update({
                "top-1": _plain(cell_pm(g)).replace(" [partial]", ""), "95% CI": _plain(cell_ci(g)).replace(
                    " [partial]", ""),
                "top-5": _plain(cell_pm(g, "top5")).replace(" [partial]", ""),
                "macro-F1": _plain(cell_pm(g, "macro_f1")).replace(" [partial]", ""),
                "std seeds": fmt_num(g.get("top1", "std_seeds")),
                "folds x seeds": f"{int(g.stats['n_folds'])} x {int(g.stats['n_seeds'])}",
                "status": g.status + ("" if g.status == "complete" else f" ({g.n_done}/{g.n_expected})")})
        rows.append(r)
    return pd.DataFrame(rows)


def per_signer_frame(rep: Report) -> pd.DataFrame:
    cols = {}
    for name, label in (("e1_gru", "GRU"), ("e1_transformer", "Transformer"), ("baseline_logreg", "LogReg"),
                        ("baseline_dtw", "DTW")):
        g = rep.group(name)
        if g.status != "missing":
            cols[label] = (g.per_signer("top1")["mean"] * 100).round(1)
    det = detection_by_signer(rep)
    if det is not None:
        cols["% frames 2 hands"] = det["pct_hands2"].round(1)
        cols["% frames 0 hands"] = det["pct_hands0"].round(1)
        if "pct_right" in det:
            cols["% frames right hand"] = det["pct_right"].round(1)
    df = pd.DataFrame(cols)
    df.index = [f"S{int(s):02d}" for s in df.index]
    df.index.name = "signer"
    return df.reset_index()


def describe_confusions(rep: Report, n: int = 5) -> str:
    """Generated text about the best E1 model's confusions (used by the notebook and the summary)."""
    model, best = rep.best_e1()
    cm = confusion_sum(rep, best) if best is not None else None
    if cm is None:
        return "E1 has no results yet."
    labs = labels_for(rep, cm)
    top = top_confusions(cm, labs, n)
    rec = per_class_recall(cm, labs)
    lines = [f"Best E1 model: {_style_of(model)[2]} ({best.status}, {int(best.stats['n_folds'])} folds x "
             f"{int(best.stats['n_seeds'])} seeds). Most frequent confusions (true -> predicted, % of the true sign's "
             f"predictions, Table 1 categories of Stassi et al. 2022):"]
    for _, r in top.iterrows():
        same = "same category" if r["cat_true"] == r["cat_pred"] else "different categories"
        lines.append(f"- {r['true']} -> {r['pred']}: {r['rate'] * 100:.1f}% ({r['count']}/{r['n_true']}); categories "
                     f"{r['cat_true']} ({CATEGORY_NAMES.get(r['cat_true'], '?')}) -> {r['cat_pred']} "
                     f"({CATEGORY_NAMES.get(r['cat_pred'], '?')}), {same}")
    low = rec.head(3)
    lines.append("Lowest per-sign recall: " + "; ".join(f"{r['sign']} {r['recall'] * 100:.1f}% (cat. {r['category']})"
                                                         for _, r in low.iterrows()))
    return "\n".join(lines)


def describe_signers(rep: Report) -> str:
    model, best = rep.best_e1()
    if best is None:
        return "E1 has no results yet."
    ps = best.per_signer("top1")
    order = ps["mean"].sort_values()
    lines = [f"Per-signer top-1 of {_style_of(model)[2]} ({best.status}): hardest "
             + ", ".join(f"S{s:02d} {v * 100:.1f}%" for s, v in order.head(3).items())
             + "; easiest " + ", ".join(f"S{s:02d} {v * 100:.1f}%" for s, v in order.tail(2)[::-1].items()) + "."]
    if len(ps) > 1:
        lines.append(f"Spread over signers: range {fmt_num(order.max() - order.min())} pp, std "
                     f"{fmt_num(ps['mean'].std(ddof=1))} pp.")
    c = signer_detection_correlation(rep)
    if c["n"] >= 3 and _finite(c["pearson"]):
        lines.append(f"Correlation with % frames with both hands detected (T2 cam0, n = {c['n']} signers): Pearson "
                     f"r = {c['pearson']:.2f} (p = {_fmt_p(c['pearson_p'])}), Spearman rho = {c['spearman']:.2f} "
                     f"(p = {_fmt_p(c['spearman_p'])}).")
    else:
        lines.append("Correlation with hand detection: needs results for >= 3 signers.")
    return "\n".join(lines)


def render_summary(rep: Report, M: Macros, tables: dict[str, Table]) -> str:
    v = lambda n: _plain(M.value(n))  # noqa: E731
    out = ["# Results summary (auto-generated)", "",
           "Generated by `uv run python scripts/make_report.py` from `results/*.csv` (via `landmark_signs.aggregate`). "
           "Do not edit by hand. Values: mean ± std over folds (LOSO: test signers; learning curves: (test signer, "
           "draw) runs), seeds averaged within a fold first; 95% CI = t-interval over folds. `[TBD]` = not run yet, "
           "`[partial]` = still running.", "",
           "## Status", "", md_table(status_frame(rep))]
    if rep.warnings:
        out += ["Warnings:", ""] + [f"- {w}" for w in rep.warnings] + [""]
    out += ["## Headline (E1 vs baselines, LSU-DS T2, camera 0, LOSO)", "",
            f"- Best E1 model: **{v('EoneBestModel')}**, top-1 **{v('EoneBestTopOne')}%** "
            f"(95% CI {v('EoneBestTopOneCILo')}-{v('EoneBestTopOneCIHi')}), macro-F1 {v('EoneBestMacroFOne')}%.",
            f"- GRU {v('EoneGRUTopOne')}% vs Transformer {v('EoneTransformerTopOne')}% (paired difference "
            f"{v('EoneGRUMinusTransformerTopOne')} pp, 95% CI {v('EoneGRUMinusTransformerTopOneCILo')} to "
            f"{v('EoneGRUMinusTransformerTopOneCIHi')}).",
            f"- Baselines: LogReg {v('BaselineLogregTopOne')}% ± {v('BaselineLogregTopOneStd')}, "
            f"1-NN DTW {v('BaselineDTWTopOne')}% ± {v('BaselineDTWTopOneStd')} (aggregated by their own config hash).",
            f"- Published VTN-PF (video + OpenPose, reported in Stassi et al. 2022, not re-run): 93.43% top-1; "
            f"best E1 - VTN-PF = {v('EoneBestMinusPublishedTopOne')} pp (different input).", "",
            md_table(tables["tab_main"].frame), ""]
    sections = [
        ("E1 label-noise sensitivity (S09 sign_12)", "tab_sensitivity", "e1_sensitivity_clean"),
        ("E2 learning curve / E7 LSA64 pretraining", "tab_learning_curve", "e2_learning_curve"),
        ("E3 robustness", "tab_robustness", "e3_robustness"),
        ("E4 viewpoint", "tab_viewpoint", "e4_viewpoint"),
        ("E5 ablations", "tab_ablations", "e5_ablations"),
        ("E6 alphabet", "tab_alphabet", "e6_alphabet"),
    ]
    for title, tab, exp in sections:
        out += [f"## {title}", "", md_table(tables[tab].frame), ""]
        if exp == "e2_learning_curve":
            out += [f"- Smallest k with mean top-1 >= 90%: all reps {v('EtwoRepsAllKatNinety')}, 1 rep "
                    f"{v('EtwoRepsOneKatNinety')}; >= 80%: all reps {v('EtwoRepsAllKatEighty')}, 1 rep "
                    f"{v('EtwoRepsOneKatEighty')}. Test signers: {v('EtwoTestSigners')}.", ""]
    out += ["## All groups (per experiment)", ""]
    for name in rep.experiments:
        out += [f"### {name}: {SPEC[name].title}", "", md_table(group_frame(rep, name)), ""]
    out += ["## Per-signer top-1 (%) and hand detection (T2, camera 0)", "", md_table(per_signer_frame(rep)), "",
            describe_signers(rep).replace("\n", "\n\n"), "",
            "## Confusions of the best E1 model", "", describe_confusions(rep, 8), "",
            "## Figures", "",
            *[f"- `{n}`: ![{n}](figures/{n}.png)" for n in FIGURE_BUILDERS], ""]
    return "\n".join(out)


# ================================================================================================== main ==
@dataclass
class OutputPaths:
    numbers: Path = REPO_ROOT / "paper" / "generated" / "numbers.tex"
    tables: Path = REPO_ROOT / "paper" / "tables"
    figures_pdf: Path = REPO_ROOT / "paper" / "figures"
    figures_png: Path = REPO_ROOT / "docs" / "figures"
    summary: Path = REPO_ROOT / "docs" / "results_summary.md"


def _write_if_changed(path: Path, text: str) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    path.write_text(text, encoding="utf-8", newline="\n")
    return True


def write_all(rep: Report, out: OutputPaths | None = None, figures: bool = True) -> dict[str, list[Path]]:
    """Write numbers.tex, tables, figures and the markdown summary. Returns the written paths per kind."""
    out = out or OutputPaths()
    M = build_macros(rep)
    tables = build_tables(rep)
    written: dict[str, list[Path]] = {"numbers": [], "tables": [], "figures": [], "summary": []}
    _write_if_changed(out.numbers, render_numbers_tex(M))
    written["numbers"].append(out.numbers)
    for name, t in tables.items():
        p = out.tables / f"{name}.tex"
        _write_if_changed(p, t.to_latex())
        written["tables"].append(p)
    if figures:
        for name, f in FIGURE_BUILDERS.items():
            try:
                fig = f(rep)
            except Exception as e:  # noqa: BLE001 - one broken figure must not stop the report
                rep.warn(f"{name}: failed ({type(e).__name__}: {e}); placeholder written")
                fig = placeholder_figure(name, f"error: {type(e).__name__}")
            written["figures"] += save_figure(fig, name, out.figures_pdf, out.figures_png)
    _write_if_changed(out.summary, render_summary(rep, M, tables))
    written["summary"].append(out.summary)
    return written
