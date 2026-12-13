"""Aggregate results/<experiment>.csv into the numbers used by the Sprint 3 notebook and the paper.

    uv run python -m landmark_signs.aggregate results/e1_gru.csv --config configs/e1_gru.yaml
    uv run python -m landmark_signs.aggregate results/e2_learning_curve.csv --config configs/e2_learning_curve.yaml \
        --by experiment variant k condition

Steps: keep rows with status == "ok"; keep only the current config_hash of each (variant, condition) (computed from
the config file; without a config: the hash of the most recent row); drop duplicated keys (keep the latest
timestamp). Then, per group (default: experiment, variant, condition):
- fold level: average the seeds within each fold, then mean, std (ddof=1) and a 95% confidence interval
  (t-distribution with n_folds - 1 degrees of freedom) over the folds;
- seed level: average the folds within each seed, then std over the seeds (seed-to-seed variability).
For learning curves the "fold" unit is one (test signer, draw) run of a given k; group by k as well.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ("top1", "top5", "macro_f1")
KEY_COLUMNS = ("experiment", "variant", "fold", "seed", "condition", "config_hash")


def load_results(path: str | Path, cfg: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """Rows of one results CSV that are usable for aggregation (see module docstring)."""
    df = pd.read_csv(path, dtype={"config_hash": str, "fold": str, "variant": str, "condition": str})
    df = df[df["status"] == "ok"].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if cfg is not None:
        from landmark_signs.train import expected_config_hashes  # lazy: imports torch

        expected = expected_config_hashes(cfg)
        cur = [expected.get((v, c)) for v, c in zip(df["variant"], df["condition"])]
        df = df[np.asarray([h is not None and h == x for h, x in zip(cur, df["config_hash"])], dtype=bool)]
    else:
        latest = (df.sort_values("timestamp").groupby(["experiment", "variant", "condition"])["config_hash"]
                  .last().rename("_latest"))
        df = df.join(latest, on=["experiment", "variant", "condition"])
        df = df[df["config_hash"] == df["_latest"]].drop(columns="_latest")
    df = df.sort_values("timestamp").drop_duplicates(list(KEY_COLUMNS), keep="last")
    return df.reset_index(drop=True)


def ci95_halfwidth(values: np.ndarray) -> float:
    n = len(values)
    if n < 2:
        return float("nan")
    return float(stats.t.ppf(0.975, n - 1) * np.std(values, ddof=1) / np.sqrt(n))


def summarize(df: pd.DataFrame, by: Iterable[str] = ("experiment", "variant", "condition"),
              metrics: Iterable[str] = METRICS, unit: str = "fold") -> pd.DataFrame:
    """One row per group: n_folds, n_seeds, n_rows and, per metric, mean / std_folds / ci95 (lo, hi) / std_seeds."""
    by, metrics = list(by), list(metrics)
    out = []
    for key, g in df.groupby(by, sort=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        per_fold = g.groupby(unit)[metrics].mean()
        per_seed = g.groupby("seed")[metrics].mean()
        row: dict[str, Any] = dict(zip(by, key))
        row.update(n_folds=len(per_fold), n_seeds=len(per_seed), n_rows=len(g))
        for m in metrics:
            vf = per_fold[m].to_numpy(float)
            vs = per_seed[m].to_numpy(float)
            mean = float(vf.mean())
            hw = ci95_halfwidth(vf)
            row[f"{m}_mean"] = mean
            row[f"{m}_std_folds"] = float(np.std(vf, ddof=1)) if len(vf) > 1 else float("nan")
            row[f"{m}_ci95_lo"] = mean - hw
            row[f"{m}_ci95_hi"] = mean + hw
            row[f"{m}_std_seeds"] = float(np.std(vs, ddof=1)) if len(vs) > 1 else float("nan")
        out.append(row)
    return pd.DataFrame(out)


def aggregate(path: str | Path, config: str | Path | None = None,
              by: Iterable[str] = ("experiment", "variant", "condition")) -> pd.DataFrame:
    cfg = None
    if config is not None:
        from landmark_signs.train import load_config

        cfg = load_config(config)
    return summarize(load_results(path, cfg), by=by)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="results/<experiment>.csv")
    ap.add_argument("--config", help="configs/<experiment>.yaml (keeps only rows of the current config)")
    ap.add_argument("--by", nargs="+", default=["experiment", "variant", "condition"])
    ap.add_argument("--out", help="write the summary CSV here")
    a = ap.parse_args(argv)
    summary = aggregate(a.csv, a.config, a.by)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary.round(4).to_string(index=False))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(a.out, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
