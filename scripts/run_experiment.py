"""Run (or resume) one experiment config.

    uv run python scripts/run_experiment.py --config configs/e1_gru.yaml            # canonical: results/e1_gru.csv
    uv run python scripts/run_experiment.py --config configs/e1_gru.yaml --dry-run  # list pending jobs

Smoke test (any --set override writes to results/scratch/<experiment>__<hash>.csv, logs/scratch/, and
results/scratch/confusion/, never to the canonical results file):

    uv run python scripts/run_experiment.py --config configs/e1_gru.yaml --set train.epochs=2 --set seeds=[0] --set "protocol.test_signers=[1]"

Pass --canonical to write an overridden run to results/<experiment>.csv anyway. Rows are keyed by
(experiment, variant, fold, seed, condition, config_hash), so a changed setting is never mistaken for a finished
row. Progress and an ETA go to logs/<run>.log. One process per experiment at a time (lock file next to the CSV).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from landmark_signs.train import config_hash, load_config, run_experiment


def scratch_outputs(cfg: dict) -> str:
    """Redirect all outputs of an overridden run to scratch locations; returns the run name."""
    out = cfg.setdefault("output", {})
    h = config_hash({k: v for k, v in cfg.items() if k != "output"}, 8)
    run = f"{cfg['experiment']}__{h}"
    results_dir = Path(out.get("results_dir") or "results")
    out["results_dir"] = str(results_dir / "scratch")
    out["confusion_dir"] = str(results_dir / "scratch" / "confusion")
    out["logs_dir"] = str(Path(out.get("logs_dir") or "logs") / "scratch")
    out["run_name"] = run
    return run


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="configs/<experiment>.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value (YAML syntax), e.g. --set train.epochs=2; repeatable; "
                         "the run then writes to results/scratch/ unless --canonical is given")
    ap.add_argument("--canonical", action="store_true",
                    help="write an overridden run to the canonical results/<experiment>.csv")
    ap.add_argument("--dry-run", action="store_true", help="list the jobs that would run and exit")
    ap.add_argument("--max-jobs", type=int, default=None, help="run at most this many pending jobs")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    if a.set and not a.canonical:
        run = scratch_outputs(cfg)
        print(f"--set given: outputs go to {cfg['output']['results_dir']}/{run}.csv "
              f"(pass --canonical to write results/{cfg['experiment']}.csv)", flush=True)
    run_experiment(cfg, dry_run=a.dry_run, max_jobs=a.max_jobs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
