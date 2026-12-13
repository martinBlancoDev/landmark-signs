"""Run (or resume) one experiment config.

    uv run python scripts/run_experiment.py --config configs/e1_gru.yaml
    uv run python scripts/run_experiment.py --config configs/e1_gru.yaml --dry-run
    uv run python scripts/run_experiment.py --config configs/e1_gru.yaml --set train.epochs=2 --set seeds=[0]

Rows already present in results/<experiment>.csv are skipped; progress and an ETA go to logs/<experiment>.log.
"""
from __future__ import annotations

import argparse
import sys

from landmark_signs.train import load_config, run_experiment


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="configs/<experiment>.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value (YAML syntax), e.g. --set train.epochs=2; repeatable")
    ap.add_argument("--dry-run", action="store_true", help="list the jobs that would run and exit")
    ap.add_argument("--max-jobs", type=int, default=None, help="run at most this many pending jobs")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    run_experiment(cfg, dry_run=a.dry_run, max_jobs=a.max_jobs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
