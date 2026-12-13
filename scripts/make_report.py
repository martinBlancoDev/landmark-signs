"""Regenerate every number, table and figure of the paper from results/*.csv (one command, idempotent).

    uv run python scripts/make_report.py                 # everything
    uv run python scripts/make_report.py --no-figures    # numbers.tex, tables and the summary only (fast)

Writes (see paper/generated/README.md for the macro/table/figure contract):
- paper/generated/numbers.tex     one \\newcommand per number used in the text
- paper/tables/tab_*.tex          booktabs tabulars (no hand-typed numbers)
- paper/figures/fig_*.pdf         + docs/figures/fig_*.png
- docs/results_summary.md         human-readable summary of every experiment

Works with partial results: missing experiments -> \\textbf{[TBD]} placeholders (and a warning), running
experiments -> values followed by \\PartialMark. The baseline CSVs carry an older config_hash than the current
configs: they are aggregated by their own latest hash (see landmark_signs.report.EXPERIMENTS).
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from landmark_signs.paths import REPO_ROOT  # noqa: E402
from landmark_signs.report import OutputPaths, load_report, status_frame, write_all  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(REPO_ROOT / "results"), help="results directory")
    ap.add_argument("--configs", default=str(REPO_ROOT / "configs"), help="configs directory")
    ap.add_argument("--no-figures", action="store_true", help="skip the figures")
    ap.add_argument("--strict", action="store_true", help="exit 1 if any experiment is missing or partial")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    t0 = time.time()
    rep = load_report(a.results, a.configs)
    written = write_all(rep, OutputPaths(), figures=not a.no_figures)
    print(status_frame(rep)[["experiment", "status", "rows done / expected"]].to_string(index=False))
    for kind, paths in written.items():
        print(f"{kind:8s} {len(paths):3d} file(s): " + ", ".join(p.relative_to(REPO_ROOT).as_posix() for p in paths[:4])
              + (" ..." if len(paths) > 4 else ""))
    print(f"{len(rep.warnings)} warning(s); done in {time.time() - t0:.1f}s")
    if a.strict and any(e.status != "complete" for e in rep.experiments.values()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
