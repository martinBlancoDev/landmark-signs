"""Measure CPU inference cost of the E1 models on an otherwise idle machine.

The per-run timings in results/e1_*.csv were measured while several experiments shared the CPU, so they are
inflated. Run this when nothing else is running:

    uv run python scripts/benchmark_inference.py --note "idle laptop, on AC power"

It builds each E1 architecture from its config (latency does not depend on the trained weights), times one
forward pass with batch size 1 (median of many runs), times feature extraction on real LSU-DS sequences, and
appends one row per (experiment, threads) to results/inference_benchmark.csv. src/report.py prefers these
numbers (threads = 1) over the per-run timings.
"""
from __future__ import annotations

import argparse
import csv
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from landmark_signs.data import load_sequence
from landmark_signs.features import FeatureConfig, compute_features, feature_layout
from landmark_signs.models import build_model, count_params, model_spec
from landmark_signs.paths import REPO_ROOT, get_path
from landmark_signs.train import load_config

OUT = REPO_ROOT / "results" / "inference_benchmark.csv"
FIELDS = ["timestamp", "git_commit", "experiment", "model", "n_params", "threads", "T", "D", "infer_ms_median",
          "infer_ms_p90", "feat_ms_median", "n_feat_seqs", "cpu", "torch", "note"]


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                               capture_output=True, text=True).stdout.strip()
        return out + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


@torch.inference_mode()
def forward_times(model: torch.nn.Module, T: int, D: int, n: int, warmup: int) -> list[float]:
    x, m = torch.randn(1, T, D), torch.ones(1, T, dtype=torch.bool)
    for _ in range(warmup):
        model(x, m)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        model(x, m)
        times.append((time.perf_counter() - t0) * 1000)
    return times


def feature_ms(fcfg: FeatureConfig, paths: list[Path]) -> float:
    times = []
    for p in paths:
        seq = load_sequence(p)
        t0 = time.perf_counter()
        compute_features(seq, fcfg)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=["configs/e1_gru.yaml", "configs/e1_transformer.yaml"])
    ap.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    ap.add_argument("--n", type=int, default=300, help="timed forward passes per setting")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--n-feat", type=int, default=100, help="real sequences used to time feature extraction")
    ap.add_argument("--note", default="", help="free text describing the machine state (e.g. idle, on AC)")
    a = ap.parse_args()

    root = get_path("lsu_npz_root")
    idx = pd.read_csv(root / "index.csv")
    idx = idx[(idx["task"] == "T2") & (idx["camera"] == 0)]
    paths = [root / p for p in idx["path"].sample(n=min(a.n_feat, len(idx)), random_state=0)]
    n_classes = int(idx["label_idx"].nunique())

    rows = []
    for cfg_path in a.configs:
        cfg = load_config(cfg_path)
        exp = cfg["experiment"]["name"] if isinstance(cfg.get("experiment"), dict) else Path(cfg_path).stem
        fcfg = FeatureConfig.from_dict(cfg["features"])
        D = feature_layout(fcfg).dim
        spec = model_spec(cfg["model"])
        torch.manual_seed(0)
        model = build_model(spec, D, n_classes, fcfg.T).eval()
        feat = feature_ms(fcfg, paths)
        for th in a.threads:
            torch.set_num_threads(th)
            t = forward_times(model, fcfg.T, D, a.n, a.warmup)
            rows.append({
                "timestamp": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
                "experiment": exp, "model": spec["type"], "n_params": count_params(model), "threads": th,
                "T": fcfg.T, "D": D, "infer_ms_median": round(float(np.median(t)), 3),
                "infer_ms_p90": round(float(np.percentile(t, 90)), 3), "feat_ms_median": round(feat, 3),
                "n_feat_seqs": len(paths), "cpu": platform.processor() or platform.machine(),
                "torch": torch.__version__, "note": a.note,
            })
            r = rows[-1]
            print(f"{exp:16s} {spec['type']:12s} threads={th}: forward {r['infer_ms_median']:.2f} ms "
                  f"(p90 {r['infer_ms_p90']:.2f}), features {feat:.2f} ms")

    new = not OUT.exists()
    with open(OUT, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"appended {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
