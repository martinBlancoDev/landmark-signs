"""Train the final *demo* model on all available signers: no held-out test signer, early stopping on one validation
signer. It uses the experiments' training code (landmark_signs.train: Standardizer, AugBank, train_neural,
save_checkpoint) and stores everything the webcam demo needs in the checkpoint: labels, feature config,
standardizer, and the training-set statistics for the demo's domain check (landmark_signs.live.domain_reference).

    uv run python scripts/train_final.py --config configs/final_lsu_t2.yaml          # private LSU-DS demo model
    uv run python scripts/train_final.py --config configs/final_lsa64.yaml           # public demo model (LSA64)
    uv run python scripts/train_final.py --config configs/final_lsu_t2.yaml --set train.epochs=20   # quick model
    uv run python scripts/train_final.py --config configs/final_lsu_t2.yaml --dry-run                # split only

Output (outside the repo): <checkpoints_root>/final/<experiment>/<model>_seed<seed>.pt plus a .json with the same
metadata and no weights. A run with --set overrides gets a "__<hash>" suffix, so a quick test model never
overwrites the real one. Log: logs/<experiment>.log.

This is a demo model, not an evaluation: there is no test signer, so the only accuracy it reports is on the
validation signer used for early stopping (optimistic). Evaluation numbers come from the LOSO experiments.
LSU-DS-trained weights stay private (docs/lsu_license_notes.md); the public demo uses final_lsa64.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import torch
import yaml

from landmark_signs.augment import AugmentConfig
from landmark_signs.data import feature_tensor, label_names, load_labels, load_raw_dataset, n_classes_for
from landmark_signs.features import FEATURES_VERSION, FeatureConfig, Standardizer, feature_layout
from landmark_signs.live import domain_reference, window_stats
from landmark_signs.metrics import classification_metrics
from landmark_signs.models import count_params, model_spec
from landmark_signs.paths import REPO_ROOT, get_path
from landmark_signs.splits import choose_val_signer
from landmark_signs.train import (
    NEURAL,
    TRAIN_VERSION,
    AugBank,
    code_fingerprint,
    config_hash,
    git_commit,
    load_config,
    measure_inference_ms,
    predict_scores,
    save_checkpoint,
    train_neural,
)

log = logging.getLogger("landmark_signs")


def drop_excluded(df: pd.DataFrame, idx: np.ndarray, rules: Iterable[Mapping[str, Any]] | None) -> np.ndarray:
    """Remove rows matching any data.exclude rule, e.g. {signer: 9, label_idx: 11} (same rule as the experiments;
    ExperimentRunner._drop_excluded is a private method, so the 6 lines are repeated here)."""
    rules = list(rules or [])
    if not rules or len(idx) == 0:
        return idx
    sub = df.iloc[idx]
    bad = np.zeros(len(idx), dtype=bool)
    for rule in rules:
        m = np.ones(len(idx), dtype=bool)
        for col, val in rule.items():
            m &= (sub[col] == val).to_numpy()
        bad |= m
    return idx[~bad]


def pick_val_signer(df: pd.DataFrame, signers: list[int], choice: Any, seed: int, min_frac: float = 0.5) -> int | None:
    """Validation signer for early stopping. "auto": `splits.choose_val_signer` among the signers that have at least
    `min_frac` x the median number of sequences (so a signer with a handful of sequences is never the validation
    set); an int: that signer; null/"none": no validation (no early stopping)."""
    if choice is None or str(choice).lower() == "none":
        return None
    if str(choice).lower() != "auto":
        v = int(choice)
        if v not in signers:
            raise ValueError(f"val_signer {v} not in the data's signers {signers}")
        return v
    counts = df.groupby("signer").size()
    eligible = [s for s in signers if counts.get(s, 0) >= min_frac * float(np.median(counts.to_numpy()))]
    return choose_val_signer(eligible or signers, seed, test_signer=0)


def setup_logging(log_file: Path) -> list[logging.Handler]:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.DEBUG)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    sh.setLevel(logging.DEBUG)  # train_neural logs epochs 1, 10, 20, ... at DEBUG: show them as progress
    log.setLevel(logging.DEBUG)
    log.addHandler(fh)
    log.addHandler(sh)
    return [fh, sh]


def checkpoint_path(cfg: Mapping[str, Any], seed: int, overrides: list[str], out: str | None) -> Path:
    if out:
        return Path(out)
    o = cfg.get("output") or {}
    root = Path(o["checkpoints_root"]) if o.get("checkpoints_root") else get_path("checkpoints_root")
    fin = cfg.get("final") or {}
    stem = f"{cfg['model']['type']}_seed{seed}"
    if overrides:
        stem += "__" + config_hash(sorted(overrides), 8)
    return root / str(fin.get("subdir", "final")) / str(cfg["experiment"]) / f"{stem}.pt"


def _plain(x: Any) -> Any:
    """numpy scalars -> Python numbers (torch.load(weights_only=True) and json need plain types)."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x)
    return x


def train_final(cfg: dict, seed: int, ckpt: Path, dry_run: bool = False) -> dict[str, Any]:
    """Train and save the final model described by a merged config; returns the saved metadata (no weights)."""
    mtype = cfg["model"]["type"]
    if mtype not in NEURAL:
        raise ValueError(f"the demo needs a neural model ({NEURAL}), got {mtype!r}")
    torch.set_num_threads(int(cfg.get("threads", 2)))
    torch.use_deterministic_algorithms(True, warn_only=True)
    out = cfg.get("output") or {}
    use_cache = bool(out.get("use_cache", True))
    cache_root = Path(out["cache_root"]) if out.get("cache_root") else get_path("cache_root")
    data = cfg["data"]
    task = str(data["task"])
    cams = [int(c) for c in data["train_cameras"]]
    signers = None if data.get("signers", "all") == "all" else [int(s) for s in data["signers"]]
    raw = load_raw_dataset(data.get("root"), task, cams, signers, cache_root, use_cache)
    n_classes = int(data.get("n_classes") or n_classes_for(task, raw.df))
    names = label_names(task, n_classes)
    all_signers = sorted(int(s) for s in raw.df["signer"].unique())
    val = pick_val_signer(raw.df, all_signers, (cfg.get("final") or {}).get("val_signer", "auto"), seed)
    train_signers = [s for s in all_signers if s != val]
    tr = drop_excluded(raw.df, raw.select(train_signers, cams), data.get("exclude"))
    va = drop_excluded(raw.df, raw.select([val], cams), data.get("exclude")) if val is not None else np.zeros(0, int)
    y = raw.labels
    missing = sorted(set(range(n_classes)) - set(y[tr].tolist()))
    log.info("=== final model %s | task %s | cameras %s | %d sequences, signers %s", cfg["experiment"], task, cams,
             len(raw), all_signers)
    log.info("train signers %s (%d sequences) | validation signer %s (%d sequences) | %d classes%s", train_signers,
             len(tr), val, len(va), n_classes, f" | classes without training data: {missing}" if missing else "")
    if dry_run:
        return {"train_signers": train_signers, "val_signer": val, "n_train": len(tr), "n_val": len(va)}
    if len(tr) == 0:
        raise ValueError("empty training set")

    fcfg = FeatureConfig.from_dict(cfg["features"])
    layout = feature_layout(fcfg)
    X, M = feature_tensor(raw, fcfg, cache_root, use_cache)
    std = Standardizer.fit(X[tr], layout)
    acfg = AugmentConfig.from_dict(cfg["augment"])
    t0 = time.time()
    if acfg.enabled:  # same number of augmented copies as ExperimentRunner._fit_neural
        copies = max(1, int(acfg.bank_size), math.ceil(int(acfg.bank_min_samples) / len(tr)))
        Xb, Mb = AugBank(raw, fcfg, acfg, seed).get(tr, copies)
        log.info("augmentation bank %s in %.1fs", Xb.shape, time.time() - t0)
    else:
        Xb, Mb = X[tr][:, None], M[tr][:, None]
    Zva = std.transform(X[va]) if len(va) else None
    spe = math.ceil(len(tr) / int(cfg["train"]["batch_size"]))
    log.info("training %s: at most %s epochs x %d steps (early stopping on signer %s)", mtype,
             cfg["train"]["epochs"], spe, val)
    model, info = train_neural(Xb, Mb, y[tr], Zva, M[va] if len(va) else None, y[va] if len(va) else None,
                               model_spec(cfg["model"]), cfg["train"], n_classes, seed, transform=std.transform)
    log.info("trained in %.0fs: best epoch %s of %s, val top-1 %.3f", info["train_time_s"], info["best_epoch"],
             info["epochs_run"], info["val_top1"])

    Ztr = std.transform(X[tr])
    train_top1 = float((predict_scores(model, Ztr, M[tr]).argmax(1) == y[tr]).mean())
    val_metrics: dict[str, Any] = {}
    if len(va):
        met = classification_metrics(y[va], predict_scores(model, Zva, M[va]), n_classes)
        val_metrics = {k: float(met[k]) for k in ("top1", "top5", "macro_f1")}
    ref = domain_reference([window_stats(raw.sequences[int(i)], Ztr[j], layout) for j, i in enumerate(tr)])
    n_params = count_params(model)
    infer_ms = measure_inference_ms(model, fcfg.T, layout.dim)
    labels_yaml = load_labels(task)
    label_info = ([{k: lab.get(k) for k in ("idx", "label", "gloss", "gloss_en")} for lab in labels_yaml[:n_classes]]
                  if labels_yaml else None)
    meta = _plain({
        # the keys ExperimentRunner.run_job stores (load_checkpoint / predict_sequence need them)
        "model_cfg": model_spec(cfg["model"]), "feature_cfg": fcfg.to_dict(), "standardizer": std.to_dict(),
        "in_dim": layout.dim, "n_classes": n_classes, "T": fcfg.T, "task": task, "labels": names,
        "train_signers": train_signers, "val_signer": val, "seed": seed,
        "train_key": config_hash({"v": TRAIN_VERSION, "cfg": {k: v for k, v in cfg.items() if k != "output"},
                                  "seed": seed, "data": raw.key, "code": code_fingerprint()}),
        "info": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in info.items()},
        # final-model extras
        "final": True, "experiment": cfg["experiment"], "label_info": label_info, "train_cameras": cams,
        "n_train": int(len(tr)), "n_val": int(len(va)), "excluded": data.get("exclude") or [],
        "train_top1": train_top1, "val_metrics": val_metrics, "n_params": n_params, "infer_ms": infer_ms,
        "domain_stats": ref.to_dict(), "features_version": FEATURES_VERSION, "data_key": raw.key,
        "data_fingerprint": raw.fingerprint, "code_fingerprint": code_fingerprint(), "git_commit": git_commit(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config_yaml": yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
    })
    save_checkpoint(ckpt, model, meta)
    side = {k: v for k, v in meta.items() if k not in ("standardizer", "config_yaml")}
    side["checkpoint"] = str(ckpt)
    ckpt.with_suffix(".json").write_text(json.dumps(side, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("saved %s (%d params, %.2f ms/forward, train top-1 %.3f, val %s)", ckpt, n_params, infer_ms, train_top1,
             {k: round(v, 3) for k, v in val_metrics.items()})
    log.info("domain reference (training means): %s",
             {k: round(v, 3) for k, v in ref.mean.items()})
    return side


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="configs/final_*.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value (YAML syntax), e.g. --set train.epochs=20 (adds a hash suffix "
                         "to the checkpoint name)")
    ap.add_argument("--seed", type=int, default=None, help="default: final.seed of the config")
    ap.add_argument("--out", default=None, help="explicit checkpoint path (.pt)")
    ap.add_argument("--dry-run", action="store_true", help="load the data, print the split and exit")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    seed = a.seed if a.seed is not None else int((cfg.get("final") or {}).get("seed", cfg["seeds"][0]))
    ckpt = checkpoint_path(cfg, seed, a.set, a.out)
    logs_dir = Path((cfg.get("output") or {}).get("logs_dir") or "logs")
    logs_dir = logs_dir if logs_dir.is_absolute() else REPO_ROOT / logs_dir
    handlers = setup_logging(logs_dir / f"{cfg['experiment']}.log")
    try:
        log.info("config %s overrides %s -> %s", a.config, a.set, ckpt)
        train_final(cfg, seed, ckpt, a.dry_run)
    finally:
        for h in handlers:
            log.removeHandler(h)
            h.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
