"""Training loop + experiment harness (LOSO, learning curves, cross-camera, test-time degradations).

    uv run python scripts/run_experiment.py --config configs/e1_gru.yaml

A config (merged on top of configs/base.yaml) defines a list of *variants* (training setups); each variant is run
for every seed and every split of its protocol (a *job*), and every job is evaluated under one or more test
*conditions*. One row per (experiment, variant, fold, seed, condition, config_hash) is appended to
results/<experiment>.csv; rows whose key already exists are skipped (resumable). `config_hash` hashes everything in
the resolved config that can change a result (data filter, features, augmentation, model, training, protocol
seeds, the test condition), but not output paths, thread count, the list of seeds/folds or other variants; so a
changed setting is re-run instead of being silently skipped. Only rows with status == "ok" carry metrics.
A lock file next to the CSV stops two processes from running the same experiment at once.

Neural models are checkpointed under get_path("checkpoints_root") by a hash of everything that defines the
training run (training files incl. size/mtime, feature config + FEATURES_VERSION, augmentation, model, training
settings, seed and a fingerprint of the code of features/augment/models/train), so an experiment that needs a model
another experiment already trained (E3/E4/E5 reuse E1 models) loads it instead of retraining, and never loads one
trained on different features or code.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import logging
import math
import os
import random
import subprocess
import time
import zlib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from landmark_signs.augment import AugmentConfig, augment_sequence, degrade
from landmark_signs.baselines import DTWKNN, LogRegBaseline
from landmark_signs.data import (
    RawDataset,
    feature_tensor,
    index_with_stats,
    label_names,
    load_raw_dataset,
    n_classes_for,
    resolve_root,
)
from landmark_signs.features import (
    FEATURES_VERSION,
    FeatureConfig,
    FeatureLayout,
    Standardizer,
    compute_features,
    feature_layout,
)
from landmark_signs.metrics import classification_metrics
from landmark_signs.models import build_model, count_params, model_spec, transfer_weights
from landmark_signs.paths import REPO_ROOT, get_path
from landmark_signs.splits import (
    Split,
    choose_val_signer,
    learning_curve_splits,
    loso_splits,
    pick_test_signers,
    subsample_repetitions,
)

TRAIN_VERSION = 1
log = logging.getLogger("landmark_signs")

RESULT_COLUMNS = [
    "experiment", "variant", "fold", "seed", "condition", "config_hash", "status", "model", "task", "protocol",
    "train_cameras", "test_cameras", "test_signer", "val_signer", "train_signers", "k", "draw", "reps", "n_train",
    "n_val", "n_test", "n_classes", "top1", "top5", "macro_f1", "val_top1", "best_epoch", "epochs_run", "steps_run",
    "n_params", "train_time_s", "infer_ms_per_seq", "feat_ms_per_seq", "feature_hash", "train_key",
    "init_key", "checkpoint_reused", "code_fingerprint", "data_fingerprint", "git_commit", "timestamp", "confusion_file",
]
KEY_COLUMNS = ("experiment", "variant", "fold", "seed", "condition", "config_hash")
NEURAL = ("gru", "transformer")
# Top-level config sections that cannot change a result row (paths, threads, which seeds/folds/variants exist).
_NON_RESULT_KEYS = ("experiment", "variants", "seeds", "threads", "output", "eval")
_NON_RESULT_PROTOCOL = ("test_signers", "n_test_signers", "ks", "n_draws")
_CODE_FILES = ("features.py", "augment.py", "models.py", "train.py")


# ======================================================================================================== config ==
def deep_merge(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict:
    """Recursive dict merge; values of b win; lists are replaced, not concatenated."""
    out = copy.deepcopy(dict(a))
    for k, v in (b or {}).items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_by_path(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = cfg
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict:
    """Read a YAML config, merge it over its `inherit` file (default base.yaml) and apply "a.b=value" overrides."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None if path.name == "base.yaml" else "base.yaml")
    if parent:
        cfg = deep_merge(load_config(path.parent / parent), cfg)
    cfg.setdefault("experiment", path.stem)
    for ov in overrides:
        k, _, v = ov.partition("=")
        set_by_path(cfg, k.strip(), yaml.safe_load(v))
    return cfg


def config_hash(obj: Any, n: int = 16) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:n]


def code_fingerprint() -> str:
    """sha1 of the source of features.py, augment.py, models.py and train.py (line endings normalized)."""
    h = hashlib.sha1()
    here = Path(__file__).resolve().parent
    for name in _CODE_FILES:
        h.update(name.encode())
        h.update((here / name).read_bytes().replace(bytes([13, 10]), bytes([10])))  # CRLF -> LF
    return h.hexdigest()[:12]


# ========================================================================================================= jobs ==
@dataclass(frozen=True)
class Condition:
    """A test condition: which camera(s) and which degradation (E3) to evaluate on."""

    name: str = "clean"
    camera: int | None = None        # None = the training cameras
    fps: float | None = None         # frame dropping to this fps (None / >= native = no change)
    hand_dropout: float = 0.0        # fraction of frames without each hand
    jitter: float = 0.0              # Gaussian sigma in shoulder widths
    # Extractor shift (E3/E5): read the test sequences from another landmark root, e.g. "tasks" ->
    # data.sources.tasks or get_path("lsu_npz_tasks_root"), matched to the main data by
    # (task, signer, label_idx, repetition, camera). Missing files -> status no_test_data.
    source: str | None = None
    match_source: str | None = None  # main data, restricted to the sequences that also exist in that source

    @property
    def degraded(self) -> bool:
        return bool(self.fps) or self.hand_dropout > 0 or self.jitter > 0


def expand_conditions(eval_cfg: Mapping[str, Any]) -> list[Condition]:
    conds = [Condition(**c) for c in (eval_cfg.get("conditions") or [])]
    grid = eval_cfg.get("grid")
    if grid:
        for fps in grid.get("fps", [None]):
            for hd in grid.get("hand_dropout", [0.0]):
                for j in grid.get("jitter", [0.0]):
                    name = f"fps{fps or 'native'}_hd{round(100 * hd)}_j{round(100 * j)}"
                    conds.append(Condition(name=name, fps=fps, hand_dropout=float(hd), jitter=float(j)))
    if not conds:
        conds = [Condition()]
    names = [c.name for c in conds]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate condition names: {names}")
    return conds


@dataclass
class Job:
    variant: str
    cfg: dict
    split: Split
    seed: int
    conditions: list[Condition]


def variant_configs(cfg: Mapping[str, Any]) -> list[tuple[str, dict]]:
    base = {k: v for k, v in cfg.items() if k != "variants"}
    out = []
    for v in cfg.get("variants") or [{"name": "default"}]:
        v = dict(v)
        name = str(v.pop("name"))
        out.append((name, deep_merge(base, v)))
    return out


def make_splits(vcfg: Mapping[str, Any], signers: list[int], seed: int) -> list[Split]:
    p = vcfg["protocol"]
    name = p.get("name", "loso")
    if name == "loso":
        tests = None if p.get("test_signers", "all") == "all" else p["test_signers"]
        return loso_splits(signers, seed, tests, with_val=bool(p.get("val_signer", True)))
    if name == "learning_curve":
        tests = p.get("test_signers", "auto")
        if tests == "auto":
            tests = pick_test_signers(signers, int(p.get("n_test_signers", 5)), int(p.get("split_seed", 0)))
        return learning_curve_splits(signers, tests, p["ks"], int(p.get("n_draws", 2)), int(p.get("split_seed", 0)))
    raise ValueError(f"unknown protocol {name!r}")


def build_jobs(cfg: Mapping[str, Any], signers: list[int]) -> list[Job]:
    jobs = []
    for vname, vcfg in variant_configs(cfg):
        conds = expand_conditions(vcfg.get("eval") or {})
        for seed in vcfg["seeds"]:
            for split in make_splits(vcfg, signers, int(seed)):
                jobs.append(Job(vname, vcfg, split, int(seed), conds))
    return jobs


def result_config(vcfg: Mapping[str, Any], cond: Condition) -> dict:
    """The part of a resolved variant config that can change one result row (input of `config_hash` column)."""
    c = {k: copy.deepcopy(v) for k, v in vcfg.items() if k not in _NON_RESULT_KEYS}
    c["model"] = model_spec(vcfg["model"])               # only the active model type's parameters
    c.get("data", {}).pop("root", None)                   # location, not content
    c.get("data", {}).pop("sources", None)
    for k in _NON_RESULT_PROTOCOL:
        c.get("protocol", {}).pop(k, None)
    c["condition"] = {k: getattr(cond, k) for k in ("name", "camera", "fps", "hand_dropout", "jitter", "source",
                                                    "match_source")}
    return c


def row_config_hash(vcfg: Mapping[str, Any], cond: Condition) -> str:
    return config_hash(result_config(vcfg, cond), 12)


def expected_config_hashes(cfg: Mapping[str, Any]) -> dict[tuple[str, str], str]:
    """{(variant, condition): config_hash} of the current config (used by aggregate.py to drop stale rows)."""
    out = {}
    for vname, vcfg in variant_configs(cfg):
        for cond in expand_conditions(vcfg.get("eval") or {}):
            out[(vname, cond.name)] = row_config_hash(vcfg, cond)
    return out


# ============================================================================================ training utilities ==
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def _crc(s: str) -> int:
    return zlib.crc32(s.encode())


class AugBank:
    """Augmented feature copies per sequence, computed lazily, deterministic per (seed, file, copy), shared by all
    folds of one seed. Copy b of sequence i uses rng = default_rng([seed, crc32(path_i), b]). Stored as float16
    (halves memory for the many copies of tiny learning-curve training sets)."""

    def __init__(self, raw: RawDataset, fcfg: FeatureConfig, acfg: AugmentConfig, seed: int):
        self.raw, self.fcfg, self.acfg, self.seed = raw, fcfg, acfg, seed
        self.store: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}

    def get(self, idx: np.ndarray, copies: int) -> tuple[np.ndarray, np.ndarray]:
        """X [len(idx), copies, T, D] float16 (standardized per batch), M [len(idx), copies, T] bool."""
        D = feature_layout(self.fcfg).dim
        X = np.zeros((len(idx), copies, self.fcfg.T, D), np.float16)
        M = np.zeros((len(idx), copies, self.fcfg.T), bool)
        for r, i in enumerate(idx):
            i = int(i)
            lst = self.store.setdefault(i, [])
            path = str(self.raw.df["path"].iat[i])
            while len(lst) < copies:
                rng = np.random.default_rng([self.seed, _crc(path), len(lst)])
                Xa, Ma = compute_features(augment_sequence(self.raw.sequences[i], rng, self.acfg), self.fcfg)
                lst.append((Xa.astype(np.float16), Ma))
            for b in range(copies):
                X[r, b], M[r, b] = lst[b]
        return X, M


def _param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or n in ("pos", "cls") else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def cosine_lambda(total_steps: int, warmup_steps: int, min_ratio: float):
    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    return f


@torch.inference_mode()
def predict_scores(model: nn.Module, Z: np.ndarray, M: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Softmax probabilities [N, C] for standardized features Z [N, T, D] and frame masks M [N, T]."""
    model.eval()
    out = []
    for a in range(0, len(Z), batch_size):
        logits = model(torch.from_numpy(Z[a:a + batch_size]), torch.from_numpy(M[a:a + batch_size]))
        out.append(torch.softmax(logits, dim=-1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


@torch.inference_mode()
def measure_inference_ms(model: nn.Module, T: int, D: int, n: int = 50, warmup: int = 5) -> float:
    """Median CPU latency (ms) of one forward pass with batch size 1, with the current torch thread setting."""
    model.eval()
    x, m = torch.randn(1, T, D), torch.ones(1, T, dtype=torch.bool)
    for _ in range(warmup):
        model(x, m)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        model(x, m)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def train_neural(Xtr: np.ndarray, Mtr: np.ndarray, ytr: np.ndarray, Zva: np.ndarray | None, Mva: np.ndarray | None,
                 yva: np.ndarray | None, model_cfg: Mapping[str, Any], train_cfg: Mapping[str, Any], n_classes: int,
                 seed: int, transform=None, init_state: Mapping[str, torch.Tensor] | None = None
                 ) -> tuple[nn.Module, dict]:
    """Train a neural model.

    Xtr [n, B, T, D] holds B (augmented) copies per training sample (float16 or float32); `transform` (the
    standardizer) is applied per batch; Zva is already standardized. Batches always have `batch_size` samples,
    drawn from a stream of random permutations (one random copy per draw), so the batch size does not depend on n.
    Schedule: AdamW, linear warmup (`warmup_steps`, or `warmup_epochs` x steps per epoch), cosine decay over the
    total number of steps = `steps_budget` exactly when set, else epochs x ceil(n / batch_size). Validation and early
    stopping run once per epoch (every ceil(n / batch_size) steps); the best weights are restored.
    init_state (fine-tuning): pretrained weights copied into every layer whose name and shape match (the
    classification head of another size is skipped and stays freshly initialized).
    """
    set_seed(seed)
    n, B, T, D = Xtr.shape
    model = build_model(model_cfg, D, n_classes, T)
    if init_state is not None:
        loaded, skipped = transfer_weights(model, init_state)
        log.debug("  initialized %d tensors from the pretrained model; skipped %s", len(loaded), skipped)
    opt = torch.optim.AdamW(_param_groups(model, float(train_cfg["weight_decay"])), lr=float(train_cfg["lr"]))
    bs = int(train_cfg["batch_size"])
    spe = max(1, math.ceil(n / bs))
    budget = train_cfg.get("steps_budget")
    total = int(budget) if budget else int(train_cfg["epochs"]) * spe
    if train_cfg.get("warmup_steps") is not None:
        warm = int(train_cfg["warmup_steps"])
    else:
        warm = int(round(float(train_cfg.get("warmup_epochs", 0)) * spe))
    warm = min(warm, total // 4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_lambda(total, warm, float(train_cfg.get("min_lr_ratio", 0.01))))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=float(train_cfg.get("label_smoothing", 0.0)))
    es = train_cfg.get("early_stopping") or {}
    use_es = bool(es.get("enabled")) and Zva is not None and len(Zva) > 0
    patience = int(es.get("patience", 15))
    monitor = es.get("monitor", "val_top1")
    clip = float(train_cfg.get("grad_clip", 0) or 0)
    rng = np.random.default_rng([seed, 909])
    ytr_t = torch.from_numpy(ytr.astype(np.int64))
    Zva_t = torch.from_numpy(np.asarray(Zva, np.float32)) if Zva is not None and len(Zva) else None
    Mva_t = torch.from_numpy(Mva) if Zva_t is not None else None
    yva_t = torch.from_numpy(yva.astype(np.int64)) if Zva_t is not None else None
    tf = transform or (lambda a: np.asarray(a, np.float32))

    def evaluate_val() -> tuple[float, float]:
        model.eval()
        with torch.inference_mode():
            logits = model(Zva_t, Mva_t)
            return float((logits.argmax(1) == yva_t).float().mean()), float(nn.functional.cross_entropy(logits, yva_t))

    buf_i, buf_c = np.zeros(0, np.int64), np.zeros(0, np.int64)

    def next_batch() -> tuple[np.ndarray, np.ndarray]:
        nonlocal buf_i, buf_c
        while len(buf_i) < bs:
            buf_i = np.concatenate([buf_i, rng.permutation(n)])
            buf_c = np.concatenate([buf_c, rng.integers(B, size=n)])
        out = buf_i[:bs], buf_c[:bs]
        buf_i, buf_c = buf_i[bs:], buf_c[bs:]
        return out

    best_score, best_state, best_step, bad = None, None, 0, 0
    t0 = time.time()
    run_loss, run_n, step = 0.0, 0, 0
    model.train()
    for step in range(1, total + 1):
        idx, cp = next_batch()
        xb = torch.from_numpy(tf(Xtr[idx, cp]))
        mb = torch.from_numpy(np.ascontiguousarray(Mtr[idx, cp]))
        loss = loss_fn(model(xb, mb), ytr_t[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        sched.step()
        run_loss += loss.item() * len(idx)
        run_n += len(idx)
        if step % spe and step != total:
            continue
        epoch = math.ceil(step / spe)                       # end of an epoch (or of the step budget)
        rec = {"train_loss": run_loss / max(run_n, 1)}
        run_loss, run_n = 0.0, 0
        if use_es:
            acc, vloss = evaluate_val()
            rec.update(val_top1=acc, val_loss=vloss)
            score = (acc, -vloss) if monitor == "val_top1" else (-vloss, acc)
            if best_score is None or score > best_score:
                best_score, best_step, bad = score, step, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            model.train()
        if epoch % 10 == 0 or epoch == 1:
            log.debug("  epoch %d (step %d) %s", epoch, step, {k: round(v, 4) for k, v in rec.items()})
        if use_es and bad >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_step = step
    info = {"best_epoch": round(best_step / spe, 2), "epochs_run": round(step / spe, 2), "steps_run": step,
            "train_time_s": time.time() - t0, "val_top1": float("nan")}
    if Zva_t is not None:
        info["val_top1"] = evaluate_val()[0]
    return model, info


def save_checkpoint(path: Path, model: nn.Module, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save({"state_dict": model.state_dict(), **payload}, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path) -> tuple[nn.Module, FeatureConfig, Standardizer, dict]:
    """Load a trained model for inference (also used by the webcam demo): model (eval mode), feature config,
    standardizer and the stored metadata (labels, train signers, info, ...)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    fcfg = FeatureConfig.from_dict(ck["feature_cfg"])
    model = build_model(ck["model_cfg"], int(ck["in_dim"]), int(ck["n_classes"]), int(ck["T"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, fcfg, Standardizer.from_dict(ck["standardizer"]), ck


def predict_sequence(model: nn.Module, fcfg: FeatureConfig, std: Standardizer, seq: Mapping[str, Any]) -> np.ndarray:
    """Class probabilities [C] for one contract sequence dict (the webcam demo passes its window here)."""
    X, M = compute_features(seq, fcfg)
    return predict_scores(model, std.transform(X[None]), M[None])[0]


# ===================================================================================================== the runner ==
def git_commit() -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                           timeout=10)
        if h.returncode != 0:
            return "nocommit"
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return h.stdout.strip() + ("+dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "nogit"


def _fmt_time(s: float) -> str:
    s = int(max(s, 0))
    return f"{s // 3600}h{(s % 3600) // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


MATCH_COLUMNS = ("task", "signer", "label_idx", "repetition", "camera")


def _files_fp(df: pd.DataFrame, idx: np.ndarray) -> str:
    """Order-independent fingerprint of (path, size, mtime) of the rows idx: re-extracted data -> new key."""
    sub = df.iloc[idx]
    cols = [c for c in ("path", "file_size", "file_mtime_ns") if c in sub.columns]
    return config_hash(sorted(map(tuple, sub[cols].astype(str).to_numpy().tolist())))


def _repo_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def _results_raw_root(out_cfg: Mapping[str, Any]) -> Path:
    if out_cfg.get("results_raw"):
        return Path(out_cfg["results_raw"])
    try:
        return get_path("results_raw")
    except KeyError:
        return get_path("cache_root").parent / "results_raw"


class ResultsLock:
    """Exclusive OS-level lock on <results csv>.lock (released automatically if the process dies)."""

    def __init__(self, path: Path):
        self.path = path
        self.fh = None

    def __enter__(self) -> "ResultsLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+")
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            raise RuntimeError(f"another process is already running this experiment (lock held on {self.path}); "
                               "wait for it to finish or stop it first") from None
        self.fh = fh
        return self

    def __exit__(self, *exc) -> None:
        try:
            if os.name == "nt":
                import msvcrt

                self.fh.seek(0)
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
        finally:
            self.fh.close()
            try:
                self.path.unlink()
            except OSError:
                pass


class ExperimentRunner:
    def __init__(self, cfg: Mapping[str, Any]):
        self.cfg = dict(cfg)
        self.name = str(cfg["experiment"])
        out = cfg.get("output") or {}
        self.out = out
        # run_name = file stem of every output; the CLI sets "<experiment>__<hash>" for --set (scratch) runs
        run = str(out.get("run_name") or self.name)
        self.run_name = run
        self.results_csv = _repo_path(out.get("results_dir", "results")) / f"{run}.csv"
        self.confusion_dir = _repo_path(out.get("confusion_dir", "results/confusion")) / run
        self.log_file = _repo_path(out.get("logs_dir", "logs")) / f"{run}.log"
        self.cache_root = Path(out["cache_root"]) if out.get("cache_root") else get_path("cache_root")
        self.ckpt_root = Path(out["checkpoints_root"]) if out.get("checkpoints_root") else get_path("checkpoints_root")
        self.raw_root = _results_raw_root(out) / run
        self._feat_memo: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        self._bank: tuple[tuple, AugBank] | None = None
        self._sources: dict[str, RawDataset | None] = {}
        self._lookup: dict[str, dict[tuple, int]] = {}
        self._pretrained: dict[str, tuple[dict, Standardizer]] = {}
        self._pindex: dict[tuple, pd.DataFrame] = {}
        self.git = git_commit()
        self.code_fp = code_fingerprint()

    # ---------------------------------------------------------------------------------------------- logging/csv --
    def _setup_logging(self) -> list[logging.Handler]:
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
        fh = logging.FileHandler(self.log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        fh.setLevel(logging.DEBUG)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        sh.setLevel(logging.INFO)
        log.setLevel(logging.DEBUG)
        log.addHandler(fh)
        log.addHandler(sh)
        return [fh, sh]

    def done_keys(self) -> set[tuple[str, ...]]:
        if not self.results_csv.exists():
            return set()
        df = pd.read_csv(self.results_csv, dtype=str, keep_default_na=False)
        missing = [c for c in KEY_COLUMNS if c not in df.columns]
        if missing:
            raise RuntimeError(f"{self.results_csv} was written by an older harness (no {missing} columns); "
                               "move it away before resuming")
        return {tuple(r) for r in df[list(KEY_COLUMNS)].itertuples(index=False, name=None)}

    def _append_rows(self, rows: list[dict]) -> list[dict]:
        """Append rows whose key is not in the CSV yet (the CSV is re-read first); returns the rows written."""
        done = self.done_keys()
        rows = [r for r in rows if tuple(str(r[k]) for k in KEY_COLUMNS) not in done]
        self.results_csv.parent.mkdir(parents=True, exist_ok=True)
        new = not self.results_csv.exists()
        with open(self.results_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=RESULT_COLUMNS, extrasaction="ignore")
            if new:
                w.writeheader()
            for r in rows:
                w.writerow(r)
        return rows

    # ------------------------------------------------------------------------------------------------- data --
    def _cameras_needed(self) -> list[int]:
        cams: set[int] = set()
        for _, v in variant_configs(self.cfg):
            cams |= {int(c) for c in v["data"]["train_cameras"]}
            cams |= {c.camera for c in expand_conditions(v.get("eval") or {}) if c.camera is not None}
        return sorted(cams)

    def features(self, fcfg: FeatureConfig, raw: RawDataset | None = None) -> tuple[np.ndarray, np.ndarray]:
        raw = raw or self.raw
        h = (raw.key, fcfg.hash())
        if h not in self._feat_memo:
            if fcfg.use_face and not any(np.asarray(sq["face_mask"]).any() for sq in raw.sequences):
                log.warning("use_face=True but no sequence has face landmarks: the face channels are all zeros")
            if len(self._feat_memo) >= 3:
                self._feat_memo.pop(next(iter(self._feat_memo)))
            self._feat_memo[h] = feature_tensor(raw, fcfg, self.cache_root, self.out.get("use_cache", True))
        return self._feat_memo[h]

    def bank(self, fcfg: FeatureConfig, acfg: AugmentConfig, seed: int, raw: RawDataset | None = None) -> AugBank:
        raw = raw or self.raw
        key = (raw.key, fcfg.hash(), config_hash(acfg.to_dict()), seed)
        if self._bank is None or self._bank[0] != key:
            self._bank = (key, AugBank(raw, fcfg, acfg, seed))
        return self._bank[1]

    # ------------------------------------------------------------------------- other landmark sources (E3/E5) --
    def source_root(self, name: str) -> Path:
        explicit = (self.cfg["data"].get("sources") or {}).get(name)
        if explicit:
            return Path(explicit)
        try:
            return get_path(f"lsu_npz_{name}_root")
        except KeyError:
            return get_path("cache_root").parent / f"lsu_npz_{name}"

    def source_raw(self, name: str) -> RawDataset | None:
        """The same task/cameras read from another landmark root (None if unavailable -> no_test_data rows)."""
        if name not in self._sources:
            root = self.source_root(name)
            raw = None
            if not (root / "index.csv").exists():
                log.warning("source %r: no %s -> its conditions get status no_test_data", name, root / "index.csv")
            else:
                try:
                    raw = load_raw_dataset(root, self.task, self.cams, None, self.cache_root,
                                           self.out.get("use_cache", True))
                    log.info("source %r: %d sequences from %s", name, len(raw), root)
                except (ValueError, FileNotFoundError) as e:
                    log.warning("source %r unusable (%s) -> status no_test_data", name, e)
            self._sources[name] = raw
            if raw is not None:
                keys = raw.df[list(MATCH_COLUMNS)].astype(str).itertuples(index=False, name=None)
                self._lookup[name] = {k: j for j, k in enumerate(keys)}
        return self._sources[name]

    def match(self, idx: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Main-data rows idx that exist in source `name` (by MATCH_COLUMNS) and their row indices there."""
        if self.source_raw(name) is None or len(idx) == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        lookup = self._lookup[name]
        keys = self.raw.df.iloc[idx][list(MATCH_COLUMNS)].astype(str).itertuples(index=False, name=None)
        pairs = [(int(i), lookup[k]) for i, k in zip(idx, keys) if k in lookup]
        if not pairs:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        a, b = zip(*pairs)
        return np.asarray(a, np.int64), np.asarray(b, np.int64)

    # ---------------------------------------------------------------------------------- pretraining (E7) --
    def pretrain_plan(self, job: Job, fcfg: FeatureConfig) -> dict | None:
        """Everything that defines the pretraining run of a job (None if pretrain.enabled is false). Computed from
        the pretraining index.csv and file stats only, so dry-runs can look the checkpoint up by its key."""
        p = job.cfg.get("pretrain") or {}
        if not p.get("enabled"):
            return None
        pdata = p.get("data") or {}
        ptask = str(pdata.get("task", "LSA64"))
        root = resolve_root(pdata.get("root"), ptask)
        cams = None if pdata.get("cameras") in (None, "all") else [int(c) for c in pdata["cameras"]]
        signers = None if pdata.get("signers", "all") == "all" else [int(s) for s in pdata["signers"]]
        mkey = (str(root), ptask, str(cams), str(signers))
        if mkey not in self._pindex:
            self._pindex[mkey] = index_with_stats(root, ptask, cams, signers)[0]
        df = self._pindex[mkey]
        all_s = sorted(int(s) for s in df["signer"].unique())
        val = choose_val_signer(all_s, job.seed, 0) if p.get("val_signer", True) and len(all_s) > 1 else None
        sig = df["signer"].to_numpy()
        tr, va = np.flatnonzero(sig != val), np.flatnonzero(sig == val)
        ptrain = deep_merge(job.cfg["train"], p.get("train") or {})
        paug = deep_merge(job.cfg["augment"], p.get("augment") or {})
        pmodel = model_spec(job.cfg["model"])
        n_cls = int(pdata.get("n_classes") or n_classes_for(ptask, df))
        payload = {"v": TRAIN_VERSION, "kind": "pretrain", "task": ptask, "train_files": _files_fp(df, tr),
                   "val_files": _files_fp(df, va), "features": fcfg.to_dict(), "feature_hash": fcfg.hash(),
                   "features_version": FEATURES_VERSION, "code": self.code_fp, "augment": paug, "model": pmodel,
                   "train": ptrain, "seed": job.seed, "n_classes": n_cls}
        key = config_hash(payload)
        return {"key": key, "path": self.ckpt_root / f"pretrain_{pmodel['type']}_{key}.pt", "root": root,
                "task": ptask, "cameras": cams, "signers": signers, "val": val, "train": ptrain, "augment": paug,
                "model": pmodel, "n_classes": n_cls, "payload": payload,
                "standardizer": p.get("standardizer", "target")}

    def pretrained(self, plan: dict, fcfg: FeatureConfig, seed: int) -> tuple[dict, Standardizer]:
        """(state_dict, standardizer) of the pretrained model: loaded by key if the checkpoint exists, else trained."""
        key = plan["key"]
        if key in self._pretrained:
            return self._pretrained[key]
        path = plan["path"]
        if self.out.get("reuse_checkpoints", True) and path.exists():
            ck = torch.load(path, map_location="cpu", weights_only=True)
            log.info("pretrained checkpoint found by key: %s", path)
        else:
            t0 = time.time()
            raw = load_raw_dataset(plan["root"], plan["task"], plan["cameras"], plan["signers"], self.cache_root,
                                   self.out.get("use_cache", True))
            val = plan["val"]
            tr = raw.select([s for s in raw.df["signer"].unique() if s != val])
            va = raw.select([val]) if val is not None else np.zeros(0, np.int64)
            if _files_fp(raw.df, tr) != plan["payload"]["train_files"]:
                raise RuntimeError("pretraining files changed between planning and loading; rerun")
            log.info("=== pretraining %s on %s: %d train / %d val sequences (validation signer %s), %d classes",
                     plan["model"]["type"], plan["task"], len(tr), len(va), val, plan["n_classes"])
            layout = feature_layout(fcfg)
            X, M = self.features(fcfg, raw)
            std = Standardizer.fit(X[tr], layout)
            acfg = AugmentConfig.from_dict(plan["augment"])
            if acfg.enabled:
                copies = max(1, int(acfg.bank_size), math.ceil(int(acfg.bank_min_samples) / len(tr)))
                Xb, Mb = self.bank(fcfg, acfg, seed, raw).get(tr, copies)
            else:
                Xb, Mb = X[tr][:, None], M[tr][:, None]
            y = raw.labels
            model, info = train_neural(Xb, Mb, y[tr], std.transform(X[va]) if len(va) else None,
                                       M[va] if len(va) else None, y[va] if len(va) else None, plan["model"],
                                       plan["train"], plan["n_classes"], seed, transform=std.transform)
            save_checkpoint(path, model, {
                "kind": "pretrain", "model_cfg": plan["model"], "feature_cfg": fcfg.to_dict(),
                "standardizer": std.to_dict(), "in_dim": layout.dim, "n_classes": plan["n_classes"], "T": fcfg.T,
                "task": plan["task"], "labels": label_names(plan["task"], plan["n_classes"]),
                "train_signers": sorted(int(s) for s in raw.df["signer"].unique() if s != val), "val_signer": val,
                "seed": seed, "train_key": key, "key_payload": json.dumps(plan["payload"], default=str),
                "info": {k: (float(x) if isinstance(x, (int, float, np.floating)) else x) for k, x in info.items()}})
            log.info("=== pretraining done in %s: val top-1 %.3f, best epoch %s -> %s", _fmt_time(time.time() - t0),
                     info["val_top1"], info["best_epoch"], path)
            ck = {"state_dict": model.state_dict(), "standardizer": std.to_dict()}
        out = (ck["state_dict"], Standardizer.from_dict(ck["standardizer"]))
        self._pretrained[key] = out
        return out

    # -------------------------------------------------------------------------------------------------- run --
    def run(self, dry_run: bool = False, max_jobs: int | None = None) -> pd.DataFrame:
        handlers = self._setup_logging()
        try:
            if dry_run:
                return self._run(dry_run, max_jobs)
            with ResultsLock(self.results_csv.with_name(self.results_csv.name + ".lock")):
                return self._run(dry_run, max_jobs)
        finally:
            for h in handlers:
                log.removeHandler(h)
                h.close()

    def _run(self, dry_run: bool, max_jobs: int | None) -> pd.DataFrame:
        cfg = self.cfg
        torch.set_num_threads(int(cfg.get("threads", 4)))
        torch.use_deterministic_algorithms(True, warn_only=True)
        data = cfg["data"]
        task = str(data["task"])
        signers = None if data.get("signers", "all") == "all" else [int(s) for s in data["signers"]]
        cams = self._cameras_needed()
        self.task, self.cams = task, cams
        log.info("=== experiment %s | task %s | cameras %s | git %s", self.name, task, cams, self.git)
        self.raw = load_raw_dataset(data.get("root"), task, cams, signers, self.cache_root,
                                    self.out.get("use_cache", True))
        self.n_classes = int(data.get("n_classes") or n_classes_for(task, self.raw.df))
        self.class_names = label_names(task, self.n_classes)
        all_signers = sorted(int(s) for s in self.raw.df["signer"].unique())
        jobs = build_jobs(cfg, all_signers)
        done = self.done_keys()
        todo = []
        for j in jobs:
            missing = [c for c in j.conditions if self._key(j, c) not in done]
            if missing:
                todo.append((j, missing))
        log.info("%d sequences, %d signers, %d classes | %d jobs, %d already done, %d to run -> %s",
                 len(self.raw), len(all_signers), self.n_classes, len(jobs), len(jobs) - len(todo), len(todo),
                 self.results_csv)
        if max_jobs is not None:
            todo = todo[:max_jobs]
        if dry_run:
            counts: dict[str, int] = {}
            for j, missing in todo:
                plan = self.checkpoint_plan(j)
                counts[plan] = counts.get(plan, 0) + 1
                log.info("  [dry-run] %s %s seed=%d -> %s | conditions=%s", j.variant, j.split.fold, j.seed, plan,
                         [c.name for c in missing][:6] + (["..."] if len(missing) > 6 else []))
            log.info("dry-run summary: %d pending jobs: %s", len(todo), counts)
            return pd.DataFrame()
        all_rows = []
        t_start = time.time()
        for n_done, (job, missing) in enumerate(todo, 1):
            t0 = time.time()
            rows = self._append_rows(self.run_job(job, missing))
            all_rows.extend(rows)
            elapsed = time.time() - t_start
            eta = elapsed / n_done * (len(todo) - n_done)
            summary = " ".join(f"{r['condition']}={r['top1']:.3f}" for r in rows[:4])
            log.info("[%d/%d] %s %s seed=%d %s (%.1fs) | elapsed %s ETA %s", n_done, len(todo), job.variant,
                     job.split.fold, job.seed, summary + (" ..." if len(rows) > 4 else ""), time.time() - t0,
                     _fmt_time(elapsed), _fmt_time(eta))
        log.info("=== done: %d rows appended to %s", len(all_rows), self.results_csv)
        return pd.DataFrame(all_rows, columns=RESULT_COLUMNS)

    def _key(self, job: Job, cond: Condition) -> tuple[str, ...]:
        return (self.name, job.variant, job.split.fold, str(job.seed), cond.name, row_config_hash(job.cfg, cond))

    # -------------------------------------------------------------------------------------------------- job --
    def _drop_excluded(self, v: Mapping[str, Any], idx: np.ndarray) -> np.ndarray:
        """Remove rows matching any data.exclude entry, e.g. {signer: 9, label_idx: 11} (known label noise)."""
        rules = v["data"].get("exclude") or []
        if not rules or len(idx) == 0:
            return idx
        sub = self.raw.df.iloc[idx]
        bad = np.zeros(len(idx), dtype=bool)
        for rule in rules:
            m = np.ones(len(idx), dtype=bool)
            for col, val in rule.items():
                m &= (sub[col] == val).to_numpy()
            bad |= m
        return idx[~bad]

    def _train_indices(self, job: Job) -> tuple[np.ndarray, np.ndarray]:
        v, sp = job.cfg, job.split
        cams = [int(c) for c in v["data"]["train_cameras"]]
        train_signers = list(sp.train_signers)
        val = sp.val_signer
        if v["data"].get("include_val_in_train") and val is not None:
            train_signers, val = train_signers + [val], None
        tr = self._drop_excluded(v, self.raw.select(train_signers, cams))
        reps = v["data"].get("reps", "all")
        if reps not in (None, "all"):
            reps_seed = int(v["data"].get("reps_seed", 0)) * 1_000_003 + sp.test_signer * 101 + (sp.draw or 0)
            sub = subsample_repetitions(self.raw.df.iloc[tr], reps, reps_seed)
            tr = np.sort(sub.index.to_numpy())
        va = self._drop_excluded(v, self.raw.select([val], cams)) if val is not None else np.zeros(0, np.int64)
        return tr, va

    def run_job(self, job: Job, conditions: list[Condition]) -> list[dict]:
        v, sp = job.cfg, job.split
        mtype = v["model"]["type"]
        fcfg = FeatureConfig.from_dict(v["features"])
        layout = feature_layout(fcfg)
        X, M = self.features(fcfg)
        y = self.raw.labels
        tr, va = self._train_indices(job)
        if len(tr) == 0:
            raise ValueError(f"empty training set for {job.variant} {sp.fold}")
        std = Standardizer.fit(X[tr], layout)
        info: dict[str, Any] = {"val_top1": float("nan"), "best_epoch": "", "epochs_run": "", "train_time_s": 0.0}
        reused = False
        train_key = ""
        init_key = ""
        t0 = time.time()

        if mtype in NEURAL:
            plan = self.pretrain_plan(job, fcfg)
            init_key = plan["key"] if plan else ""
            if plan and plan["standardizer"] == "pretrain":
                std = self.pretrained(plan, fcfg, job.seed)[1]
            train_key = self._train_key(job, fcfg, tr, va)
            ckpt = self.ckpt_root / f"{mtype}_{train_key}.pt"
            if self.out.get("reuse_checkpoints", True) and ckpt.exists():
                model, _, std, meta = load_checkpoint(ckpt)
                info.update(meta.get("info", {}))
                reused = True
            else:
                init_state = self.pretrained(plan, fcfg, job.seed)[0] if plan else None
                model, info = self._fit_neural(job, fcfg, layout, std, X, M, y, tr, va, init_state)
                if self.out.get("save_checkpoints", True):
                    save_checkpoint(ckpt, model, {
                        "model_cfg": model_spec(v["model"]), "feature_cfg": fcfg.to_dict(), "standardizer": std.to_dict(),
                        "in_dim": layout.dim, "n_classes": self.n_classes, "T": fcfg.T, "task": v["data"]["task"],
                        "labels": self.class_names, "train_signers": list(sp.train_signers),
                        "val_signer": sp.val_signer, "seed": job.seed, "train_key": train_key, "init_key": init_key,
                        "key_payload": json.dumps(self._train_key_payload(job, fcfg, tr, va), default=str),
                        "info": {k: (float(x) if isinstance(x, (int, float, np.floating)) else x)
                                 for k, x in info.items()}})
            n_params = count_params(model)
            infer_ms = measure_inference_ms(model, fcfg.T, layout.dim)

            def scorer(Xq, Mq):
                return predict_scores(model, std.transform(Xq), Mq)
        elif mtype == "logreg":
            scorer, n_params, info = self._fit_logreg(v, std, X, M, y, tr, va, job.seed)
            infer_ms = float("nan")
        elif mtype == "dtw_knn":
            scorer, n_params = self._fit_dtw(v, layout, std, X, y, tr, job.seed)
            infer_ms = float("nan")
        else:
            raise ValueError(f"unknown model type {mtype!r}")
        if not reused and mtype not in NEURAL:
            info["train_time_s"] = time.time() - t0

        rows = []
        nan = float("nan")
        for cond in conditions:
            te_cams = [cond.camera] if cond.camera is not None else [int(c) for c in v["data"]["train_cameras"]]
            te = self._drop_excluded(v, self.raw.select([sp.test_signer], te_cams))
            if mtype == "dtw_knn" and v["model"]["dtw"].get("max_test"):
                rng = np.random.default_rng([job.seed, sp.test_signer, 606])
                k = min(len(te), int(v["model"]["dtw"]["max_test"]))
                te = np.sort(rng.choice(te, size=k, replace=False))
            eval_raw, eval_idx = self.raw, te
            src = cond.source or cond.match_source
            if src:  # extractor shift: the same recordings, landmarks from another extractor
                te, src_idx = self.match(te, src)
                eval_raw, eval_idx = (self._sources[src], src_idx) if cond.source else (self.raw, te)
            if len(te) == 0:  # recorded (status no_test_data) so resume does not retry it and aggregation sees it
                log.warning("no test sequences for %s %s %s", job.variant, sp.fold, cond.name)
                status, met, feat_ms, cm_file = "no_test_data", {"top1": nan, "top5": nan, "macro_f1": nan}, nan, ""
            else:
                Xte, Mte, feat_ms = self._test_features(eval_raw, eval_idx, fcfg, cond, job.seed)
                ts = time.perf_counter()
                scores = scorer(Xte, Mte)
                if mtype not in NEURAL:
                    infer_ms = (time.perf_counter() - ts) * 1000 / len(te)
                met = classification_metrics(y[te], scores, self.n_classes)
                cm_file = self._save_outputs(job, cond, met, scores, y[te], eval_raw, eval_idx)
                status = "ok"
            rows.append({
                "experiment": self.name, "variant": job.variant, "fold": sp.fold, "seed": job.seed,
                "condition": cond.name, "config_hash": row_config_hash(v, cond), "status": status,
                "model": mtype, "task": v["data"]["task"],
                "protocol": v["protocol"].get("name", "loso"),
                "train_cameras": ";".join(str(c) for c in v["data"]["train_cameras"]),
                "test_cameras": ";".join(str(c) for c in te_cams), "test_signer": sp.test_signer,
                "val_signer": "" if sp.val_signer is None else sp.val_signer,
                "train_signers": ";".join(str(s) for s in sp.train_signers),
                "k": "" if sp.k is None else sp.k, "draw": "" if sp.draw is None else sp.draw,
                "reps": v["data"].get("reps", "all"), "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                "n_classes": self.n_classes, "top1": met["top1"], "top5": met["top5"], "macro_f1": met["macro_f1"],
                "val_top1": info.get("val_top1", float("nan")), "best_epoch": info.get("best_epoch", ""),
                "epochs_run": info.get("epochs_run", ""), "steps_run": info.get("steps_run", ""),
                "n_params": n_params,
                "train_time_s": round(float(info.get("train_time_s", 0.0)), 2),
                "infer_ms_per_seq": round(float(infer_ms), 4), "feat_ms_per_seq": round(feat_ms, 4),
                "feature_hash": fcfg.hash(), "train_key": train_key, "init_key": init_key,
                "checkpoint_reused": int(reused),
                "code_fingerprint": self.code_fp, "data_fingerprint": self.raw.fingerprint, "git_commit": self.git, "timestamp": datetime.now().isoformat(timespec="seconds"),
                "confusion_file": cm_file,
            })
        return rows

    def _train_key_payload(self, job: Job, fcfg: FeatureConfig, tr: np.ndarray, va: np.ndarray) -> dict:
        v = job.cfg
        plan = self.pretrain_plan(job, fcfg)
        init = {"key": plan["key"], "standardizer": plan["standardizer"]} if plan else None
        return {"v": TRAIN_VERSION, "task": v["data"]["task"],
                "train_cameras": sorted(int(c) for c in v["data"]["train_cameras"]),
                "train_files": _files_fp(self.raw.df, tr), "val_files": _files_fp(self.raw.df, va), "init": init,
                "features": fcfg.to_dict(), "feature_hash": fcfg.hash(), "features_version": FEATURES_VERSION,
                "code": self.code_fp, "augment": v["augment"], "model": model_spec(v["model"]),
                "train": v["train"], "seed": job.seed, "n_classes": self.n_classes}

    def _train_key(self, job: Job, fcfg: FeatureConfig, tr: np.ndarray, va: np.ndarray) -> str:
        return config_hash(self._train_key_payload(job, fcfg, tr, va))

    def checkpoint_plan(self, job: Job) -> str:
        """What a job will do: 'reuse' (its checkpoint exists), 'train', or 'fit' (baselines); E7 jobs also say
        whether the pretrained checkpoint exists. Cheap: no features or training needed."""
        if job.cfg["model"]["type"] not in NEURAL:
            return "fit"
        fcfg = FeatureConfig.from_dict(job.cfg["features"])
        tr, va = self._train_indices(job)
        try:
            plan = self.pretrain_plan(job, fcfg)
        except (FileNotFoundError, ValueError) as e:
            return f"train (pretraining data unavailable: {type(e).__name__})"
        key = self._train_key(job, fcfg, tr, va)
        what = "reuse" if (self.ckpt_root / f"{job.cfg['model']['type']}_{key}.pt").exists() else "train"
        if plan:
            what += " + pretrained " + ("reuse" if plan["path"].exists() else "train")
        return what

    def _fit_neural(self, job, fcfg, layout, std, X, M, y, tr, va, init_state=None):
        v = job.cfg
        acfg = AugmentConfig.from_dict(v["augment"])
        if acfg.enabled:
            copies = max(1, int(acfg.bank_size), math.ceil(int(acfg.bank_min_samples) / len(tr)))
            t0 = time.time()
            Xb, Mb = self.bank(fcfg, acfg, job.seed).get(tr, copies)
            log.debug("  augmentation bank %s in %.1fs", Xb.shape, time.time() - t0)
        else:
            Xb, Mb = X[tr][:, None], M[tr][:, None]
        Zva = std.transform(X[va]) if len(va) else None
        model, info = train_neural(Xb, Mb, y[tr], Zva, M[va] if len(va) else None, y[va] if len(va) else None,
                                   model_spec(v["model"]), v["train"], self.n_classes, job.seed,
                                   transform=std.transform, init_state=init_state)
        return model, info

    def _fit_logreg(self, v, std, X, M, y, tr, va, seed):
        lcfg = v["model"].get("logreg") or {}
        Cs = lcfg.get("C", [1.0])
        Cs = Cs if isinstance(Cs, list) else [Cs]
        best, best_acc = None, -1.0
        for C in Cs:
            m = LogRegBaseline(C=float(C), max_iter=int(lcfg.get("max_iter", 2000)), seed=seed).fit(X[tr], M[tr], y[tr])
            acc = float((m.scores(X[va], M[va], self.n_classes).argmax(1) == y[va]).mean()) if len(va) else 0.0
            if best is None or acc > best_acc:
                best, best_acc = m, acc
        lr = best.pipe_[-1]
        n_params = int(lr.coef_.size + lr.intercept_.size)
        info = {"val_top1": best_acc if len(va) else float("nan"), "best_epoch": "", "epochs_run": "",
                "C": best.C}
        return (lambda Xq, Mq: best.scores(Xq, Mq, self.n_classes)), n_params, info

    def _fit_dtw(self, v, layout, std, X, y, tr, seed):
        dcfg = v["model"].get("dtw") or {}
        ch = layout.groups[dcfg.get("channels", "hands")]
        knn = DTWKNN(k=int(dcfg.get("k", 1)), band=dcfg.get("band", 0.1),
                     max_train_per_class=dcfg.get("max_train_per_class"), seed=seed)
        knn.fit(std.transform(X[tr])[..., ch], y[tr])
        return (lambda Xq, Mq: knn.scores(std.transform(Xq)[..., ch], self.n_classes)), 0

    def _test_features(self, raw: RawDataset, te: np.ndarray, fcfg: FeatureConfig, cond: Condition, seed: int
                       ) -> tuple[np.ndarray, np.ndarray, float]:
        """Features of raw.sequences[te], degraded first if the condition says so (deterministic per seed/file)."""
        D = feature_layout(fcfg).dim
        Xte = np.zeros((len(te), fcfg.T, D), np.float32)
        Mte = np.zeros((len(te), fcfg.T), bool)
        t0 = time.perf_counter()
        for r, i in enumerate(te):
            seq = raw.sequences[int(i)]
            if cond.degraded:
                rng = np.random.default_rng([seed, _crc(str(raw.df["path"].iat[int(i)])), _crc(cond.name)])
                seq = degrade(seq, rng, cond.fps, cond.hand_dropout, cond.jitter)
            Xte[r], Mte[r] = compute_features(seq, fcfg)
        feat_ms = (time.perf_counter() - t0) * 1000 / len(te)
        return Xte, Mte, feat_ms

    def _save_outputs(self, job: Job, cond: Condition, met: dict, scores: np.ndarray, y_true: np.ndarray,
                      raw: RawDataset, te: np.ndarray) -> str:
        stem = f"{job.variant}__{job.split.fold}__s{job.seed}__{cond.name}"
        rel = ""
        if self.out.get("save_confusion", True):
            self.confusion_dir.mkdir(parents=True, exist_ok=True)
            f = self.confusion_dir / f"{stem}.csv"
            pd.DataFrame(met["confusion"], index=self.class_names, columns=self.class_names).to_csv(f)
            try:
                rel = f.relative_to(REPO_ROOT).as_posix()
            except ValueError:
                rel = f.as_posix()
        if self.out.get("save_predictions", True):
            self.raw_root.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.raw_root / f"{stem}.npz", scores=scores.astype(np.float32),
                                y_true=y_true, y_pred=met["y_pred"],
                                path=np.array(raw.df["path"].iloc[te].tolist()),
                                signer=raw.df["signer"].to_numpy()[te])
        return rel


def run_experiment(cfg: Mapping[str, Any], dry_run: bool = False, max_jobs: int | None = None) -> pd.DataFrame:
    """Run (or resume) the experiment described by a merged config dict; returns the rows appended now."""
    return ExperimentRunner(cfg).run(dry_run=dry_run, max_jobs=max_jobs)
