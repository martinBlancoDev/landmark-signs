"""Export a trained checkpoint to ONNX for the browser demo (onnxruntime-web) and verify PyTorch vs ONNX Runtime.

    # the real demo model (LSA64, produced by scripts/train_final.py), also copied to web/public/models/ for `npm run dev`
    uv run python scripts/export_onnx.py C:/data/checkpoints/final/<checkpoint>.pt --name lsa64 --web

    # until then: train a small model on synthetic sequences (tests/synthetic.py) in a scratch place, then export it
    uv run python scripts/export_onnx.py --train-synthetic C:/data/exports/synthetic/synthetic_gru.pt
    uv run python scripts/export_onnx.py C:/data/exports/synthetic/synthetic_gru.pt --name synthetic_gru --web

What is exported (one graph, fixed shapes, batch 1):
    inputs   features   float32 [1, T, D]  raw features from landmark_signs.features.compute_features (or the
                                           TypeScript port web/src/features.ts), NOT standardized
             frame_mask float32 [1, T]     1 = valid frame (the `frame_mask` returned by compute_features)
    outputs  logits     float32 [1, C]
             probs      float32 [1, C]     softmax(logits)
The checkpoint's Standardizer (z-score with mask gating) is part of the graph, so the browser only computes features.
A JSON sidecar `<name>.json` next to `<name>.onnx` holds the feature config, the standardizer (mean/std/gate, for
reference), the labels, the channel names, versions and the parity check results.

Parity check (always run, written to stdout and to the sidecar): ONNX Runtime (CPU) vs the Python reference
(numpy Standardizer.transform + the PyTorch model) on random inputs and on features of synthetic sequences;
the export fails (exit code 1, nothing copied to web/) if max |logits diff| or max |probs diff| >= --tol (1e-4).

Outputs go to C:/data/exports (outside the repo; `get_path("checkpoints_root").parent / "exports"`). `--web` also
writes web/public/models/model.onnx + model.json (gitignored; the dev server serves them). Never commit .onnx files,
and never publish a model trained on LSU-DS (docs/lsu_license_notes.md). Deployment is pending the user's decision.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import math
import platform
import shutil
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from landmark_signs.data import load_labels
from landmark_signs.features import (
    FEATURES_VERSION,
    FeatureConfig,
    Standardizer,
    compute_features,
    feature_layout,
)
from landmark_signs.models import count_params
from landmark_signs.paths import REPO_ROOT, get_path
from landmark_signs.train import git_commit, load_checkpoint

FORMAT = "landmark-signs-onnx/1"
INPUT_NAMES = ("features", "frame_mask")
OUTPUT_NAMES = ("logits", "probs")
WEB_MODELS_DIR = REPO_ROOT / "web" / "public" / "models"
WEB_MODEL_STEM = "model"  # the web app loads models/model.json, which names the .onnx file
DEFAULT_TOL = 1e-4
LSU_TASKS = ("T1", "T2")  # LSU-DS tasks (alphabet, isolated signs)


def default_out_dir() -> Path:
    return get_path("checkpoints_root").parent / "exports"


# ------------------------------------------------------------------------------------------------------- the graph
class ExportWrapper(nn.Module):
    """Standardizer + classifier + softmax: (raw features [B,T,D], frame mask [B,T] float) -> (logits, probs)."""

    def __init__(self, model: nn.Module, std: Standardizer):
        super().__init__()
        self.model = model
        gate = np.asarray(std.gate, dtype=np.int64)
        self.register_buffer("mean", torch.from_numpy(np.asarray(std.mean, np.float32).copy()))
        self.register_buffer("std", torch.from_numpy(np.asarray(std.std, np.float32).copy()))
        self.register_buffer("gate_idx", torch.from_numpy(np.where(gate >= 0, gate, 0)))
        self.register_buffer("gated", torch.from_numpy(gate >= 0))

    def forward(self, features: torch.Tensor, frame_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = (features - self.mean) / self.std
        valid = features.index_select(-1, self.gate_idx) > 0.5   # value of each channel's gating mask channel
        z = torch.where(self.gated & ~valid, torch.zeros_like(z), z)
        logits = self.model(z, frame_mask > 0.5)
        return logits, torch.softmax(logits, dim=-1)


def export_graph(wrapper: nn.Module, T: int, D: int, path: Path, opset: int, exporter: str) -> None:
    """Write the ONNX file (weights embedded, fixed shapes [1, T, D] / [1, T])."""
    wrapper.eval()
    x = torch.zeros(1, T, D)
    m = torch.ones(1, T)
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if exporter == "dynamo":
            prog = torch.onnx.export(wrapper, (x, m), dynamo=True, opset_version=opset,
                                     input_names=list(INPUT_NAMES), output_names=list(OUTPUT_NAMES),
                                     external_data=False, verbose=False, report=False)
            prog.save(str(path), external_data=False)
        elif exporter == "legacy":
            torch.onnx.export(wrapper, (x, m), str(path), dynamo=False, opset_version=opset,
                              input_names=list(INPUT_NAMES), output_names=list(OUTPUT_NAMES),
                              do_constant_folding=True)
        else:
            raise ValueError(f"exporter must be 'dynamo' or 'legacy', got {exporter!r}")


# ---------------------------------------------------------------------------------------------------- parity check
def random_inputs(n: int, T: int, D: int, layout, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """n random (X, frame_mask) pairs: N(0, 2) channels, 0/1 mask channels, a valid span with random gaps."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 2.0, (n, T, D)).astype(np.float32)
    M = np.zeros((n, T), bool)
    for i in range(n):
        a = int(rng.integers(0, T // 2))
        b = int(rng.integers(a + 1, T + 1))
        M[i, a:b] = True
        M[i, rng.random(T) < 0.1] = False
        M[i, a] = True  # at least one valid frame (the app never runs the model on an empty window)
        for ch in layout.mask_channels.values():
            X[i, :, ch] = (rng.random(T) < 0.8).astype(np.float32)
    return X, M


def synthetic_inputs(n: int, fcfg: FeatureConfig, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Features of n synthetic sequences (tests/synthetic.py), with some missing hands."""
    synth = _import_synthetic()
    Xs, Ms = [], []
    for i in range(n):
        rng = np.random.default_rng([seed, 17, i])
        seq = synth.synth_sequence(rng, signer=1 + i % 5, c=i % 10, camera=i % 3, with_face=fcfg.use_face,
                                   p_miss=0.03 + 0.05 * (i % 4))
        seq["meta"] = {"image_wh": list(synth.IMAGE_WH), "fps": 25.0}
        X, M = compute_features(seq, fcfg)
        Xs.append(X)
        Ms.append(M)
    return np.stack(Xs), np.stack(Ms)


@torch.inference_mode()
def reference_outputs(model: nn.Module, std: Standardizer, X: np.ndarray, M: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Python reference, exactly as in training/evaluation: numpy Standardizer, then the PyTorch model (batch 1)."""
    model.eval()
    logits = []
    for i in range(len(X)):
        z = torch.from_numpy(std.transform(X[i:i + 1]))
        logits.append(model(z, torch.from_numpy(M[i:i + 1])).numpy())
    lg = np.concatenate(logits)
    return lg, torch.softmax(torch.from_numpy(lg), dim=-1).numpy()


def onnx_outputs(session, X: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lg, pr = [], []
    for i in range(len(X)):
        a, b = session.run(list(OUTPUT_NAMES), {INPUT_NAMES[0]: X[i:i + 1].astype(np.float32),
                                                 INPUT_NAMES[1]: M[i:i + 1].astype(np.float32)})
        lg.append(a)
        pr.append(b)
    return np.concatenate(lg), np.concatenate(pr)


def parity_check(model: nn.Module, std: Standardizer, fcfg: FeatureConfig, onnx_path: Path, n_random: int,
                 n_synthetic: int, tol: float) -> dict[str, Any]:
    import onnxruntime as ort

    layout = feature_layout(fcfg)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    sets = {"random": random_inputs(n_random, fcfg.T, layout.dim, layout),
            "synthetic": synthetic_inputs(n_synthetic, fcfg)}
    out: dict[str, Any] = {"tolerance": tol}
    ok = True
    for name, (X, M) in sets.items():
        ref_l, ref_p = reference_outputs(model, std, X, M)
        onx_l, onx_p = onnx_outputs(sess, X, M)
        dl, dp = float(np.abs(ref_l - onx_l).max()), float(np.abs(ref_p - onx_p).max())
        top1 = float((ref_l.argmax(1) == onx_l.argmax(1)).mean())
        out[name] = {"n": int(len(X)), "max_abs_diff_logits": dl, "max_abs_diff_probs": dp, "top1_agreement": top1}
        ok &= bool(np.isfinite(dl) and np.isfinite(dp) and dl < tol and dp < tol)
    # ONNX Runtime CPU latency, batch 1 (one thread; the browser uses single-threaded WASM)
    X, M = sets["synthetic"]
    feed = {INPUT_NAMES[0]: X[:1].astype(np.float32), INPUT_NAMES[1]: M[:1].astype(np.float32)}
    for _ in range(5):
        sess.run(None, feed)
    times = []
    for _ in range(50):
        t0 = time.perf_counter()
        sess.run(None, feed)
        times.append((time.perf_counter() - t0) * 1000)
    out["ort_cpu_ms_median"] = float(np.median(times))
    out["passed"] = ok
    return out


def print_parity(par: Mapping[str, Any]) -> None:
    print(f"\nParity: ONNX Runtime vs PyTorch reference (tolerance {par['tolerance']:g})")
    print(f"  {'inputs':<10} {'n':>4} {'max|dlogits|':>14} {'max|dprobs|':>13} {'top1 agree':>11}")
    for name in ("random", "synthetic"):
        r = par[name]
        print(f"  {name:<10} {r['n']:>4} {r['max_abs_diff_logits']:>14.3e} {r['max_abs_diff_probs']:>13.3e} "
              f"{r['top1_agreement']:>11.3f}")
    print(f"  ONNX Runtime CPU latency (batch 1, 1 thread): {par['ort_cpu_ms_median']:.2f} ms median")
    print(f"  => {'PASSED' if par['passed'] else 'FAILED'}")


# --------------------------------------------------------------------------------------------------------- sidecar
def label_records(ck: Mapping[str, Any], n_classes: int) -> list[dict[str, Any]]:
    """[{idx, name, label?, gloss?, gloss_en?}]: names from the checkpoint, details from configs/labels_<task>.yaml."""
    names = list(ck.get("labels") or [str(i) for i in range(n_classes)])
    table = load_labels(str(ck.get("task"))) if ck.get("task") else None
    recs = []
    for i in range(n_classes):
        rec: dict[str, Any] = {"idx": i, "name": str(names[i]) if i < len(names) else str(i)}
        if table is not None and i < len(table):
            for k in ("label", "gloss", "gloss_en"):
                if table[i].get(k) is not None:
                    rec[k] = str(table[i][k])
        recs.append(rec)
    return recs


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def build_sidecar(ck: Mapping[str, Any], ckpt_path: Path, onnx_path: Path, fcfg: FeatureConfig, std: Standardizer,
                  model: nn.Module, opset: int, exporter: str, parity: Mapping[str, Any]) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort

    layout = feature_layout(fcfg)
    n_classes = int(ck["n_classes"])
    info = ck.get("info") or {}
    return {
        "format": FORMAT,
        "model_file": onnx_path.name,
        "inputs": {INPUT_NAMES[0]: [1, fcfg.T, layout.dim], INPUT_NAMES[1]: [1, fcfg.T]},
        "outputs": {OUTPUT_NAMES[0]: [1, n_classes], OUTPUT_NAMES[1]: [1, n_classes]},
        "standardizer_in_graph": True,
        "task": ck.get("task"),
        "dataset": ck.get("dataset") or ("LSA64" if ck.get("task") == "LSA64" else ck.get("task")),
        "labels": label_records(ck, n_classes),
        "feature_config": fcfg.to_dict(),
        "features_version": FEATURES_VERSION,
        "feature_hash": fcfg.hash(),
        "feature_dim": layout.dim,
        "feature_names": layout.names,
        "standardizer": std.to_dict(),
        "model": {**dict(ck.get("model_cfg") or {}), "n_params": count_params(model)},
        "checkpoint": {
            "file": ckpt_path.name, "sha256": sha256_file(ckpt_path), "seed": ck.get("seed"),
            "train_signers": ck.get("train_signers"), "val_signer": ck.get("val_signer"),
            "info": {k: v for k, v in info.items() if isinstance(v, (int, float, str, bool)) or v is None},
        },
        "landmarks": {
            "note": "same MediaPipe Tasks models as the Python extractor (src/mp_extract.py)",
            "pose_model": "pose_landmarker_full", "hand_model": "hand_landmarker", "num_hands": 2,
            "hand_assignment": "pose wrists (15 = left, 16 = right), handedness label as fallback ('as_is')",
        },
        "parity": dict(parity),
        "versions": {
            "torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
            "numpy": np.__version__, "python": platform.python_version(), "opset": opset, "exporter": exporter,
            "git_commit": git_commit(),
        },
        "exported_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "license_note": ("Local research demo only. Never publish weights trained on LSU-DS. LSA64-trained weights: "
                         "license unclear (CC BY-NC-SA 4.0 vs BY-NC-ND 4.0), non-commercial only, deployment "
                         "pending the user's decision (docs/browser_demo.md)."),
    }


# ----------------------------------------------------------------------------------------------------- the export
def export_checkpoint(ckpt_path: str | Path, name: str, out_dir: str | Path, web: bool = False, opset: int = 18,
                      exporter: str = "dynamo", n_random: int = 32, n_synthetic: int = 16,
                      tol: float = DEFAULT_TOL) -> dict[str, Any]:
    """Export + verify; returns the sidecar dict. Raises RuntimeError if the parity check fails."""
    import onnx

    ckpt_path = Path(ckpt_path)
    out_dir = Path(out_dir)
    if web and out_dir.resolve() == WEB_MODELS_DIR.resolve():
        raise ValueError("--out-dir must not be web/public/models (use --web)")
    model, fcfg, std, ck = load_checkpoint(ckpt_path)
    if web and (str(ck.get("task")) in LSU_TASKS or ck.get("dataset") == "LSU-DS"):
        # the browser demo must never ship an LSU-DS model (docs/lsu_license_notes.md)
        raise ValueError(f"checkpoint task {ck.get('task')!r} is LSU-DS: not exported to the web demo")
    layout = feature_layout(fcfg)
    if int(ck["in_dim"]) != layout.dim:
        raise ValueError(f"checkpoint in_dim {ck['in_dim']} != feature layout dim {layout.dim}")
    if fcfg.use_face:
        print("WARNING: the model uses face features; the browser demo runs no face mesh, so face channels are "
              "zeros with mask 0 (as in training data without face landmarks, e.g. LSA64 Tasks extraction).")
    onnx_path = out_dir / f"{name}.onnx"
    t0 = time.time()
    export_graph(ExportWrapper(model, std), fcfg.T, layout.dim, onnx_path, opset, exporter)
    onnx.checker.check_model(onnx.load(str(onnx_path)), full_check=True)
    print(f"exported {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB, opset {opset}, {exporter}, "
          f"{time.time() - t0:.1f}s); onnx.checker OK")
    parity = parity_check(model, std, fcfg, onnx_path, n_random, n_synthetic, tol)
    print_parity(parity)
    side = build_sidecar(ck, ckpt_path, onnx_path, fcfg, std, model, opset, exporter, parity)
    side_path = onnx_path.with_suffix(".json")
    side_path.write_text(json.dumps(side, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {side_path}")
    if not parity["passed"]:
        raise RuntimeError(f"parity check failed (tolerance {tol:g}); not copied to the web app")
    if web:
        WEB_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(onnx_path, WEB_MODELS_DIR / f"{WEB_MODEL_STEM}.onnx")
        (WEB_MODELS_DIR / f"{WEB_MODEL_STEM}.json").write_text(
            json.dumps({**side, "model_file": f"{WEB_MODEL_STEM}.onnx", "export_name": name}, indent=1,
                       ensure_ascii=False), encoding="utf-8")
        print(f"copied to {WEB_MODELS_DIR / (WEB_MODEL_STEM + '.onnx')} (+ .json) for the local dev server "
              f"(gitignored; do not commit, do not deploy)")
    return side


# ------------------------------------------------------------------------------- synthetic stand-in checkpoint
def _import_synthetic():
    p = str(REPO_ROOT / "tests")
    if p not in sys.path:
        sys.path.insert(0, p)
    import synthetic  # tests/synthetic.py

    return synthetic


SYNTH_KINDS = ("circle", "vertical", "horizontal", "diagonal")


def synthetic_label(c: int) -> str:
    """Readable name of synthetic class c (trajectory kind, frequency, one/two hands; see tests/synthetic.py)."""
    kind, freq = SYNTH_KINDS[c % 4], 1 + (c // 4) % 2
    return f"syn{c:02d} {kind}{' x2' if freq == 2 else ''}{' 2H' if c % 2 else ''}"


def train_synthetic_checkpoint(out_path: str | Path, model_type: str = "gru", n_classes: int = 8,
                               n_signers: int = 5, n_reps: int = 3, epochs: int = 30, seed: int = 0,
                               model_overrides: Mapping[str, Any] | None = None) -> Path:
    """Train a small model on synthetic sequences and save it in the training checkpoint format (src/train.py).

    Only a stand-in to test the export and the browser pipeline before the LSA64 model exists; its predictions on a
    real webcam are meaningless. Signer n_signers is the validation signer. Features/model/training settings come
    from configs/base.yaml (the same defaults the real experiments use), with `epochs` and no augmentation.
    """
    from landmark_signs.train import load_config, model_spec, save_checkpoint, set_seed, train_neural

    synth = _import_synthetic()
    cfg = load_config(REPO_ROOT / "configs" / "base.yaml")
    fcfg = FeatureConfig.from_dict(cfg["features"])
    mcfg = dict(cfg["model"])
    mcfg["type"] = model_type
    spec = model_spec(mcfg)
    spec.update(model_overrides or {})
    tcfg = dict(cfg["train"])
    tcfg["epochs"] = int(epochs)
    set_seed(seed)
    Xs, Ms, ys, ss = [], [], [], []
    for s in range(1, n_signers + 1):
        for c in range(n_classes):
            for r in range(1, n_reps + 1):
                rng = np.random.default_rng([seed, s, c, r])
                seq = synth.synth_sequence(rng, s, c, 0, fcfg.use_face)
                seq["meta"] = {"image_wh": list(synth.IMAGE_WH), "fps": 25.0}
                X, M = compute_features(seq, fcfg)
                Xs.append(X)
                Ms.append(M)
                ys.append(c)
                ss.append(s)
    X, M, y, sig = np.stack(Xs), np.stack(Ms), np.array(ys), np.array(ss)
    layout = feature_layout(fcfg)
    tr, va = sig != n_signers, sig == n_signers
    std = Standardizer.fit(X[tr], layout)
    model, info = train_neural(X[tr][:, None], M[tr][:, None], y[tr], std.transform(X[va]), M[va], y[va], spec,
                               tcfg, n_classes, seed, transform=std.transform)
    out_path = Path(out_path)
    save_checkpoint(out_path, model, {
        "model_cfg": spec, "feature_cfg": fcfg.to_dict(), "standardizer": std.to_dict(), "in_dim": layout.dim,
        "n_classes": n_classes, "T": fcfg.T, "task": "synthetic", "dataset": "synthetic",
        "labels": [synthetic_label(c) for c in range(n_classes)],
        "train_signers": list(range(1, n_signers)), "val_signer": n_signers, "seed": seed,
        "info": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in info.items()},
    })
    print(f"synthetic checkpoint: {out_path} ({model_type}, {n_classes} classes, {count_params(model)} params, "
          f"val top-1 {info['val_top1']:.3f} on signer {n_signers}, {info['train_time_s']:.1f}s)")
    return out_path


# ------------------------------------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # the dynamo exporter prints non-cp1252 characters on Windows
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", nargs="?", help="training checkpoint (.pt) from src/train.py / train_final.py")
    ap.add_argument("--name", help="export name (default: checkpoint file stem)")
    ap.add_argument("--out-dir", default=None, help="output directory (default: C:/data/exports)")
    ap.add_argument("--web", action="store_true", help="also copy to web/public/models/model.onnx + model.json")
    ap.add_argument("--opset", type=int, default=18, help="ONNX opset (>= 17; default 18)")
    ap.add_argument("--exporter", choices=("dynamo", "legacy"), default="dynamo",
                    help="torch.onnx exporter: dynamo (torch.export, default) or the legacy TorchScript one")
    ap.add_argument("--n-random", type=int, default=32)
    ap.add_argument("--n-synthetic", type=int, default=16)
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL)
    ap.add_argument("--train-synthetic", metavar="OUT.pt",
                    help="train a stand-in model on synthetic data, save it to OUT.pt and exit")
    ap.add_argument("--model", choices=("gru", "transformer"), default="gru", help="with --train-synthetic")
    ap.add_argument("--epochs", type=int, default=30, help="with --train-synthetic")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    torch.set_num_threads(max(1, a.threads))
    if a.opset < 17:
        ap.error("--opset must be >= 17 (LayerNormalization)")
    if a.train_synthetic:
        train_synthetic_checkpoint(a.train_synthetic, a.model, epochs=a.epochs)
        return 0
    if not a.checkpoint:
        ap.error("give a checkpoint (or --train-synthetic OUT.pt)")
    name = a.name or Path(a.checkpoint).stem
    out_dir = Path(a.out_dir) if a.out_dir else default_out_dir()
    try:
        export_checkpoint(a.checkpoint, name, out_dir, web=a.web, opset=a.opset, exporter=a.exporter,
                          n_random=a.n_random, n_synthetic=a.n_synthetic, tol=a.tol)
    except (RuntimeError, ValueError) as e:  # parity failure, LSU-DS guard, layout mismatch
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
