"""Read `index.csv` + contract `.npz` files, filter them, and cache raw arrays and feature tensors.

Two caches under get_path("cache_root") (C:/data/cache, outside the repo):
- raw/   one .npz per (root, index.csv content, task, cameras, signers, size + mtime of every listed .npz): all
         sequences concatenated (face reduced to features.FACE_SUBSET_IDX), so a LOSO run does not re-open
         thousands of files, and re-extracted files invalidate the cache;
- features/  one .npz per (raw cache key, FeatureConfig hash): clean feature tensors X [N, T, D], M [N, T].
Cache files hold plain arrays only (np.load with allow_pickle=False); nothing from C:/data is ever executed.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import yaml

from landmark_signs.features import FACE_SUBSET_IDX, FeatureConfig, compute_features, face_subset, feature_layout
from landmark_signs.paths import REPO_ROOT, get_path

log = logging.getLogger(__name__)

RAW_CACHE_VERSION = 2
REQUIRED_COLUMNS = ("path", "task", "signer", "label_idx", "repetition", "camera")
_PARTS = ("pose", "left", "right", "face")


# --- labels -------------------------------------------------------------------------------------------------------
def load_labels(task: str) -> list[dict] | None:
    """Label list from configs/labels_<task>.yaml (label_idx = list order), or None if there is no such file."""
    p = REPO_ROOT / "configs" / f"labels_{task}.yaml"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        labels = yaml.safe_load(f)["labels"]
    for i, lab in enumerate(labels):
        if int(lab["idx"]) != i:
            raise ValueError(f"{p}: idx {lab['idx']} at position {i}")
    return labels


def label_names(task: str, n_classes: int) -> list[str]:
    labels = load_labels(task)
    if labels is None:
        return [str(i) for i in range(n_classes)]
    return [str(lab.get("gloss") or lab["label"]) for lab in labels][:n_classes]


def n_classes_for(task: str, df: pd.DataFrame | None = None) -> int:
    labels = load_labels(task)
    if labels is not None:
        return len(labels)
    if df is None or df.empty:
        raise ValueError(f"no labels file for task {task!r} and no index to infer the number of classes")
    return int(df["label_idx"].max()) + 1


# --- index + single files -----------------------------------------------------------------------------------------
def resolve_root(root: str | Path | None, task: str | None = None) -> Path:
    if root:
        return Path(root)
    return get_path("lsa64_npz_root" if task == "LSA64" else "lsu_npz_root")


def load_index(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    df = pd.read_csv(root / "index.csv")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{root / 'index.csv'} lacks columns {missing}")
    df["path"] = df["path"].astype(str).str.replace("\\", "/", regex=False)
    df["task"] = df["task"].astype(str)
    for c in ("signer", "label_idx", "repetition", "camera"):
        df[c] = df[c].astype(int)
    return df


def index_fingerprint(root: str | Path) -> str:
    return hashlib.sha1((Path(root) / "index.csv").read_bytes()).hexdigest()[:12]


def filter_index(df: pd.DataFrame, task: str | None = None, cameras: Iterable[int] | None = None,
                 signers: Iterable[int] | None = None) -> pd.DataFrame:
    m = np.ones(len(df), dtype=bool)
    if task is not None:
        m &= (df["task"] == str(task)).to_numpy()
    if cameras is not None:
        m &= df["camera"].isin([int(c) for c in cameras]).to_numpy()
    if signers is not None:
        m &= df["signer"].isin([int(s) for s in signers]).to_numpy()
    out = df[m].sort_values(["camera", "signer", "label_idx", "repetition"], kind="stable")
    return out.reset_index(drop=True)


def load_sequence(path: str | Path, reduce_face: bool = False) -> dict[str, Any]:
    """One contract .npz -> sequence dict (meta parsed). reduce_face keeps only FACE_SUBSET_IDX (F > 0)."""
    with np.load(path, allow_pickle=False) as z:
        seq = {k: np.asarray(z[k]) for k in ("pose", "left", "right", "face")}
        for p in _PARTS:
            seq[f"{p}_mask"] = np.asarray(z[f"{p}_mask"], dtype=bool)
        meta = json.loads(str(z["meta"].item()))
    n = seq["pose"].shape[0]
    for k, shape in (("pose", (33, 4)), ("left", (21, 3)), ("right", (21, 3))):
        if seq[k].shape != (n, *shape):
            raise ValueError(f"{path}: {k} has shape {seq[k].shape}, expected {(n, *shape)}")
    if reduce_face and seq["face"].shape[1] > 0:
        seq["face"] = face_subset(seq["face"])
    seq["meta"] = meta
    return seq


# --- raw dataset (all sequences of one filter, in memory) ---------------------------------------------------------
@dataclass
class RawDataset:
    root: Path
    df: pd.DataFrame            # one row per sequence (filtered index, reset 0..N-1)
    sequences: list[dict]       # contract dicts aligned with df
    key: str                    # cache key (index contents, filter, and size/mtime of every listed file)
    fingerprint: str            # sha1 of index.csv

    def __len__(self) -> int:
        return len(self.sequences)

    def select(self, signers: Iterable[int] | None = None, cameras: Iterable[int] | None = None) -> np.ndarray:
        m = np.ones(len(self.df), dtype=bool)
        if signers is not None:
            m &= self.df["signer"].isin([int(s) for s in signers]).to_numpy()
        if cameras is not None:
            m &= self.df["camera"].isin([int(c) for c in cameras]).to_numpy()
        return np.flatnonzero(m)

    @property
    def labels(self) -> np.ndarray:
        return self.df["label_idx"].to_numpy(np.int64)


def _raw_key(root: Path, fingerprint: str, task: str, cameras, signers, files_fp: str) -> str:
    payload = json.dumps({"v": RAW_CACHE_VERSION, "root": str(Path(root).resolve()), "index": fingerprint,
                          "task": task, "cameras": sorted(cameras) if cameras is not None else None,
                          "signers": sorted(signers) if signers is not None else None, "files": files_fp},
                         sort_keys=True)
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def add_file_stats(df: pd.DataFrame, root: Path) -> tuple[pd.DataFrame, str]:
    """Add file_size / file_mtime_ns columns (raises if a listed file is missing) and return a fingerprint of
    (path, size, mtime) of all files, so re-extracted .npz files invalidate every cache built on them."""
    sizes, mtimes, missing = [], [], []
    for p in df["path"]:
        try:
            st = (root / p).stat()
        except FileNotFoundError:
            missing.append(p)
            continue
        sizes.append(st.st_size)
        mtimes.append(st.st_mtime_ns)
    if missing:
        raise FileNotFoundError(f"{len(missing)} files listed in index.csv are missing, e.g. {missing[:3]}")
    df = df.assign(file_size=sizes, file_mtime_ns=mtimes)
    h = hashlib.sha1()
    for row in zip(df["path"], sizes, mtimes):
        h.update(("|".join(map(str, row)) + ";").encode())
    return df, h.hexdigest()[:12]


def _pack(seqs: Sequence[dict], df: pd.DataFrame) -> dict[str, np.ndarray]:
    lengths = np.array([s["pose"].shape[0] for s in seqs], dtype=np.int64)
    has_face = any(s["face"].shape[1] > 0 for s in seqs)
    out: dict[str, np.ndarray] = {"offsets": np.concatenate([[0], np.cumsum(lengths)])}
    for k in ("pose", "left", "right"):
        out[k] = np.concatenate([s[k] for s in seqs]).astype(np.float32)
    if has_face:
        out["face"] = np.concatenate(
            [face_subset(s["face"]) if s["face"].shape[1] else np.zeros((len(s["pose"]), len(FACE_SUBSET_IDX), 3),
                                                                         np.float32) for s in seqs]).astype(np.float32)
    else:
        out["face"] = np.zeros((int(lengths.sum()), 0, 3), np.float32)
    for p in _PARTS:
        out[f"{p}_mask"] = np.concatenate([s[f"{p}_mask"] for s in seqs]).astype(bool)
    out["meta_json"] = np.array([json.dumps(s["meta"]) for s in seqs])
    out["index_csv"] = np.array(df.to_csv(index=False))
    return out


def _unpack(z) -> tuple[list[dict], pd.DataFrame]:
    off = z["offsets"]
    arrays = {k: z[k] for k in ("pose", "left", "right", "face", "pose_mask", "left_mask", "right_mask", "face_mask")}
    metas = z["meta_json"]
    seqs = []
    for i in range(len(off) - 1):
        a, b = int(off[i]), int(off[i + 1])
        s = {k: v[a:b] for k, v in arrays.items()}
        s["meta"] = json.loads(str(metas[i]))
        seqs.append(s)
    df = pd.read_csv(io.StringIO(str(z["index_csv"].item())))
    return seqs, df


def index_with_stats(root: str | Path, task: str, cameras: Iterable[int] | None = None,
                     signers: Iterable[int] | None = None) -> tuple[pd.DataFrame, str, str]:
    """Filtered index (same row order as RawDataset.df) with file_size / file_mtime_ns, without loading any .npz;
    returns (df, index.csv fingerprint, files fingerprint). Raises if nothing matches or a file is missing."""
    root = Path(root)
    fp = index_fingerprint(root)
    df = filter_index(load_index(root), task, cameras, signers)
    if df.empty:
        raise ValueError(f"no sequences for task={task} cameras={cameras} signers={signers} in {root}")
    df, files_fp = add_file_stats(df, root)
    return df, fp, files_fp


def load_raw_dataset(root: str | Path | None = None, task: str = "T2", cameras: Iterable[int] | None = None,
                     signers: Iterable[int] | None = None, cache_root: str | Path | None = None,
                     use_cache: bool = True) -> RawDataset:
    """All sequences of (task, cameras, signers) from index.csv, using the raw cache when it exists."""
    root = resolve_root(root, task)
    cameras = sorted(int(c) for c in cameras) if cameras is not None else None
    signers = sorted(int(s) for s in signers) if signers is not None else None
    df, fp, files_fp = index_with_stats(root, task, cameras, signers)
    key = _raw_key(root, fp, task, cameras, signers, files_fp)
    cache_dir = Path(cache_root) if cache_root else get_path("cache_root")
    cache_file = cache_dir / "raw" / f"raw_{task}_{key}.npz"
    if use_cache and cache_file.exists():
        with np.load(cache_file, allow_pickle=False) as z:
            seqs, df = _unpack({k: z[k] for k in z.files})
        log.info("raw cache hit: %s (%d sequences)", cache_file, len(seqs))
        return RawDataset(root, df, seqs, key, fp)
    t0 = time.time()
    seqs = []
    for i, p in enumerate(df["path"]):
        seqs.append(load_sequence(root / p, reduce_face=True))
        if (i + 1) % 500 == 0:
            log.info("loaded %d/%d files (%.0fs)", i + 1, len(df), time.time() - t0)
    if use_cache:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(f".{os.getpid()}.tmp.npz")  # unique: parallel runs may race
        np.savez(tmp, **_pack(seqs, df))
        tmp.replace(cache_file)
        log.info("raw cache written: %s", cache_file)
        with np.load(cache_file, allow_pickle=False) as z:  # use the packed layout (same arrays, fewer objects)
            seqs, df = _unpack({k: z[k] for k in z.files})
    return RawDataset(root, df, seqs, key, fp)


# --- feature tensors ----------------------------------------------------------------------------------------------
def compute_feature_tensor(sequences: Sequence[dict], fcfg: FeatureConfig) -> tuple[np.ndarray, np.ndarray]:
    D = feature_layout(fcfg).dim
    X = np.zeros((len(sequences), fcfg.T, D), np.float32)
    M = np.zeros((len(sequences), fcfg.T), bool)
    for i, s in enumerate(sequences):
        X[i], M[i] = compute_features(s, fcfg)
    return X, M


def feature_tensor(raw: RawDataset, fcfg: FeatureConfig, cache_root: str | Path | None = None,
                   use_cache: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Clean features of every sequence of `raw` -> X [N, T, D] float32, M [N, T] bool (cached on disk)."""
    cache_dir = Path(cache_root) if cache_root else get_path("cache_root")
    f = cache_dir / "features" / f"feat_{raw.key}_{fcfg.hash()}.npz"
    if use_cache and f.exists():
        with np.load(f, allow_pickle=False) as z:
            X, M = z["X"], z["M"]
        if X.shape[0] == len(raw):
            return X, M
    t0 = time.time()
    X, M = compute_feature_tensor(raw.sequences, fcfg)
    log.info("features %s for %d sequences in %.1fs (D=%d)", fcfg.hash(), len(raw), time.time() - t0, X.shape[-1])
    if use_cache:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, X=X, M=M)
        tmp.replace(f)
    return X, M
