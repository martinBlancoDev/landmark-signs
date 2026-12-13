"""Signer-independent splits: LOSO folds, learning-curve draws and repetition subsampling (deterministic, seeded)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Split:
    """One train/val/test partition by signer. val_signer is None when no signer is left for validation."""

    fold: str                       # id used in results CSVs, e.g. "S03" or "S03_k5_d1"
    test_signer: int
    train_signers: tuple[int, ...]
    val_signer: int | None
    k: int | None = None            # learning curve: number of training signers
    draw: int | None = None         # learning curve: random draw index
    extra: dict = field(default_factory=dict, compare=False)


def _sorted(signers: Iterable[int]) -> list[int]:
    return sorted(int(s) for s in set(signers))


def choose_val_signer(train_signers: Sequence[int], seed: int, test_signer: int) -> int:
    """Validation signer drawn from the training signers, deterministic for (seed, test signer)."""
    pool = _sorted(train_signers)
    rng = np.random.default_rng([int(seed), int(test_signer), 101])
    return int(pool[rng.integers(len(pool))])


def loso_splits(signers: Iterable[int], seed: int, test_signers: Iterable[int] | None = None,
                with_val: bool = True) -> list[Split]:
    """Leave-one-signer-out: each test signer once; one validation signer held out of the training signers."""
    all_s = _sorted(signers)
    tests = all_s if test_signers is None else _sorted(test_signers)
    out = []
    for t in tests:
        if t not in all_s:
            raise ValueError(f"test signer {t} not in {all_s}")
        rest = [s for s in all_s if s != t]
        val = choose_val_signer(rest, seed, t) if with_val and len(rest) > 1 else None
        train = tuple(s for s in rest if s != val)
        out.append(Split(fold=f"S{t:02d}", test_signer=t, train_signers=train, val_signer=val))
    return out


def pick_test_signers(signers: Iterable[int], n: int, seed: int) -> list[int]:
    """n test signers drawn without replacement (sorted), deterministic for the seed."""
    all_s = _sorted(signers)
    rng = np.random.default_rng([int(seed), 202])
    return sorted(int(s) for s in rng.choice(all_s, size=min(n, len(all_s)), replace=False))


def learning_curve_splits(signers: Iterable[int], test_signers: Iterable[int], ks: Iterable[int], n_draws: int,
                          seed: int) -> list[Split]:
    """For each test signer s and draw d: a random permutation of the other signers; train = its first k.

    The subsets are *nested* within a draw (k=1 is contained in k=2, ...), which makes the curves smoother. The
    validation signer is the last signer of the permutation when k leaves it unused, else None (k = all others).
    """
    all_s = _sorted(signers)
    out = []
    for t in _sorted(test_signers):
        pool = [s for s in all_s if s != t]
        for d in range(n_draws):
            perm = [int(x) for x in np.random.default_rng([int(seed), int(t), int(d), 303]).permutation(pool)]
            for k in sorted(set(int(k) for k in ks)):
                if not 1 <= k <= len(pool):
                    raise ValueError(f"k={k} impossible with {len(pool)} non-test signers")
                train = tuple(sorted(perm[:k]))
                val = perm[-1] if k < len(pool) else None
                out.append(Split(fold=f"S{t:02d}_k{k}_d{d}", test_signer=t, train_signers=train, val_signer=val,
                                 k=k, draw=d))
    return out


def subsample_repetitions(df: pd.DataFrame, reps: int | str | None, seed: int,
                          group_cols: Sequence[str] = ("signer", "label_idx")) -> pd.DataFrame:
    """Keep `reps` repetitions per (signer, label): "all"/None = keep all; int r = r random repetition ids.

    The same repetition ids are kept for every camera of a (signer, label), so multi-camera training stays aligned.
    """
    if reps is None or reps == "all":
        return df
    r = int(reps)
    keep = []
    for key, g in df.groupby(list(group_cols), sort=True):
        ids = np.unique(g["repetition"].to_numpy())
        key_t = key if isinstance(key, tuple) else (key,)
        rng = np.random.default_rng([int(seed), *[int(k) for k in key_t], 404])
        chosen = set(rng.choice(ids, size=min(r, len(ids)), replace=False).tolist())
        keep.append(g[g["repetition"].isin(chosen)])
    return pd.concat(keep).sort_index() if keep else df.iloc[:0]
