"""Non-neural baselines on the same feature tensors as the neural models.

(a) Logistic regression on per-sequence summary statistics (masked mean / std / min / max of every channel).
(b) k-nearest neighbours with dynamic time warping (DTW, Sakoe-Chiba band) on the hand position features;
    pure numpy, vectorised over the gallery. `max_train_per_class` / `max_test` subsample when it is slow.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# --- (a) summary statistics + logistic regression -----------------------------------------------------------------
def summary_stats(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    """X [N, T, D], M [N, T] -> [N, 4D] = mean, std, min, max over valid frames (all frames if none is valid)."""
    X = np.asarray(X, dtype=np.float64)
    M = np.asarray(M, dtype=bool).copy()
    M[~M.any(axis=1)] = True
    w = M[..., None].astype(np.float64)
    cnt = w.sum(axis=1)
    mean = (X * w).sum(axis=1) / cnt
    std = np.sqrt(np.maximum((((X - mean[:, None]) ** 2) * w).sum(axis=1) / cnt, 0))
    mn = np.where(M[..., None], X, np.inf).min(axis=1)
    mx = np.where(M[..., None], X, -np.inf).max(axis=1)
    return np.concatenate([mean, std, mn, mx], axis=1).astype(np.float32)


@dataclass
class LogRegBaseline:
    C: float = 1.0
    max_iter: int = 2000
    seed: int = 0

    def fit(self, X: np.ndarray, M: np.ndarray, y: np.ndarray) -> "LogRegBaseline":
        from sklearn.linear_model import LogisticRegression  # lazy: keeps the neural-model processes light
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.pipe_ = make_pipeline(StandardScaler(),
                                   LogisticRegression(C=self.C, max_iter=self.max_iter, random_state=self.seed))
        self.pipe_.fit(summary_stats(X, M), y)
        return self

    def scores(self, X: np.ndarray, M: np.ndarray, n_classes: int) -> np.ndarray:
        """[N, n_classes] class probabilities (0 for classes unseen in training)."""
        p = self.pipe_.predict_proba(summary_stats(X, M))
        out = np.zeros((len(p), n_classes), dtype=np.float64)
        out[:, self.pipe_.classes_] = p
        return out


# --- (b) DTW + kNN ------------------------------------------------------------------------------------------------
def band_radius(T: int, band: float | int) -> int:
    """Sakoe-Chiba radius: an int is used as is, a float in (0, 1] is a fraction of T."""
    if isinstance(band, float) and band <= 1.0:
        return max(1, int(np.ceil(band * T)))
    return int(band)


def dtw_naive(a: np.ndarray, b: np.ndarray, radius: int | None = None) -> float:
    """Reference O(T^2) DTW (Euclidean frame cost) for tests."""
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if radius is not None and abs(i - j) > radius:
                continue
            c = np.linalg.norm(a[i - 1] - b[j - 1])
            D[i, j] = c + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, m])


def dtw_to_gallery(q: np.ndarray, G: np.ndarray, radius: int) -> np.ndarray:
    """DTW distances from one query q [T, d] to every gallery sequence G [N, T, d] (same T), band radius."""
    T = q.shape[0]
    q2 = (q ** 2).sum(-1)                                     # [T]
    g2 = (G ** 2).sum(-1)                                     # [N, T]
    cost = q2[None, :, None] + g2[:, None, :] - 2.0 * np.einsum("id,njd->nij", q, G)
    cost = np.sqrt(np.maximum(cost, 0.0))                     # [N, T, T]
    N = G.shape[0]
    D = np.full((N, T + 1, T + 1), np.inf)
    D[:, 0, 0] = 0.0
    for i in range(1, T + 1):
        for j in range(max(1, i - radius), min(T, i + radius) + 1):
            best = np.minimum(np.minimum(D[:, i - 1, j], D[:, i, j - 1]), D[:, i - 1, j - 1])
            D[:, i, j] = cost[:, i - 1, j - 1] + best
    return D[:, T, T]


@dataclass
class DTWKNN:
    k: int = 1
    band: float = 0.1                 # Sakoe-Chiba band (fraction of T, or an int radius)
    max_train_per_class: int | None = None
    seed: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DTWKNN":
        """X [N, T, d]: already restricted to the channels to compare (e.g. hand positions)."""
        idx = np.arange(len(y))
        if self.max_train_per_class:
            rng = np.random.default_rng([self.seed, 505])
            keep = []
            for c in np.unique(y):
                ci = idx[y == c]
                keep.extend(rng.choice(ci, size=min(len(ci), self.max_train_per_class), replace=False))
            idx = np.sort(np.asarray(keep, dtype=np.int64))
        self.X_ = np.asarray(X[idx], dtype=np.float64)
        self.y_ = np.asarray(y[idx], dtype=np.int64)
        return self

    def distances(self, Q: np.ndarray) -> np.ndarray:
        r = band_radius(self.X_.shape[1], self.band)
        return np.stack([dtw_to_gallery(np.asarray(q, np.float64), self.X_, r) for q in Q])

    def scores(self, Q: np.ndarray, n_classes: int) -> np.ndarray:
        """Class scores = -(mean distance of the k nearest gallery items of that class); -inf if class absent."""
        Dm = self.distances(Q)
        out = np.full((len(Q), n_classes), -np.inf)
        for c in np.unique(self.y_):
            d = np.sort(Dm[:, self.y_ == c], axis=1)[:, : self.k]
            out[:, c] = -d.mean(axis=1)
        return out
