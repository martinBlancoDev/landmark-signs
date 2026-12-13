import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, top_k_accuracy_score

from landmark_signs.baselines import DTWKNN, LogRegBaseline, band_radius, dtw_naive, dtw_to_gallery, summary_stats
from landmark_signs.metrics import classification_metrics


def toy_data(n_per_class=6, n_classes=3, T=32, d=4, seed=0):
    """Class c = sinusoid with frequency c+1 plus noise, random phase shift (DTW-friendly)."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    t = np.linspace(0, 1, T)
    for c in range(n_classes):
        for _ in range(n_per_class):
            shift = rng.uniform(-0.1, 0.1)
            base = np.sin(2 * np.pi * (c + 1) * (t + shift))[:, None] * np.ones(d)
            X.append(base + rng.normal(0, 0.1, (T, d)))
            y.append(c)
    return np.asarray(X, np.float32), np.asarray(y)


def test_summary_stats_ignore_masked_frames():
    X, _ = toy_data()
    M = np.ones(X.shape[:2], bool)
    M[:, 25:] = False
    S = summary_stats(X, M)
    assert S.shape == (len(X), 4 * X.shape[-1])
    X2 = X.copy()
    X2[:, 25:] = 1e3
    np.testing.assert_allclose(summary_stats(X2, M), S, rtol=1e-5)
    np.testing.assert_allclose(S[:, :4], X[:, :25].mean(1), rtol=1e-4, atol=1e-5)


def test_dtw_matches_naive_reference():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(12, 3))
    G = rng.normal(size=(5, 12, 3))
    for r in (2, 12):
        fast = dtw_to_gallery(q, G, r)
        ref = [dtw_naive(q, g, r) for g in G]
        np.testing.assert_allclose(fast, ref, rtol=1e-6)
    assert dtw_to_gallery(q, q[None], 3)[0] < 1e-6
    np.testing.assert_allclose(dtw_to_gallery(G[0], G[1:2], 3), dtw_to_gallery(G[1], G[0:1], 3))
    assert band_radius(32, 0.1) == 4 and band_radius(32, 3) == 3


def test_knn_dtw_and_logreg_separate_toy_classes():
    Xtr, ytr = toy_data(seed=0)
    Xte, yte = toy_data(n_per_class=3, seed=1)
    knn = DTWKNN(k=1, band=0.1).fit(Xtr, ytr)
    s = knn.scores(Xte, n_classes=4)
    assert s.shape == (len(Xte), 4) and np.all(np.isneginf(s[:, 3]))
    assert (s.argmax(1) == yte).mean() == 1.0
    sub = DTWKNN(max_train_per_class=2).fit(Xtr, ytr)
    assert len(sub.y_) == 6
    # summary statistics cannot see frequency, so give the logistic regression a class-dependent offset
    M = np.ones(Xtr.shape[:2], bool)
    lr = LogRegBaseline(C=1.0).fit(Xtr + ytr[:, None, None], M, ytr)
    p = lr.scores(Xte + yte[:, None, None], np.ones(Xte.shape[:2], bool), n_classes=4)
    assert p.shape == (len(Xte), 4) and (p.argmax(1) == yte).mean() >= 0.8


def test_metrics_agree_with_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 7, 200)
    scores = rng.normal(size=(200, 8))
    scores[np.arange(200), y] += 1.0
    m = classification_metrics(y, scores, n_classes=8)
    pred = scores.argmax(1)
    assert np.isclose(m["top1"], (pred == y).mean())
    assert np.isclose(m["top5"], top_k_accuracy_score(y, scores, k=5, labels=np.arange(8)))
    assert np.isclose(m["macro_f1"], f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0))
    # class 7 is predicted but never true: it gets no F1 term of its own
    pred_extra = pred.copy()
    pred_extra[:20] = 7
    m2 = classification_metrics(y, np.eye(8)[pred_extra], n_classes=8)
    assert np.isclose(m2["macro_f1"], f1_score(y, pred_extra, labels=np.unique(y), average="macro", zero_division=0))
    assert not np.isclose(m2["macro_f1"], f1_score(y, pred_extra, average="macro", zero_division=0))
    np.testing.assert_array_equal(m["confusion"], confusion_matrix(y, pred, labels=np.arange(8)))
