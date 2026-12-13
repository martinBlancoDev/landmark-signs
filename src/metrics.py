"""Classification metrics from class scores: top-1, top-5, macro-F1 and the confusion matrix (pure numpy, so the
training process does not need to import scikit-learn; tests check agreement with sklearn).

Macro-F1 convention (fixed for the paper): computed per fold over the classes present in that fold's y_true,
i.e. sklearn f1_score(y_true, y_pred, labels=np.unique(y_true), average="macro", zero_division=0). A prediction of
a class that does not occur in the fold counts as an error (it lowers the recall of the true class) but that
absent class gets no F1 term of its own. Fold-level values are then averaged over folds (see aggregate.py).
"""
from __future__ import annotations

import numpy as np


def topk_accuracy(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Fraction of samples whose true class is among the k highest scores (ties broken by class index)."""
    y_true = np.asarray(y_true)
    if len(y_true) == 0:
        return float("nan")
    k = min(k, scores.shape[1])
    topk = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return float((topk == y_true[:, None]).any(axis=1).mean())


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """[C, C] counts: rows = true class, columns = predicted class."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true, np.int64), np.asarray(y_pred, np.int64)), 1)
    return cm


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Unweighted mean of per-class F1 over the classes present in y_true (labels=np.unique(y_true),
    zero_division=0); see the module docstring."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    classes = np.unique(y_true)
    if len(classes) == 0:
        return float("nan")
    f1 = []
    for c in classes:
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        denom = 2 * tp + fp + fn
        f1.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1))


def classification_metrics(y_true: np.ndarray, scores: np.ndarray, n_classes: int) -> dict:
    """top1, top5, macro_f1, confusion [C, C] and y_pred from scores [N, C]."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.argmax(scores, axis=1)
    return {
        "top1": topk_accuracy(y_true, scores, 1),
        "top5": topk_accuracy(y_true, scores, 5),
        "macro_f1": macro_f1(y_true, y_pred),
        "confusion": confusion(y_true, y_pred, n_classes),
        "y_pred": y_pred,
    }
