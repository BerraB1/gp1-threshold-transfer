"""Metrics: FPR is computed on normal flows only; violation ratio = FPR / alpha.

Conventions: y = 1 attack, y = 0 normal; y_pred = 1 means the detector raised an alarm.
If a denominator is zero (e.g. no alarm at all) the metric is 0.0 (no error, no NaN).
"""
import numpy as np


def fpr(scores_normal, threshold):
    return float(np.mean(scores_normal > threshold))


def violation_ratio(realized_fpr, alpha):
    return realized_fpr / alpha


def _confusion_counts(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tp, fp, fn


def recall(y_true, y_pred):
    """Share of attacks that raised an alarm: TP / (TP + FN)."""
    tp, _, fn = _confusion_counts(y_true, y_pred)
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def precision(y_true, y_pred):
    """Share of alarms that are real attacks: TP / (TP + FP)."""
    tp, fp, _ = _confusion_counts(y_true, y_pred)
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def f1(y_true, y_pred):
    """Harmonic mean of precision and recall: 2PR / (P + R)."""
    p, r = precision(y_true, y_pred), recall(y_true, y_pred)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0
