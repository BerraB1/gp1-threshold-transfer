"""Metrics: FPR is computed on normal flows only; violation ratio = FPR / alpha."""
import numpy as np


def fpr(scores_normal, threshold):
    return float(np.mean(scores_normal > threshold))


def violation_ratio(realized_fpr, alpha):
    return realized_fpr / alpha
