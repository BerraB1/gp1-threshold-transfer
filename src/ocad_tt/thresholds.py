"""Threshold methods. Higher score = more anomalous.

v0 uses only direct transfer. The other methods are added in later weeks.
"""
import numpy as np


def percentile_threshold(normal_scores, alpha):
    """(1 - alpha) percentile of normal scores."""
    return float(np.quantile(normal_scores, 1.0 - alpha))


# TODO (week 11 Dec - 18 Dec): alert_budget(), robust_mad(), clean_reference()
