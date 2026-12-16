"""Threshold methods. Higher score = more anomalous; a flow raises an alarm if score > threshold.

All functions take 1-D score arrays and return one float. alpha is the target false positive rate.

    percentile_threshold(normal_scores, alpha)  direct transfer: (1 - alpha) percentile of SOURCE normal scores
    alert_budget(scores, alpha)                 (1 - alpha) percentile of UNLABELED target scores
    robust_mad(scores, alpha)                   median + k(alpha) * 1.4826 * MAD of UNLABELED target scores,
                                                k(alpha) = norm.ppf(1 - alpha) (one-sided: only high scores alarm)
    clean_reference(scores, labels, alpha)      (1 - alpha) percentile of the NORMAL target scores only
                                                (labels: 0 = normal, 1 = attack); uses labels, so it is
                                                only a reference for comparison, not a label-free method

Percentiles use np.quantile(..., method="higher"), so the threshold is always one of the scores
(about the n*alpha-th largest), as the finite-sample theory in theory_bound.py assumes.
"""
import numpy as np
from scipy.stats import norm

MAD_TO_STD = 1.4826  # makes the MAD comparable to a standard deviation for normally distributed scores


def _as_scores(scores):
    s = np.asarray(scores, dtype=float).ravel()
    if s.size == 0:
        raise ValueError("scores is empty")
    return s


def _check_alpha(alpha):
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")


def percentile_threshold(normal_scores, alpha):
    """(1 - alpha) percentile of normal scores (direct transfer when computed on the source)."""
    _check_alpha(alpha)
    return float(np.quantile(_as_scores(normal_scores), 1.0 - alpha, method="higher"))


def alert_budget(scores, alpha):
    """(1 - alpha) percentile of unlabeled target scores: about alpha of all target flows raise an alarm.

    Attacks in the target data push this threshold up (fewer false alarms, but some attacks are missed).
    """
    _check_alpha(alpha)
    return float(np.quantile(_as_scores(scores), 1.0 - alpha, method="higher"))


def robust_mad(scores, alpha):
    """median + k(alpha) * 1.4826 * MAD of unlabeled target scores, with one-sided k = norm.ppf(1 - alpha).

    k = 3.09 / 2.33 / 1.64 for alpha = 0.1% / 1% / 5%. The median and the MAD are robust,
    so a few extreme attack scores do not move the threshold.
    """
    _check_alpha(alpha)
    s = _as_scores(scores)
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med)))
    if mad == 0.0:
        raise ValueError("MAD is 0 (more than half of the scores are identical); robust_mad cannot be used")
    return med + float(norm.ppf(1.0 - alpha)) * MAD_TO_STD * mad


def clean_reference(scores, labels, alpha):
    """(1 - alpha) percentile of the normal part (labels == 0) of the target scores."""
    _check_alpha(alpha)
    s = _as_scores(scores)
    y = np.asarray(labels).ravel()
    if y.shape != s.shape:
        raise ValueError("scores and labels must have the same length")
    normal = s[y == 0]
    if normal.size == 0:
        raise ValueError("no normal flows (labels == 0) in the target data")
    return float(np.quantile(normal, 1.0 - alpha, method="higher"))
