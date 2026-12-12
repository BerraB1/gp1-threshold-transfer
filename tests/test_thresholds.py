"""Tests for the threshold methods in src/ocad_tt/thresholds.py.

Contract (so Aslihan and Ceren agree): scores are 1-D arrays, HIGHER score = MORE anomalous,
a flow raises an alarm if score > threshold. Every function returns one float.

    percentile_threshold(normal_scores, alpha)   direct transfer, exists in v0
    alert_budget(scores, alpha)                  (1 - alpha) percentile of UNLABELED target scores
    robust_mad(scores, alpha)                    median + k(alpha) * 1.4826 * MAD, k = norm.ppf(1 - alpha)
    clean_reference(scores, labels, alpha)       (1 - alpha) percentile of the NORMAL part only

Tests of methods that are not written yet are skipped automatically (TODO week 11-18 Dec).
"""
import numpy as np
import pytest
from scipy.stats import norm

import src.ocad_tt.thresholds as th

ALPHAS = [0.05, 0.01, 0.001]  # decreasing alpha


def needs(name):
    return pytest.mark.skipif(not hasattr(th, name), reason=f"{name}() is not implemented yet")


def _normal_scores(n=20_000, seed=0):
    return np.random.default_rng(seed).normal(0.0, 1.0, size=n)


def _mixture(p_attack, n=20_000, seed=1):
    """Normal scores N(0,1) plus attack scores N(5,1); returns (scores, labels)."""
    rng = np.random.default_rng(seed)
    n_att = int(round(n * p_attack))
    scores = np.concatenate([rng.normal(0, 1, n - n_att), rng.normal(5, 1, n_att)])
    labels = np.concatenate([np.zeros(n - n_att, int), np.ones(n_att, int)])
    return scores, labels


# ---------- direct transfer (exists in v0) ----------
def test_direct_transfer_grows_when_alpha_shrinks():
    s = _normal_scores()
    t = [th.percentile_threshold(s, a) for a in ALPHAS]
    assert t[0] < t[1] < t[2]


def test_direct_transfer_leaves_about_alpha_of_source_scores_above():
    s = _normal_scores(n=10_000)
    for a in ALPHAS:
        share_above = np.mean(s > th.percentile_threshold(s, a))
        assert share_above == pytest.approx(a, abs=2 / len(s))


def test_direct_transfer_known_value():
    s = np.arange(1, 101, dtype=float)             # 1..100
    assert th.percentile_threshold(s, 0.10) == pytest.approx(np.quantile(s, 0.90))
    assert th.percentile_threshold(s, 0.10) == pytest.approx(90.1)


# ---------- alert budget ----------
@needs("alert_budget")
def test_alert_budget_grows_when_alpha_shrinks():
    s, _ = _mixture(0.0)
    t = [th.alert_budget(s, a) for a in ALPHAS]
    assert t[0] < t[1] < t[2]


@needs("alert_budget")
def test_alert_budget_moves_up_when_attacks_are_added():
    s0, _ = _mixture(0.00)
    s5, _ = _mixture(0.05)
    assert th.alert_budget(s5, 0.01) > th.alert_budget(s0, 0.01) + 1.0


# ---------- robust MAD ----------
@needs("robust_mad")
def test_robust_mad_grows_when_alpha_shrinks():
    s = _normal_scores()
    t = [th.robust_mad(s, a) for a in ALPHAS]
    assert t[0] < t[1] < t[2]


@needs("robust_mad")
def test_robust_mad_known_example_with_one_sided_k():
    # scores 1,2,3,4,100: median = 3; |x - 3| = 2,1,0,1,97 -> MAD = 1
    scores = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    for alpha, k in [(0.05, 1.6449), (0.01, 2.3263), (0.001, 3.0902)]:
        assert th.robust_mad(scores, alpha) == pytest.approx(3.0 + k * 1.4826, rel=1e-3)


@needs("robust_mad")
def test_robust_mad_is_not_two_sided():
    # Only high scores raise alarms: k = norm.ppf(1 - alpha), NOT norm.ppf(1 - alpha/2).
    scores = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    two_sided = 3.0 + norm.ppf(1 - 0.001 / 2) * 1.4826
    assert th.robust_mad(scores, 0.001) < two_sided - 0.2   # gap is about 0.30


@needs("robust_mad")
def test_robust_mad_ignores_how_extreme_an_outlier_is():
    a = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    b = np.array([1.0, 2.0, 3.0, 4.0, 100_000.0])
    assert th.robust_mad(a, 0.01) == pytest.approx(th.robust_mad(b, 0.01))


# ---------- clean reference ----------
@needs("clean_reference")
def test_clean_reference_grows_when_alpha_shrinks():
    s, y = _mixture(0.05)
    t = [th.clean_reference(s, y, a) for a in ALPHAS]
    assert t[0] < t[1] < t[2]


@needs("clean_reference")
def test_clean_reference_equals_quantile_of_normal_part_only():
    s, y = _mixture(0.10)
    for a in ALPHAS:
        assert th.clean_reference(s, y, a) == pytest.approx(np.quantile(s[y == 0], 1 - a))
