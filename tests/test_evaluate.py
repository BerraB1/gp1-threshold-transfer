"""Tests for src/ocad_tt/evaluate.py (Week 3).

Hand-checked example (do it on paper once):
    y_true = 1 1 1 1 0 0 0 0 0 0      (4 attacks, 6 normal)
    y_pred = 1 1 1 0 1 1 0 0 0 0
    TP = 3, FN = 1, FP = 2, TN = 4
    precision = 3 / (3 + 2) = 0.6 | recall = 3 / (3 + 1) = 0.75 | F1 = 2*0.6*0.75/(0.6+0.75) = 2/3
"""
import numpy as np
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score

from src.ocad_tt.evaluate import f1, fpr, precision, recall, violation_ratio

Y_TRUE = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
Y_PRED = np.array([1, 1, 1, 0, 1, 1, 0, 0, 0, 0])


def test_fpr_counts_only_scores_above_threshold():
    normal = np.array([0.1, 0.2, 0.3, 0.9])
    assert fpr(normal, 0.5) == pytest.approx(0.25)       # 1 of 4 above
    assert fpr(normal, 0.3) == pytest.approx(0.25)       # equal is NOT an alarm (score > threshold)
    assert fpr(normal, 1.0) == pytest.approx(0.0)


def test_violation_ratio():
    assert violation_ratio(0.25, 0.01) == pytest.approx(25.0)
    assert violation_ratio(0.001, 0.001) == pytest.approx(1.0)


def test_precision_recall_f1_hand_example():
    assert precision(Y_TRUE, Y_PRED) == pytest.approx(0.6)
    assert recall(Y_TRUE, Y_PRED) == pytest.approx(0.75)
    assert f1(Y_TRUE, Y_PRED) == pytest.approx(2 / 3)


def test_perfect_prediction_gives_one():
    y = np.array([0, 1, 0, 1, 1, 0])
    assert precision(y, y) == pytest.approx(1.0)
    assert recall(y, y) == pytest.approx(1.0)
    assert f1(y, y) == pytest.approx(1.0)


def test_no_alarm_at_all_gives_zero_not_error():
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.zeros(4, dtype=int)
    assert precision(y_true, y_pred) == 0.0
    assert recall(y_true, y_pred) == 0.0
    assert f1(y_true, y_pred) == 0.0


def test_matches_scikit_learn_on_random_data():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=500)
    y_pred = rng.integers(0, 2, size=500)
    assert precision(y_true, y_pred) == pytest.approx(precision_score(y_true, y_pred))
    assert recall(y_true, y_pred) == pytest.approx(recall_score(y_true, y_pred))
    assert f1(y_true, y_pred) == pytest.approx(f1_score(y_true, y_pred))
