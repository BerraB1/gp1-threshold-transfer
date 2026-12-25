"""Tests for src/ocad_tt/models.py. They use small fake data.

The autoencoder tests need PyTorch and are skipped (not failed) when it is not installed.
"""
import sys
from unittest import mock

import numpy as np
import pytest

from src.ocad_tt.models import AutoencoderModel, IsolationForestModel, make_model


def _normal_and_outliers(d=8, seed=0):
    rng = np.random.default_rng(seed)
    normal = rng.normal(0.0, 1.0, (3_000, d))
    outliers = rng.normal(6.0, 1.0, (300, d))            # far away from the normal flows
    return normal, outliers


# ---------- make_model ----------
def test_make_model_returns_the_right_class():
    assert isinstance(make_model("iforest"), IsolationForestModel)
    assert isinstance(make_model("autoencoder"), AutoencoderModel)    # no PyTorch needed to create it


def test_make_model_accepts_aliases_and_ignores_case():
    assert isinstance(make_model("Isolation_Forest"), IsolationForestModel)
    assert isinstance(make_model("AE"), AutoencoderModel)


def test_make_model_unknown_name_raises():
    with pytest.raises(ValueError, match="unknown model"):
        make_model("svm")


# ---------- Isolation Forest ----------
def test_iforest_gives_higher_scores_to_outliers():
    normal, outliers = _normal_and_outliers()
    model = make_model("iforest", seed=0).fit(normal)
    assert model.score(outliers).mean() > model.score(normal).mean()


def test_iforest_one_score_per_flow_and_finite():
    normal, outliers = _normal_and_outliers()
    s = make_model("iforest").fit(normal).score(outliers)
    assert s.shape == (len(outliers),)
    assert np.isfinite(s).all()


# ---------- Autoencoder ----------
def test_autoencoder_without_pytorch_gives_a_clear_message():
    normal, _ = _normal_and_outliers()
    with mock.patch.dict(sys.modules, {"torch": None}):           # pretend PyTorch is not installed
        with pytest.raises(ImportError, match="PyTorch"):
            AutoencoderModel().fit(normal)


def test_autoencoder_score_before_fit_raises():
    with pytest.raises(RuntimeError, match="fit"):
        AutoencoderModel().score(np.zeros((3, 4)))


def test_autoencoder_gives_higher_scores_to_outliers():
    pytest.importorskip("torch")
    normal, outliers = _normal_and_outliers()
    model = AutoencoderModel(seed=0, epochs=5).fit(normal)
    assert model.score(outliers).mean() > 5 * model.score(normal).mean()


def test_autoencoder_one_finite_score_per_flow():
    pytest.importorskip("torch")
    normal, outliers = _normal_and_outliers()
    s = AutoencoderModel(seed=0, epochs=2).fit(normal).score(outliers)
    assert s.shape == (len(outliers),)
    assert np.isfinite(s).all()
    assert (s >= 0).all()                                          # a mean of squares is never negative


def test_autoencoder_same_seed_same_scores():
    pytest.importorskip("torch")
    normal, outliers = _normal_and_outliers()
    a = AutoencoderModel(seed=3, epochs=2).fit(normal).score(outliers)
    b = AutoencoderModel(seed=3, epochs=2).fit(normal).score(outliers)
    assert np.allclose(a, b, rtol=1e-4, atol=1e-6)


def test_autoencoder_survives_a_huge_value():
    pytest.importorskip("torch")
    normal, outliers = _normal_and_outliers()
    model = AutoencoderModel(seed=0, epochs=1).fit(normal)
    huge = outliers[:5].copy()
    huge[0, 0] = 1e30                                              # like the big CIC values
    assert np.isfinite(model.score(huge)).all()
