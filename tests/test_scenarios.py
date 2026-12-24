"""Tests for src/ocad_tt/scenarios.py. They use small fake label arrays, never real data."""
import numpy as np
import pytest

from src.ocad_tt.scenarios import make_scenario, sample_target, split_calibration_test, time_scenario


def _fake_y(n=10_000, attack_share=0.2, seed=0):
    return (np.random.default_rng(seed).random(n) < attack_share).astype(int)


# ---------- sample_target ----------
def test_sample_has_requested_size_and_no_repeats():
    y = _fake_y()
    idx = sample_target(y, n=2_000)
    assert len(idx) == 2_000
    assert len(np.unique(idx)) == 2_000


def test_sample_with_attack_rate_is_exact():
    y = _fake_y()
    idx = sample_target(y, n=2_000, attack_rate=0.05)
    assert int(y[idx].sum()) == 100          # 5% of 2000


def test_sample_attack_rate_zero_gives_only_normal():
    y = _fake_y()
    idx = sample_target(y, n=1_000, attack_rate=0.0)
    assert y[idx].sum() == 0


def test_same_seed_same_sample_and_different_seed_different_sample():
    y = _fake_y()
    a = sample_target(y, n=1_000, seed=1)
    b = sample_target(y, n=1_000, seed=1)
    c = sample_target(y, n=1_000, seed=2)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_sample_larger_than_data_raises():
    with pytest.raises(ValueError):
        sample_target(_fake_y(n=100), n=200)


def test_not_enough_attacks_raises():
    y = np.array([0] * 95 + [1] * 5)
    with pytest.raises(ValueError):
        sample_target(y, n=50, attack_rate=0.5)   # needs 25 attacks, only 5 exist


# ---------- split_calibration_test ----------
def test_calibration_and_test_do_not_overlap():
    y = _fake_y()
    idx = sample_target(y, n=3_000)
    cal, test = split_calibration_test(idx, y)
    assert np.intersect1d(cal, test).size == 0


def test_calibration_plus_test_is_the_whole_sample():
    y = _fake_y()
    idx = sample_target(y, n=3_000)
    cal, test = split_calibration_test(idx, y)
    assert np.array_equal(np.sort(np.concatenate([cal, test])), idx)


def test_split_keeps_the_same_attack_share_in_both_parts():
    y = _fake_y()
    idx = sample_target(y, n=4_000, attack_rate=0.10)
    cal, test = split_calibration_test(idx, y)
    assert y[cal].mean() == pytest.approx(0.10, abs=0.002)
    assert y[test].mean() == pytest.approx(0.10, abs=0.002)


def test_cal_frac_controls_the_sizes():
    y = _fake_y()
    idx = sample_target(y, n=1_000)
    cal, test = split_calibration_test(idx, y, cal_frac=0.3)
    assert len(cal) == pytest.approx(300, abs=2)
    assert len(test) == pytest.approx(700, abs=2)


def test_bad_cal_frac_raises():
    y = _fake_y()
    idx = sample_target(y, n=100)
    for bad in (0.0, 1.0, -0.5):
        with pytest.raises(ValueError):
            split_calibration_test(idx, y, cal_frac=bad)


# ---------- make_scenario ----------
def test_make_scenario_is_reproducible_and_disjoint():
    y = _fake_y()
    s1 = make_scenario(y, n=2_000, attack_rate=0.05, seed=7)
    s2 = make_scenario(y, n=2_000, attack_rate=0.05, seed=7)
    assert np.array_equal(s1["calibration"], s2["calibration"])
    assert np.array_equal(s1["test"], s2["test"])
    assert np.intersect1d(s1["calibration"], s1["test"]).size == 0
    assert s1["n"] == 2_000
    assert s1["attack_rate"] == pytest.approx(0.05)


def test_labels_other_than_0_and_1_raise():
    with pytest.raises(ValueError):
        make_scenario(np.array([0, 1, 2, 1]), n=2)


# ---------- time_scenario (calibration = early period, test = late period) ----------
def _fake_time(n=10_000, seed=3):
    """Time stamps that are NOT in row order, so the tests prove that the rows are sorted by time."""
    return np.random.default_rng(seed).permutation(n).astype(float)


def test_calibration_is_earlier_than_test():
    y, t = _fake_y(), _fake_time()
    sc = time_scenario(y, t, n=2_000, attack_rate=0.05)
    assert t[sc["calibration"]].max() < t[sc["test"]].min()
    assert sc["cal_period"][1] < sc["test_period"][0]


def test_time_scenario_sizes_and_no_shared_flow():
    y, t = _fake_y(), _fake_time()
    sc = time_scenario(y, t, n=2_000, attack_rate=0.05, cal_frac=0.25)
    assert len(sc["calibration"]) == 500
    assert len(sc["test"]) == 1_500
    assert sc["n"] == 2_000
    assert np.intersect1d(sc["calibration"], sc["test"]).size == 0


def test_time_scenario_attack_rate_is_exact_in_both_parts():
    y, t = _fake_y(), _fake_time()
    sc = time_scenario(y, t, n=2_000, attack_rate=0.05)
    assert y[sc["calibration"]].mean() == pytest.approx(0.05)
    assert y[sc["test"]].mean() == pytest.approx(0.05)
    assert sc["test_attack_rate"] == pytest.approx(0.05)


def test_clean_calibration_set_has_no_attack():
    y, t = _fake_y(), _fake_time()
    sc = time_scenario(y, t, n=2_000, attack_rate=0.05, cal_attack_rate=0.0)
    assert y[sc["calibration"]].sum() == 0
    assert y[sc["test"]].mean() == pytest.approx(0.05)


def test_time_window_keeps_only_flows_inside_it():
    y, t = _fake_y(), _fake_time()
    sc = time_scenario(y, t, n=1_000, attack_rate=0.05, start=2_000, end=6_000)
    chosen = np.concatenate([sc["calibration"], sc["test"]])
    assert t[chosen].min() >= 2_000
    assert t[chosen].max() < 6_000


def test_time_scenario_does_not_depend_on_row_order():
    y, t = _fake_y(), _fake_time()
    sc = time_scenario(y, t, n=1_000, attack_rate=0.05, seed=4)
    # the chosen flows must be early/late according to t, whatever their row number is
    cut = sc["cut"]
    assert (t[sc["calibration"]] < cut).all()
    assert (t[sc["test"]] >= cut).all()


def test_time_scenario_same_seed_same_result():
    y, t = _fake_y(), _fake_time()
    a = time_scenario(y, t, n=1_000, attack_rate=0.05, seed=1)
    b = time_scenario(y, t, n=1_000, attack_rate=0.05, seed=1)
    c = time_scenario(y, t, n=1_000, attack_rate=0.05, seed=2)
    assert np.array_equal(a["calibration"], b["calibration"]) and np.array_equal(a["test"], b["test"])
    assert not np.array_equal(a["test"], c["test"])


def test_natural_attack_rate_when_none():
    y, t = _fake_y(attack_share=0.2), _fake_time()
    sc = time_scenario(y, t, n=4_000, attack_rate=None)
    assert sc["test_attack_rate"] == pytest.approx(0.2, abs=0.03)


def test_not_enough_attacks_in_the_early_period_raises():
    # attacks happen only in the second half of the time line
    t = np.arange(1_000, dtype=float)
    y = np.zeros(1_000, dtype=int)
    y[800:850] = 1
    with pytest.raises(ValueError, match="attack"):
        time_scenario(y, t, n=400, attack_rate=0.1)             # calibration needs 20 early attacks
    sc = time_scenario(y, t, n=400, attack_rate=0.1, cal_attack_rate=0.0)   # clean calibration works
    assert y[sc["calibration"]].sum() == 0
    assert y[sc["test"]].sum() == 20


def test_all_flows_at_the_same_time_raises():
    y = _fake_y(n=500)
    with pytest.raises(ValueError):
        time_scenario(y, np.full(500, 7.0), n=100, attack_rate=0.05)


def test_time_scenario_bad_input_raises():
    y, t = _fake_y(n=500), _fake_time(n=500)
    with pytest.raises(ValueError):
        time_scenario(y, t[:-1], n=100)                          # different lengths
    bad = t.copy(); bad[3] = np.nan
    with pytest.raises(ValueError):
        time_scenario(y, bad, n=100)                             # missing time
    with pytest.raises(ValueError):
        time_scenario(y, t, n=100, cal_frac=1.0)
    with pytest.raises(ValueError):
        time_scenario(y, t, n=100, start=10_000, end=20_000)     # empty window
