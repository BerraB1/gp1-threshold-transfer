"""Target scenario builder: a fixed-size target sample and a disjoint calibration/test split.

Only the labels y (0 = normal, 1 = attack) are needed, so this works on a few MB even when the
target dataset (NF-CSE-CIC-IDS2018-v2) has millions of flows. The functions return ROW INDICES;
use them to pick rows from X / scores:  X.iloc[sc["calibration"]], scores[sc["test"]], ...

    sample_target(y, n, attack_rate, seed)           pick n flows (200_000 by default)
    split_calibration_test(idx, y, cal_frac, seed)   split them into two sets with NO shared flow
    make_scenario(y, ...)                            both steps in one call

Labels are used here ONLY to build the scenario (attack rate, stratified split). The unlabeled
threshold methods in thresholds.py never see them.

Quick check from the repository root (does not need real data):
    python -m src.ocad_tt.scenarios
"""
import numpy as np

DEFAULT_N = 200_000


def _check_labels(y):
    y = np.asarray(y).ravel()
    if y.size == 0:
        raise ValueError("y is empty")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y must contain only 0 (normal) and 1 (attack)")
    return y.astype(int)


def sample_target(y, n=DEFAULT_N, attack_rate=None, seed=0):
    """Pick n flows without replacement and return their row indices (sorted).

    attack_rate=None   keep the natural attack share of the data.
    attack_rate=0.05   force exactly round(n * 0.05) attacks and the rest normal.
    """
    y = _check_labels(y)
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if n > y.size:
        raise ValueError(f"cannot sample {n} flows from only {y.size}")
    rng = np.random.default_rng(seed)

    if attack_rate is None:
        return np.sort(rng.choice(y.size, size=n, replace=False))

    if not 0.0 <= attack_rate <= 1.0:
        raise ValueError(f"attack_rate must be between 0 and 1, got {attack_rate}")
    n_att = int(round(n * attack_rate))
    n_norm = n - n_att
    att_pool = np.flatnonzero(y == 1)
    norm_pool = np.flatnonzero(y == 0)
    if n_att > att_pool.size:
        raise ValueError(f"need {n_att} attack flows but only {att_pool.size} exist")
    if n_norm > norm_pool.size:
        raise ValueError(f"need {n_norm} normal flows but only {norm_pool.size} exist")
    picked = np.concatenate([
        rng.choice(att_pool, size=n_att, replace=False),
        rng.choice(norm_pool, size=n_norm, replace=False),
    ])
    return np.sort(picked)


def split_calibration_test(idx, y, cal_frac=0.5, seed=0):
    """Split the sampled indices into calibration and test sets that do not overlap.

    The split is done separately for normal and attack flows, so both sets keep the same
    attack share. Returns (calibration_idx, test_idx), both sorted.
    """
    y = _check_labels(y)
    idx = np.asarray(idx)
    if len(np.unique(idx)) != len(idx):
        raise ValueError("idx contains repeated indices")
    if not 0.0 < cal_frac < 1.0:
        raise ValueError(f"cal_frac must be between 0 and 1, got {cal_frac}")
    rng = np.random.default_rng(seed)

    cal_parts, test_parts = [], []
    for label in (0, 1):
        group = idx[y[idx] == label]
        group = rng.permutation(group)
        cut = int(round(len(group) * cal_frac))
        cal_parts.append(group[:cut])
        test_parts.append(group[cut:])
    return np.sort(np.concatenate(cal_parts)), np.sort(np.concatenate(test_parts))


def make_scenario(y, n=DEFAULT_N, attack_rate=None, cal_frac=0.5, seed=0):
    """Sample the target data and split it. Returns a dict with row indices into y.

    keys: "calibration", "test", "n", "attack_rate" (the real share in the sample)
    """
    y = _check_labels(y)
    idx = sample_target(y, n=n, attack_rate=attack_rate, seed=seed)
    cal, test = split_calibration_test(idx, y, cal_frac=cal_frac, seed=seed)
    return {
        "calibration": cal,
        "test": test,
        "n": int(len(idx)),
        "attack_rate": float(y[idx].mean()),
    }


if __name__ == "__main__":
    # tiny self-check with fake labels: 100,000 flows, 20% attacks
    fake_y = (np.random.default_rng(0).random(100_000) < 0.20).astype(int)
    sc = make_scenario(fake_y, n=10_000, attack_rate=0.05)
    overlap = np.intersect1d(sc["calibration"], sc["test"]).size
    print(f"sample: {sc['n']} | calibration: {len(sc['calibration'])} | test: {len(sc['test'])}")
    print(f"attack rate in sample: {sc['attack_rate']:.3f} | shared flows: {overlap}")
