"""Tests for the NF-v3 functions in src/ocad_tt/data.py, using a tiny fake NF-v3 CSV (no real data)."""
import numpy as np
import pandas as pd
import pytest

from src.ocad_tt.data import (ID_COLS, TIME_COLS, feature_columns, read_rows, read_time_labels,
                              time_split_normals)

FEATURES = [f"F{i}" for i in range(47)]


def _write_csv(tmp_path, n=40, seed=0):
    """Fake NF-v3 file: rows are NOT in time order, every 5th flow in time is an attack."""
    rng = np.random.default_rng(seed)
    rank = rng.permutation(n)                      # time rank of every row
    start = rank * 1000 + 1_600_000_000_000
    df = pd.DataFrame({
        "IPV4_SRC_ADDR": "10.0.0.1", "L4_SRC_PORT": 1, "IPV4_DST_ADDR": "10.0.0.2", "L4_DST_PORT": 80,
        **{f: np.arange(n, dtype=float) + i for i, f in enumerate(FEATURES)},
        "FLOW_START_MILLISECONDS": start, "FLOW_END_MILLISECONDS": start + 5,
        "Label": (rank % 5 == 0).astype(int),
        "Attack": np.where(rank % 5 == 0, "DoS", "Benign"),
    })
    path = tmp_path / "NF-fake-v3.csv"
    df.to_csv(path, index=False)
    return str(path), df


def test_feature_columns_drop_ids_time_and_labels(tmp_path):
    path, _ = _write_csv(tmp_path)
    cols = feature_columns(path)
    assert cols == FEATURES
    assert not set(cols) & set(ID_COLS + TIME_COLS + ["Label", "Attack"])


def test_duplicates_are_kept(tmp_path):
    path, df = _write_csv(tmp_path, n=10)
    pd.concat([df, df]).to_csv(path, index=False)      # every flow twice
    t, y, _ = read_time_labels(path, chunksize=3)
    assert len(y) == 20


def test_read_time_labels_matches_file(tmp_path):
    path, df = _write_csv(tmp_path)
    t, y, at = read_time_labels(path, chunksize=7)
    assert np.array_equal(t, df["FLOW_START_MILLISECONDS"].to_numpy(float))
    assert np.array_equal(y, df["Label"].to_numpy())
    assert list(at) == list(df["Attack"])


def test_read_rows_keeps_the_asked_order(tmp_path):
    path, df = _write_csv(tmp_path)
    rows = np.array([33, 2, 17, 2, 39])
    X = read_rows(path, rows, chunksize=4)
    assert X.dtype == np.float32
    assert np.allclose(X, df.loc[rows, FEATURES].to_numpy())


def test_read_rows_cleans_missing_and_huge_values(tmp_path):
    path, df = _write_csv(tmp_path, n=5)
    df.loc[0, "F0"] = np.nan
    df.loc[1, "F1"] = 1e300
    df.to_csv(path, index=False)
    X = read_rows(path, [0, 1])
    assert X[0, 0] == 0.0
    assert np.isfinite(X).all()


def test_time_split_is_in_time_order(tmp_path):
    path, _ = _write_csv(tmp_path)
    t, y, _ = read_time_labels(path)
    train, val, test = time_split_normals(t, y, n_train=16, n_val=8)
    assert len(train) == 16 and len(val) == 8
    assert (y[train] == 0).all() and (y[val] == 0).all()
    assert t[train].max() < t[val].min()          # validation is later than training
    assert t[val].max() < t[test].min()           # test is later than validation
    assert (y[test] == 1).any() and (y[test] == 0).any()
    assert not set(train) & set(val) and not set(val) & set(test)


def test_time_split_needs_enough_normals(tmp_path):
    path, _ = _write_csv(tmp_path, n=10)
    t, y, _ = read_time_labels(path)
    with pytest.raises(ValueError):
        time_split_normals(t, y, n_train=8, n_val=8)
