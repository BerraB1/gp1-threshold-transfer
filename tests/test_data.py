"""Tests for load_netflow() in src/ocad_tt/data.py, using a tiny fake NF-v2 CSV (no real data)."""
import numpy as np
import pandas as pd
import pytest

from src.ocad_tt.data import ID_COLS, load_netflow

FEATURES = [f"F{i}" for i in range(39)]


def _row(src_port, feat_value, label=0, attack="Benign"):
    row = {
        "IPV4_SRC_ADDR": "10.0.0.1",
        "L4_SRC_PORT": src_port,
        "IPV4_DST_ADDR": "10.0.0.2",
        "L4_DST_PORT": 80,
    }
    row.update({f: feat_value for f in FEATURES})
    row.update({"Label": label, "Attack": attack})
    return row


def _write_csv(tmp_path, rows):
    path = tmp_path / "fake.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def test_returns_39_features_without_id_columns(tmp_path):
    path = _write_csv(tmp_path, [_row(1, 1.0), _row(2, 2.0, 1, "DoS")])
    X, y, attack = load_netflow(path)
    assert X.shape == (2, 39)
    assert not any(c in X.columns for c in ID_COLS + ["Label", "Attack"])
    assert list(y) == [0, 1]
    assert list(attack) == ["Benign", "DoS"]


def test_exact_duplicates_are_removed(tmp_path):
    path = _write_csv(tmp_path, [_row(1, 1.0), _row(1, 1.0), _row(2, 2.0)])
    X, y, _ = load_netflow(path)
    assert len(X) == 2


def test_duplicates_are_removed_across_chunks(tmp_path):
    # the same flow appears in different chunks (chunksize=2): it must still be kept only once
    rows = [_row(1, 1.0), _row(2, 2.0), _row(3, 3.0), _row(1, 1.0), _row(2, 2.0), _row(4, 4.0)]
    path = _write_csv(tmp_path, rows)
    X, _, _ = load_netflow(path, chunksize=2)
    assert len(X) == 4


def test_same_features_different_port_kept_by_default(tmp_path):
    # default: IP/port count when looking for duplicates, so these two flows are different
    path = _write_csv(tmp_path, [_row(1, 1.0), _row(2, 1.0)])
    X, _, _ = load_netflow(path)
    assert len(X) == 2


def test_dedup_ignoring_ids_merges_them(tmp_path):
    path = _write_csv(tmp_path, [_row(1, 1.0), _row(2, 1.0), _row(3, 5.0)])
    X, _, _ = load_netflow(path, dedup_ignoring_ids=True)
    assert len(X) == 2


def test_chunked_and_whole_file_reading_give_the_same_result(tmp_path):
    rows = [_row(i, float(i % 4)) for i in range(10)]
    path = _write_csv(tmp_path, rows)
    X1, y1, _ = load_netflow(path, chunksize=3)
    X2, y2, _ = load_netflow(path, chunksize=None)
    assert len(X1) == len(X2)
    assert np.array_equal(y1, y2)


def test_wrong_number_of_features_raises(tmp_path):
    rows = [_row(1, 1.0)]
    df = pd.DataFrame(rows).drop(columns=["F0"])
    path = tmp_path / "bad.csv"
    df.to_csv(path, index=False)
    with pytest.raises(AssertionError):
        load_netflow(str(path))
