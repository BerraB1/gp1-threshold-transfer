"""Real data loading for the NetFlow datasets.

NF-v3 (used from week 5, e.g. NF-UNSW-NB15-v3, NF-CSE-CIC-IDS2018-v3):
    Every flow has a start time (FLOW_START_MILLISECONDS), so the data are split by TIME.
    Duplicate flows are KEPT (advisor, 17 Dec: do not shrink the data by removing duplicates).
    IP/port columns and the two time columns are not used as model features.
    Large files are read twice in chunks: first only time + label (small), then only the rows
    that the split needs (read_rows), so the full feature table never has to fit in memory.

    python -m src.ocad_tt.data data/NF-UNSW-NB15-v3.csv

NF-v2 (weeks 3-4, kept for reference): load_netflow() removes duplicate flows.
"""
import sys

import numpy as np
import pandas as pd

ID_COLS = ["IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT"]
DEFAULT_CHUNKSIZE = 1_000_000

TIME_COL = "FLOW_START_MILLISECONDS"
TIME_COLS = ["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"]
LABEL_COLS = ["Label", "Attack"]
N_FEATURES_V3 = 47  # 53 NetFlow v3 features - 4 IP/port - 2 time columns
MAX_ABS = 1e30      # models work in float32 (max about 3.4e38); larger values are clipped


def feature_columns(path):
    """Names of the model features of an NF-v3 CSV, in file order (no IP/port, time or labels)."""
    cols = pd.read_csv(path, nrows=0).columns
    missing = [c for c in [TIME_COL] + LABEL_COLS if c not in cols]
    if missing:
        raise ValueError(f"{path}: column(s) {missing} not found; is this an NF-v3 file?")
    skip = set(ID_COLS + TIME_COLS + LABEL_COLS)
    return [c for c in cols if c.strip() not in skip]


def read_time_labels(path, chunksize=DEFAULT_CHUNKSIZE, with_attack_type=True):
    """Read only the start time, the label and (optionally) the attack type of every flow.

    Returns t (float64, ms), y (0 = normal, 1 = attack) and attack_type (numpy array of str,
    or None). Row i of the results is row i of the file. Nothing is removed.
    """
    use = [TIME_COL, "Label"] + (["Attack"] if with_attack_type else [])
    ts, ys, ats = [], [], []
    for chunk in pd.read_csv(path, usecols=use, chunksize=chunksize):
        ts.append(pd.to_numeric(chunk[TIME_COL], errors="coerce").to_numpy(np.float64))
        ys.append(pd.to_numeric(chunk["Label"], errors="coerce").to_numpy(np.float64))
        if with_attack_type:
            ats.append(chunk["Attack"].astype(str).to_numpy())
    if not ts:
        raise ValueError(f"{path}: the file has no rows")
    t, y = np.concatenate(ts), np.concatenate(ys)
    bad = ~np.isfinite(t) | ~np.isin(y, (0, 1))
    if bad.any():
        raise ValueError(f"{path}: {int(bad.sum())} rows have a missing time or a label "
                         "that is not 0/1; check the file")
    return t, y.astype(np.int8), (np.concatenate(ats) if with_attack_type else None)


def read_rows(path, rows, cols=None, chunksize=DEFAULT_CHUNKSIZE):
    """Read the feature values of the given rows only (row = position in the file, from 0).

    The result is a float32 matrix whose row k belongs to rows[k], so the order of `rows` is
    kept. Missing/infinite values are set to 0 and values above 1e30 are clipped (a few
    CSE-CIC-IDS2018 values are larger than the float32 range).
    """
    rows = np.asarray(rows, dtype=np.int64)
    cols = feature_columns(path) if cols is None else list(cols)
    out = np.zeros((len(rows), len(cols)), dtype=np.float32)
    order = np.argsort(rows, kind="stable")
    sorted_rows = rows[order]
    start = 0
    for chunk in pd.read_csv(path, usecols=cols, chunksize=chunksize):
        end = start + len(chunk)
        lo, hi = np.searchsorted(sorted_rows, [start, end])
        if hi > lo:
            X = chunk[cols].to_numpy(np.float64)
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            np.clip(X, -MAX_ABS, MAX_ABS, out=X)
            out[order[lo:hi]] = X[sorted_rows[lo:hi] - start]
        start = end
    if len(rows) and sorted_rows[-1] >= start:
        raise ValueError(f"{path}: row {int(sorted_rows[-1])} asked, but the file has {start} rows")
    return out


def time_split_normals(t, y, n_train=200_000, n_val=50_000):
    """Split by time (proposal: 200,000 train + 50,000 validation normals).

    Normal flows are sorted by start time: the first n_train are training, the next n_val are
    validation. Test = every flow (normal or attack) that starts after the last validation flow,
    so the model is always tested on LATER traffic than it was trained and calibrated on.
    Returns three arrays of row indices: train, val, test.
    """
    y = np.asarray(y)
    t = np.asarray(t, dtype=np.float64)
    normal = np.flatnonzero(y == 0)
    normal = normal[np.argsort(t[normal], kind="stable")]
    if len(normal) < n_train + n_val:
        raise ValueError(f"need {n_train + n_val} normal flows, the file has {len(normal)}")
    train = normal[:n_train]
    val = normal[n_train:n_train + n_val]
    test = np.flatnonzero(t > t[val].max())
    if len(test) == 0:
        raise ValueError("no flow starts after the validation period")
    return train, val, test


def describe_v3(path):
    """Print a short check of an NF-v3 file (column count, rows, time range, attacks)."""
    cols = feature_columns(path)
    t, y, at = read_time_labels(path)
    print(f"file: {path}")
    print(f"model features: {len(cols)} (expected {N_FEATURES_V3})")
    print(f"flows: {len(y)} | normal: {int((y == 0).sum())} | attack: {int((y == 1).sum())}")
    print(f"time ({TIME_COL}): {pd.to_datetime(t.min(), unit='ms')} -> "
          f"{pd.to_datetime(t.max(), unit='ms')}")
    tr, va, te = time_split_normals(t, y)
    print(f"time split: train {len(tr)} | validation {len(va)} | test {len(te)} "
          f"({int((y[te] == 0).sum())} normal + {int((y[te] == 1).sum())} attack)")
    print("attack types in the test period:")
    names, counts = np.unique(at[te][y[te] == 1], return_counts=True)
    for name, c in zip(names, counts):
        print(f"  {name:<16} {c}")


def load_netflow(path, dedup_ignoring_ids=False, chunksize=DEFAULT_CHUNKSIZE):
    """NF-v2 only (weeks 3-4; not used by the v3 pipeline). Read an NF-v2 CSV in chunks, remove duplicate flows globally, and drop IP/port columns.

    Default: remove exact duplicates across the full file (IP/port included), then drop IP/port.
    dedup_ignoring_ids=True: drop IP/port first, then remove duplicates across the full file.

    Returns X (39 features), y (0 = normal, 1 = attack), attack_type (str).
    """
    reader = [pd.read_csv(path)] if chunksize is None else pd.read_csv(path, chunksize=chunksize)

    n_raw = 0
    seen_hashes = set()
    unique_chunks = []

    for chunk in reader:
        n_raw += len(chunk)
        if dedup_ignoring_ids:
            chunk = chunk.drop(columns=ID_COLS)

        chunk = chunk.drop_duplicates()
        row_hashes = pd.util.hash_pandas_object(chunk, index=False).to_numpy()

        keep_mask = []
        for h in row_hashes:
            h_int = int(h)
            if h_int in seen_hashes:
                keep_mask.append(False)
            else:
                seen_hashes.add(h_int)
                keep_mask.append(True)

        filtered = chunk.loc[keep_mask]
        if not filtered.empty:
            unique_chunks.append(filtered)

    if unique_chunks:
        df = pd.concat(unique_chunks, ignore_index=True).drop_duplicates()
    else:
        cols = pd.read_csv(path, nrows=0).columns.tolist()
        if dedup_ignoring_ids:
            cols = [c for c in cols if c not in ID_COLS]
        df = pd.DataFrame(columns=cols)

    if not dedup_ignoring_ids:
        df = df.drop(columns=ID_COLS)

    print(f"raw flows: {n_raw} | after duplicate removal: {len(df)}")
    y = df["Label"].astype(int).to_numpy()
    attack_type = df["Attack"].astype(str).reset_index(drop=True)
    X = df.drop(columns=["Label", "Attack"]).reset_index(drop=True)
    assert X.shape[1] == 39, f"expected 39 features, got {X.shape[1]}"
    return X, y, attack_type


if __name__ == "__main__":
    if "-v3" in sys.argv[1]:
        describe_v3(sys.argv[1])
        sys.exit(0)
    ignore_ids = "--ignore-ids" in sys.argv
    chunksize = DEFAULT_CHUNKSIZE
    if "--chunksize" in sys.argv:
        idx = sys.argv.index("--chunksize")
        chunksize = int(sys.argv[idx + 1])

    X, y, attack_type = load_netflow(
        sys.argv[1],
        dedup_ignoring_ids=ignore_ids,
        chunksize=chunksize,
    )
    print("flows:", len(X), "| features:", X.shape[1])
    print("normal:", int((y == 0).sum()), "| attack:", int((y == 1).sum()))
