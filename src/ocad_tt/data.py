"""Real data loading for NF-v2 NetFlow datasets (e.g. NF-UNSW-NB15-v2, NF-CSE-CIC-IDS2018-v2).

Run from the repository root:
    python -m src.ocad_tt.data data/NF-UNSW-NB15-v2.csv
    python -m src.ocad_tt.data data/NF-UNSW-NB15-v2.csv --ignore-ids
"""
import sys

import pandas as pd

ID_COLS = ["IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT"]
DEFAULT_CHUNKSIZE = 1_000_000


def load_netflow(path, dedup_ignoring_ids=False, chunksize=DEFAULT_CHUNKSIZE):
    """Read an NF-v2 CSV in chunks, remove duplicate flows globally, and drop IP/port columns.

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
