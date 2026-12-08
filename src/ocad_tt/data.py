"""Real data loading for NF-v2 NetFlow datasets (e.g. NF-UNSW-NB15-v2).

Run from the repository root:
    python -m src.ocad_tt.data data/NF-UNSW-NB15-v2.csv
    python -m src.ocad_tt.data data/NF-UNSW-NB15-v2.csv --ignore-ids
"""
import sys

import pandas as pd

ID_COLS = ["IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT"]


def load_netflow(path, dedup_ignoring_ids=False):
    """Read an NF-v2 CSV, remove duplicate flows and drop the IP/port columns.

    Default: remove exact duplicates (IP/port included), then drop IP/port.
    dedup_ignoring_ids=True: drop IP/port first, then remove duplicates.

    Returns X (39 features), y (0 = normal, 1 = attack), attack_type (str).
    """
    df = pd.read_csv(path)
    n_raw = len(df)
    if not dedup_ignoring_ids:
        df = df.drop_duplicates()
    df = df.drop(columns=ID_COLS)
    if dedup_ignoring_ids:
        df = df.drop_duplicates()
    print(f"raw flows: {n_raw} | after duplicate removal: {len(df)}")
    y = df["Label"].astype(int).to_numpy()
    attack_type = df["Attack"].astype(str).reset_index(drop=True)
    X = df.drop(columns=["Label", "Attack"]).reset_index(drop=True)
    assert X.shape[1] == 39, f"expected 39 features, got {X.shape[1]}"
    return X, y, attack_type


if __name__ == "__main__":
    X, y, attack_type = load_netflow(sys.argv[1], dedup_ignoring_ids="--ignore-ids" in sys.argv)
    print("flows:", len(X), "| features:", X.shape[1])
    print("normal:", int((y == 0).sum()), "| attack:", int((y == 1).sum()))