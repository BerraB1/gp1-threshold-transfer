"""Week 3: check whether NF-CSE-CIC-IDS2018-v2 can be read on this computer.

Reads the CSV in chunks (never the whole file at once) and prints the file size,
the columns, the number of flows, normal/attack counts and attack types, and an
estimate of how much memory a full pandas load would need.

Run from the repository root:
    python -m src.ocad_tt.check_cic data/NF-CSE-CIC-IDS2018-v2.csv
"""
import os
import sys
import time
from collections import Counter

import pandas as pd

from .data import ID_COLS


def main():
    path = sys.argv[1]
    chunksize = 1_000_000
    t0 = time.time()
    print(f"file: {path}")
    print(f"size on disk: {os.path.getsize(path) / 1e9:.2f} GB")

    n_rows, labels, attacks, mem_per_row, cols = 0, Counter(), Counter(), None, None
    for i, chunk in enumerate(pd.read_csv(path, chunksize=chunksize)):
        if cols is None:
            cols = list(chunk.columns)
            mem_per_row = chunk.memory_usage(deep=True).sum() / len(chunk)
        n_rows += len(chunk)
        labels.update(chunk["Label"].astype(int).value_counts().to_dict())
        attacks.update(chunk["Attack"].astype(str).value_counts().to_dict())
        print(f"  chunk {i + 1}: {n_rows:,} rows read", end="\r")
    print()

    n_feat = len([c for c in cols if c not in ID_COLS + ["Label", "Attack"]])
    print(f"columns: {len(cols)} | features after dropping IP/port, Label, Attack: {n_feat}")
    print(f"flows: {n_rows:,} | normal: {labels[0]:,} | attack: {labels[1]:,} "
          f"({100 * labels[1] / n_rows:.1f}%)")
    print("attack types:")
    for name, c in attacks.most_common():
        print(f"  {name:<28} {c:,}")
    print(f"estimated memory for a full pandas load: {mem_per_row * n_rows / 1e9:.1f} GB")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
