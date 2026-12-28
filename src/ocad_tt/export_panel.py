"""Prepare real NF-v3 data for the panel (UNSW -> CIC, split by time, duplicates kept).

    python -m src.ocad_tt.export_panel data/NF-UNSW-NB15-v3.csv data/NF-CSE-CIC-IDS2018-v3.csv

Writes data/panel_data.npz (ignored by Git).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ID_COLS

TIME = "FLOW_START_MILLISECONDS"
NOT_FEATURES = set(list(ID_COLS) + [TIME, "FLOW_END_MILLISECONDS", "Label", "Attack"])
CHUNK = 500_000


def feature_cols(path):
    """Return ordered feature column names excluding identifiers, timestamps, and labels."""
    return [c for c in pd.read_csv(path, nrows=0).columns if c not in NOT_FEATURES]


def times_and_labels(path):
    """Read timestamp and label columns in chunks to limit peak memory usage."""
    ts, ys = [], []
    for chunk in pd.read_csv(path, usecols=[TIME, "Label"], chunksize=CHUNK):
        ts.append(pd.to_numeric(chunk[TIME], errors="coerce").to_numpy(np.float64))
        ys.append(pd.to_numeric(chunk["Label"], errors="coerce").to_numpy(np.float64))
    if not ts:
        raise SystemExit(f"No rows found in {path}.")
    return np.concatenate(ts), np.concatenate(ys)


def read_rows(path, cols, groups):
    """Read the file in chunks and keep only the wanted rows of each group (in group order)."""
    out = {k: np.empty((len(v), len(cols)), np.float32) for k, v in groups.items()}
    start = 0
    for chunk in pd.read_csv(path, usecols=cols, chunksize=CHUNK):
        X = np.nan_to_num(
            chunk[cols].to_numpy(np.float64), nan=0.0, posinf=0.0, neginf=0.0
        ).clip(-1e30, 1e30)
        for k, idx in groups.items():
            here = (idx >= start) & (idx < start + len(X))
            if np.any(here):
                out[k][here] = X[idx[here] - start]
        start += len(X)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("target")
    ap.add_argument("--train-n", type=int, default=200_000)
    ap.add_argument("--val-n", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/panel_data.npz")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    # Check schema alignment before scanning large CSV files
    cols = feature_cols(args.source)
    tcols = feature_cols(args.target)
    if cols != tcols:
        raise SystemExit(
            f"Source and target feature columns differ ({len(cols)} vs {len(tcols)})."
        )

    t, y = times_and_labels(args.source)
    valid_src = np.isfinite(t) & np.isfinite(y)
    skipped_src = int((~valid_src).sum())
    if skipped_src:
        print(f"Warning: skipping {skipped_src} source rows with missing/invalid timestamp or label.")
    normal = np.flatnonzero(valid_src & (y == 0))
    normal = normal[np.argsort(t[normal], kind="stable")]
    need = args.train_n + args.val_n
    if len(normal) < need:
        raise SystemExit(f"Need {need} normal source flows, found {len(normal)}.")
    src = read_rows(
        args.source,
        cols,
        {"train": normal[:args.train_n], "val": normal[args.train_n:need]},
    )

    t, y = times_and_labels(args.target)
    valid_tgt = np.isfinite(t) & np.isfinite(y)
    skipped_tgt = int((~valid_tgt).sum())
    if skipped_tgt:
        print(f"Warning: skipping {skipped_tgt} target rows with missing/invalid timestamp or label.")
    if not np.any(valid_tgt):
        raise SystemExit("No valid timestamps/labels found in target file.")

    med = np.median(t[valid_tgt])
    early = valid_tgt & (t < med)
    late = valid_tgt & (t >= med)

    groups = {}
    targets = (
        ("cal_normal", early & (y == 0), 100_000),
        ("cal_attack", early & (y == 1), 10_000),
        ("test_normal", late & (y == 0), 10_000),
        ("test_attack", late & (y == 1), 1_000),
    )
    for name, mask, size in targets:
        pool = np.flatnonzero(mask)
        if len(pool) == 0:
            raise SystemExit(f"Target pool '{name}' is empty after chronological split.")
        groups[name] = rng.permutation(pool)[:size]
        note = " (fewer than requested)" if len(groups[name]) < size else ""
        print(f"{name}: {len(groups[name])} flows (wanted {size}){note}")

    tgt = read_rows(args.target, cols, groups)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, features=np.array(cols), **src, **tgt)
    print(f"{len(cols)} features. Saved {out_path}")


if __name__ == "__main__":
    main()