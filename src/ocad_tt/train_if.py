"""Train a one-class model on real NF-UNSW-NB15-v3 normal flows, split by TIME.

Steps
1. Read only the start time and the label of every flow (data.read_time_labels).
   Duplicate flows are kept (advisor, 17 Dec).
2. Time split (proposal: 200,000 train + 50,000 validation normals):
   normal flows sorted by start time -> first 200,000 = training, next 50,000 = validation;
   test = every flow (normal or attack) that starts after the validation period.
3. Read the features (47; no IP/port, no time columns) of these rows only (data.read_rows).
4. Fit the scaler and the model on the training normals only (the model never sees attacks).
5. Score validation and test flows (higher score = more anomalous) and save them to
   data/scores/ (not in Git) for the threshold methods.
6. Report the within-dataset ROC-AUC (success criterion in the proposal: >= 0.80),
   also per attack type.

Run from the repository root:
    python -m src.ocad_tt.train_if data/NF-UNSW-NB15-v3.csv
    python -m src.ocad_tt.train_if data/NF-UNSW-NB15-v3.csv --model autoencoder
"""
import argparse
import os
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from .data import read_rows, read_time_labels, time_split_normals
from .models import make_model


def split_normals(n_normal, train_frac, val_frac, seed):
    """NF-v2 only (weeks 3-4): random disjoint indices for train / validation / test normals."""
    idx = np.random.default_rng(seed).permutation(n_normal)
    n_train = int(n_normal * train_frac)
    n_val = int(n_normal * val_frac)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def auc_per_attack_type(test_y, test_scores, types):
    """AUC of every attack type against all test normals (lines of text)."""
    lines = []
    for t in sorted(set(types[test_y == 1])):
        m = (test_y == 0) | (types == t)
        lines.append(f"  {t:<16} n={int((types == t).sum()):>7}  "
                     f"AUC={roc_auc_score(test_y[m], test_scores[m]):.4f}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="path to NF-UNSW-NB15-v3.csv")
    ap.add_argument("--model", default="iforest", help="iforest (default) or autoencoder")
    ap.add_argument("--n-train", type=int, default=200_000)
    ap.add_argument("--n-val", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/scores")
    args = ap.parse_args()

    t0 = time.time()
    print(f"[1/4] reading time and labels: {args.csv}")
    t, y, attack_type = read_time_labels(args.csv)
    train_idx, val_idx, test_idx = time_split_normals(t, y, args.n_train, args.n_val)
    test_y = y[test_idx]
    print(f"      flows {len(y)} (duplicates kept) | train normals {len(train_idx)} | "
          f"val normals {len(val_idx)} | test {len(test_idx)} "
          f"({int((test_y == 0).sum())} normal + {int((test_y == 1).sum())} attack)")

    print("[2/4] reading features of these rows")
    X_train = read_rows(args.csv, train_idx)
    X_val = read_rows(args.csv, val_idx)
    X_test = read_rows(args.csv, test_idx)
    print(f"      features: {X_train.shape[1]}")

    print(f"[3/4] training {args.model} on the training normals")
    model = make_model(args.model, seed=args.seed).fit(X_train)
    val_scores = model.score(X_val)
    test_scores = model.score(X_test)

    print("[4/4] results")
    mean_normal = test_scores[test_y == 0].mean()
    mean_attack = test_scores[test_y == 1].mean()
    auc = roc_auc_score(test_y, test_scores)
    print(f"mean test score  normal: {mean_normal:.4f} | attack: {mean_attack:.4f}"
          f"  ({'OK, attacks higher' if mean_attack > mean_normal else 'CHECK: attacks not higher'})")
    print(f"within-dataset ROC-AUC: {auc:.4f}  (target >= 0.80)")
    types = attack_type[test_idx]
    lines = auc_per_attack_type(test_y, test_scores, types)
    print("AUC per attack type:")
    print("\n".join(lines))

    os.makedirs(args.out, exist_ok=True)
    name = f"unsw_{args.model}_time_seed{args.seed}"
    path = os.path.join(args.out, name + ".npz")
    np.savez_compressed(path, val_scores=val_scores, test_scores=test_scores,
                        test_y=test_y, test_attack_type=types)

    # short text summary of the run, to copy into the notebook / README / report
    summary = os.path.join(args.out, name + "_summary.txt")
    with open(summary, "w", encoding="utf-8") as f:
        f.write(f"data: {args.csv} | model: {args.model} | split: by time, duplicates kept | "
                f"seed: {args.seed}\n")
        f.write(f"flows: {len(y)} | train normals: {len(train_idx)} | val normals: {len(val_idx)} | "
                f"test normals: {int((test_y == 0).sum())} | test attacks: {int((test_y == 1).sum())}\n")
        f.write(f"train period: {t[train_idx].min():.0f} -> {t[train_idx].max():.0f} ms | "
                f"test period starts: {t[test_idx].min():.0f} ms\n")
        f.write(f"mean test score normal: {mean_normal:.4f} | attack: {mean_attack:.4f}\n")
        f.write(f"within-dataset ROC-AUC: {auc:.4f}\n")
        f.write("AUC per attack type:\n" + "\n".join(lines) + "\n")
    print(f"scores saved to {path}")
    print(f"summary saved to {summary} | total time {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
