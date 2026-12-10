"""Week 3: train Isolation Forest on real NF-UNSW-NB15-v2 normal flows.

Steps
1. Load the CSV with Berra's loader (39 features, IP/port removed).
2. Split NORMAL flows into train / validation / test; all attack flows go to test.
3. Fit the scaler and Isolation Forest on the training normals only
   (no contamination setting: the model never sees attacks).
4. Score validation and test flows (higher score = more anomalous) and save them
   to data/scores/ for next week's threshold methods.
5. Report the within-dataset ROC-AUC (success criterion in the proposal: >= 0.80).

Run from the repository root:
    python -m src.ocad_tt.train_if data/NF-UNSW-NB15-v2.csv
    python -m src.ocad_tt.train_if data/NF-UNSW-NB15-v2.csv --keep-id-duplicates

Default: duplicates are removed AFTER dropping IP/port (load_netflow(..., dedup_ignoring_ids=True)),
so no identical feature vector can appear in both train and test. --keep-id-duplicates uses the
loader's default instead (exact duplicates only); then about 90% of flows share a feature vector
with another flow and the test AUC can be optimistic. See data/README.md.
"""
import argparse
import os
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from .data import load_netflow
from .models import IsolationForestModel


def split_normals(n_normal, train_frac, val_frac, seed):
    """Random disjoint indices for train / validation / test normals."""
    idx = np.random.default_rng(seed).permutation(n_normal)
    n_train = int(n_normal * train_frac)
    n_val = int(n_normal * val_frac)
    return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="path to NF-UNSW-NB15-v2.csv")
    ap.add_argument("--keep-id-duplicates", action="store_true",
                    help="remove exact duplicates only (IP/port included)")
    ap.add_argument("--train-frac", type=float, default=0.60)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/scores")
    args = ap.parse_args()

    t0 = time.time()
    X, y, attack_type = load_netflow(args.csv, dedup_ignoring_ids=not args.keep_id_duplicates)
    X = X.to_numpy(dtype=np.float64)
    bad = ~np.isfinite(X)
    if bad.any():
        print(f"WARNING: {int(bad.sum())} missing/infinite values set to 0 "
              f"(rows affected: {int(bad.any(axis=1).sum())})")
        X[bad] = 0.0

    normal_idx = np.flatnonzero(y == 0)
    attack_idx = np.flatnonzero(y == 1)
    tr, va, te = split_normals(len(normal_idx), args.train_frac, args.val_frac, args.seed)
    train_idx, val_idx = normal_idx[tr], normal_idx[va]
    test_idx = np.concatenate([normal_idx[te], attack_idx])

    print(f"train normals: {len(train_idx)} | val normals: {len(val_idx)} | "
          f"test: {len(test_idx)} ({len(te)} normal + {len(attack_idx)} attack)")

    model = IsolationForestModel(seed=args.seed).fit(X[train_idx])
    val_scores = model.score(X[val_idx])
    test_scores = model.score(X[test_idx])
    test_y = y[test_idx]

    # score direction check: attacks should get higher scores than normals on average
    mean_normal = test_scores[test_y == 0].mean()
    mean_attack = test_scores[test_y == 1].mean()
    auc = roc_auc_score(test_y, test_scores)
    print(f"mean test score  normal: {mean_normal:.4f} | attack: {mean_attack:.4f}"
          f"  ({'OK, attacks higher' if mean_attack > mean_normal else 'CHECK: attacks not higher'})")
    print(f"within-dataset ROC-AUC: {auc:.4f}  (target >= 0.80)")

    # AUC per attack type: each attack type vs. all test normals
    types = attack_type.to_numpy()[test_idx]
    lines = []
    for t in sorted(set(types[test_y == 1])):
        m = (test_y == 0) | (types == t)
        lines.append(f"  {t:<16} n={int((types == t).sum()):>6}  "
                     f"AUC={roc_auc_score(test_y[m], test_scores[m]):.4f}")
    print("AUC per attack type:")
    print("\n".join(lines))

    os.makedirs(args.out, exist_ok=True)
    tag = "keepids" if args.keep_id_duplicates else "dedup"
    path = os.path.join(args.out, f"unsw_if_{tag}_seed{args.seed}.npz")
    np.savez_compressed(path, val_scores=val_scores, test_scores=test_scores,
                        test_y=test_y, test_attack_type=types)

    # short text summary of the run, to copy into the notebook / README / report
    summary = os.path.join(args.out, f"unsw_if_{tag}_seed{args.seed}_summary.txt")
    with open(summary, "w", encoding="utf-8") as f:
        f.write(f"data: {args.csv} | duplicate handling: {tag} | seed: {args.seed}\n")
        f.write(f"train normals: {len(train_idx)} | val normals: {len(val_idx)} | "
                f"test normals: {len(te)} | test attacks: {len(attack_idx)}\n")
        f.write(f"mean test score normal: {mean_normal:.4f} | attack: {mean_attack:.4f}\n")
        f.write(f"within-dataset ROC-AUC: {auc:.4f}\n")
        f.write("AUC per attack type:\n" + "\n".join(lines) + "\n")
    print(f"scores saved to {path}")
    print(f"summary saved to {summary} | total time {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
