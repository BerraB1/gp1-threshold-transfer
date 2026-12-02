"""v0 scenario (demo mode with synthetic data).

1. Train an Isolation Forest on normal flows of the SOURCE network.
2. Source threshold = (1 - alpha) percentile of normal validation scores.
3. Apply it unchanged to the TARGET network.
4. Report FPR and violation ratio (FPR / alpha).

Run from the repository root:  python -m src.ocad_tt.run_v0 --demo
The real NF-UNSW-NB15-v2 / NF-CSE-CIC-IDS2018-v2 loading is added next (see data/README).
"""
import argparse

import numpy as np

from .evaluate import fpr, violation_ratio
from .models import IsolationForestModel
from .thresholds import percentile_threshold


def make_demo_data(seed=0, n_features=10, shift=0.6):
    """Two fake 'networks'. Target normal traffic is shifted, to mimic distribution shift."""
    rng = np.random.default_rng(seed)
    src_train = rng.normal(0.0, 1.0, (20000, n_features))
    src_val = rng.normal(0.0, 1.0, (5000, n_features))
    tgt_normal = rng.normal(shift, 1.2, (20000, n_features))
    return src_train, src_val, tgt_normal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="use synthetic data")
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not args.demo:
        raise SystemExit("Real datasets are not wired in yet. Use --demo for now.")

    src_train, src_val, tgt_normal = make_demo_data(args.seed)
    model = IsolationForestModel(seed=args.seed).fit(src_train)
    thr = percentile_threshold(model.score(src_val), args.alpha)

    src_fpr = fpr(model.score(src_val), thr)
    tgt_fpr = fpr(model.score(tgt_normal), thr)
    print(f"alpha                  : {args.alpha}")
    print(f"threshold (source)     : {thr:.4f}")
    print(f"FPR on source val     : {src_fpr:.4f}  (= alpha by construction)")
    print(f"FPR on target (as-is)  : {tgt_fpr:.4f}  (violation ratio {violation_ratio(tgt_fpr, args.alpha):.2f})")


if __name__ == "__main__":
    main()
