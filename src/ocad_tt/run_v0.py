"""v0 scenario: move an alarm threshold from a SOURCE network to a TARGET network.

1. Train an Isolation Forest on normal flows of the source network (NF-UNSW-NB15-v2).
2. Source threshold = (1 - alpha) percentile of the normal validation scores (direct transfer).
3. Build a target sample (NF-CSE-CIC-IDS2018-v2) and split it into a calibration set and a
   test set that share no flow (scenarios.make_scenario).
4. Compute the other three thresholds on the target calibration set: alert budget and
   median + k(alpha) x MAD use no labels; the clean reference uses labels (comparison only).
5. Report, on the target test set, the FPR, the violation ratio (FPR / alpha), recall,
   precision and F1 of every method, plus the theoretical 95% FPR bound and the run time.

Run from the repository root:
    python -m src.ocad_tt.run_v0 --demo
    python -m src.ocad_tt.run_v0 --unsw data/NF-UNSW-NB15-v2.csv --target data/NF-CSE-CIC-IDS2018-v2.csv

Both datasets are read with load_netflow(..., dedup_ignoring_ids=True), the same rule as train_if.py
(duplicates removed after dropping IP/port), until the advisor confirms the split rule.
"""
import argparse
import time

import numpy as np

from .evaluate import f1, fpr, precision, recall, violation_ratio
from .models import IsolationForestModel
from .thresholds import alert_budget, clean_reference, percentile_threshold, robust_mad


def make_demo_data(seed=0, n_features=10, shift=0.6):
    """Two fake 'networks'. Target normal traffic is shifted, to mimic distribution shift."""
    rng = np.random.default_rng(seed)
    src_train = rng.normal(0.0, 1.0, (20000, n_features))
    src_val = rng.normal(0.0, 1.0, (5000, n_features))
    tgt_normal = rng.normal(shift, 1.2, (20000, n_features))
    return src_train, src_val, tgt_normal


def run_demo(args):
    src_train, src_val, tgt_normal = make_demo_data(args.seed)
    model = IsolationForestModel(seed=args.seed).fit(src_train)
    thr = percentile_threshold(model.score(src_val), args.alpha)

    src_fpr = fpr(model.score(src_val), thr)
    tgt_fpr = fpr(model.score(tgt_normal), thr)
    print(f"alpha                  : {args.alpha}")
    print(f"threshold (source)     : {thr:.4f}")
    print(f"FPR on source val     : {src_fpr:.4f}  (= alpha by construction)")
    print(f"FPR on target (as-is)  : {tgt_fpr:.4f}  (violation ratio {violation_ratio(tgt_fpr, args.alpha):.2f})")


MAX_ABS = 1e30  # Isolation Forest works in float32 (max about 3.4e38)


def _to_matrix(X_df, rows=None):
    """DataFrame -> float64 array (only the given rows).

    Missing/infinite values are set to 0. A few NF-CSE-CIC-IDS2018-v2 values are too large for
    float32; they are clipped to +-1e30. This does not change any score: such a value is above
    every split value of the trees either way.
    """
    part = X_df if rows is None else X_df.iloc[rows]
    X = part.to_numpy(dtype=np.float64)
    bad = ~np.isfinite(X)
    if bad.any():
        print(f"  note: {int(bad.sum())} missing/infinite values set to 0")
        X[bad] = 0.0
    big = np.abs(X) > MAX_ABS
    if big.any():
        print(f"  note: {int(big.sum())} values larger than 1e30 clipped (float32 limit)")
        np.clip(X, -MAX_ABS, MAX_ABS, out=X)
    return X


def _report(name, thr, scores, y, alpha):
    if thr is None:
        return f"{name:<17} {'not usable (MAD = 0)':>12}"
    pred = (scores > thr).astype(int)
    f = fpr(scores[y == 0], thr)
    line = f"{name:<17} {thr:>10.4f} {f:>8.4f} {violation_ratio(f, alpha):>9.2f} "
    if not (y == 1).any():  # attack rate 0: only the FPR can be evaluated
        return line + f"{'-':>7} {'-':>9} {'-':>6}"
    return line + f"{recall(y, pred):>7.3f} {precision(y, pred):>9.3f} {f1(y, pred):>6.3f}"


def run_real(args):
    # imported here so that --demo does not need pandas or the data files
    from ..theory_bound import fpr_upper_bound
    from .data import load_netflow
    from .scenarios import make_scenario
    from .train_if import split_normals

    t0 = time.time()
    a = args.alpha

    print(f"[1/4] source: {args.unsw}")
    Xs_df, ys, _ = load_netflow(args.unsw, dedup_ignoring_ids=True)
    src_cols = list(Xs_df.columns)
    Xs = _to_matrix(Xs_df)
    del Xs_df
    normal_idx = np.flatnonzero(ys == 0)
    tr, va, te = split_normals(len(normal_idx), args.train_frac, args.val_frac, args.seed)
    model = IsolationForestModel(seed=args.seed).fit(Xs[normal_idx[tr]])
    val_scores = model.score(Xs[normal_idx[va]])
    src_test_scores = model.score(Xs[normal_idx[te]])
    thr_direct = percentile_threshold(val_scores, a)
    src_fpr = fpr(src_test_scores, thr_direct)
    n_val = len(va)
    del Xs
    t_src = time.time() - t0
    print(f"      train normals {len(tr)} | validation normals {n_val} | test normals {len(te)} "
          f"| {t_src:.0f} s")

    print(f"[2/4] target: {args.target}")
    Xt_df, yt, _ = load_netflow(args.target, dedup_ignoring_ids=True)
    if list(Xt_df.columns) != src_cols:
        raise SystemExit("source and target feature columns differ; stop and check the files")
    sc = make_scenario(yt, n=args.n_target, attack_rate=args.attack_rate,
                       cal_frac=args.cal_frac, seed=args.seed)
    cal, test = sc["calibration"], sc["test"]
    assert np.intersect1d(cal, test).size == 0, "calibration and test share flows"
    cal_scores = model.score(_to_matrix(Xt_df, cal))
    test_scores = model.score(_to_matrix(Xt_df, test))
    cal_y, test_y = yt[cal], yt[test]
    del Xt_df
    print(f"      sample {sc['n']} flows (attack rate {sc['attack_rate']:.4f}) | "
          f"calibration {len(cal)} | test {len(test)} ({int((test_y == 0).sum())} normal + "
          f"{int((test_y == 1).sum())} attack)")

    print("[3/4] thresholds")
    try:
        thr_mad = robust_mad(cal_scores, a)
    except ValueError:
        thr_mad = None
    thresholds = [
        ("(a) direct", thr_direct),
        ("(b) alert budget", alert_budget(cal_scores, a)),
        ("(c) median+k*MAD", thr_mad),
        ("(d) clean ref.", clean_reference(cal_scores, cal_y, a)),
    ]

    print("[4/4] results on the target test set")
    ub = fpr_upper_bound(a, n_val)
    print(f"alpha {a} | source in-domain test FPR (direct threshold): {src_fpr:.4f} "
          f"(violation ratio {violation_ratio(src_fpr, a):.2f})")
    print(f"theoretical 95% FPR bound for n = {n_val} validation normals: {ub:.5f} "
          f"({ub / a:.2f} x alpha; valid only without distribution shift)")
    print(f"{'method':<17} {'threshold':>10} {'FPR':>8} {'FPR/alpha':>9} {'recall':>7} "
          f"{'precision':>9} {'F1':>6}")
    for name, thr in thresholds:
        print(_report(name, thr, test_scores, test_y, a))
    print("(b) and (c) use no labels; (d) uses target labels and is only a reference.")
    print(f"total run time: {time.time() - t0:.1f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--demo", action="store_true", help="use synthetic data")
    ap.add_argument("--unsw", help="source CSV, e.g. data/NF-UNSW-NB15-v2.csv")
    ap.add_argument("--target", help="target CSV, e.g. data/NF-CSE-CIC-IDS2018-v2.csv")
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-frac", type=float, default=0.60)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--n-target", type=int, default=200_000, help="target sample size")
    ap.add_argument("--attack-rate", type=float, default=0.01,
                    help="attack share of the target sample (0 = normal flows only)")
    ap.add_argument("--cal-frac", type=float, default=0.5,
                    help="share of the target sample used for calibration")
    args = ap.parse_args()

    if args.demo:
        run_demo(args)
    elif args.unsw and args.target:
        run_real(args)
    else:
        raise SystemExit("Use --demo, or give both --unsw and --target.")


if __name__ == "__main__":
    main()
