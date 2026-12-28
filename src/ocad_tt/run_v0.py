"""v0 scenario: move an alarm threshold from a SOURCE network to a TARGET network.

Data: NetFlow v3 files. Duplicate flows are kept and every split is by TIME (advisor, 17 Dec).
1. Source (NF-UNSW-NB15-v3): normal flows sorted by start time -> first 200,000 train the model
   (Isolation Forest or autoencoder), the next 50,000 are validation; later flows are the
   in-domain test set.
2. Source threshold = (1 - alpha) percentile of the normal validation scores (direct transfer).
3. Target (NF-CSE-CIC-IDS2018-v3): time-ordered scenario (scenarios.time_scenario) ->
   the calibration flows are EARLY, the test flows are LATE; attacks are added at a fixed rate.
4. Compute the other three thresholds on the target calibration set: alert budget and
   median + k(alpha) x MAD use no labels; the clean reference uses labels (comparison only).
5. Report, on the target test set, the FPR, the violation ratio (FPR / alpha), recall,
   precision and F1 of every method, plus the theoretical 95% FPR bound and the run time.

Large files are read in two passes (first time + label, then only the needed rows), so the
20-million-flow CIC file never has to fit in memory.

Run from the repository root:
    python -m src.ocad_tt.run_v0 --demo
    python -m src.ocad_tt.run_v0 --unsw data/NF-UNSW-NB15-v3.csv --target data/NF-CSE-CIC-IDS2018-v3.csv
    python -m src.ocad_tt.run_v0 --unsw ... --target ... --model autoencoder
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


def _report(name, thr, scores, y, alpha):
    if thr is None:
        return f"{name:<17} {'not usable (MAD = 0)':>12}"
    pred = (scores > thr).astype(int)
    f = fpr(scores[y == 0], thr)
    line = f"{name:<17} {thr:>10.4f} {f:>8.4f} {violation_ratio(f, alpha):>9.2f} "
    if not (y == 1).any():  # attack rate 0: only the FPR can be evaluated
        return line + f"{'-':>7} {'-':>9} {'-':>6}"
    return line + f"{recall(y, pred):>7.3f} {precision(y, pred):>9.3f} {f1(y, pred):>6.3f}"


def _date(ms):
    import pandas as pd
    return str(pd.to_datetime(ms, unit="ms"))[:16]


def run_real(args):
    # imported here so that --demo does not need pandas or the data files
    from ..theory_bound import fpr_upper_bound
    from .data import feature_columns, read_rows, read_time_labels, time_split_normals
    from .models import make_model
    from .scenarios import time_scenario

    t0 = time.time()
    a = args.alpha

    cols = feature_columns(args.unsw)
    if [c.strip() for c in feature_columns(args.target)] != [c.strip() for c in cols]:
        raise SystemExit("source and target feature columns differ; stop and check the files")

    print(f"[1/4] source: {args.unsw}")
    ts, ys, _ = read_time_labels(args.unsw, with_attack_type=False)
    tr, va, te = time_split_normals(ts, ys, args.n_train, args.n_val)
    te = te[ys[te] == 0]                       # in-domain test: later NORMAL flows
    model = make_model(args.model, seed=args.seed).fit(read_rows(args.unsw, tr, cols))
    val_scores = model.score(read_rows(args.unsw, va, cols))
    src_test_scores = model.score(read_rows(args.unsw, te, cols))
    thr_direct = percentile_threshold(val_scores, a)
    src_fpr = fpr(src_test_scores, thr_direct)
    n_val = len(va)
    print(f"      model {args.model} | {len(ys)} flows (duplicates kept) | train normals {len(tr)} "
          f"({_date(ts[tr].min())} -> {_date(ts[tr].max())}) | validation normals {n_val} | "
          f"later test normals {len(te)} | {time.time() - t0:.0f} s")

    print(f"[2/4] target: {args.target}")
    tt, yt, _ = read_time_labels(args.target, with_attack_type=False)
    sc = time_scenario(yt, tt, n=args.n_target, attack_rate=args.attack_rate,
                       cal_frac=args.cal_frac, seed=args.seed)
    cal, test = sc["calibration"], sc["test"]
    assert tt[cal].max() < tt[test].min(), "calibration flows must be earlier than test flows"
    X = read_rows(args.target, np.concatenate([cal, test]), cols)
    cal_scores, test_scores = model.score(X[:len(cal)]), model.score(X[len(cal):])
    cal_y, test_y = yt[cal], yt[test]
    del X
    print(f"      {len(yt)} flows (duplicates kept) | sample {sc['n']} flows")
    print(f"      calibration {len(cal)} (EARLY: {_date(sc['cal_period'][0])} -> "
          f"{_date(sc['cal_period'][1])}, attack rate {sc['cal_attack_rate']:.4f})")
    print(f"      test {len(test)} (LATE: {_date(sc['test_period'][0])} -> "
          f"{_date(sc['test_period'][1])}, {int((test_y == 0).sum())} normal + "
          f"{int((test_y == 1).sum())} attack) | {time.time() - t0:.0f} s")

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
    ap.add_argument("--unsw", help="source CSV, e.g. data/NF-UNSW-NB15-v3.csv")
    ap.add_argument("--target", help="target CSV, e.g. data/NF-CSE-CIC-IDS2018-v3.csv")
    ap.add_argument("--model", default="iforest", help="iforest (default) or autoencoder")
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=200_000, help="source training normals")
    ap.add_argument("--n-val", type=int, default=50_000, help="source validation normals")
    ap.add_argument("--n-target", type=int, default=200_000, help="target sample size")
    ap.add_argument("--attack-rate", type=float, default=0.01,
                    help="attack share of the target calibration and test sets (0 = normal flows only)")
    ap.add_argument("--cal-frac", type=float, default=0.5,
                    help="share of the target sample used for calibration (the early part)")
    args = ap.parse_args()

    if args.demo:
        run_demo(args)
    elif args.unsw and args.target:
        run_real(args)
    else:
        raise SystemExit("Use --demo, or give both --unsw and --target.")


if __name__ == "__main__":
    main()
