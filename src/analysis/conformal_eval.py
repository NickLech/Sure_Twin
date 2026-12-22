"""
Compares six ways to turn the forecast into an upper bound (no margin, Gaussian ensemble, conformal global / by
predicted-level decile / divided by the spread, both), calibrated on val and evaluated on test, to justify "conformal
by level". It also provides load_split(), load_cal_ev(), conf_q() and N_BINS to the other scripts.

Results (printed and saved in --out_dir, default results/figures/conformal, next to the conformal figures):
  conformal_eval_h<min>.csv          coverage, margin and worst/best coverage over level deciles, 4-hour blocks and
                                     days, per method and target (90 / 95 / 99 %)
  conformal_eval_deciles_h<min>.csv  per predicted-level decile: level range, Spearman(spread, |error|), coverage and
                                     margin of the global and by-level margins at 90 %
  conformal_eval_days_h<min>.csv     per test day (and calibration / evaluation totals): MAE, WAPE, mean activity,
                                     normalised MAE of BasicTS, coverage of the by-level margin at 95 %
RESULTS_ANALYSIS.md sections 3-4.

Run: python src/analysis/conformal_eval.py --horizon 1 \
         --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
     (--horizon is 1-based: 1 = 10 min; without --cal_data the first --cal_frac of the test calibrates)
"""
import argparse
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from analyse_result import (
    STEP_H,
    STEPS_PER_DAY,
    WEEKDAYS,
    cross_check_with_basicts,
    find_run_dirs,
    fix_misplaced_last_batch,
    kept_columns,
    load_results,
    load_series,
    save_csv,
)

EPS_LIST = [0.10, 0.05, 0.01]   # target violation rate
N_BINS = 10                     # predicted-level deciles
TOD_GROUPS = 6                  # 6 groups of 4 hours (real clock time)
SPREAD_FLOOR = 1e-3             # avoids dividing by ~0 spread (original units)
MIN_DAY_WINDOWS = 36            # days with fewer windows (partial days) are ignored in day min/max
DAY_TABLE_EPS = 0.05            # eps used for the per-day table


def add_common_args(ap):
    """Options of every script that loads a calibration and an evaluation split (see load_cal_ev)."""
    ap.add_argument("--ckpts", default="checkpoints/STID_MILAN/seed*/*", help="runs of the EVALUATION split (test)")
    ap.add_argument("--data", default="datasets/MILAN", help="dataset of the EVALUATION split (test)")
    ap.add_argument("--cal_ckpts", default=None, help="runs of the CALIBRATION split (e.g. val view)")
    ap.add_argument("--cal_data", default=None, help="dataset view of the calibration split")
    ap.add_argument("--input_len", type=int, default=144)
    ap.add_argument("--output_len", type=int, default=12)
    ap.add_argument("--horizon", type=int, default=1, help="1..output_len (x10 min ahead; 1 = first step = 10 min)")
    ap.add_argument("--cal_frac", type=float, default=0.5, help="only used without --cal_data")
    ap.add_argument("--exclude", type=int, nargs="*", default=[])
    ap.add_argument("--csv", default="milan_raw.csv")
    return ap


def parse_args():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--out_dir", default="results/figures/conformal", help="folder of the CSV tables")
    return ap.parse_args()


def conf_q(scores, eps):
    """Finite-sample conformal quantile: the ceil((n+1)(1-eps))-th smallest score.
    In:  scores = calibration errors (truth - pred), eps = allowed violation rate (0.10 -> 90% coverage).
    Out: one number, the margin: the error exceeded in at most eps of the cases."""
    scores = np.asarray(scores).ravel()
    n = scores.size
    # position of the margin in the sorted errors: (n+1)(1-eps) instead of n(1-eps); the +1 (finite-sample correction)
    # makes the coverage at least 1 - eps. With few errors it can exceed n, so it is capped at the largest error.
    idx = min(n - 1, math.ceil((n + 1) * (1 - eps)) - 1)
    # np.partition puts the idx-th smallest value at position idx without sorting the whole array (faster)
    return np.partition(scores, idx)[idx]


def level_bound(cal, ev, eps):
    """Conformal-by-level bound on ev: prediction + margin of its predicted-level decile, calibrated on cal at 1 - eps.
    In:  cal = validation split (calibration), ev = test split, eps.
    Out: the upper bound on the test, array [windows, cells]."""
    # 9 edges that split the validation forecasts into 10 groups of equal size (deciles of the PREDICTED level,
    # known at decision time)
    edges = np.quantile(cal["pred"], np.linspace(0, 1, N_BINS + 1)[1:-1])
    # group (0..9) of every forecast; test forecasts use the edges of the validation
    lb_c = np.searchsorted(edges, cal["pred"], side="right")
    lb_e = np.searchsorted(edges, ev["pred"], side="right")
    # validation errors: positive = the model predicted too little
    res_c = cal["truth"] - cal["pred"]
    # one margin per group: conformal quantile of the errors of that group only
    qb = np.array([conf_q(res_c[lb_c == b], eps) for b in range(N_BINS)])
    # every test forecast gets the margin of its own group
    return ev["pred"] + qb[lb_e]


def time_axis(ev, start=0, length=None):
    """Time axis of per-window plots from step `start` for `length` steps (None or 0 = to the end).
    Returns x (hours), tod0 / dow0 for clock_axis, and place(v): per-window values on x, NaN where a window is missing."""
    u = ev["day"] * STEPS_PER_DAY + ev["slot"]
    idx = u - u.min()
    n = int(idx.max()) + 1
    if start >= n:
        raise ValueError(f"--start must be < {n}")
    end = n if not length else min(start + length, n)
    slot0 = int(ev["slot"][0]) + start
    x = np.arange(start, end) * STEP_H

    def place(v):
        full = np.full(n, np.nan)
        full[idx] = v
        return full[start:end]

    return x, slot0 * STEP_H % 24, int(ev["dow"][0]) + slot0 // STEPS_PER_DAY, place


def spearman(a, b):
    """Spearman rank correlation (ties are ranked arbitrarily)."""
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


def load_split(data_dir, ckpts, args, tag):
    """One split at one horizon, in a.u.: pred (ensemble mean), spread (ensemble std), truth, last, seasonal
    [windows, cells], plus slot / day / dow of the forecast target of each window."""
    IN, OUT, H = args.input_len, args.output_len, args.horizon - 1   # H = 0-based index
    if not 1 <= args.horizon <= OUT:
        raise ValueError(f"--horizon must be in 1..{OUT}")
    data = Path(data_dir)
    train = load_series(data / "train_data.npy")
    test = load_series(data / "test_data.npy")
    test_ts = np.load(data / "test_timestamps.npy")
    mean, std = train.mean(0), train.std(0) + 1e-8      # per-node z-score
    N = test.shape[1]
    S_all = test.shape[0] - IN - OUT + 1

    win = sliding_window_view(test, IN + OUT, axis=0)    # [S, N, IN+OUT]
    true = win[:, :, IN:].transpose(0, 2, 1)             # [S, OUT, N]

    run_dirs = find_run_dirs(ckpts)
    print(f"\n[{tag}] {len(run_dirs)} run(s) from {ckpts}")
    shape = (S_all, OUT, N)
    targets = load_results(Path(run_dirs[0]) / "test_results" / "targets.npy", shape, mean, std)
    preds = np.stack([load_results(Path(d) / "test_results" / "prediction.npy", shape, mean, std)
                      for d in run_dirs])                # [M, S, OUT, N]
    targets, preds, true, keep = fix_misplaced_last_batch(targets, preds, true)
    print(f"[{tag}] windows evaluated: {true.shape[0]} of {S_all}; "
          f"max |targets - raw| = {np.abs(targets - true).max():.4g}")
    basicts = cross_check_with_basicts(run_dirs, preds, true, std)

    cols = kept_columns(args, N)
    P = preds[:, :, H, :][..., cols].astype(np.float64)  # [M, S, cells]
    n_m = P.shape[0]
    out = {
        "pred": P.mean(0),
        "spread": P.std(0),
        "truth": true[:, H][:, cols].astype(np.float64),
        "members": n_m,
        "mae_norm": float(np.mean([b["mae_norm"] for b in basicts])),   # all horizons, mean over seeds
    }
    del preds, P

    t = np.flatnonzero(keep) + IN + H                    # row of the series forecast by each kept window
    out["last"] = test[t - H - 1][:, cols].astype(np.float64)               # last observed value
    out["seasonal"] = test[t - STEPS_PER_DAY][:, cols].astype(np.float64)   # same slot, 24 h earlier
    off = int(round(test_ts[0, 0] * STEPS_PER_DAY))      # clock slot of the first test row
    out["slot"] = (t + off) % STEPS_PER_DAY
    out["day"] = (t + off) // STEPS_PER_DAY
    out["dow"] = np.round(test_ts[t, 1] * 7).astype(int) % 7
    return out


def subset(d, sl):
    """Slice every per-window array of a split dict (non-array entries are kept)."""
    return {k: (v[sl] if isinstance(v, np.ndarray) else v) for k, v in d.items()}


def load_cal_ev(args):
    """(calibration, evaluation) splits: the val split (--cal_data) and the whole test, or, without --cal_data,
    the first --cal_frac of the test and the rest."""
    ev = load_split(args.data, args.ckpts, args, "evaluation")
    if args.cal_data:
        if not args.cal_ckpts:
            raise SystemExit("--cal_data needs --cal_ckpts")
        cal = load_split(args.cal_data, args.cal_ckpts, args, "calibration")
        if cal["members"] != ev["members"]:
            raise SystemExit(f"different number of members: calibration {cal['members']} vs evaluation {ev['members']}")
    else:
        cut = int(ev["pred"].shape[0] * args.cal_frac)
        cal, ev = subset(ev, slice(0, cut)), subset(ev, slice(cut, ev["pred"].shape[0]))
        print(f"FALLBACK: calibration = first {args.cal_frac:.0%} of test, evaluation = the rest")
    return cal, ev


def main():
    args = parse_args()
    cal, ev = load_cal_ev(args)
    mode = "calibration = val split" if args.cal_data else f"calibration = first {args.cal_frac:.0%} of test"
    print(f"\n{ev['members']} members | horizon {args.horizon * 10} min | ORIGINAL scale [a.u.] | {mode}")
    print(f"calibration windows: {cal['pred'].shape[0]} | evaluation windows: {ev['pred'].shape[0]}")

    # predicted-level deciles, defined on the calibration set
    edges = np.quantile(cal["pred"], np.linspace(0, 1, N_BINS + 1)[1:-1])
    lb_c = np.searchsorted(edges, cal["pred"], side="right")
    lb_e = np.searchsorted(edges, ev["pred"], side="right")
    res_c = cal["truth"] - cal["pred"]                   # positive = underestimation
    res_e = ev["truth"] - ev["pred"]

    print("\n== SPREAD vs |ERROR| WITHIN each predicted-level decile (evaluation set) ==")
    rng = np.random.default_rng(0)
    within = []
    for b in range(N_BINS):
        m = lb_e == b
        sp, ae = ev["spread"][m], np.abs(res_e)[m]
        idx = rng.choice(sp.size, size=min(100_000, sp.size), replace=False)
        within.append(spearman(sp[idx], ae[idx]))
    print("  per decile:", " ".join(f"{w:.2f}" for w in within))
    tag = f"h{args.horizon * 10}"
    print(f"  mean within-level Spearman = {np.mean(within):.2f}")
    print("  near 0 -> spread adds nothing beyond the level;  clearly > 0 -> spread is useful")

    def build(eps):
        """Every upper-bound method, calibrated on cal and applied to ev."""
        out = {"point (no margin)": ev["pred"]}
        z = NormalDist().inv_cdf(1 - eps)
        out["gaussian ensemble (uncalibrated)"] = ev["pred"] + z * ev["spread"]
        out["conformal global"] = ev["pred"] + conf_q(res_c, eps)
        qb = np.array([conf_q(res_c[lb_c == b], eps) for b in range(N_BINS)])
        out["conformal by level"] = ev["pred"] + qb[lb_e]
        sp_c, sp_e = cal["spread"] + SPREAD_FLOOR, ev["spread"] + SPREAD_FLOOR
        score = res_c / sp_c                             # residual in units of ensemble spread
        out["conformal / spread"] = ev["pred"] + conf_q(score, eps) * sp_e
        qnb = np.array([conf_q(score[lb_c == b], eps) for b in range(N_BINS)])
        out["conformal by level / spread"] = ev["pred"] + qnb[lb_e] * sp_e
        return out

    tod_e = ev["slot"] // (STEPS_PER_DAY // TOD_GROUPS)
    days_e = np.unique(ev["day"])
    mean_true = ev["truth"].mean()

    def group_cov(ok, labels, values):
        """Lowest and highest coverage over the groups (empty groups are skipped)."""
        covs = [ok[labels == g].mean() for g in values if (labels == g).any()]
        return (min(covs), max(covs)) if covs else (np.nan, np.nan)

    def evaluate(up):
        ok = ev["truth"] <= up
        width = (up - ev["pred"]).mean()
        lo_l, hi_l = group_cov(ok, lb_e, range(N_BINS))
        lo_t, hi_t = group_cov(ok, np.broadcast_to(tod_e[:, None], ok.shape), range(TOD_GROUPS))
        covs = [ok[ev["day"] == d].mean() for d in days_e if (ev["day"] == d).sum() >= MIN_DAY_WINDOWS]
        lo_d, hi_d = (min(covs), max(covs)) if covs else (np.nan, np.nan)
        return ok.mean(), width, width / mean_true, lo_l, hi_l, lo_t, hi_t, lo_d, hi_d

    rows = []
    for eps in EPS_LIST:
        print(f"\n== TARGET COVERAGE {1 - eps:.0%}  (eps = {eps}) ==")
        print(f"{'method':34s} {'cover':>6s} {'margin':>7s} {'marg%':>6s} | {'level min/max':>13s} | "
              f"{'clock min/max':>13s} | {'day min/max':>13s}")
        for name, up in build(eps).items():
            cov, w, wr, lo_l, hi_l, lo_t, hi_t, lo_d, hi_d = evaluate(up)
            print(f"{name:34s} {cov:6.3f} {w:7.2f} {100 * wr:5.1f}% | {lo_l:6.3f}/{hi_l:6.3f} | "
                  f"{lo_t:6.3f}/{hi_t:6.3f} | {lo_d:6.3f}/{hi_d:6.3f}")
            rows.append({"target": 1 - eps, "method": name, "coverage": cov, "margin_au": w,
                         "margin_%_of_mean_activity": 100 * wr,
                         "level_decile_cov_min": lo_l, "level_decile_cov_max": hi_l,
                         "4h_block_cov_min": lo_t, "4h_block_cov_max": hi_t,
                         "day_cov_min": lo_d, "day_cov_max": hi_d})
    save_csv(rows, Path(args.out_dir) / f"conformal_eval_{tag}.csv", digits=4)

    eps0 = EPS_LIST[0]                                   # per-decile view of the global vs by-level margin
    b90 = build(eps0)
    dec_rows = []
    for b in range(N_BINS):
        m = lb_e == b
        row = {"decile": b, "pred_from_au": float(edges[b - 1]) if b else 0.0,
               "pred_to_au": float(edges[b]) if b < N_BINS - 1 else float("inf"),
               "mean_pred_au": ev["pred"][m].mean(), "mean_truth_au": ev["truth"][m].mean(),
               "spearman_spread_abs_err": within[b]}
        for k, short in (("conformal global", "global"), ("conformal by level", "by_level")):
            row[f"coverage_{short}_{1 - eps0:.0%}"] = (ev["truth"][m] <= b90[k][m]).mean()
            row[f"margin_{short}_{1 - eps0:.0%}_au"] = (b90[k][m] - ev["pred"][m]).mean()
        dec_rows.append(row)
    save_csv(dec_rows, Path(args.out_dir) / f"conformal_eval_deciles_{tag}.csv", digits=4)

    up = build(DAY_TABLE_EPS)["conformal by level"]
    ok = ev["truth"] <= up
    cov_col = f"coverage_by_level_{1 - DAY_TABLE_EPS:.0%}"

    def split_row(name, d):
        err = np.abs(d["truth"] - d["pred"])
        return {"split": name, "day": "all", "weekday": "", "windows": d["pred"].shape[0], "partial_day": "",
                "MAE_au": err.mean(), "WAPE": err.sum() / max(d["truth"].sum(), 1e-12),
                "mean_activity_au": d["truth"].mean(), "MAE_norm_all_horizons": d["mae_norm"]}

    day_rows = [split_row("calibration", cal), split_row("evaluation", ev)]
    day_rows[-1][cov_col] = ok.mean()
    print(f"\n== PER-DAY on the evaluation set: conformal by level, eps = {DAY_TABLE_EPS} (target coverage {1 - DAY_TABLE_EPS:.0%}) ==")
    print(f"{'day':>5s} {'weekday':>8s} {'windows':>8s} {'MAE[a.u.]':>10s} {'mean act.[a.u.]':>16s} {'coverage':>9s}")
    for d in days_e:
        m = ev["day"] == d
        wd = WEEKDAYS[int(ev["dow"][m][0])]
        partial = m.sum() < MIN_DAY_WINDOWS
        print(f"{int(d - days_e[0]):5d} {wd:>8s} {int(m.sum()):8d} {np.abs(res_e[m]).mean():10.2f} "
              f"{ev['truth'][m].mean():16.1f} {ok[m].mean():9.3f}{'  (partial day)' if partial else ''}")
        day_rows.append({"split": "evaluation", "day": int(d - days_e[0]), "weekday": wd, "windows": int(m.sum()),
                         "partial_day": bool(partial), "MAE_au": np.abs(res_e[m]).mean(),
                         "WAPE": np.abs(res_e[m]).sum() / max(ev["truth"][m].sum(), 1e-12),
                         "mean_activity_au": ev["truth"][m].mean(), cov_col: ok[m].mean()})
    print(f"\nMAE / WAPE / normalised MAE (BasicTS, all horizons): calibration "
          f"{day_rows[0]['MAE_au']:.2f} / {day_rows[0]['WAPE']:.3f} / {cal['mae_norm']:.4f}, evaluation "
          f"{day_rows[1]['MAE_au']:.2f} / {day_rows[1]['WAPE']:.3f} / {ev['mae_norm']:.4f}")
    save_csv(day_rows, Path(args.out_dir) / f"conformal_eval_days_{tag}.csv", digits=4)

    print("\ncover ~ 1-eps; margin = mean (bound - prediction) [a.u.]; level / clock / day min/max should be uniform.")


if __name__ == "__main__":
    main()