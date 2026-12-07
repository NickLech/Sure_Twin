"""
What and why: chooses the forecast horizon and the high-coverage window using the VAL split only (blocked
cross-validation, the test set is never loaded), because comparing them on the test set, as
schedule_final_metrics.py does, would make the test numbers slightly optimistic.

Results: results/final_metrics/selection_val/ - selection_val_folds.csv (unmet %, over-provisioning %, J of every
approach, combination, fold and band), selection_val_summary.csv (mean / std of J over the folds) and
selection_val.json (selected combination and reason); they show whether 10 min / 9-18 h is still the choice without
the test set (it is: results/final_metrics/horizons_windows/README.md).

Run (from the repository root, on the cluster where MILAN_val links to the data):
    python src/analysis/schedule_select_val.py         --val_data datasets/MILAN_val --val_ckpts "checkpoints_eval/MILAN_val/seed*/*"

Method: the val windows are cut into --n_folds contiguous blocks; in fold k block k is the selection set and the
margins are calibrated on the other blocks, minus the windows within --gap_steps (24 h) of it, so that calibration
and selection share no neighbouring windows. Each (horizon, window) runs the pipeline of schedule_final_metrics.py
with its default lam (1 - eps per band).
Rule, fixed before looking at the results: 1) horizon, at the reference window, by the lowest mean J "all hours";
2) window, at that horizon, judged on the two bands separately (J "all hours" is not comparable across windows).
A candidate replaces the reference (--ref_horizon, --ref_window) only if it is cheaper in EVERY fold (for the
window: in both bands); otherwise the difference is not distinguishable from noise.
"""
import argparse
import csv
import json
import os

import numpy as np

import schedule_conformal as sc
import schedule_final_metrics as fm
from analyse_result import STEPS_PER_DAY
from conformal_eval import load_split, subset


def parse_all(argv=None):
    """Own options + every option of schedule_conformal.py (the ones of the test split are not used)."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--val_data", default="datasets/MILAN_val", help="dataset view of the val split")
    ap.add_argument("--val_ckpts", default="checkpoints_eval/MILAN_val/seed*/*", help="runs evaluated on the val split")
    ap.add_argument("--out_dir", default="results/final_metrics/selection_val")
    ap.add_argument("--horizons", type=int, nargs="*", default=[1, 2, 3],
                    help="1-based horizons (1 = 10 min, 2 = 20 min, 3 = 30 min)")
    ap.add_argument("--windows", nargs="*", default=["8-21", "9-18", "9-19"], help="START-END hours")
    ap.add_argument("--n_folds", type=int, default=3, help="contiguous blocks of the val split (>= 2)")
    ap.add_argument("--gap_steps", type=int, default=144,
                    help="steps left out of the calibration on each side of the selection block (144 = 24 h)")
    ap.add_argument("--ref_horizon", type=int, default=1, help="reference horizon (kept unless clearly beaten)")
    ap.add_argument("--ref_window", default="9-18", help="reference window (kept unless clearly beaten)")
    ap.add_argument("--lam", type=float, default=None, help="weight of unmet in J inside the window; default 1 - day_eps")
    ap.add_argument("--lam_night", type=float, default=None, help="same outside the window; default 1 - night_eps")
    extra, rest = ap.parse_known_args(argv)
    args = sc.parse_args(rest)
    args.val_data, args.val_ckpts, args.out_dir = extra.val_data, extra.val_ckpts, extra.out_dir
    args.horizons, args.windows = extra.horizons, [fm.parse_window(w) for w in extra.windows]
    args.n_folds, args.gap_steps = extra.n_folds, extra.gap_steps
    args.ref_horizon, args.ref_window = extra.ref_horizon, fm.parse_window(extra.ref_window)
    args.lam = (1 - args.day_eps) if extra.lam is None else extra.lam
    args.lam_night = (1 - args.night_eps) if extra.lam_night is None else extra.lam_night
    return args


def make_folds(val, n_folds, gap):
    """Yield (k, calibration, selection, (t_from, t_to)): selection = block k of the time axis,
    calibration = windows farther than `gap` steps from the block (on both sides)."""
    t = val["day"].astype(np.int64) * STEPS_PER_DAY + val["slot"]    # time step of the forecast target
    edges = np.linspace(t.min(), t.max() + 1, n_folds + 1)
    for k in range(n_folds):
        lo, hi = edges[k], edges[k + 1]
        sel = (t >= lo) & (t < hi)
        cal = (t < lo - gap) | (t >= hi + gap)
        yield k, subset(val, cal), subset(val, sel), (lo, hi)


def beats(a, b):
    """True if the per-fold costs a are lower than b in EVERY fold."""
    return bool(np.all(np.array(a) < np.array(b)))


def choose(J, combos, ref):
    """J[(h, window)][period] = list of J per fold. Two stages, because "all hours" J is comparable across
    horizons (same window, same hours) but NOT across windows (a wider window puts more hours at lam = 0.90):
      1. horizon: at the reference window, the one with the lowest mean J "all hours"; it replaces the reference
         horizon only if it is cheaper in every fold;
      2. window: at the selected horizon, a window replaces the reference only if it is cheaper in every fold in
         BOTH bands (J window and J other hours); among those, the lowest sum of the two mean J.
    Returns (selected, reason)."""
    h_ref, w_ref = ref
    cands = [h for h in sorted({c[0] for c in combos}) if (h, w_ref) in J]
    best_h = min(cands, key=lambda h: np.mean(J[(h, w_ref)]["all hours"]))
    h_sel, why_h = h_ref, f"horizon {h_ref * 10} min kept"
    if best_h != h_ref:
        if beats(J[(best_h, w_ref)]["all hours"], J[(h_ref, w_ref)]["all hours"]):
            h_sel, why_h = best_h, f"horizon {best_h * 10} min cheaper than {h_ref * 10} min in every fold"
        else:
            why_h = f"horizon {best_h * 10} min cheaper on average but not in every fold: not distinguishable"
    else:
        why_h = f"horizon {h_ref * 10} min is the cheapest at the reference window"

    wins = [w for w in sorted({c[1] for c in combos}) if w != w_ref and (h_sel, w) in J
            and all(beats(J[(h_sel, w)][p], J[(h_sel, w_ref)][p]) for p in ("window", "other hours"))]
    if wins:
        w_sel = min(wins, key=lambda w: sum(np.mean(J[(h_sel, w)][p]) for p in ("window", "other hours")))
        why_w = f"window {w_sel[0]:g}-{w_sel[1]:g} cheaper than {w_ref[0]:g}-{w_ref[1]:g} in every fold in both bands"
    else:
        w_sel = w_ref
        why_w = f"no window cheaper than {w_ref[0]:g}-{w_ref[1]:g} in every fold in both bands: reference kept"
    return (h_sel, w_sel), f"{why_h}; {why_w}"


def main():
    args = parse_all()
    if args.n_folds < 2:
        raise SystemExit("--n_folds must be >= 2")
    if not (0 <= args.lam <= 1 and 0 <= args.lam_night <= 1):
        raise SystemExit("--lam and --lam_night must be in [0, 1]")
    ref = (args.ref_horizon, args.ref_window)
    combos = [(h, w) for h in args.horizons for w in args.windows]
    if ref not in combos:
        raise SystemExit("the reference (--ref_horizon, --ref_window) must be one of the tested combinations")
    os.makedirs(args.out_dir, exist_ok=True)

    # the val split takes the place of the evaluation split: the test set is never read
    args.data, args.ckpts = args.val_data, args.val_ckpts

    fold_rows = []                                   # one row per (combination, fold, approach, period)
    J = {c: {p: [] for p in fm.PERIODS} for c in combos}   # J of the proposal per fold
    for h in args.horizons:
        args.horizon = h
        val = load_split(args.val_data, args.val_ckpts, args, "val")
        print(f"\n##### horizon {h * 10} min | {val['members']} members | val windows {val['pred'].shape[0]}")
        for k, cal, ev, (lo, hi) in make_folds(val, args.n_folds, args.gap_steps):
            print(f"  fold {k}: selection {ev['pred'].shape[0]} windows (steps {lo:.0f}-{hi:.0f}), "
                  f"calibration {cal['pred'].shape[0]} windows")
            if ev["pred"].shape[0] == 0 or cal["pred"].shape[0] == 0:
                raise SystemExit("empty calibration or selection set: lower --n_folds or --gap_steps")
            for w in args.windows:
                args.day_start, args.day_end = w
                try:
                    res = fm.run_one(cal, ev, args)
                except SystemExit as e:
                    raise SystemExit(f"fold {k}, horizon {h * 10} min, window {w[0]:g}-{w[1]:g}: {e}")
                cost = fm.weighted_cost(res, args.lam, args.lam_night)
                for p in fm.PERIODS:
                    J[(h, w)][p].append(cost[sc.K_SCHED][p])
                for n, per in res.items():
                    for p, m in per.items():
                        fold_rows.append([h * 10, f"{w[0]:g}-{w[1]:g}", k, n, p,
                                          m["unmet_%"], m["overprov_%"], cost[n][p]])

    label = lambda c: f"{c[0] * 10} min, {c[1][0]:g}-{c[1][1]:g} h"
    print(f"\nJ of the proposal on the selection blocks of the val split ({args.n_folds} folds)")
    print(f"{'combination':22s} | " + " | ".join(f"{p:>22s}" for p in fm.PERIODS) + " | per fold (all hours)")
    summary = []
    for c in combos:
        stats = {p: (float(np.mean(J[c][p])), float(np.std(J[c][p]))) for p in fm.PERIODS}
        print(f"{label(c):22s} | " + " | ".join(f"{stats[p][0]:10.3f} +- {stats[p][1]:7.3f}" for p in fm.PERIODS)
              + " | " + " ".join(f"{v:.3f}" for v in J[c]["all hours"]) + ("   <- reference" if c == ref else ""))
        summary.append({"horizon_min": c[0] * 10, "window": f"{c[1][0]:g}-{c[1][1]:g}",
                        **{f"J_{p.replace(' ', '_')}_{s}": stats[p][i] for p in fm.PERIODS
                           for i, s in enumerate(("mean", "std"))},
                        "J_all_hours_per_fold": J[c]["all hours"]})

    selected, why = choose(J, combos, ref)
    print(f"\nSelected: {label(selected)}  ({why})")
    print("Next step: evaluate the selected combination ONCE on the test set with schedule_final_metrics.py.")

    with open(os.path.join(args.out_dir, "selection_val_folds.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["horizon_min", "window", "fold", "approach", "period", "unmet_%", "overprov_%", "cost_J"])
        wr.writerows(fold_rows)
    with open(os.path.join(args.out_dir, "selection_val_summary.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        keys = [k for k in summary[0] if k != "J_all_hours_per_fold"]
        wr.writerow(keys + ["J_all_hours_per_fold"])
        for s in summary:
            wr.writerow([s[k] for k in keys] + [" ".join(f"{v:.4f}" for v in s["J_all_hours_per_fold"])])
    with open(os.path.join(args.out_dir, "selection_val.json"), "w") as f:
        json.dump({"n_folds": args.n_folds, "gap_steps": args.gap_steps,
                   "eps_window": args.day_eps, "eps_outside": args.night_eps,
                   "lam_window": args.lam, "lam_outside": args.lam_night,
                   "reference": label(ref), "selected": label(selected), "reason": why,
                   "summary": summary}, f, indent=2)
    print(f"Saved selection_val_folds.csv, selection_val_summary.csv, selection_val.json in {args.out_dir}")


if __name__ == "__main__":
    main()
