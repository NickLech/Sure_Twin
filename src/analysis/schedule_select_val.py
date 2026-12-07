"""
What and why: chooses the forecast horizon and the high-coverage window using the VAL split only (blocked
cross-validation, the test set is never loaded) and without any weight between unmet traffic and over-provisioning,
because comparing them on the test set, as schedule_final_metrics.py does, would make the test numbers slightly
optimistic, and a weight would decide the result in advance.

Results: results/final_metrics/selection_val/selection_val.png (for the scheduled bound, all hours: average of unmet
and over-provisioning (50 / 50), unmet only and over-provisioning only, by horizon and window, mean over the folds
with the fold range) and a printed table with the selected combination and the reason; lower bars are better.

Run (from the repository root, on the cluster where MILAN_val links to the data):
    python src/analysis/schedule_select_val.py \
        --val_data datasets/MILAN_val --val_ckpts "checkpoints_eval/MILAN_val/seed*/*"

Method: the val windows are cut into --n_folds contiguous blocks; in fold k block k is the selection set and the
margins are calibrated on the other blocks, minus the windows within --gap_steps (24 h) of it, so that calibration
and selection share no neighbouring windows. Each (horizon, window) is scored by the unmet % and over-provisioning %
of the scheduled bound over all hours (comparable across windows, unlike a per-band score).
Rule, fixed before looking at the results: a candidate replaces the reference (--ref_horizon, --ref_window) only if
it has LOWER unmet AND LOWER over-provisioning in EVERY fold, i.e. it is better whatever the weight between the
two; first the horizon at the reference window, then the window at the selected horizon.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

import schedule_conformal as sc
import schedule_final_metrics as fm
from analyse_result import STEPS_PER_DAY
from conformal_eval import load_split, subset

METRICS = ("average_%", "unmet_%", "overprov_%")
C_WINDOWS = ("#257de0", "#f47230", "#00b894", "#f2a600")       # one colour per window, in the order given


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
    ap.add_argument("--ref_horizon", type=int, default=1, help="reference horizon (kept unless beaten)")
    ap.add_argument("--ref_window", default="9-18", help="reference window (kept unless beaten)")
    extra, rest = ap.parse_known_args(argv)
    args = sc.parse_args(rest)
    args.val_data, args.val_ckpts, args.out_dir = extra.val_data, extra.val_ckpts, extra.out_dir
    args.horizons, args.windows = extra.horizons, [fm.parse_window(w) for w in extra.windows]
    args.n_folds, args.gap_steps = extra.n_folds, extra.gap_steps
    args.ref_horizon, args.ref_window = extra.ref_horizon, fm.parse_window(extra.ref_window)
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


def dominates(a, b):
    """True if a has lower unmet AND lower over-provisioning than b in every fold (a, b: {metric: [per fold]})."""
    return all(np.all(np.array(a[m]) < np.array(b[m])) for m in ("unmet_%", "overprov_%"))


def choose(M, ref):
    """M[(h, window)][metric] = list per fold. Two stages, each keeping the reference unless a candidate dominates it
    (and, among several, dominates the others too). Returns (selected, reason)."""
    def pick(cands, current, what):
        winners = [c for c in cands if c != current and dominates(M[c], M[current])]
        best = [c for c in winners if all(dominates(M[c], M[o]) for o in winners if o != c)]
        if best:
            return best[0], f"{what}: {label(best[0])} has lower unmet and over-provisioning in every fold"
        others = [c for c in cands if c != current]
        if others and all(dominates(M[current], M[o]) for o in others):
            return current, f"{what}: {label(current)} has lower unmet and over-provisioning than every other in every fold"
        return current, (f"{what}: no candidate is better on both unmet and over-provisioning (a trade-off that only "
                         f"a weight could settle), reference {label(current)} kept")
    h_ref, w_ref = ref
    sel_h, why_h = pick([c for c in M if c[1] == w_ref], (h_ref, w_ref), "horizon")
    sel, why_w = pick([c for c in M if c[0] == sel_h[0]], sel_h, "window")
    return sel, f"{why_h}; {why_w}"


def label(c):
    return f"{c[0] * 10} min, {c[1][0]:g}-{c[1][1]:g} h"


def print_table(M, ref):
    print(f"\nScheduled bound, all hours, on the selection blocks of the val split (mean +- std over folds)")
    print(f"{'combination':18s} | " + " | ".join(f"{m.replace('_%', ''):>16s}" for m in METRICS)
          + " | unmet / overprov per fold")
    for c, v in M.items():
        folds = "  ".join(f"{u:.2f}/{o:.2f}" for u, o in zip(v["unmet_%"], v["overprov_%"]))
        print(f"{label(c):18s} | " + " | ".join(f"{np.mean(v[m]):8.2f} +- {np.std(v[m]):5.2f}" for m in METRICS)
              + f" | {folds}" + ("   <- reference" if c == ref else ""))


def figure(M, selected, path):
    """Three panels like schedule_final_metrics.py; x = horizon, one bar per window (mean over folds, whisker =
    fold range); the selected combination has a black edge."""
    hs = sorted({c[0] for c in M})
    ws = list(dict.fromkeys(c[1] for c in M))
    x = np.arange(len(hs))
    w = 0.8 / len(ws)
    titles = dict(fm.PANELS)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4))
    for ax, m in zip(axes, METRICS):
        for i, win in enumerate(ws):
            cs = [(h, win) for h in hs]
            mean = np.array([np.mean(M[c][m]) for c in cs])
            lo = mean - [np.min(M[c][m]) for c in cs]
            hi = np.array([np.max(M[c][m]) for c in cs]) - mean
            pos = x + (i - (len(ws) - 1) / 2) * w
            ax.bar(pos, mean, w, color=C_WINDOWS[i % len(C_WINDOWS)],
                   edgecolor=["black" if c == selected else "white" for c in cs],
                   linewidth=[2.0 if c == selected else 1.5 for c in cs])
            ax.errorbar(pos, mean, yerr=[lo, hi], fmt="none", ecolor=fm.C_TEXT, elinewidth=1, capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{h * 10} min" for h in hs])
        ax.set_xlabel("forecast horizon")
        ax.set_title(titles[m], fontsize=11)
        ax.set_ylabel("% of the true activity (all hours)")
        ax.grid(axis="y", color=fm.C_GRID)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    handles = [Patch(facecolor=C_WINDOWS[i % len(C_WINDOWS)], label=f"window {win[0]:g}-{win[1]:g} h")
               for i, win in enumerate(ws)]
    fig.legend(handles=handles, loc="lower center", ncol=len(ws), fontsize=10, frameon=False)
    fig.suptitle(f"Horizon and window chosen on the val split only (scheduled bound, mean over folds, whisker = "
                 f"fold range) - selected: {label(selected)} (black edge)", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    args = parse_all()
    if args.n_folds < 2:
        raise SystemExit("--n_folds must be >= 2")
    ref = (args.ref_horizon, args.ref_window)
    combos = [(h, w) for h in args.horizons for w in args.windows]
    if ref not in combos:
        raise SystemExit("the reference (--ref_horizon, --ref_window) must be one of the tested combinations")
    os.makedirs(args.out_dir, exist_ok=True)

    # the val split takes the place of the evaluation split: the test set is never read
    args.data, args.ckpts = args.val_data, args.val_ckpts

    M = {c: {m: [] for m in METRICS} for c in combos}     # metrics of the scheduled bound, all hours, per fold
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
                for m in METRICS:
                    M[(h, w)][m].append(res[sc.K_SCHED]["all hours"][m])

    print_table(M, ref)
    selected, why = choose(M, ref)
    print(f"\nSelected: {label(selected)}  ({why})")
    print("Next step: evaluate the selected combination ONCE on the test set with schedule_final_metrics.py.")
    figure(M, selected, os.path.join(args.out_dir, "selection_val.png"))


if __name__ == "__main__":
    main()
