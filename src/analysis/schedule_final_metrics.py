"""
What and why: compares, on the test set, the plain STID forecast, our scheduled bound and the conformal bound fixed
at 90 % or 75 % all day, for every forecast horizon x high-coverage window, by how much activity each leaves
unserved (unmet %) and how much capacity it reserves without using it (over-provisioning %), to see which horizon
and window work best and what the schedule gains over a single coverage level.

Results: one figure per combination in results/final_metrics/horizons_windows/,
schedule_final_metrics_h<min>_w<start>-<end>.png, with three panels (average of unmet and over-provisioning with
equal weights, unmet only, over-provisioning only), each split into all hours / window hours / other hours, plus a
printed table; lower bars are better.

Run (from the repository root; data/checkpoint options as in schedule_conformal.py):
    python src/analysis/schedule_final_metrics.py \
        --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
    python src/analysis/schedule_final_metrics.py --horizons 1 --windows 9-18 CAL    # a single combination

Metrics, in percent of the total true activity of the period (original units):
    unmet_%     = sum(max(truth - est, 0)) / sum(truth)
    overprov_%  = sum(max(est - truth, 0)) / sum(truth)
    average_%   = (unmet_% + overprov_%) / 2
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import schedule_conformal as sc

K_POINT = "STID point prediction (no confidence)"
PERIODS = ("all hours", "window", "other hours")
OUT_DIR = "results/final_metrics/horizons_windows"
PANELS = (("average_%", "average of unmet and over-provisioning (50 / 50)"),
          ("unmet_%", "unmet activity (lower = safer)"),
          ("overprov_%", "over-provisioning (lower = less waste)"))
C_TEXT, C_GRID = "#191919", "#e6e6e6"


def parse_window(s):
    """'9-18' -> (9.0, 18.0)."""
    a, b = s.split("-")
    return float(a), float(b)


def parse_all():
    """Own options + every option of schedule_conformal.py."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--horizons", type=int, nargs="*", default=[1, 2, 3],
                    help="1-based horizons to run (1 = 10 min, 2 = 20 min, 3 = 30 min)")
    ap.add_argument("--windows", nargs="*", default=["8-21", "9-18", "9-19"],
                    help="high-coverage windows as START-END hours")
    extra, rest = ap.parse_known_args()
    args = sc.parse_args(rest)
    args.out_dir, args.horizons = extra.out_dir, extra.horizons
    args.windows = [parse_window(w) for w in extra.windows]
    return args


def evaluate(estimates, ev, c):
    """{approach: {period: {"unmet_%", "overprov_%", "average_%", "share"}}}; share = fraction of the true activity
    in the period (used by schedule_select_val.py)."""
    day = c.day_e[:, 0]
    masks = {"all hours": np.ones_like(day), "window": day, "other hours": ~day}
    truth = ev["truth"]
    total = {p: truth[m].sum() for p, m in masks.items()}
    out = {}
    for n, est in estimates.items():
        d = est - truth
        out[n] = {}
        for p, m in masks.items():
            u = float(100 * np.maximum(-d[m], 0).sum() / total[p])
            o = float(100 * np.maximum(d[m], 0).sum() / total[p])
            out[n][p] = {"unmet_%": u, "overprov_%": o, "average_%": (u + o) / 2,
                         "share": float(total[p] / total["all hours"])}
    return out


def run_one(cal, ev, args):
    """Metrics of STID, fixed 90 %, fixed 75 % and the scheduled bound for the horizon and window set in args."""
    c = sc.Calib(cal, ev, args)
    bounds, _, keys = sc.build_bounds(c, ev, args)
    estimates = {K_POINT: ev["pred"], sc.K_SCHED: bounds[sc.K_SCHED],
                 keys[0]: bounds[keys[0]], keys[1]: bounds[keys[1]]}
    return evaluate(estimates, ev, c)


def short(name):
    return {K_POINT: "STID forecast", sc.K_SCHED: "scheduled (proposal)"}.get(
        name, name.replace("fixed", "margin fixed").replace(" (always)", ""))


def print_table(res, window):
    heads = [f"{window} h" if p == "window" else p for p in PERIODS]
    print(f"\n{'approach':24s} | " + " | ".join(f"{h:^26s}" for h in heads))
    print(f"{'':24s} | " + " | ".join(f"{'average':>8s} {'unmet':>8s} {'overprov':>8s}" for _ in PERIODS))
    for n, per in res.items():
        print(f"{short(n):24s} | " + " | ".join(
            f"{per[p]['average_%']:8.2f} {per[p]['unmet_%']:8.2f} {per[p]['overprov_%']:8.2f}" for p in PERIODS))


def figure(res, args, path):
    """Three panels (average, unmet, over-provisioning); in each, one group of bars per period and one bar per
    approach, with its value."""
    names = list(res)
    colors = ["#f47230", "#257de0", "#00b894", "#f2a600"]       # STID, proposal, fixed 90 %, fixed 75 %
    xt = [f"{args.day_start:g}-{args.day_end:g} h" if p == "window" else p for p in PERIODS]
    x = np.arange(len(PERIODS))
    w = 0.8 / len(names)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6))
    for ax, (key, title) in zip(axes, PANELS):
        top = max(res[n][p][key] for n in names for p in PERIODS)
        for i, n in enumerate(names):
            vals = [res[n][p][key] for p in PERIODS]
            pos = x + (i - (len(names) - 1) / 2) * w
            ax.bar(pos, vals, w, color=colors[i], edgecolor="white", linewidth=1.5, label=short(n))
            for xp, v in zip(pos, vals):
                ax.text(xp, v + 0.01 * top, f"{v:.1f}", ha="center", va="bottom", fontsize=7, color=C_TEXT)
        ax.set_xticks(x)
        ax.set_xticklabels(xt)
        ax.set_ylim(0, 1.1 * top)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("% of the true activity of the period")
        ax.grid(axis="y", color=C_GRID)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(names), fontsize=10, frameon=False)
    fig.suptitle(f"Horizon {args.horizon * 10} min - coverage {1 - args.day_eps:.0%} in {args.day_start:g}-"
                 f"{args.day_end:g} h, {1 - args.night_eps:.0%} in the other hours - test set (lower = better)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    args = parse_all()
    if not (0 < args.day_eps < 1 and 0 < args.night_eps < 1):
        raise SystemExit("--day_eps and --night_eps must be in (0, 1)")
    os.makedirs(args.out_dir, exist_ok=True)
    for h in args.horizons:
        args.horizon = h
        cal, ev = sc.load_cal_ev(args)     # model outputs loaded once per horizon
        for start, end in args.windows:
            args.day_start, args.day_end = start, end
            window = f"{start:g}-{end:g}"
            print(f"\n##### horizon {h * 10} min, window {window} h")
            try:
                res = run_one(cal, ev, args)
            except SystemExit as e:
                print(f"SKIPPED: {e}")
                continue
            print_table(res, window)
            figure(res, args, os.path.join(args.out_dir, f"schedule_final_metrics_h{h * 10}_w{window}.png"))


if __name__ == "__main__":
    main()
