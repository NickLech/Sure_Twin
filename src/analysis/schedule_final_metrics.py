"""
What and why: measures, on the test set, how much activity each bound leaves unserved (unmet %) and how much
capacity it reserves without using it (over-provisioning %, a proxy of wasted energy) for every horizon x
high-coverage window, to show that the adopted scheduled bound removes most of the unmet traffic of the plain STID
forecast at a lower cost than the alternatives, and to compare horizons and windows; energy itself is measured by
energy_eval.py.

Results: results/final_metrics/horizons_windows/ - schedule_final_metrics_all.csv / .json (every number),
schedule_final_metrics_h<min>_w<start>-<end>.png per combination (per band: unmet vs over-provisioning with the
iso-cost line of the proposal, and the weighted cost J of each approach) and schedule_final_metrics_overview.png
(J of the proposal per horizon and window); they show the proposal against STID and the ablations, and that
10 min is clearly the best horizon while the windows are nearly tied.

Run (from the repository root; data/checkpoint options as in schedule_conformal.py):
    python src/analysis/schedule_final_metrics.py \
        --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
    python src/analysis/schedule_final_metrics.py --horizons 1 --windows 9-18 CAL   # a single combination
    python src/analysis/schedule_final_metrics.py --from_json                       # figures only, no data needed

Metrics (percent of the total true activity, original units):
    unmet_%     = sum(max(truth - est, 0)) / sum(truth)
    overprov_%  = sum(max(est - truth, 0)) / sum(truth)
    J           = lam * unmet_% + (1 - lam) * overprov_%, lam = 1 - eps in each band (--lam / --lam_night): a bound
                  at coverage 1 - eps is the (1 - eps)-quantile of the truth, which minimises this J. J of "all hours"
                  = s * J_window + (1 - s) * J_other, s = window share of the true activity; it is in the CSV but not
                  plotted, because it is not comparable across windows (a wider window puts more hours at lam 0.90).
Approaches: STID point forecast (no margin), constant margin per band (no deciles: ablation), conformal by level at
fixed 90 % and fixed 75 % all day, scheduled calibrated per band (the proposal).
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import schedule_conformal as sc
from conformal_eval import conf_q

K_POINT = "STID point prediction (no confidence)"
K_CONST = "constant margin per period (no deciles)"
PERIODS = ("all hours", "window", "other hours")
BANDS = ("window", "other hours")                 # the plotted bands ("all hours" only in CSV / JSON)
OUT_DIR = "results/final_metrics/horizons_windows"

# Figure style: the two approaches being compared carry colour, the ablations stay grey.
C_PROP, C_STID, C_OTHER, C_TEXT, C_GRID = "#257de0", "#f47230", "#9c9c9c", "#191919", "#e6e6e6"
C_WINDOWS = ("#257de0", "#f47230", "#00b894")     # overview: one hue per window, in fixed order


def short(name):
    """Label used in the figures."""
    return {K_POINT: "STID forecast", K_CONST: "constant margin", sc.K_SCHED: "scheduled (proposal)"}.get(
        name, name.replace(" (always)", " all day"))


def style(name):
    """(colour, marker, size) of an approach in the figures."""
    if name == sc.K_SCHED:
        return C_PROP, "o", 130
    if name == K_POINT:
        return C_STID, "o", 90
    return C_OTHER, {K_CONST: "s"}.get(name, "^" if "90" in name else "v"), 70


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
    ap.add_argument("--lam", type=float, default=None,
                    help="weight of unmet in J inside the window, in [0, 1]; default 1 - day_eps")
    ap.add_argument("--lam_night", type=float, default=None, help="same outside the window; default 1 - night_eps")
    ap.add_argument("--from_json", action="store_true",
                    help="only redraw the figures from <out_dir>/schedule_final_metrics_all.json (no data needed)")
    extra, rest = ap.parse_known_args()
    args = sc.parse_args(rest)
    args.out_dir, args.horizons, args.from_json = extra.out_dir, extra.horizons, extra.from_json
    args.windows = [parse_window(w) for w in extra.windows]
    args.lam = (1 - args.day_eps) if extra.lam is None else extra.lam
    args.lam_night = (1 - args.night_eps) if extra.lam_night is None else extra.lam_night
    return args


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def constant_margin_bound(c, ev, args):
    """Ablation: one margin per band (window / other hours), no level deciles."""
    q_day = conf_q(c.res_c[c.day_c[:, 0]], args.day_eps)
    q_night = conf_q(c.res_c[~c.day_c[:, 0]], args.night_eps)
    return ev["pred"] + np.where(c.day_e, q_day, q_night)


def evaluate(estimates, ev, c):
    """{approach: {period: {"unmet_%", "overprov_%", "share"}}}; share = fraction of the true activity in the period."""
    day = c.day_e[:, 0]
    masks = {"all hours": np.ones_like(day), "window": day, "other hours": ~day}
    truth = ev["truth"]
    total = {p: truth[m].sum() for p, m in masks.items()}
    out = {}
    for n, est in estimates.items():
        d = est - truth
        out[n] = {p: {"unmet_%": float(100 * np.maximum(-d[m], 0).sum() / total[p]),
                      "overprov_%": float(100 * np.maximum(d[m], 0).sum() / total[p]),
                      "share": float(total[p] / total["all hours"])} for p, m in masks.items()}
    return out


def weighted_cost(res, lam, lam_night):
    """{approach: {period: J}}; "all hours" combines the bands by their share of the true activity (exact)."""
    lams = {"window": lam, "other hours": lam_night}
    out = {}
    for n, per in res.items():
        j = {p: lams[p] * per[p]["unmet_%"] + (1 - lams[p]) * per[p]["overprov_%"] for p in BANDS}
        s = per["window"]["share"]
        j["all hours"] = s * j["window"] + (1 - s) * j["other hours"]
        out[n] = j
    return out


def run_one(cal, ev, args):
    """Metrics of every approach for the horizon and window currently set in args."""
    c = sc.Calib(cal, ev, args)
    bounds, _, keys = sc.build_bounds(c, ev, args)
    estimates = {K_POINT: ev["pred"], K_CONST: constant_margin_bound(c, ev, args),
                 keys[0]: bounds[keys[0]], keys[1]: bounds[keys[1]], sc.K_SCHED: bounds[sc.K_SCHED]}
    return evaluate(estimates, ev, c)


def print_tables(res, cost, window):
    """Unmet %, over-provisioning % and J per approach and period."""
    heads = [f"{window} h" if p == "window" else p for p in PERIODS]
    print(f"\n{'approach':40s} | " + " | ".join(f"{h:^29s}" for h in heads))
    print(f"{'':40s} | " + " | ".join(f"{'unmet%':>8s} {'overprov%':>10s} {'J':>8s}" for _ in PERIODS))
    for n, per in res.items():
        tag = "  <- proposal" if n == sc.K_SCHED else ""
        print(f"{n:40s} | " + " | ".join(f"{per[p]['unmet_%']:8.2f} {per[p]['overprov_%']:10.2f} {cost[n][p]:8.3f}"
                                         for p in PERIODS) + tag)


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
def clean_axes(ax):
    """Recessive grid and frame."""
    ax.grid(color=C_GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def band_title(band, meta):
    if band == "window":
        return (f"{meta['window']} h: target {100 * (1 - meta['eps_window']):.0f} %, "
                f"$\\lambda$ = {meta['lam_window']:.2f}")
    return (f"other hours: target {100 * (1 - meta['eps_outside']):.0f} %, "
            f"$\\lambda$ = {meta['lam_outside']:.2f}")


def figure_combination(res, cost, meta, path):
    """One column per band. Top: unmet vs over-provisioning, one point per approach, arrow from STID to the
    proposal and the iso-cost line through the proposal (points above it cost more). Bottom: J per approach."""
    names = list(res)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), gridspec_kw={"height_ratios": [3, 2]})
    for col, band in enumerate(BANDS):
        lam = meta["lam_window"] if band == "window" else meta["lam_outside"]
        ax = axes[0, col]
        pts = {n: (res[n][band]["overprov_%"], res[n][band]["unmet_%"]) for n in names}
        xmax = 1.12 * max(x for x, _ in pts.values())
        ymax = 1.18 * max(y for _, y in pts.values())
        # iso-cost line: lam * u + (1 - lam) * o = J of the proposal
        xs = np.array([0, xmax])
        ax.plot(xs, (cost[sc.K_SCHED][band] - (1 - lam) * xs) / lam, ls=":", lw=1.5, color=C_PROP, zorder=1,
                label="same J as the proposal (points above it cost more)" if col == 0 else None)
        for n in names:
            colr, mk, size = style(n)
            if colr == C_OTHER:     # hollow and on top: visible even where it coincides with the proposal
                ax.scatter(*pts[n], s=size, facecolors="none", edgecolors=colr, marker=mk, linewidths=1.8,
                           zorder=4, label=short(n) if col == 0 else None)
            else:
                ax.scatter(*pts[n], s=size, color=colr, marker=mk, edgecolors="white", linewidths=1.5, zorder=3,
                           label=short(n) if col == 0 else None)
        # direct labels: the proposal below its point, the rest above, so near-coincident points stay readable
        for n in names:
            below = n == sc.K_SCHED
            ax.annotate(short(n), pts[n], xytext=(0, -14 if below else 9), textcoords="offset points",
                        ha="center", va="top" if below else "bottom", fontsize=8, color=C_TEXT,
                        fontweight="bold" if n in (sc.K_SCHED, K_POINT) else "normal")
        (x0, y0), (x1, y1) = pts[K_POINT], pts[sc.K_SCHED]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.0, alpha=0.7, shrinkA=8, shrinkB=9))
        ax.text(0.98, 0.97, f"STID -> proposal\nunmet {y1 - y0:+.2f} pp\nover-provisioning {x1 - x0:+.1f} pp",
                transform=ax.transAxes, ha="right", va="top", fontsize=9, color=C_TEXT,
                bbox=dict(facecolor="white", edgecolor=C_GRID, pad=4))
        ax.set(xlim=(0, xmax), ylim=(0, ymax), xlabel="over-provisioning [% of true activity]  (lower = less waste)",
               ylabel="unmet activity [% of true activity]  (lower = safer)" if col == 0 else None)
        ax.set_title(band_title(band, meta), fontsize=11)
        clean_axes(ax)

        # J per approach, best at the top
        ax = axes[1, col]
        order = sorted(names, key=lambda n: cost[n][band], reverse=True)
        vals = [cost[n][band] for n in order]
        ax.barh(range(len(order)), vals, height=0.62, color=[style(n)[0] for n in order])
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.2f}", va="center", fontsize=8, color=C_TEXT)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([short(n) for n in order], fontsize=9)
        ax.set_xlim(0, 1.15 * max(vals))
        ax.set_xlabel(f"J = {lam:.2f} unmet + {1 - lam:.2f} over-prov.  (lower = better)")
        clean_axes(ax)
        ax.grid(axis="y", visible=False)

    best = {b: min(names, key=lambda n: cost[n][b]) for b in BANDS}
    lines = []
    for b in BANDS:
        where = f"{meta['window']} h" if b == "window" else "other hours"
        d_unmet = res[sc.K_SCHED][b]["unmet_%"] - res[K_POINT][b]["unmet_%"]
        rank = "lowest" if best[b] == sc.K_SCHED else f"best: {short(best[b])}, {cost[best[b]][b]:.2f}"
        lines.append(f"{where}: unmet {d_unmet:+.2f} pp vs STID, J {cost[sc.K_SCHED][b]:.2f} ({rank})")
    fig.suptitle(f"Scheduled bound vs plain STID forecast - horizon {meta['horizon_min']} min, test set\n"
                 + "   |   ".join(lines), fontsize=11)
    fig.legend(loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def figure_overview(runs, meta, path):
    """J of the proposal per horizon (x) and window (one line each), one panel per band."""
    windows = list(dict.fromkeys(r["window"] for r in runs))
    hs = sorted({r["horizon_min"] for r in runs})
    if len(hs) < 2 and len(windows) < 2:
        return
    J = {(r["horizon_min"], r["window"]): r["cost"][sc.K_SCHED] for r in runs}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, band in zip(axes, BANDS):
        for w, colr in zip(windows, C_WINDOWS * 3):
            x = [h for h in hs if (h, w) in J]
            y = [J[(h, w)][band] for h in x]
            ax.plot(x, y, "-o", color=colr, lw=2, ms=8, mec="white", mew=1.5, label=f"window {w} h")
        ref = (hs[0], "9-18")
        if ref in J:
            ax.scatter(*[ref[0], J[ref][band]], s=260, facecolors="none", edgecolors=C_TEXT, lw=1.3, zorder=4)
            ax.annotate("adopted", (ref[0], J[ref][band]), xytext=(0, 14), textcoords="offset points",
                        ha="center", fontsize=8, color=C_TEXT)
        ax.set_xticks(hs)
        ax.set_xlim(hs[0] - 3, hs[-1] + 3)
        lam = meta["lam_window"] if band == "window" else meta["lam_outside"]
        ax.set(xlabel="forecast horizon [min]", ylabel=f"J of the proposal ($\\lambda$ = {lam:.2f})")
        ax.set_title("inside the window" if band == "window" else "other hours", fontsize=11)
        clean_axes(ax)
    fig.suptitle("Scheduled bound: weighted cost J by horizon and window (test set, lower = better)\n"
                 "J grows with the horizon in both bands; the windows differ much less", fontsize=12)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(windows), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def draw_all(runs, meta, out_dir):
    for r in runs:
        m = {**meta, "horizon_min": r["horizon_min"], "window": r["window"]}
        figure_combination(r["results"], r["cost"], m,
                           os.path.join(out_dir, f"schedule_final_metrics_h{r['horizon_min']}_w{r['window']}.png"))
    figure_overview(runs, meta, os.path.join(out_dir, "schedule_final_metrics_overview.png"))


# ----------------------------------------------------------------------
def save(runs, meta, out_dir):
    csv_path = os.path.join(out_dir, "schedule_final_metrics_all.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["horizon_min", "window", "approach", "period", "unmet_%", "overprov_%", "cost_J"])
        for r in runs:
            for n, per in r["results"].items():
                for p, m in per.items():
                    w.writerow([r["horizon_min"], r["window"], n, p, m["unmet_%"], m["overprov_%"], r["cost"][n][p]])
    json_path = os.path.join(out_dir, "schedule_final_metrics_all.json")
    with open(json_path, "w") as f:
        json.dump({**meta, "runs": runs}, f, indent=2)
    print(f"\nSaved {csv_path}, {json_path} ({len(runs)} combinations)")


def main():
    args = parse_all()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.from_json:
        with open(os.path.join(args.out_dir, "schedule_final_metrics_all.json")) as f:
            data = json.load(f)
        draw_all(data.pop("runs"), data, args.out_dir)
        return
    if not (0 < args.day_eps < 1 and 0 < args.night_eps < 1):
        raise SystemExit("--day_eps and --night_eps must be in (0, 1)")
    if not (0 <= args.lam <= 1 and 0 <= args.lam_night <= 1):
        raise SystemExit("--lam and --lam_night must be in [0, 1]")
    meta = {"eps_window": args.day_eps, "eps_outside": args.night_eps,
            "lam_window": args.lam, "lam_outside": args.lam_night}
    runs = []
    for h in args.horizons:
        args.horizon = h
        cal, ev = sc.load_cal_ev(args)     # model outputs loaded once per horizon
        print(f"\n##### horizon {h * 10} min | {ev['members']} members | "
              f"calibration windows {cal['pred'].shape[0]}, evaluation windows {ev['pred'].shape[0]}")
        for start, end in args.windows:
            args.day_start, args.day_end = start, end
            window = f"{start:g}-{end:g}"
            try:
                res = run_one(cal, ev, args)
            except SystemExit as e:
                print(f"SKIPPED horizon {h * 10} min, window {window}: {e}")
                continue
            cost = weighted_cost(res, args.lam, args.lam_night)
            print_tables(res, cost, window)
            runs.append({"horizon_min": h * 10, "window": window, "results": res, "cost": cost})
    save(runs, meta, args.out_dir)
    draw_all(runs, meta, args.out_dir)


if __name__ == "__main__":
    main()
