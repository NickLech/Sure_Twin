"""
Builds the ADOPTED bound: forecast + conformal margin per (time band, predicted-level decile), 90 % coverage in the
9-18 h window and 75 % outside. Calibrating per band makes the conformal guarantee hold by construction inside each
band; the figure also shows a whole-day table switched by hour, for comparison. The other scripts import its options,
Calib, build_bounds and load_cal_ev.

Results: results/figures/schedule/schedule_summary.png (coverage and margin per clock hour, margin table, coverage per
test day of the proposal) and schedule_busiest.png (truth, forecast, bound on the busiest cells). Next to them:
  schedule_summary.csv          coverage and margin of fixed 90 %, fixed 75 %, scheduled per period (proposal) and
                                scheduled on the whole day: all hours / window / other hours
  schedule_summary_hourly.csv   coverage and margin per clock hour (panels a-b)
  schedule_summary_margins.csv  margin table per predicted-level decile (panel c)
  schedule_summary_days.csv     coverage per test day: all hours / window / other hours (panel d)
  schedule_busiest.csv          coverage of the busiest cells in the window and in the other hours
RESULTS_ANALYSIS.md section 5.

Run: python src/analysis/schedule_conformal.py --horizon 1 \
         --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyse_result import STEPS_PER_DAY, WEEKDAYS, clock_axis, save_csv
from conformal_eval import (MIN_DAY_WINDOWS, N_BINS, add_common_args, conf_q, load_cal_ev,  # noqa: F401  (sc.load_cal_ev)
                            time_axis)

C_TRUE, C_PRED, C_UP = "tab:blue", "tab:orange", "tab:red"
# Names of the two scheduled bounds: margins calibrated separately in each time band (the proposal), or on the whole
# day and only switched by hour (comparison).
K_SCHED = "scheduled, calibrated per period"
K_SCHED_ALL = "scheduled, calibrated on all day"


def parse_args(argv=None):
    """Options shared by every script that builds the bound (argv=None reads sys.argv)."""
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--day_eps", type=float, default=0.10, help="violation rate inside the window (0.10 = 90%%)")
    ap.add_argument("--night_eps", type=float, default=0.25, help="violation rate outside it (0.25 = 75%%)")
    ap.add_argument("--day_start", type=float, default=9.0, help="start of the high-coverage window, hour of day (adopted 9)")
    ap.add_argument("--day_end", type=float, default=18.0, help="end of the window (exclusive), hour of day (adopted 18)")
    ap.add_argument("--n_busy", type=int, default=5, help="cells in schedule_busiest.png")
    ap.add_argument("--start", type=int, default=0, help="first time step of the busiest plot")
    ap.add_argument("--length", type=int, default=None, help="number of time steps (default: all)")
    ap.add_argument("--out", default="results/figures/schedule/schedule_summary.png")
    ap.add_argument("--out_busy", default="results/figures/schedule/schedule_busiest.png")
    return ap.parse_args(argv)


def in_window(slot, start_h, end_h):
    """True where the clock slot is inside [start_h, end_h) hours (wraps over midnight if start > end)."""
    h = np.asarray(slot) * 24 / STEPS_PER_DAY
    if start_h <= end_h:
        return (h >= start_h) & (h < end_h)
    return (h >= start_h) | (h < end_h)


class Calib:
    """Level deciles and calibration residuals; builds margin tables per eps, optionally per period.
    Suffix _c = calibration split, _e = evaluation split; pred and truth have shape (windows, cells).
    Same grouping as conformal_eval.level_bound, plus a mask of the 9-18 h window to calibrate each time band apart."""

    def __init__(self, cal, ev, args):
        # decile edges come from the calibration forecasts only, then both splits are binned with them
        # (lb = group 0..9 of every forecast)
        self.edges = np.quantile(cal["pred"], np.linspace(0, 1, N_BINS + 1)[1:-1])
        self.lb_c = np.searchsorted(self.edges, cal["pred"], side="right")
        self.lb_e = np.searchsorted(self.edges, ev["pred"], side="right")
        # signed residual: positive where the forecast is too low
        self.res_c = cal["truth"] - cal["pred"]
        # True for windows inside the high-coverage hours; [:, None] broadcasts over the cells
        self.day_c = in_window(cal["slot"], args.day_start, args.day_end)[:, None]
        self.day_e = in_window(ev["slot"], args.day_start, args.day_end)[:, None]

    def table(self, eps, period=None):
        """Margin per decile. period: None = all calibration windows, True = window hours only, False = other hours only.
        Out: array of 10 margins, one per group (e.g. table(0.10, True) = the 90% table of 9-18 h)."""
        qb = []
        for b in range(N_BINS):
            # residuals of this decile, restricted to one time band if requested
            sel = self.lb_c == b
            if period is not None:
                sel = sel & (self.day_c == period)
            r = self.res_c[sel]
            if r.size == 0:
                raise SystemExit("a calibration group is empty: check --day_start / --day_end")
            # margin = finite-sample (1 - eps) quantile of the residuals
            qb.append(conf_q(r, eps))
        return np.array(qb)


def build_bounds(c, ev, args):
    """Upper bounds (forecast + margin) on the evaluation set, for the four approaches compared.
    Returns (bounds by name, (q_window, q_outside) = margin tables of the proposal, (key_hi, key_lo) = names of the
    two fixed bounds)."""
    pred, d = ev["pred"], c.day_e
    # proposal: each time band has its own calibration residuals
    q_day, q_night = c.table(args.day_eps, True), c.table(args.night_eps, False)
    # comparison: same targets, calibrated on all hours together
    qa_day, qa_night = c.table(args.day_eps), c.table(args.night_eps)
    k_hi, k_lo = f"fixed {1 - args.day_eps:.0%} (always)", f"fixed {1 - args.night_eps:.0%} (always)"
    # q[c.lb_e] looks up the margin of each forecast's decile; np.where picks the table of its time band
    # (d True = 9-18 h -> 90% table, False -> 75% table). K_SCHED is the adopted bound, passed to the digital twin;
    # the other three are comparisons.
    bounds = {
        k_hi: pred + qa_day[c.lb_e],
        k_lo: pred + qa_night[c.lb_e],
        K_SCHED: pred + np.where(d, q_day[c.lb_e], q_night[c.lb_e]),
        K_SCHED_ALL: pred + np.where(d, qa_day[c.lb_e], qa_night[c.lb_e]),
    }
    return bounds, (q_day, q_night), (k_hi, k_lo)


def stats(up, ev, rows=None):
    """Coverage, mean margin and margin as % of mean activity (optionally on a subset of windows)."""
    t, p, u = ev["truth"], ev["pred"], up
    if rows is not None:
        t, p, u = t[rows], p[rows], u[rows]
    return {"cover": (t <= u).mean(), "margin": (u - p).mean(),
            "marg_pct": 100 * (u - p).mean() / t.mean()}


def prepare(path):
    """Create the parent folder of an output file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def report(c, ev, bounds, keys, args):
    """Print coverage and margin of every approach. Returns {approach: (all hours, window, other hours)} of stats()."""
    day, night = c.day_e[:, 0], ~c.day_e[:, 0]
    lab_d = f"{args.day_start:g}-{args.day_end:g} h (target {1 - args.day_eps:.0%})"
    lab_n = f"other hours (target {1 - args.night_eps:.0%})"
    print(f"\n{'approach':36s} | {'ALL HOURS':^22s} | {lab_d:^28s} | {lab_n:^28s}")
    print(f"{'':36s} | {'cover':>6s} {'marg':>6s} {'marg%':>6s} | {'cover':>6s} {'marg':>7s} {'marg%':>6s}    "
          f"| {'cover':>6s} {'marg':>7s} {'marg%':>6s}")
    res = {}
    for k, up in bounds.items():
        a, dd, nn = stats(up, ev), stats(up, ev, day), stats(up, ev, night)
        res[k] = (a, dd, nn)
        tag = "  <- proposal" if k == K_SCHED else ""
        print(f"{k:36s} | {a['cover']:6.3f} {a['margin']:6.2f} {a['marg_pct']:5.1f}% | "
              f"{dd['cover']:6.3f} {dd['margin']:7.2f} {dd['marg_pct']:5.1f}%    | "
              f"{nn['cover']:6.3f} {nn['margin']:7.2f} {nn['marg_pct']:5.1f}%{tag}")
    # what the schedule saves compared with the high coverage kept all day
    hi = res[keys[0]]
    sched = res[K_SCHED]
    print(f"\nscheduled vs {keys[0]}: mean margin {100 * (sched[0]['margin'] / hi[0]['margin'] - 1):+.1f}% overall, "
          f"{100 * (sched[2]['margin'] / hi[2]['margin'] - 1):+.1f}% in the other hours "
          f"(coverage there {sched[2]['cover']:.3f} instead of {hi[2]['cover']:.3f})")
    print("per-period calibration gives the target inside each band by construction; compare 'calibrated on all day'.")
    return res


def csv_path(fig_path, suffix=""):
    """CSV next to a figure: <figure name><suffix>.csv."""
    p = Path(fig_path)
    return p.with_name(f"{p.stem}{suffix}.csv")


def save_report(res, keys, args):
    """schedule_summary.csv: one row per approach and period (the table printed by report)."""
    # targets in the order all hours / window / other hours; the schedule has no single all-hours target
    targets = {keys[0]: (1 - args.day_eps,) * 3, keys[1]: (1 - args.night_eps,) * 3}
    sched_t = (None, 1 - args.day_eps, 1 - args.night_eps)
    periods = ("all hours", f"{args.day_start:g}-{args.day_end:g} h", "other hours")
    rows = []
    for k, per in res.items():
        for i, (pname, st) in enumerate(zip(periods, per)):
            rows.append({"approach": k, "period": pname, "target": targets.get(k, sched_t)[i],
                         "coverage": st["cover"], "margin_au": st["margin"],
                         "margin_%_of_mean_activity": st["marg_pct"]})
    save_csv(rows, csv_path(args.out), digits=4)


def per_day(up, ev, day_rows):
    """Coverage per test day: (day index, weekday, windows, partial, all hours, window, other hours)."""
    days = np.unique(ev["day"])
    out = []
    for d in days:
        m = ev["day"] == d
        ok = ev["truth"][m] <= up[m]
        w = day_rows[m]
        out.append((int(d - days[0]), WEEKDAYS[int(ev["dow"][m][0])], int(m.sum()), bool(m.sum() < MIN_DAY_WINDOWS),
                    ok.mean(), ok[w].mean() if w.any() else np.nan, ok[~w].mean() if (~w).any() else np.nan))
    return out


def hourly(up, ev):
    """Coverage and mean margin per clock hour (0-23) of the forecast target."""
    # 10-minute slot of the day -> clock hour
    hr = ev["slot"] // (STEPS_PER_DAY // 24)
    cov = np.array([(ev["truth"][hr == h] <= up[hr == h]).mean() for h in range(24)])
    mar = np.array([(up[hr == h] - ev["pred"][hr == h]).mean() for h in range(24)])
    return cov, mar


def figure_summary(c, ev, bounds, tables, keys, args):
    """schedule_summary.png: (a) coverage and (b) margin per clock hour, (c) margin table by decile, (d) coverage per test
    day of the proposal. Also writes the data as the _hourly, _margins and _days CSVs."""
    colors = {keys[0]: "tab:green", keys[1]: "tab:purple", K_SCHED: C_UP, K_SCHED_ALL: "tab:gray"}
    styles = {keys[0]: "-", keys[1]: "-", K_SCHED: "-", K_SCHED_ALL: "--"}
    hrs = np.arange(24)
    target = np.where(in_window(hrs * (STEPS_PER_DAY // 24), args.day_start, args.day_end),
                      1 - args.day_eps, 1 - args.night_eps)
    fig, axes = plt.subplots(1, 4, figsize=(25, 5.5))

    # (a) coverage per clock hour, against the target of the schedule
    ax = axes[0]
    ax.step(np.append(hrs, 24), np.append(target, target[-1]), where="post", color="k", ls=":", lw=1.5,
            label="target of the schedule")
    for k, up in bounds.items():
        ax.plot(hrs + 0.5, hourly(up, ev)[0], "o" + styles[k], color=colors[k], ms=4, label=k)
    ax.set_xlabel("clock hour of the forecast target")
    ax.set_ylabel("coverage on test (fraction)")
    ax.set_title("(a) coverage per clock hour", fontsize=10)
    ax.set_xticks(range(0, 25, 3))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")

    # (b) mean margin per clock hour
    ax = axes[1]
    for k, up in bounds.items():
        ax.plot(hrs + 0.5, hourly(up, ev)[1], "o" + styles[k], color=colors[k], ms=4, label=k)
    ax.set_xlabel("clock hour of the forecast target")
    ax.set_ylabel("mean margin [a.u.]")
    ax.set_title("(b) margin per clock hour (smaller = more energy saved)", fontsize=10)
    ax.set_xticks(range(0, 25, 3))
    ax.grid(alpha=0.3)

    # (c) margin per decile in the two time bands; ticks = mean forecast of the decile
    ax = axes[2]
    q_day, q_night = tables
    lvl = np.array([ev["pred"][c.lb_e == b].mean() for b in range(N_BINS)])
    dec = np.arange(N_BINS)
    ax.plot(dec, q_day, "o-", color="tab:green", label=f"{args.day_start:g}-{args.day_end:g} h, {1 - args.day_eps:.0%}")
    ax.plot(dec, q_night, "o-", color="tab:purple", label=f"other hours, {1 - args.night_eps:.0%}")
    ax.set_xticks(dec)
    ax.set_xticklabels([f"{v:.0f}" for v in lvl], fontsize=8)
    ax.set_xlabel("predicted level (mean prediction of the decile) [a.u.]")
    ax.set_ylabel("margin added to the prediction [a.u.]")
    ax.set_title("(c) margin table used by the schedule", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # (d) coverage per test day of the proposal
    ax = axes[3]
    days = per_day(bounds[K_SCHED], ev, c.day_e[:, 0])
    xd = np.arange(len(days))
    lab_d = f"{args.day_start:g}-{args.day_end:g} h"
    ax.axhline(1 - args.day_eps, color="tab:green", ls=":", lw=1.2, label=f"target {lab_d}")
    ax.axhline(1 - args.night_eps, color="tab:purple", ls=":", lw=1.2, label="target other hours")
    ax.plot(xd, [r[5] for r in days], "o-", color="tab:green", label=f"proposal, {lab_d}")
    ax.plot(xd, [r[6] for r in days], "o-", color="tab:purple", label="proposal, other hours")
    ax.set_xticks(xd)
    ax.set_xticklabels([f"{r[1]}{' (partial)' if r[3] else ''}" for r in days], fontsize=8)
    ax.set_xlabel("test day")
    ax.set_ylabel("coverage on test (fraction)")
    ax.set_title("(d) coverage per test day, proposal", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")

    fig.suptitle(f"Coverage {1 - args.day_eps:.0%} between {args.day_start:g}:00 and {args.day_end:g}:00, "
                 f"{1 - args.night_eps:.0%} otherwise - horizon {args.horizon * 10} min - test set", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    prepare(args.out)
    plt.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"Saved {args.out}")

    # CSV tables with the data of the panels
    hourly_rows = []
    curves = {k: hourly(up, ev) for k, up in bounds.items()}
    for h in hrs:
        row = {"hour": int(h), "target_of_schedule": target[h]}
        for k in bounds:
            row[f"coverage | {k}"] = curves[k][0][h]
            row[f"margin_au | {k}"] = curves[k][1][h]
        hourly_rows.append(row)
    save_csv(hourly_rows, csv_path(args.out, "_hourly"), digits=4)
    save_csv([{"decile": int(b), "mean_pred_au": lvl[b], f"margin_{lab_d.replace(' ', '_')}_{1 - args.day_eps:.0%}_au": q_day[b],
               f"margin_other_hours_{1 - args.night_eps:.0%}_au": q_night[b]} for b in dec],
             csv_path(args.out, "_margins"), digits=4)
    day_rows = []
    for k, up in bounds.items():
        for d, wd, n, partial, a, w, o in per_day(up, ev, c.day_e[:, 0]):
            day_rows.append({"approach": k, "day": d, "weekday": wd, "windows": n, "partial_day": partial,
                             "coverage_all": a, f"coverage_{lab_d.replace(' ', '_')}": w, "coverage_other_hours": o})
    print(f"\ncoverage per test day of the proposal ({lab_d} / other hours):")
    for r in days:
        print(f"  day {r[0]} {r[1]}{' (partial)' if r[3] else ''}: {r[5]:.3f} / {r[6]:.3f}")
    save_csv(day_rows, csv_path(args.out, "_days"), digits=4)


def figure_busiest(ev, up, args):
    """schedule_busiest.png: true value, forecast and scheduled bound of the --n_busy busiest cells, one panel per cell.
    Also writes their coverage in the window and in the other hours to schedule_busiest.csv."""
    # cells ranked by mean true activity on the evaluation set
    order = np.argsort(ev["truth"].mean(0))[::-1]
    cells = [int(x) for x in order[:min(args.n_busy, order.size)]]
    x, tod0, dow0, place = time_axis(ev, args.start, args.length)
    # night follows the plotted time axis (grey shading), day_rows follows the evaluation windows (coverage)
    slot0 = int(ev["slot"][0]) + args.start
    night = ~in_window((slot0 + np.arange(x.size)) % STEPS_PER_DAY, args.day_start, args.day_end)
    day_rows = in_window(ev["slot"], args.day_start, args.day_end)

    fig, axes = plt.subplots(len(cells), 1, figsize=(24 if x.size > 432 else 16, 3.8 * len(cells)),
                             sharex=True, squeeze=False)
    rows = []
    for j, ax in enumerate(axes[:, 0]):
        c = cells[j]
        t, p, U = place(ev["truth"][:, c]), place(ev["pred"][:, c]), place(up[:, c])
        ax.fill_between(x, 0, 1, where=night, transform=ax.get_xaxis_transform(), color="0.85", alpha=0.5, lw=0)
        ax.plot(x, t, color=C_TRUE, lw=1.3, label="true")
        ax.plot(x, p, color=C_PRED, lw=1.3, ls="--", label="pred (ensemble mean)")
        ax.plot(x, U, color=C_UP, lw=1.2,
                label=f"pred + margin ({1 - args.day_eps:.0%} {args.day_start:g}-{args.day_end:g} h, "
                      f"{1 - args.night_eps:.0%} otherwise)")
        # coverage uses the whole evaluation set, not only the plotted steps
        ok = ev["truth"][:, c] <= up[:, c]
        rows.append({"rank": j + 1, "column": c, "mean_activity_au": ev["truth"][:, c].mean(),
                     f"coverage_{args.day_start:g}-{args.day_end:g}_h": ok[day_rows].mean(),
                     "coverage_other_hours": ok[~day_rows].mean(), "target_window": 1 - args.day_eps,
                     "target_other_hours": 1 - args.night_eps})
        ax.set_ylim(bottom=0)
        ax.set_ylabel("activity [a.u.]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
        ax.set_title(f"#{j + 1} busiest (col {c}): mean activity {ev['truth'][:, c].mean():.0f} a.u., coverage "
                     f"{ok[day_rows].mean():.3f} in {args.day_start:g}-{args.day_end:g} h / "
                     f"{ok[~day_rows].mean():.3f} otherwise", fontsize=10, pad=14)
        clock_axis(ax, x, tod0, dow0)
    axes[-1, 0].set_xlabel("time (clock) - grey = hours with the lower coverage")
    plt.tight_layout()
    prepare(args.out_busy)
    plt.savefig(args.out_busy, dpi=150)
    plt.close(fig)
    print(f"cells plotted (busiest first): {cells}")
    print(f"Saved {args.out_busy}")
    save_csv(rows, csv_path(args.out_busy), digits=4)


def run(cal, ev, args):
    """Whole analysis on loaded splits: calibrate, build the bounds, then write the tables and the two figures."""
    c = Calib(cal, ev, args)
    bounds, tables, keys = build_bounds(c, ev, args)
    save_report(report(c, ev, bounds, keys, args), keys, args)
    figure_summary(c, ev, bounds, tables, keys, args)
    figure_busiest(ev, bounds[K_SCHED], args)


def main():
    """Read the options, load the calibration and evaluation splits, run the analysis."""
    args = parse_args()
    if not (0 < args.day_eps < 1 and 0 < args.night_eps < 1):
        raise SystemExit("--day_eps and --night_eps must be in (0, 1)")
    cal, ev = load_cal_ev(args)
    print(f"\n{ev['members']} members | horizon {args.horizon * 10} min | ORIGINAL scale [a.u.] | "
          f"calibration windows {cal['pred'].shape[0]}, evaluation windows {ev['pred'].shape[0]}")
    run(cal, ev, args)


if __name__ == "__main__":
    main()