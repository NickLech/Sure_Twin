"""
Same layout as plot_signed_error.py for the conformal-by-level bound: bound - true (red = margin paid, blue =
violation), with the STID error dashed, to show where the margin is spent and where it is not enough. The mean over
cells lets margins and violations cancel, so coverage is printed separately.

Results: coverage, mean margin and the 3 hours with the lowest coverage (printed);
results/figures/accuracy/signed_error_conformal.png. RESULTS_ANALYSIS.md section 4.

Run: python src/plotting/plot_signed_error_conformal.py --horizon 1 [--level 0.95] [--cell 1800] \
         --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
"""
import argparse
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from analyse_result import STEP_H, STEPS_PER_DAY, WEEKDAYS, clock_axis
from conformal_eval import add_common_args, level_bound, load_cal_ev, time_axis


def parse_args():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--level", type=float, default=0.95, help="target coverage of the bound (0.95 = eps 0.05)")
    ap.add_argument("--cell", type=int, default=None, help="single column index; default: mean over all cells")
    ap.add_argument("--out", default="results/figures/accuracy/signed_error_conformal.png")
    return ap.parse_args()


def hhmm(slot):
    m = int(slot) * 10
    return f"{m // 60:02d}:{m % 60:02d}"


def signed_fill(ax, x, y):
    """Line + red/blue fill depending on the sign of y (NaN-safe)."""
    fin = np.isfinite(y)
    y0 = np.where(fin, y, 0.0)
    ax.plot(x, y, color="0.25", lw=1.0)
    ax.fill_between(x, 0, y0, where=fin & (y0 > 0), color="tab:red", alpha=0.35, lw=0, interpolate=True)
    ax.fill_between(x, 0, y0, where=fin & (y0 < 0), color="tab:blue", alpha=0.35, lw=0, interpolate=True)
    ax.axhline(0, color="k", lw=0.8)
    ax.grid(alpha=0.3)


def fold(vec, day, slot, n_days):
    """E[d, s] = value of day d at clock slot s (NaN where missing)."""
    E = np.full((n_days, STEPS_PER_DAY), np.nan, dtype=np.float32)
    E[day, slot] = vec
    return E


def main():
    args = parse_args()
    if not 0.5 < args.level < 1:
        raise SystemExit("--level must be a coverage in (0.5, 1), e.g. 0.95")
    cal, ev = load_cal_ev(args)

    up = level_bound(cal, ev, 1 - args.level)
    err_b = up - ev["truth"]                              # positive = bound above truth (covered)
    err_p = ev["pred"] - ev["truth"]                      # STID, as in plot_signed_error.py
    N = err_b.shape[1]
    if args.cell is None:
        vb, vp, label = err_b.mean(1), err_p.mean(1), "all cells (mean per cell)"
        viol = (ev["truth"] > up).mean(1)                 # share of cells in violation at each window
    else:
        if not 0 <= args.cell < N:
            raise ValueError(f"--cell must be in 0..{N - 1}")
        vb, vp, label = err_b[:, args.cell], err_p[:, args.cell], f"cell col {args.cell}"
        viol = (ev["truth"][:, args.cell] > up[:, args.cell]).astype(float)

    x, tod0, dow0, place = time_axis(ev)
    full_b, full_p = place(vb), place(vp)
    day = (ev["day"] - ev["day"].min()).astype(int)
    slot = ev["slot"].astype(int)
    n_days = int(day.max()) + 1
    days_present = np.unique(day)
    dow_day = np.zeros(n_days, int)
    dow_day[day] = ev["dow"]
    dow = dow_day[days_present]
    is_wd = dow < 5                                       # Sat/Sun excluded

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        Eb, Ep = fold(vb, day, slot, n_days)[days_present], fold(vp, day, slot, n_days)[days_present]
        mean_all, mean_wd, mean_all_p = np.nanmean(Eb, axis=0), np.nanmean(Eb[is_wd], axis=0), np.nanmean(Ep, axis=0)

    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 2)
    ax_t = fig.add_subplot(gs[0, :])
    ax_a = fig.add_subplot(gs[1, 0])
    ax_w = fig.add_subplot(gs[1, 1], sharey=ax_a)

    bias, cover = np.nanmean(full_b), 1 - float(viol.mean())
    signed_fill(ax_t, x, full_b)
    ax_t.plot(x, full_p, color="0.5", lw=0.8, ls="--", label="STID error (pred - true)")
    ax_t.legend(fontsize=8, loc="upper right")
    ax_t.set_ylabel("error = bound - true [a.u.]")
    ax_t.set_title(f"{label} - signed error of the conformal bound ({args.level:.0%}, horizon {args.horizon * 10} min)\n"
                   f"mean margin paid {bias:+.2f} a.u.  |  coverage {cover:.3f} (target {args.level:.2f})  "
                   f"(red = bound above true, blue = violation)", fontsize=10, pad=16)
    clock_axis(ax_t, x, tod0, dow0)

    xs = np.arange(STEPS_PER_DAY) * STEP_H
    wd_names = f"{WEEKDAYS[dow[is_wd][0]]}-{WEEKDAYS[dow[is_wd][-1]]}" if is_wd.any() else "none"
    all_names = f"{WEEKDAYS[dow[0]]}-{WEEKDAYS[dow[-1]]}"
    n_d, n_wd = len(days_present), int(is_wd.sum())

    signed_fill(ax_a, xs, mean_all)
    ax_a.plot(xs, mean_all_p, color="0.5", lw=1.2, ls="--", label="STID (pred - true)")
    ax_a.legend(fontsize=8, loc="best")
    ax_a.set_title(f"mean of {n_d} days ({all_names})", fontsize=10)

    signed_fill(ax_w, xs, mean_wd)
    ax_w.lines[0].set_label(f"mean of {n_wd} weekdays ({wd_names})")
    ax_w.plot(xs, mean_all, color="tab:orange", lw=1.6, ls="--", label=f"mean of {n_d} days ({all_names})")
    ax_w.set_title(f"weekdays ({wd_names}) vs all days ({all_names})", fontsize=10)
    handles, labels = ax_w.get_legend_handles_labels()
    ax_w.legend(dict(zip(labels, handles)).values(), dict(zip(labels, handles)).keys(), fontsize=8, loc="best")

    for ax in (ax_a, ax_w):
        ax.set_xlim(0, 24)
        ax.set_xticks(range(0, 25, 3))
        ax.set_xticklabels([f"{t:02d}:00" for t in range(0, 25, 3)], fontsize=8)
        ax.set_xlabel("time of day")
    ax_a.set_ylabel("mean error = bound - true [a.u.]")

    print(f"{label}: coverage {cover:.3f} (target {args.level:.2f}), mean margin paid {bias:+.2f} a.u., "
          f"STID bias {np.nanmean(full_p):+.2f} a.u.")
    for name, m in [("all days", mean_all), ("weekdays", mean_wd)]:
        w = int(np.nanargmax(np.abs(m)))
        print(f"{name:10s} largest mean error {m[w]:+.2f} a.u. at {hhmm(w)}")
    hour = (slot * 24 // STEPS_PER_DAY).astype(int)
    cov_h = np.array([1 - viol[hour == h].mean() if (hour == h).any() else np.nan for h in range(24)])
    worst = np.argsort(np.nan_to_num(cov_h, nan=9))[:3]
    print("hours with the lowest coverage: " + ", ".join(f"{h:02d}h ({100 * cov_h[h]:.1f}%)" for h in worst))

    plt.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=110)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
