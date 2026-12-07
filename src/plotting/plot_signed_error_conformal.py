"""
Signed error of the conformal upper bound (bound - true) over the whole evaluated test period, same layout as
plot_signed_error.py, with the STID error (pred - true) drawn for comparison.

  bound error = (STID + conformal margin by level) - true
      positive (red)  = the bound is above the true traffic: covered, the difference is the margin paid
      negative (blue) = the bound is below the true traffic: a VIOLATION, the depth is the unmet traffic
  top    : error over time, all evaluated windows (grey dashed: STID error pred - true)
  bottom : the same error folded on the 24 h clock and averaged over the days
           left  = mean over ALL days (grey dashed: STID)
           right = mean over weekdays only (Saturday/Sunday excluded), all-days mean dashed

Default series: mean error over all cells. Use --cell N for a single cell. Units are the original scale [a.u.].
NOTE: averaging over cells lets violations (negative) and margins (positive) cancel: the mean of the bound error is
NOT a measure of coverage. The coverage of the plotted series and its worst hours are printed.

Calibration on the val split, plot on the test split (same setup as conformal_eval.py).

Usage (from the repository root):
    python src/plotting/plot_signed_error_conformal.py --horizon 1 \
        --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
    python src/plotting/plot_signed_error_conformal.py --level 0.90 --cell 1800 \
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))  # analyse_result.py, conformal_eval.py
from analyse_result import STEP_H, STEPS_PER_DAY, WEEKDAYS, clock_axis
from conformal_eval import N_BINS, conf_q, load_split, subset


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", default="checkpoints/STID_MILAN/seed*/*", help="runs of the EVALUATION split (test)")
    ap.add_argument("--data", default="datasets/MILAN", help="dataset of the EVALUATION split (test)")
    ap.add_argument("--cal_ckpts", default=None, help="runs of the CALIBRATION split (e.g. val view)")
    ap.add_argument("--cal_data", default=None, help="dataset view of the calibration split")
    ap.add_argument("--input_len", type=int, default=144)
    ap.add_argument("--output_len", type=int, default=12)
    ap.add_argument("--horizon", type=int, default=1, help="1..output_len (x10 min ahead)")
    ap.add_argument("--cal_frac", type=float, default=0.5, help="only used without --cal_data")
    ap.add_argument("--exclude", type=int, nargs="*", default=[])
    ap.add_argument("--csv", default="milan_raw.csv")
    ap.add_argument("--level", type=float, default=0.95, help="target coverage of the bound (0.95 = eps 0.05)")
    ap.add_argument("--cell", type=int, default=None, help="single column index; default: mean over all cells")
    ap.add_argument("--out", default="results/figures/accuracy/signed_error_conformal.png")
    return ap.parse_args()


def to_full(v, idx, n):
    """Put windows on a regular time grid, NaN where windows were dropped (lines break at gaps)."""
    full = np.full(n, np.nan, dtype=np.float32)
    full[idx] = v
    return full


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


def bound(cal, ev, level):
    """Conformal-by-level additive upper bound on the whole evaluation set [windows, cells]."""
    edges = np.quantile(cal["pred"], np.linspace(0, 1, N_BINS + 1)[1:-1])
    lb_c = np.searchsorted(edges, cal["pred"], side="right")
    lb_e = np.searchsorted(edges, ev["pred"], side="right")
    res_c = cal["truth"] - cal["pred"]
    qb = np.array([conf_q(res_c[lb_c == b], 1 - level) for b in range(N_BINS)])
    return ev["pred"] + qb[lb_e]


def fold(vec, day, slot, n_days):
    """E[d, s] = value of day d at clock slot s (NaN where missing)."""
    E = np.full((n_days, STEPS_PER_DAY), np.nan, dtype=np.float32)
    E[day, slot] = vec
    return E


def main():
    args = parse_args()
    if not 0.5 < args.level < 1:
        raise SystemExit("--level must be a coverage in (0.5, 1), e.g. 0.95")
    ev = load_split(args.data, args.ckpts, args, "evaluation")
    if args.cal_data:
        if not args.cal_ckpts:
            raise SystemExit("--cal_data needs --cal_ckpts")
        cal = load_split(args.cal_data, args.cal_ckpts, args, "calibration")
        if cal["members"] != ev["members"]:
            raise SystemExit("different number of members between calibration and evaluation")
    else:
        cut = int(ev["pred"].shape[0] * args.cal_frac)
        cal, ev = subset(ev, slice(0, cut)), subset(ev, slice(cut, ev["pred"].shape[0]))
        print(f"FALLBACK: calibration = first {args.cal_frac:.0%} of test, evaluation = the rest")

    up = bound(cal, ev, args.level)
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

    # --- time axes (windows placed on a regular grid, NaN at gaps) ---
    u = ev["day"] * STEPS_PER_DAY + ev["slot"]
    idx = u - u.min()
    n = int(idx.max()) + 1
    full_b, full_p = to_full(vb, idx, n), to_full(vp, idx, n)
    x = np.arange(n) * STEP_H
    tod0 = int(ev["slot"][0]) * STEP_H % 24
    dow0 = int(ev["dow"][0])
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

    # --- figure ---
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 2)
    ax_t = fig.add_subplot(gs[0, :])
    ax_a = fig.add_subplot(gs[1, 0])
    ax_w = fig.add_subplot(gs[1, 1], sharey=ax_a)

    bias, mae, cover = np.nanmean(full_b), np.nanmean(np.abs(full_b)), 1 - float(viol.mean())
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

    # --- numbers ---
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
