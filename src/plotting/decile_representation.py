"""
One representative cell per activity decile (default: the LAST one of each decile, i.e. the busiest cell inside it):
true traffic against the STID forecast and the conformal-by-level upper bound. Saves ONE png
(default results/figures/conformal/decile_representation.png), 10 panels, decile 0 (quietest) on top.

  blue   = real activity
  orange = STID prediction (ensemble mean), dashed
  red    = prediction + conformal margin by level (additive, one margin per predicted-level decile), shaded in between

The activity deciles are those of the MEAN activity of each cell on the calibration split (val), as in
energy_eval.py / cell_diagnosis.py. Within a decile the cells are sorted by that mean: "last" = highest, "first" =
lowest, "median" = the middle one. The coverage of each cell is computed over ALL evaluated test windows (not only the
plotted ones) and written in the title next to the target.

Calibration on the val split, plot on the test split (same setup as conformal_eval.py).

Usage (from the repository root):
    python src/plotting/decile_representation.py --horizon 1 \
        --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
    python src/plotting/decile_representation.py --level 0.90 --start 0 --length 288      # 90 %, first 2 days
    python src/plotting/decile_representation.py --pick median

--horizon is 1-based (1 = 10 min ahead, 3 = 30 min). Original scale [a.u.].
Needs only analyse_result.py and conformal_eval.py (in src/analysis/).
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))  # analyse_result.py, conformal_eval.py
from analyse_result import STEP_H, STEPS_PER_DAY, clock_axis
from conformal_eval import N_BINS, conf_q, load_split, subset

C_TRUE, C_PRED, C_BOUND = "tab:blue", "tab:orange", "tab:red"


def parse_args():
    ap = argparse.ArgumentParser()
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
    ap.add_argument("--level", type=float, default=0.95, help="target coverage of the bound (0.95 = eps 0.05)")
    ap.add_argument("--pick", choices=["last", "median", "first"], default="last",
                    help="which cell of each decile (sorted by mean activity on val): last = busiest of the decile")
    ap.add_argument("--start", type=int, default=0, help="first time step to plot")
    ap.add_argument("--length", type=int, default=432, help="number of time steps (default 432 = 3 days; 0 = all)")
    ap.add_argument("--out", default="results/figures/conformal/decile_representation.png")
    return ap.parse_args()


def to_full(v, idx, n):
    """Place windows on a regular time grid, NaN where windows were dropped (line breaks at gaps)."""
    full = np.full(n, np.nan)
    full[idx] = v
    return full


def pick_cells(cal, pick):
    """One cell per activity decile of the val mean activity. Returns (cells, decile of every cell)."""
    mean = cal["truth"].mean(0)
    decile = np.searchsorted(np.quantile(mean, np.linspace(0, 1, N_BINS + 1)[1:-1]), mean, side="right")
    cells = []
    for g in range(N_BINS):
        members = np.flatnonzero(decile == g)
        members = members[np.argsort(mean[members])]          # ascending mean activity
        cells.append(int(members[{"last": -1, "first": 0, "median": len(members) // 2}[pick]]))
    return cells, decile


def bound(cal, ev, level):
    """Conformal-by-level additive upper bound on the whole evaluation set [windows, cells]."""
    edges = np.quantile(cal["pred"], np.linspace(0, 1, N_BINS + 1)[1:-1])
    lb_c = np.searchsorted(edges, cal["pred"], side="right")
    lb_e = np.searchsorted(edges, ev["pred"], side="right")
    res_c = cal["truth"] - cal["pred"]
    qb = np.array([conf_q(res_c[lb_c == b], 1 - level) for b in range(N_BINS)])
    return ev["pred"] + qb[lb_e]


def plot(cal, ev, args):
    h_min = args.horizon * 10
    cells, decile = pick_cells(cal, args.pick)
    up = bound(cal, ev, args.level)
    cell_cov = (ev["truth"] <= up).mean(0)

    u = ev["day"] * STEPS_PER_DAY + ev["slot"]           # absolute time step of each window
    idx = u - u.min()
    n = int(idx.max()) + 1
    a = args.start
    if a >= n:
        raise ValueError(f"--start must be < {n}")
    b = n if args.length in (None, 0) else min(a + args.length, n)
    x = np.arange(a, b) * STEP_H
    tod0 = (int(ev["slot"][0]) + a) * STEP_H % 24
    dow0 = int(ev["dow"][0]) + (int(ev["slot"][0]) + a) // STEPS_PER_DAY

    fig, axes = plt.subplots(N_BINS, 1, figsize=(24 if (b - a) > 432 else 16, 3.0 * N_BINS), sharex=True, squeeze=False)
    for g, ax in enumerate(axes[:, 0]):
        c = cells[g]
        t = to_full(ev["truth"][:, c], idx, n)[a:b]
        p = to_full(ev["pred"][:, c], idx, n)[a:b]
        U = to_full(up[:, c], idx, n)[a:b]
        ax.fill_between(x, p, U, color=C_BOUND, alpha=0.12, lw=0)
        ax.plot(x, t, color=C_TRUE, lw=1.3, label="true traffic", zorder=3)
        ax.plot(x, p, color=C_PRED, lw=1.3, ls="--", label="STID (ensemble mean)", zorder=4)
        ax.plot(x, U, color=C_BOUND, lw=1.1, label=f"STID + conformal margin ({args.level:.0%})", zorder=2)
        mae = np.abs(ev["truth"][:, c] - ev["pred"][:, c]).mean()
        ax.set_ylim(bottom=0)
        ax.set_ylabel("activity [a.u.]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper right", ncol=3)
        ax.set_title(f"decile {g} ({args.pick} cell, col {c}): mean activity {ev['truth'][:, c].mean():.0f}, "
                     f"MAE {mae:.1f}, coverage of the cell {cell_cov[c]:.3f} (target {args.level:.2f}) "
                     f"(h={h_min} min; values in a.u.)", fontsize=10, pad=14)
        clock_axis(ax, x, tod0, dow0)
    axes[-1, 0].set_xlabel("time (clock)")
    plt.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=150)
    plt.close(fig)

    print(f"overall test coverage (all cells): {(ev['truth'] <= up).mean():.3f} (target {args.level:.2f})")
    print(f"{'decile':>6s} {'col':>5s} {'mean act.':>10s} {'MAE':>8s} {'coverage':>9s}")
    for g, c in enumerate(cells):
        print(f"{g:6d} {c:5d} {ev['truth'][:, c].mean():10.1f} {np.abs(ev['truth'][:, c] - ev['pred'][:, c]).mean():8.2f} "
              f"{cell_cov[c]:9.3f}")
    print(f"Saved {args.out}")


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
    plot(cal, ev, args)


if __name__ == "__main__":
    main()
