"""
Shows one cell per activity decile (deciles of the mean activity on val; default the busiest cell of each) with truth,
STID forecast and the conformal-by-level bound, to show what the bound looks like from quiet to busy cells.

Results: results/figures/conformal/decile_representation.png (10 panels, first 3 days by default) and, next to it,
decile_representation.csv (mean activity, MAE and coverage of each plotted cell over the whole test, plus all cells).
RESULTS_ANALYSIS.md section 4.

Run: python src/plotting/decile_representation.py --horizon 1 [--level 0.95] [--pick last|median|first] \
         --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from analyse_result import clock_axis, save_csv
from conformal_eval import N_BINS, add_common_args, level_bound, load_cal_ev, time_axis

C_TRUE, C_PRED, C_BOUND = "tab:blue", "tab:orange", "tab:red"


def parse_args():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--level", type=float, default=0.95, help="target coverage of the bound (0.95 = eps 0.05)")
    ap.add_argument("--pick", choices=["last", "median", "first"], default="last",
                    help="which cell of each decile (sorted by mean activity on val): last = busiest of the decile")
    ap.add_argument("--start", type=int, default=0, help="first time step to plot")
    ap.add_argument("--length", type=int, default=432, help="number of time steps (default 432 = 3 days; 0 = all)")
    ap.add_argument("--out", default="results/figures/conformal/decile_representation.png")
    return ap.parse_args()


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


def plot(cal, ev, args):
    h_min = args.horizon * 10
    cells, decile = pick_cells(cal, args.pick)
    up = level_bound(cal, ev, 1 - args.level)
    cell_cov = (ev["truth"] <= up).mean(0)
    x, tod0, dow0, place = time_axis(ev, args.start, args.length)

    fig, axes = plt.subplots(N_BINS, 1, figsize=(24 if x.size > 432 else 16, 3.0 * N_BINS), sharex=True, squeeze=False)
    for g, ax in enumerate(axes[:, 0]):
        c = cells[g]
        t, p, U = place(ev["truth"][:, c]), place(ev["pred"][:, c]), place(up[:, c])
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
    rows = [{"decile": "all cells", "column": "", "mean_activity_au": ev["truth"].mean(),
             "MAE_au": np.abs(ev["truth"] - ev["pred"]).mean(), "coverage": (ev["truth"] <= up).mean(),
             "target": args.level}]
    for g, c in enumerate(cells):
        mae = np.abs(ev["truth"][:, c] - ev["pred"][:, c]).mean()
        print(f"{g:6d} {c:5d} {ev['truth'][:, c].mean():10.1f} {mae:8.2f} {cell_cov[c]:9.3f}")
        rows.append({"decile": g, "column": c, "mean_activity_au": ev["truth"][:, c].mean(), "MAE_au": mae,
                     "coverage": cell_cov[c], "target": args.level})
    print(f"Saved {args.out}")
    save_csv(rows, Path(args.out).with_suffix(".csv"), digits=4)


def main():
    args = parse_args()
    if not 0.5 < args.level < 1:
        raise SystemExit("--level must be a coverage in (0.5, 1), e.g. 0.95")
    plot(*load_cal_ev(args), args)


if __name__ == "__main__":
    main()
