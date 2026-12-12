"""
Draws the conformal-by-level bound at several target coverages (70-95 %) on the 5 busiest cells, to show the limit of
the marginal guarantee: these cells stay below target at every level.

Results: overall coverage per level (printed); results/figures/conformal/busiest_levels.png (one panel per cell: truth,
forecast, one bound per level with the coverage of that cell) and, next to it, busiest_levels.csv (coverage of each
plotted cell and of all cells, per target). RESULTS_ANALYSIS.md section 4.

Run: python src/plotting/busiest_levels.py --horizon 1 [--levels 0.95 0.90] [--n_busy 5] \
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
from conformal_eval import add_common_args, level_bound, load_cal_ev, time_axis

C_TRUE, C_PRED = "tab:blue", "tab:orange"


def parse_args():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--levels", type=float, nargs="+", default=[0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
                    help="target coverages to draw")
    ap.add_argument("--n_busy", type=int, default=5, help="number of busiest cells")
    ap.add_argument("--start", type=int, default=0, help="first time step to plot")
    ap.add_argument("--length", type=int, default=None, help="number of time steps (default: all)")
    ap.add_argument("--out", default="results/figures/conformal/busiest_levels.png")
    return ap.parse_args()


def plot(cal, ev, args):
    levels = sorted(args.levels)
    h_min = args.horizon * 10
    order = np.argsort(ev["truth"].mean(0))[::-1]        # busiest first
    cells = [int(c) for c in order[:min(args.n_busy, order.size)]]
    bounds = {lev: level_bound(cal, ev, 1 - lev) for lev in levels}
    x, tod0, dow0, place = time_axis(ev, args.start, args.length)

    cmap = plt.get_cmap("Reds")
    shade = {lev: cmap(0.30 + 0.65 * k / max(len(levels) - 1, 1)) for k, lev in enumerate(levels)}

    fig, axes = plt.subplots(len(cells), 1, figsize=(24 if x.size > 432 else 16, 3.8 * len(cells)),
                             sharex=True, squeeze=False)
    for j, ax in enumerate(axes[:, 0]):
        c = cells[j]
        t, p = place(ev["truth"][:, c]), place(ev["pred"][:, c])
        ax.fill_between(x, p, place(bounds[levels[-1]][:, c]), color=shade[levels[-1]], alpha=0.10, lw=0)
        ax.plot(x, t, color=C_TRUE, lw=1.3, label="true", zorder=3)
        ax.plot(x, p, color=C_PRED, lw=1.3, ls="--", label="pred (ensemble mean)", zorder=4)
        for lev in levels:
            cov = (ev["truth"][:, c] <= bounds[lev][:, c]).mean()
            ax.plot(x, place(bounds[lev][:, c]), color=shade[lev], lw=1.0,
                    label=f"{lev:.0%} (cell coverage {cov:.3f})", zorder=2)
        mae = np.abs(ev["truth"][:, c] - ev["pred"][:, c]).mean()
        ax.set_ylim(bottom=0)
        ax.set_ylabel("activity [a.u.]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper right", ncol=4)
        ax.set_title(f"#{j + 1} busiest (col {c}): mean activity {ev['truth'][:, c].mean():.0f}, MAE {mae:.1f} "
                     f"(h={h_min} min, all evaluated windows; values in a.u.)", fontsize=10, pad=14)
        clock_axis(ax, x, tod0, dow0)
    axes[-1, 0].set_xlabel("time (clock)")
    plt.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=150)
    plt.close(fig)

    print("overall test coverage (all cells):")
    for lev in levels:
        print(f"  target {lev:.0%}: {(ev['truth'] <= bounds[lev]).mean():.3f}")
    print(f"cells plotted (column index, busiest first): {cells}")
    print(f"Saved {args.out}")
    rows = [{"rank": "all cells", "column": "", "mean_activity_au": ev["truth"].mean(),
             **{f"coverage_{lev:.0%}": (ev["truth"] <= bounds[lev]).mean() for lev in levels}}]
    for j, c in enumerate(cells):
        rows.append({"rank": j + 1, "column": c, "mean_activity_au": ev["truth"][:, c].mean(),
                     **{f"coverage_{lev:.0%}": (ev["truth"][:, c] <= bounds[lev][:, c]).mean() for lev in levels}})
    save_csv(rows, Path(args.out).with_suffix(".csv"), digits=4)


def main():
    args = parse_args()
    if not all(0.5 < c < 1 for c in args.levels):
        raise SystemExit("--levels must be coverages in (0.5, 1), e.g. 0.70 0.95")
    plot(*load_cal_ev(args), args)


if __name__ == "__main__":
    main()
