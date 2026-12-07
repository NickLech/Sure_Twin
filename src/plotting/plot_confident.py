"""
Plots truth, forecast and the conformal-by-level bound for the busiest, the median and a quiet (5th percentile) cell,
to show that typical cells are covered on target while the busiest one is below it.

Results: overall coverage (printed); results/figures/conformal/confident_pred.png (one panel per cell, with its
coverage and mean margin). RESULTS_ANALYSIS.md section 4.

Run: python src/plotting/plot_confident.py --horizon 1 --eps 0.05 \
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
from analyse_result import clock_axis
from conformal_eval import add_common_args, level_bound, load_cal_ev, time_axis

C_TRUE, C_PRED, C_UP = "tab:blue", "tab:orange", "tab:red"


def parse_args():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--eps", type=float, default=0.05, help="target violation rate (0.05 = 95%% coverage)")
    ap.add_argument("--start", type=int, default=0, help="first time step to plot")
    ap.add_argument("--length", type=int, default=None, help="number of time steps (default: all)")
    ap.add_argument("--out_pred", default="results/figures/conformal/confident_pred.png")
    return ap.parse_args()


def draw(ev, up, cells, labels, h_min, eps, start, length, path):
    ok = ev["truth"] <= up
    x, tod0, dow0, place = time_axis(ev, start, length)

    fig, axes = plt.subplots(len(cells), 1, figsize=(24 if x.size > 432 else 16, 3.6 * len(cells)),
                             sharex=True, squeeze=False)
    for j, ax in enumerate(axes[:, 0]):
        c = cells[j]
        t, p, U = place(ev["truth"][:, c]), place(ev["pred"][:, c]), place(up[:, c])
        ax.plot(x, t, color=C_TRUE, lw=1.3, label="true")
        ax.plot(x, p, color=C_PRED, lw=1.3, ls="--", label="pred (ensemble mean)")
        ax.plot(x, U, color=C_UP, lw=1.2, label=f"pred + conformal margin ({1 - eps:.0%} target)")
        ax.set_ylim(bottom=0)
        ax.set_ylabel("activity [a.u.]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
        mae = np.abs(ev["truth"][:, c] - ev["pred"][:, c]).mean()
        ax.set_title(f"{labels[j]} (col {c}): mean activity {ev['truth'][:, c].mean():.0f}, MAE {mae:.1f}, "
                     f"coverage {ok[:, c].mean():.3f}, mean margin {(up[:, c] - ev['pred'][:, c]).mean():.1f} "
                     f"(h={h_min} min, all evaluated windows; values in a.u.)", fontsize=10, pad=14)
        clock_axis(ax, x, tod0, dow0)
    axes[-1, 0].set_xlabel("time (clock)")
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"cells plotted: {dict(zip(labels, cells))}")
    print(f"Saved {path}")


def make_figures(cal, ev, args):
    h_min = args.horizon * 10
    up = level_bound(cal, ev, args.eps)
    print(f"overall test coverage {(ev['truth'] <= up).mean():.3f} (target {1 - args.eps:.0%})")

    order = np.argsort(ev["truth"].mean(0))              # ascending mean activity
    N = order.size
    # 5th percentile instead of the quietest cell, which has no traffic at all
    cells = [int(order[-1]), int(order[N // 2]), int(order[int(0.05 * N)])]
    draw(ev, up, cells, ["busiest", "median", "quiet (p5)"], h_min, args.eps, args.start, args.length, args.out_pred)


def main():
    args = parse_args()
    if not 0 < args.eps < 1:
        raise SystemExit("--eps must be in (0, 1)")
    make_figures(*load_cal_ev(args), args)


if __name__ == "__main__":
    main()