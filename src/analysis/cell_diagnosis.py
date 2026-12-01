"""
Which cells are under-covered, and why? (diagnosis of the per-cell coverage of the conformal margins)

energy_eval.py shows that the conformal margins reach the target on average in every activity decile, but a few
percent of the cells cover 5 points or more BELOW the target (eps = 0.05: about 2.7 % of the cells, the worst one
at 82 %). This script characterises those cells for the additive and the relative margin (energy_eval.py):

  - per-cell features: activity (val and test), shift test/val, forecast error (WAPE), bias, variability (CV),
    share of zeros, burstiness (p99 / median), share of the misses on the busiest day of the test;
  - does the problem PERSIST? correlation between the coverage of a cell on val (calibration, in sample) and on
    test: high = a property of the cell (heterogeneity within its level decile), low = sampling noise or shift;
  - when do the misses happen: by hour of the day and by day, low-coverage cells against the others;
  - optional spatial check (--grid_side, assumes the columns are the cells of a square grid in row-major order,
    NOT verified): are the low-coverage cells next to each other?

Saved in --out_dir (default results/costs/energy):
    cell_diagnosis_h<min>.csv    one row per cell: features and coverage (val, test) of both margins
    cell_diagnosis_h<min>.png    histogram of the coverage, val vs test coverage, coverage vs error scale, misses by hour

Usage (from the repository root; data/checkpoint options as in schedule_conformal.py):
    python src/analysis/cell_diagnosis.py --horizon 1 --eps 0.05 \
        --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import energy_eval as ee
import schedule_conformal as sc
from conformal_eval import N_BINS

KINDS = ("additive", "relative")


def parse_all(argv=None):
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--out_dir", default="results/costs/energy")
    ap.add_argument("--eps", type=float, default=0.05, help="violation rate of the margins (0.05 = 95 %% target)")
    ap.add_argument("--low_gap", type=float, default=0.05, help="a cell is 'low' if its coverage < target - gap")
    ap.add_argument("--rel_floor", type=float, default=1.0, help="a.u., floor of the relative margin")
    ap.add_argument("--grid_side", type=int, default=0,
                    help="side of the square grid of the cells for the spatial check (0 = skip; 50 for 2500 cells)")
    own, rest = ap.parse_known_args(argv)
    args = sc.parse_args(rest)
    vars(args).update(vars(own))
    return args


def estimates(cal, ev, args):
    """{kind: (cal estimate, ev estimate)} of the additive and relative margin at eps."""
    c = sc.Calib(cal, ev, args)
    q_rel = ee.relative_table(c, cal, args.eps, args.rel_floor)
    q_add = c.table(args.eps)
    return {"additive": (cal["pred"] + q_add[c.lb_c], ev["pred"] + q_add[c.lb_e]),
            "relative": (cal["pred"] + np.maximum(cal["pred"], args.rel_floor) * q_rel[c.lb_c],
                         ev["pred"] + np.maximum(ev["pred"], args.rel_floor) * q_rel[c.lb_e])}, c


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if np.std(ra) > 0 and np.std(rb) > 0 else float("nan")


def cell_features(cal, ev):
    """Per-cell features on val ('v') and test ('t')."""
    f = {}
    for tag, d in (("v", cal), ("t", ev)):
        y, p = d["truth"], d["pred"]
        mean = np.maximum(y.mean(0), 1e-9)
        f[f"mean_{tag}"] = y.mean(0)
        f[f"wape_{tag}"] = np.abs(y - p).mean(0) / mean
        f[f"under_bias_{tag}"] = (y - p).mean(0) / mean              # > 0: the forecast is below the truth
        f[f"cv_{tag}"] = y.std(0) / mean
        f[f"zero_frac_{tag}"] = (y == 0).mean(0)
        f[f"burst_{tag}"] = np.quantile(y, 0.99, axis=0) / np.maximum(np.median(y, axis=0), 1e-9)
    f["shift"] = f["mean_t"] / np.maximum(f["mean_v"], 1e-9)
    return f


def run(cal, ev, args):
    est, c = estimates(cal, ev, args)
    target = 1 - args.eps
    feats = cell_features(cal, ev)
    cell_mean = cal["truth"].mean(0)
    decile = np.searchsorted(np.quantile(cell_mean, np.linspace(0, 1, N_BINS + 1)[1:-1]), cell_mean, side="right")
    n = cell_mean.size
    cov = {k: {"v": (cal["truth"] <= est[k][0]).mean(0), "t": (ev["truth"] <= est[k][1]).mean(0)} for k in KINDS}
    miss = {k: ev["truth"] > est[k][1] for k in KINDS}               # [windows, cells]
    hour = (ev["slot"] * 24 // 144).astype(int)
    day = ev["day"] - ev["day"].min()
    out = {"target": target, "features": feats, "decile": decile, "cov": cov, "miss": miss, "hour": hour,
           "day": day, "low": {k: cov[k]["t"] < target - args.low_gap for k in KINDS}, "n": n}
    return out


FEATURES = [("mean_t", "mean activity, test"), ("shift", "mean test / mean val"), ("wape_t", "forecast error WAPE, test"),
            ("wape_v", "forecast error WAPE, val"), ("under_bias_t", "under-forecast bias / mean, test"),
            ("under_bias_v", "under-forecast bias / mean, val"), ("cv_t", "variability CV, test"),
            ("zero_frac_t", "share of zeros, test"), ("burst_t", "burstiness p99 / median, test")]


def print_report(r, args):
    target = r["target"]
    print(f"\n##### eps = {args.eps:g} (target {100 * target:.0f}%), low = coverage < {100 * (target - args.low_gap):.0f}%")
    for k in KINDS:
        low = r["low"][k]
        ct, cv = r["cov"][k]["t"], r["cov"][k]["v"]
        print(f"\n=== {k} margin: {int(low.sum())} of {r['n']} cells low ({100 * low.mean():.1f}%) | "
              f"coverage on test: mean {100 * ct.mean():.1f}%, worst {100 * ct.min():.1f}% ===")
        print(f"coverage of the cell on val (calibration, in sample) against test: Spearman {spearman(cv, ct):+.2f}; "
              f"among the low cells the val coverage is {100 * cv[low].mean():.1f}% (all cells {100 * cv.mean():.1f}%)")
        print("low cells by activity decile (0 = quietest): " +
              " ".join(f"{g}:{int((low & (r['decile'] == g)).sum())}" for g in range(N_BINS)))
        print(f"{'feature':36s} {'low (median)':>13s} {'others (median)':>16s} {'Spearman with test coverage':>28s}")
        for key, label in FEATURES:
            v = r["features"][key]
            print(f"{label:36s} {np.median(v[low]):13.3f} {np.median(v[~low]):16.3f} {spearman(v, ct):28.2f}")
        m = r["miss"][k]
        day_share = [m[r["day"] == d][:, low].sum() / max(m[:, low].sum(), 1) for d in np.unique(r["day"])]
        day_share_oth = [m[r["day"] == d][:, ~low].sum() / max(m[:, ~low].sum(), 1) for d in np.unique(r["day"])]
        print("share of the misses by day of the test, low cells: " + " ".join(f"{100 * x:.0f}%" for x in day_share) +
              " | others: " + " ".join(f"{100 * x:.0f}%" for x in day_share_oth))
        hrs = [m[r["hour"] == h][:, low].sum() for h in range(24)]
        hrs_oth = [m[r["hour"] == h][:, ~low].sum() for h in range(24)]
        top = np.argsort(hrs)[::-1][:3]
        print("hours with most misses of the low cells: " +
              ", ".join(f"{h}h ({100 * hrs[h] / max(sum(hrs), 1):.0f}%)" for h in top) +
              f" | others: {', '.join(f'{h}h ({100 * hrs_oth[h] / max(sum(hrs_oth), 1):.0f}%)' for h in np.argsort(hrs_oth)[::-1][:3])}")
        if args.grid_side and args.grid_side ** 2 == r["n"]:
            side = args.grid_side
            grid = low.reshape(side, side)
            nb = np.zeros((side, side))
            cnt = np.zeros((side, side))
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                sh = np.roll(grid, (dr, dc), axis=(0, 1)).astype(float)
                valid = np.ones((side, side))
                if dr == 1: valid[0, :] = 0
                if dr == -1: valid[-1, :] = 0
                if dc == 1: valid[:, 0] = 0
                if dc == -1: valid[:, -1] = 0
                nb += sh * valid
                cnt += valid
            frac_nb = nb[grid].sum() / max(cnt[grid].sum(), 1)
            print(f"spatial check (assumes a {side}x{side} row-major grid): neighbours of a low cell that are low "
                  f"{100 * frac_nb:.1f}% (all cells {100 * low.mean():.1f}%)")
    a, b = r["low"]["additive"], r["low"]["relative"]
    print(f"\nlow cells in both margins: {int((a & b).sum())} (additive only {int((a & ~b).sum())}, "
          f"relative only {int((~a & b).sum())})")


def save_csv(r, args, path):
    names = ["cell", "decile"] + list(r["features"].keys())
    rows = []
    for i in range(r["n"]):
        row = {"cell": i, "decile": int(r["decile"][i]), **{k: float(v[i]) for k, v in r["features"].items()}}
        for k in KINDS:
            row[f"cov_val_{k}"] = float(r["cov"][k]["v"][i])
            row[f"cov_test_{k}"] = float(r["cov"][k]["t"][i])
            row[f"low_{k}"] = bool(r["low"][k][i])
        rows.append(row)
    sc.prepare(path)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {path}")


def figure(r, args, path):
    k = "relative"
    low = r["low"][k]
    ct, cv = 100 * r["cov"][k]["t"], 100 * r["cov"][k]["v"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    ax.hist(ct, bins=50, color="tab:green", alpha=0.8)
    ax.axvline(100 * r["target"], color="black", ls=":")
    ax.set(title=f"coverage of each cell on test ({k} margin, target {100 * r['target']:.0f}%)",
           xlabel="coverage [%]", ylabel="cells")
    ax = axes[0, 1]
    ax.scatter(cv, ct, s=6, alpha=0.4, color="tab:green")
    ax.scatter(cv[low], ct[low], s=10, color="tab:red", label="low on test")
    ax.axhline(100 * r["target"], color="black", ls=":")
    ax.axvline(100 * r["target"], color="black", ls=":")
    ax.set(title=f"coverage on val vs test (Spearman {spearman(cv, ct):+.2f})", xlabel="coverage on val [%]",
           ylabel="coverage on test [%]")
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    ax.scatter(r["features"]["wape_t"], ct, s=6, alpha=0.4, color="tab:green")
    ax.scatter(r["features"]["wape_t"][low], ct[low], s=10, color="tab:red")
    ax.set(title="coverage vs forecast error of the cell", xlabel="WAPE on test", ylabel="coverage on test [%]",
           xscale="log")
    ax = axes[1, 1]
    m = r["miss"][k]
    hrs = np.array([m[r["hour"] == h][:, low].sum() for h in range(24)], float)
    oth = np.array([m[r["hour"] == h][:, ~low].sum() for h in range(24)], float)
    ax.plot(range(24), 100 * hrs / max(hrs.sum(), 1), "o-", color="tab:red", label="low cells")
    ax.plot(range(24), 100 * oth / max(oth.sum(), 1), "o-", color="tab:blue", label="other cells")
    ax.set(title="share of the misses by hour of the day", xlabel="hour", ylabel="% of the misses")
    ax.legend(fontsize=8)
    for a in axes.ravel():
        a.grid(alpha=0.3)
    fig.tight_layout()
    sc.prepare(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    args = parse_all()
    os.makedirs(args.out_dir, exist_ok=True)
    cal, ev = sc.load_cal_ev(args)
    print(f"\n##### horizon {args.horizon * 10} min | evaluation windows {ev['pred'].shape[0]} x {ev['pred'].shape[1]} cells")
    r = run(cal, ev, args)
    print_report(r, args)
    save_csv(r, args, os.path.join(args.out_dir, f"cell_diagnosis_h{args.horizon * 10}.csv"))
    figure(r, args, os.path.join(args.out_dir, f"cell_diagnosis_h{args.horizon * 10}.png"))


if __name__ == "__main__":
    main()
