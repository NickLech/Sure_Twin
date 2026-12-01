"""
Candidate fixes for the cells that the adopted margin under-covers (see cell_diagnosis.py and section 10.1 of
results/RESULTS_ANALYSIS.md): 68 of the 2500 cells (2.7 %) cover more than 5 points below the 95 % target, with about
twice the forecast error and a persistent under-forecast of +6 %. The adopted margin is calibrated per decile of the
predicted level and does not know the cell.

The calibration split (val) is cut in two halves in time: the FIRST half gives the parameters of each cell, the SECOND
half gives the conformal quantiles per level decile (so the cell parameters are not fitted on the data that sets the
margin); the test set is only used to evaluate. Methods (eps = violation rate):

    adopted                   forecast + additive margin per level decile, calibrated on the whole val split
    adopted (half split)      the same, calibrated on the second half only (control: same data as the others)
    cell-scaled s=<s>         forecast + q * sigma_i: sigma_i = mean absolute residual of the cell on the first half,
                              q = conformal quantile per level decile of residual / sigma_i on the second half
    bias-corrected s=<s>      (forecast + b_i) + additive margin: b_i = mean residual of the cell on the first half
    scaled+bias s=<s>         both: sigma_i from the residuals of the corrected forecast
    s in [0, 1] shrinks the parameters of the cell towards the median of its activity decile (s = 0: only the cell,
    s = 1: only the decile) because 2.4 days per cell are a noisy estimate; the bias is shrunk towards 0.

Reported (test set, all cells): per-cell coverage (all values, worst cell, 1st and 10th percentile, cells more than 5 and
10 points below the target, quietest and busiest decile), the coverage of the cells that the adopted margin under-covers,
the mean margin in a.u. (the price), and the energy / unmet traffic of every method in the energy model
(energy_eval.py: on/off and partial shutdown, saving obtained against the optimum). The best parameter of each method is
taken with hindsight on the test set, as in energy_eval.py.

Saved in --out_dir (default results/costs/cell_margin):
    cell_margin_coverage.csv    per method and eps: distribution of the per-cell coverage, mean margin
    cell_margin_energy.csv      energy, unmet traffic, J and saving obtained per method, scenario and lam
    cell_margin_cdf_h<min>.png  distribution of the per-cell coverage at eps 0.05

Usage (from the repository root; data/checkpoint options as in schedule_conformal.py):
    python src/analysis/cell_margin_eval.py --horizon 1 \
        --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
"""
import argparse
import copy
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import energy_eval as ee
import energy_model as em
import schedule_conformal as sc
from conformal_eval import N_BINS, conf_q

ADOPTED = "bound (level margin)"            # name of the adopted margin in energy_eval.py


def parse_all(argv=None):
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--out_dir", default="results/costs/cell_margin")
    ap.add_argument("--shrink", type=float, nargs="*", default=[0.0, 0.5],
                    help="shrinkage s of the parameters of the cell towards its activity decile (0 = none)")
    ap.add_argument("--sigma_floor", type=float, default=1.0, help="a.u., lower bound of the scale of a cell")
    ap.add_argument("--report_eps", type=float, nargs="*", default=[0.1, 0.05, 0.02], help="eps of the coverage table")
    ap.add_argument("--low_gap", type=float, default=0.05, help="a cell is low if its coverage < target - gap")
    own, rest = ap.parse_known_args(argv)
    args = ee.parse_all(rest)
    vars(args).update(vars(own))
    args.lams = [0.9, 0.95, 0.99]          # energy comparison: the lam of interest (the same as the sensitivity runs)
    return args


def split_halves(cal):
    """Indices of the first and of the second half in time of the calibration windows."""
    t = cal["day"] * em.STEPS_PER_DAY + cal["slot"]
    order = np.argsort(t, kind="stable")
    h = len(order) // 2
    return order[:h], order[h:]


def shrink(value, decile, s):
    """Shrink a per-cell value towards the median of the cells of its activity decile."""
    med = np.array([np.median(value[decile == g]) if np.any(decile == g) else 0.0 for g in range(N_BINS)])
    return (1 - s) * value + s * med[decile]


def build_methods(cal, ev, c, args):
    """{name: function eps -> upper bound on the evaluation windows [windows, cells]}."""
    A, B = split_halves(cal)
    res = cal["truth"] - cal["pred"]
    lb_b = c.lb_c[B]

    def qtable(scores, eps):                                   # conformal quantile per level decile, second half
        return np.array([conf_q(scores[lb_b == b], eps) for b in range(N_BINS)])

    cell_level = cal["pred"][A].mean(0)
    edges = np.quantile(cell_level, np.linspace(0, 1, N_BINS + 1)[1:-1])
    cdec = np.searchsorted(edges, cell_level, side="right")    # activity decile of each cell
    pred = ev["pred"]
    methods = {ADOPTED: lambda eps: pred + c.table(eps)[c.lb_e],
               "adopted (half split)": lambda eps: pred + qtable(res[B], eps)[c.lb_e]}
    for s in args.shrink:
        sigma = np.maximum(shrink(np.abs(res[A]).mean(0), cdec, s), args.sigma_floor)
        bias = (1 - s) * res[A].mean(0)
        sigma_b = np.maximum(shrink(np.abs(res[A] - bias).mean(0), cdec, s), args.sigma_floor)
        sc_scores, bc_res, sb_scores = res[B] / sigma, res[B] - bias, (res[B] - bias) / sigma_b
        methods[f"cell-scaled s={s:g}"] = lambda eps, sig=sigma, q=sc_scores: pred + sig * qtable(q, eps)[c.lb_e]
        methods[f"bias-corrected s={s:g}"] = lambda eps, b=bias, q=bc_res: pred + b + qtable(q, eps)[c.lb_e]
        methods[f"scaled+bias s={s:g}"] = lambda eps, b=bias, sig=sigma_b, q=sb_scores: \
            pred + b + sig * qtable(q, eps)[c.lb_e]
    return methods, cdec


def coverage_row(truth, est, pred, target, cdec, low_ref, gap):
    cov = (truth <= est).mean(0)
    row = {"coverage_%": 100 * float((truth <= est).mean()), "cell_cov_min_%": 100 * float(cov.min()),
           "cell_cov_p1_%": 100 * float(np.quantile(cov, 0.01)), "cell_cov_p10_%": 100 * float(np.quantile(cov, 0.10)),
           "cells_5pt_below_%": 100 * float(np.mean(cov < target - gap)),
           "cells_10pt_below_%": 100 * float(np.mean(cov < target - 2 * gap)),
           "decile0_cov_%": 100 * float(cov[cdec == 0].mean()), "decile9_cov_%": 100 * float(cov[cdec == N_BINS - 1].mean()),
           "mean_margin_au": float((est - pred).mean())}
    if low_ref is not None and low_ref.any():
        row["adopted_low_cells_cov_%"] = 100 * float(cov[low_ref].mean())
    return row, cov


def coverage_tables(cal, ev, methods, cdec, args):
    truth, pred = ev["truth"], ev["pred"]
    rows, covs = [], {}
    for eps in args.report_eps:
        target = 1 - eps
        low_ref = (truth <= methods[ADOPTED](eps)).mean(0) < target - args.low_gap       # the cells to repair
        for name, f in methods.items():
            row, cov = coverage_row(truth, f(eps), pred, target, cdec, low_ref, args.low_gap)
            rows.append({"method": name, "eps": eps, "target_%": 100 * target, "adopted_low_cells": int(low_ref.sum()),
                         **row})
            covs[(name, eps)] = cov
    return rows, covs


def print_coverage(rows, args):
    for eps in args.report_eps:
        sub = [r for r in rows if r["eps"] == eps]
        print(f"\n=== per-cell coverage, eps = {eps:g} (target {100 * (1 - eps):.0f}%); "
              f"{sub[0]['adopted_low_cells']} cells are low with the adopted margin ===")
        print(f"{'method':24s} {'all':>6s} {'worst':>6s} {'p1':>6s} {'p10':>6s} {'<-5pt':>6s} {'<-10pt':>7s} "
              f"{'dec0':>6s} {'dec9':>6s} {'those cells':>12s} {'margin':>8s}")
        for r in sub:
            print(f"{r['method']:24s} {r['coverage_%']:5.1f}% {r['cell_cov_min_%']:5.1f}% {r['cell_cov_p1_%']:5.1f}% "
                  f"{r['cell_cov_p10_%']:5.1f}% {r['cells_5pt_below_%']:5.1f}% {r['cells_10pt_below_%']:6.1f}% "
                  f"{r['decile0_cov_%']:5.1f}% {r['decile9_cov_%']:5.1f}% {r['adopted_low_cells_cov_%']:11.1f}% "
                  f"{r['mean_margin_au']:7.1f}a")


def energy_part(cal, ev, methods, args):
    """Energy / unmet traffic of every method (best eps at each lam, with hindsight)."""
    extra = [(name, eps, f(eps)) for name, f in methods.items() if name != ADOPTED for eps in args.eps_grid
             for _ in [0]]
    a = copy.copy(args)
    pol, opt = ee.run(cal, ev, a, extra=extra)
    fams = [ADOPTED] + [n for n in methods if n != ADOPTED]
    out = []
    for scen in ee.scenarios(a):
        for lam in a.lams:
            o = next(r for r in opt if r["scenario"] == scen and r["lam"] == lam)
            for fam in ["always on", "point / target"] + fams:
                r = ee.best(pol, scen, fam, lam)
                out.append({"scenario": scen, "lam": lam, "method": fam, "param": r["param"], "energy_%": r["energy_%"],
                            "unmet_%": r["unmet_%"], "J": ee.cost_J(r, lam), "saving_obtained_%": ee.captured(r, o),
                            "coverage_%": r.get("coverage_%", ""), "cell_cov_p10_%": r.get("cell_cov_p10_%", "")})
            out.append({"scenario": scen, "lam": lam, "method": "optimal (oracle)", "param": "",
                        "energy_%": o["energy_%"], "unmet_%": o["unmet_%"], "J": ee.cost_J(o, lam),
                        "saving_obtained_%": 100.0, "coverage_%": "", "cell_cov_p10_%": ""})
    return out


def print_energy(rows, args):
    for scen in ee.scenarios(args):
        print(f"\n=== energy model, scenario {scen}: best parameter of each method (hindsight on test) ===")
        for lam in args.lams:
            print(f"\nlam = {lam:g}")
            print(f"{'method':24s} {'param':>6s} {'energy%':>8s} {'unmet%':>7s} {'J':>8s} {'saving obtained':>16s}")
            for r in [x for x in rows if x["scenario"] == scen and x["lam"] == lam]:
                print(f"{r['method']:24s} {str(r['param']):>6s} {r['energy_%']:8.2f} {r['unmet_%']:7.3f} {r['J']:8.3f} "
                      f"{r['saving_obtained_%']:15.0f}%")


def figure_cdf(covs, args, path, eps=0.05):
    fig, ax = plt.subplots(figsize=(8, 5))
    names = sorted({k[0] for k in covs if k[1] == eps}, key=lambda n: (n != ADOPTED, n))
    for n in names:
        v = np.sort(100 * covs[(n, eps)])
        ax.plot(v, 100 * np.arange(1, v.size + 1) / v.size, label=n, lw=2 if n == ADOPTED else 1.2,
                ls="--" if n == ADOPTED else "-")
    ax.axvline(100 * (1 - eps), color="black", ls=":", label="target")
    ax.set(xlim=(80, 100), xlabel="coverage of the cell on test [%]", ylabel="% of the cells with at most this coverage",
           title=f"Distribution of the per-cell coverage (eps = {eps:g})")
    ax.grid(alpha=0.3)
    fig.legend(loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    sc.prepare(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def save_csv(rows, path):
    sc.prepare(path)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {path}")


def main():
    args = parse_all()
    os.makedirs(args.out_dir, exist_ok=True)
    cal, ev = sc.load_cal_ev(args)
    print(f"\n##### horizon {args.horizon * 10} min | evaluation windows {ev['pred'].shape[0]} x {ev['pred'].shape[1]} cells")
    c = sc.Calib(cal, ev, args)
    methods, cdec = build_methods(cal, ev, c, args)
    rows, covs = coverage_tables(cal, ev, methods, cdec, args)
    print_coverage(rows, args)
    save_csv(rows, os.path.join(args.out_dir, "cell_margin_coverage.csv"))
    figure_cdf(covs, args, os.path.join(args.out_dir, f"cell_margin_cdf_h{args.horizon * 10}.png"))
    energy = energy_part(cal, ev, methods, args)
    print_energy(energy, args)
    save_csv(energy, os.path.join(args.out_dir, "cell_margin_energy.csv"))


if __name__ == "__main__":
    main()
