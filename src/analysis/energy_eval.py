"""
Energy and QoS of simple decision rules against the best possible one, with a power model.

For every cell the decision is a LEVEL = number of active transceiver chains (see energy_model.py: EARTH
macro base station, 0 = asleep ... N_TRX = fully on). Two scenarios use the same cells and costs:
    on/off     levels (0, N_TRX)             global on/off
    partial    levels --levels_partial       partial shutdown (default 0, 2, 4, 6)

Policies (causal, per cell; estimate = what the policy believes the activity of the next step will be). They
are listed in order of "progression": each one adds something to the previous.
    always on                  the highest level
    point / target             estimate = STID forecast / tau: the cheapest level whose capacity covers it
                               (tau < 1 = utilisation target: the plain operator rule, no calibration, no guarantee)
    bound (level margin)       estimate = forecast + ADDITIVE conformal margin of its predicted-level decile (eps):
                               marginal coverage guarantee (the method used so far)
    bound (relative margin)    estimate = forecast + max(forecast, --rel_floor) * q, q = conformal quantile of the
                               relative error (y - forecast) / max(forecast, --rel_floor) in the decile (eps):
                               the same guarantee with a margin proportional to the forecast
    optimal (oracle)           the best level sequence knowing the true activity, by dynamic programming:
                               a lower bound on the cost of ANY policy with the same levels and assumptions

Cost: J = lam * unmet_% + (1 - lam) * energy_% (see energy_model.py). The parameters tau and eps are swept and
the best of each family at each lam is reported WITH HINDSIGHT on the test set (a best case for the policies,
not a selection procedure). Besides J, the summary gives the share of the achievable saving that a policy
obtains: (100 - energy_%) / (100 - energy_% of the optimum), which is easier to read than the gap in J.

Coverage columns of every policy (in energy_policies.csv): coverage_% over all values, cell_cov_p10_% = 10th
percentile over cells of the per-cell coverage, busiest5_cov_% = mean coverage of the 5 busiest cells.

ASSUMPTIONS (not measured, all are options): each cell is one macro site with the EARTH parameters;
capacity of a fully on cell = --cap_headroom x the --cap_q quantile of its own activity on the calibration
split; capacity of an asleep cell (traffic absorbed by neighbours) = --sleep_frac x that capacity; waking up
costs --kappa_wh per full wake-up. Results depend on them: --sensitivity repeats the comparison varying one
assumption at a time (sleep_frac, cap_headroom, kappa_wh) and writes energy_sensitivity.csv.

Saved in --out_dir (default results/costs/energy):
    energy_policies.csv          every policy and parameter: energy %, unmet %, switching, coverage, J for each lam
    energy_optimal.csv           the optimum for each lam
    energy_frontier_h<min>.png   unmet % vs energy %, one panel per scenario
    energy_sensitivity.csv       (with --sensitivity) one row per variant, scenario, lam and family

Usage (from the repository root; data/checkpoint options as in schedule_conformal.py):
    python src/analysis/energy_eval.py --horizon 1 \
        --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
    python src/analysis/energy_eval.py --horizon 1 --sensitivity \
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

import energy_model as em
import schedule_conformal as sc
from conformal_eval import N_BINS, conf_q

FAMILIES = ("point / target", "bound (level margin)", "bound (relative margin)")
COLORS = {"point / target": "tab:orange", "bound (level margin)": "tab:red",
          "bound (relative margin)": "tab:green", "optimal (oracle)": "black"}
# one-at-a-time variants of the assumptions: (option, value)
SENSITIVITY = [("sleep_frac", 0.05), ("sleep_frac", 0.2), ("cap_headroom", 1.0), ("cap_headroom", 1.5),
               ("kappa_wh", 0.0), ("kappa_wh", 300.0)]


def parse_all(argv=None):
    """Own options + every option of schedule_conformal.py."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--out_dir", default="results/costs/energy")
    ap.add_argument("--levels_partial", type=int, nargs="*", default=[0, 2, 4, 6],
                    help="levels (active chains) of the partial scenario; 0 and n_trx are added if missing")
    ap.add_argument("--n_trx", type=int, default=6)
    ap.add_argument("--p_max", type=float, default=20.0, help="W, max RF output power per chain")
    ap.add_argument("--p0", type=float, default=130.0, help="W, active chain at zero load")
    ap.add_argument("--dp", type=float, default=4.7, help="slope of the load-dependent power")
    ap.add_argument("--p_sleep", type=float, default=75.0, help="W, sleeping chain")
    ap.add_argument("--cap_q", type=float, default=1.0, help="quantile of the cell's activity (calibration split)")
    ap.add_argument("--cap_headroom", type=float, default=1.2, help="capacity of a fully on cell = headroom x quantile")
    ap.add_argument("--sleep_frac", type=float, default=0.1, help="capacity of an asleep cell / full capacity")
    ap.add_argument("--kappa_wh", type=float, default=100.0, help="Wh per full wake-up (sleep -> all chains on)")
    ap.add_argument("--rel_floor", type=float, default=1.0,
                    help="a.u.; forecasts below it use it as scale of the relative margin (avoids dividing by ~0)")
    ap.add_argument("--eps_grid", type=float, nargs="*", default=[0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01])
    ap.add_argument("--tau_grid", type=float, nargs="*", default=[1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    ap.add_argument("--lams", type=float, nargs="*", default=[0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999],
                    help="weight of unmet in J (energy % is about 100 times larger than unmet %: lam must be high)")
    ap.add_argument("--sensitivity", action="store_true",
                    help="also repeat the comparison changing one assumption at a time (see SENSITIVITY)")
    ap.add_argument("--sens_lams", type=float, nargs="*", default=[0.9, 0.95, 0.99],
                    help="lam values of the sensitivity runs")
    own, rest = ap.parse_known_args(argv)
    args = sc.parse_args(rest)
    vars(args).update(vars(own))
    return args


def scenarios(args):
    partial = sorted(set(args.levels_partial) | {0, args.n_trx})
    return {"on/off": [0, args.n_trx], "partial": partial}


def relative_table(c, cal, eps, floor):
    """Per-decile conformal quantile of the relative error (y - forecast) / max(forecast, floor)."""
    rel = c.res_c / np.maximum(cal["pred"], floor)
    return np.array([conf_q(rel[c.lb_c == b], eps) for b in range(N_BINS)])


def policy_estimates(cal, ev, args):
    """(family, parameter, estimate [windows, cells]) of every policy that is swept."""
    c = sc.Calib(cal, ev, args)
    pred = ev["pred"]
    for tau in args.tau_grid:
        yield FAMILIES[0], tau, pred / tau
    for eps in args.eps_grid:
        yield FAMILIES[1], eps, pred + c.table(eps)[c.lb_e]
    for eps in args.eps_grid:
        q = relative_table(c, cal, eps, args.rel_floor)
        yield FAMILIES[2], eps, pred + np.maximum(pred, args.rel_floor) * q[c.lb_e]


def coverage_stats(truth, est, busiest):
    """Coverage of an estimate: overall, 10th percentile over cells, mean of the busiest cells."""
    ok = truth <= est
    per_cell = ok.mean(axis=0)
    return {"coverage_%": 100 * float(ok.mean()), "cell_cov_p10_%": 100 * float(np.quantile(per_cell, 0.10)),
            "busiest5_cov_%": 100 * float(per_cell[busiest].mean())}


def cost_J(row, lam):
    return lam * row["unmet_%"] + (1 - lam) * row["energy_%"]


def run(cal, ev, args):
    """(policy rows, optimal rows). Each row is a dict with the metrics of energy_model.evaluate."""
    power = em.Power(args.n_trx, args.p_max, args.p0, args.dp, args.p_sleep)
    truth = ev["truth"]
    steps = ev["day"] * em.STEPS_PER_DAY + ev["slot"]
    consec = np.diff(steps) == 1
    cap_full = np.maximum(args.cap_headroom * np.quantile(cal["truth"], args.cap_q, axis=0), 1e-6)
    theta = args.sleep_frac * cap_full
    busiest = np.argsort(truth.mean(0))[-5:]
    estimates = [(fam, param, est, coverage_stats(truth, est, busiest))
                 for fam, param, est in policy_estimates(cal, ev, args)]
    pol_rows, opt_rows = [], []
    for scen, levels in scenarios(args).items():
        cap = em.capacities(levels, cap_full, theta, args.n_trx)
        energy, unmet = em.step_costs(truth, cap, levels, power)
        ev_ = lambda idx: em.evaluate(idx, energy, unmet, truth, levels, power, args.kappa_wh, consec)
        pol_rows.append({"scenario": scen, "family": "always on", "param": "",
                         **ev_(np.full(truth.shape, len(levels) - 1))})
        for fam, param, est, cov in estimates:
            pol_rows.append({"scenario": scen, "family": fam, "param": param,
                             **ev_(em.choose_levels(est, cap)), **cov})
        for lam in args.lams:
            idx = em.optimal_levels(energy, unmet, truth, levels, power, args.kappa_wh, consec, lam)
            opt_rows.append({"scenario": scen, "lam": lam, **ev_(idx)})
        print(f"[{scen}] levels {levels}: done")
    for r in pol_rows:
        r.update({f"J_lam{lam:g}": cost_J(r, lam) for lam in args.lams})
    return pol_rows, opt_rows


def best(rows, scen, fam, lam):
    sub = [r for r in rows if r["scenario"] == scen and r["family"] == fam]
    return min(sub, key=lambda r: cost_J(r, lam))


def captured(row, opt):
    """Share of the achievable energy saving (always on = 100 %) that a policy obtains."""
    room = 100 - opt["energy_%"]
    return 100 * (100 - row["energy_%"]) / room if room > 1e-9 else float("nan")


def print_summary(pol_rows, opt_rows, args):
    for scen in scenarios(args):
        print(f"\n=== scenario {scen}: levels {scenarios(args)[scen]} ===")
        print(f"{'lam':>6s} {'policy':25s} {'param':>6s} {'energy%':>8s} {'unmet%':>7s} {'J':>8s} "
              f"{'gap J':>8s} {'saving obtained':>16s}")
        for lam in args.lams:
            opt = next(r for r in opt_rows if r["scenario"] == scen and r["lam"] == lam)
            j_opt = cost_J(opt, lam)
            lines = [("always on", best(pol_rows, scen, "always on", lam))]
            lines += [(f, best(pol_rows, scen, f, lam)) for f in FAMILIES]
            lines.append(("optimal (oracle)", opt))
            for name, r in lines:
                j = cost_J(r, lam)
                last = name == "optimal (oracle)"
                gap = "" if last else f"{100 * (j - j_opt) / j_opt:+7.1f}%"
                share = "" if last else f"{captured(r, opt):15.0f}%"
                print(f"{lam:6g} {name:25s} {str(r.get('param', '')):>6s} {r['energy_%']:8.2f} "
                      f"{r['unmet_%']:7.3f} {j:8.3f} {gap:>8s} {share:>16s}")
            print()


def print_coverage(pol_rows, args):
    """Coverage of the best parameter (at lam = 0.95) of each family: does the guarantee hold per cell?"""
    lam = min(args.lams, key=lambda x: abs(x - 0.95))
    for scen in scenarios(args):
        print(f"\ncoverage of the best policy at lam = {lam:g}, scenario {scen}")
        print(f"{'policy':25s} {'param':>6s} {'all values':>11s} {'cell p10':>9s} {'busiest 5':>10s}")
        for fam in FAMILIES:
            r = best(pol_rows, scen, fam, lam)
            print(f"{fam:25s} {str(r['param']):>6s} {r['coverage_%']:10.1f}% {r['cell_cov_p10_%']:8.1f}% "
                  f"{r['busiest5_cov_%']:9.1f}%")


def figure(pol_rows, opt_rows, args, path):
    scens = list(scenarios(args))
    fig, axes = plt.subplots(1, len(scens), figsize=(6.5 * len(scens), 5), squeeze=False)
    for ax, scen in zip(axes[0], scens):
        for fam in FAMILIES:
            sub = sorted((r for r in pol_rows if r["scenario"] == scen and r["family"] == fam),
                         key=lambda r: r["unmet_%"])
            ax.plot([r["unmet_%"] for r in sub], [r["energy_%"] for r in sub], "o-", color=COLORS[fam], label=fam)
        sub = sorted((r for r in opt_rows if r["scenario"] == scen), key=lambda r: r["unmet_%"])
        ax.plot([r["unmet_%"] for r in sub], [r["energy_%"] for r in sub], "s--", color=COLORS["optimal (oracle)"],
                label="optimal (oracle), one point per lam")
        on = next(r for r in pol_rows if r["scenario"] == scen and r["family"] == "always on")
        ax.plot([on["unmet_%"]], [on["energy_%"]], "*", color="tab:blue", ms=14, label="always on")
        ax.set(title=f"{scen}: levels {scenarios(args)[scen]}", xlabel="unmet traffic [% of total activity]",
               ylabel="energy [% of always on, switching included]")
        ax.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    sc.prepare(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def sensitivity(cal, ev, args):
    """Rows of energy_sensitivity.csv: the base assumptions and each one-at-a-time variant."""
    rows = []
    for name, value in [("base", None)] + SENSITIVITY:
        a = copy.copy(args)
        a.lams = args.sens_lams
        if name != "base":
            setattr(a, name, value)
        label = "base" if name == "base" else f"{name}={value:g}"
        print(f"\n--- sensitivity variant: {label} ---")
        pol, opt = run(cal, ev, a)
        for scen in scenarios(a):
            for lam in a.lams:
                o = next(r for r in opt if r["scenario"] == scen and r["lam"] == lam)
                rows.append({"variant": label, "scenario": scen, "lam": lam, "family": "optimal (oracle)",
                             "param": "", "energy_%": o["energy_%"], "unmet_%": o["unmet_%"],
                             "J": cost_J(o, lam), "saving_obtained_%": 100.0})
                for fam in ("always on",) + FAMILIES:
                    r = best(pol, scen, fam, lam)
                    rows.append({"variant": label, "scenario": scen, "lam": lam, "family": fam,
                                 "param": r["param"], "energy_%": r["energy_%"], "unmet_%": r["unmet_%"],
                                 "J": cost_J(r, lam), "saving_obtained_%": captured(r, o)})
    return rows


def print_sensitivity(rows, args):
    """Share of the achievable saving obtained by each family, per variant (rows) and lam (columns)."""
    for scen in scenarios(args):
        print(f"\n=== sensitivity, scenario {scen}: share of the achievable saving obtained [%] ===")
        for lam in args.sens_lams:
            print(f"\nlam = {lam:g}")
            print(f"{'variant':20s} {'optimum E%':>10s} " + " ".join(f"{f:>24s}" for f in FAMILIES))
            variants = []
            for r in rows:
                if r["variant"] not in variants:
                    variants.append(r["variant"])
            for v in variants:
                sel = [r for r in rows if r["variant"] == v and r["scenario"] == scen and r["lam"] == lam]
                opt = next(r for r in sel if r["family"] == "optimal (oracle)")
                cells = []
                for f in FAMILIES:
                    r = next(x for x in sel if x["family"] == f)
                    cells.append(f"{r['saving_obtained_%']:20.0f}% ({r['param']:>4})")
                print(f"{v:20s} {opt['energy_%']:10.1f} " + " ".join(f"{c:>24s}" for c in cells))


def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {path}")


def main():
    args = parse_all()
    os.makedirs(args.out_dir, exist_ok=True)
    cal, ev = sc.load_cal_ev(args)
    print(f"\n##### horizon {args.horizon * 10} min | {ev['members']} members | evaluation windows "
          f"{ev['pred'].shape[0]} x {ev['pred'].shape[1]} cells")
    pol_rows, opt_rows = run(cal, ev, args)
    print_summary(pol_rows, opt_rows, args)
    print_coverage(pol_rows, args)
    figure(pol_rows, opt_rows, args, os.path.join(args.out_dir, f"energy_frontier_h{args.horizon * 10}.png"))
    save_csv(pol_rows, os.path.join(args.out_dir, "energy_policies.csv"))
    save_csv(opt_rows, os.path.join(args.out_dir, "energy_optimal.csv"))
    if args.sensitivity:
        rows = sensitivity(cal, ev, args)
        print_sensitivity(rows, args)
        save_csv(rows, os.path.join(args.out_dir, "energy_sensitivity.csv"))


if __name__ == "__main__":
    main()
