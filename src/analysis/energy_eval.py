"""
Energy and QoS of simple decision rules against the best possible one, with a power model.

For every cell the decision is a LEVEL = number of active transceiver chains (see energy_model.py: EARTH
macro base station, 0 = asleep ... N_TRX = fully on). Two scenarios use the same cells and costs:
    on/off     levels (0, N_TRX)             global on/off
    partial    levels --levels_partial       partial shutdown (default 0, 2, 4, 6)

Policies (causal, per cell; estimate = what the policy believes the activity of the next step will be)
    always on                  the highest level
    point / target             estimate = STID forecast / tau: the cheapest level whose capacity covers it
                               (tau < 1 = utilisation target: the plain operator rule, no calibration)
    bound (level margin)       estimate = STID forecast + conformal margin of its predicted-level decile (eps)
    optimal (oracle)           the best level sequence knowing the true activity, by dynamic programming:
                               a lower bound on the cost of ANY policy with the same levels and assumptions

Cost: J = lam * unmet_% + (1 - lam) * energy_% (see energy_model.py). The parameters tau and eps are swept and
the best of each family at each lam is reported WITH HINDSIGHT on the test set (a best case for the policies,
not a selection procedure). The question answered is: how far from the optimum are the simple rules, and does
the conformal margin do better than the plain utilisation target at the same energy?

ASSUMPTIONS (not measured, all are options): each cell is one macro site with the EARTH parameters;
capacity of a fully on cell = --cap_headroom x the --cap_q quantile of its own activity on the calibration
split; capacity of an asleep cell (traffic absorbed by neighbours) = --sleep_frac x that capacity; waking up
costs --kappa_wh per full wake-up. Results depend on them: check the sensitivity before drawing conclusions.

Saved in --out_dir (default results/costs/energy):
    energy_policies.csv          every policy and parameter: energy %, unmet %, switching, J for each lam
    energy_optimal.csv           the optimum for each lam
    energy_frontier_h<min>.png   unmet % vs energy %, one panel per scenario

Usage (from the repository root; data/checkpoint options as in schedule_conformal.py):
    python src/analysis/energy_eval.py --horizon 1 \
        --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import energy_model as em
import schedule_conformal as sc

FAMILIES = ("point / target", "bound (level margin)")
COLORS = {"point / target": "tab:orange", "bound (level margin)": "tab:red", "optimal (oracle)": "black"}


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
    ap.add_argument("--eps_grid", type=float, nargs="*", default=[0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01])
    ap.add_argument("--tau_grid", type=float, nargs="*", default=[1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    ap.add_argument("--lams", type=float, nargs="*", default=[0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999],
                    help="weight of unmet in J (energy % is about 100 times larger than unmet %: lam must be high)")
    own, rest = ap.parse_known_args(argv)
    args = sc.parse_args(rest)
    vars(args).update(vars(own))
    return args


def scenarios(args):
    partial = sorted(set(args.levels_partial) | {0, args.n_trx})
    return {"on/off": [0, args.n_trx], "partial": partial}


def policy_estimates(cal, ev, args):
    """(family, parameter, estimate [windows, cells]) of every policy that is swept."""
    c = sc.Calib(cal, ev, args)
    for tau in args.tau_grid:
        yield FAMILIES[0], tau, ev["pred"] / tau
    for eps in args.eps_grid:
        yield FAMILIES[1], eps, ev["pred"] + c.table(eps)[c.lb_e]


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
    estimates = list(policy_estimates(cal, ev, args))
    pol_rows, opt_rows = [], []
    for scen, levels in scenarios(args).items():
        cap = em.capacities(levels, cap_full, theta, args.n_trx)
        energy, unmet = em.step_costs(truth, cap, levels, power)
        ev_ = lambda idx: em.evaluate(idx, energy, unmet, truth, levels, power, args.kappa_wh, consec)
        pol_rows.append({"scenario": scen, "family": "always on", "param": "",
                         **ev_(np.full(truth.shape, len(levels) - 1))})
        for fam, param, est in estimates:
            pol_rows.append({"scenario": scen, "family": fam, "param": param, **ev_(em.choose_levels(est, cap))})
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


def print_summary(pol_rows, opt_rows, args):
    for scen in scenarios(args):
        print(f"\n=== scenario {scen}: levels {scenarios(args)[scen]} ===")
        print(f"{'lam':>6s} {'policy':24s} {'param':>6s} {'energy%':>8s} {'unmet%':>7s} {'J':>8s} "
              f"{'gap to optimum':>15s}")
        for lam in args.lams:
            opt = next(r for r in opt_rows if r["scenario"] == scen and r["lam"] == lam)
            j_opt = cost_J(opt, lam)
            lines = [("always on", best(pol_rows, scen, "always on", lam))]
            lines += [(f, best(pol_rows, scen, f, lam)) for f in FAMILIES]
            lines.append(("optimal (oracle)", opt))
            for name, r in lines:
                j = cost_J(r, lam)
                gap = "" if name == "optimal (oracle)" else f"{100 * (j - j_opt) / j_opt:+14.1f}%"
                print(f"{lam:6g} {name:24s} {str(r.get('param', '')):>6s} {r['energy_%']:8.2f} "
                      f"{r['unmet_%']:7.3f} {j:8.3f} {gap:>15s}")
            print()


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
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    sc.prepare(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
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
    figure(pol_rows, opt_rows, args, os.path.join(args.out_dir, f"energy_frontier_h{args.horizon * 10}.png"))
    save_csv(pol_rows, os.path.join(args.out_dir, "energy_policies.csv"))
    save_csv(opt_rows, os.path.join(args.out_dir, "energy_optimal.csv"))


if __name__ == "__main__":
    main()
