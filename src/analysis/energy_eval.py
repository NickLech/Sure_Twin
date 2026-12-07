"""
Energy and QoS of simple decision rules against the best possible one, with a power model.

For every cell the decision is a LEVEL = number of active transceiver chains (see energy_model.py: 0 = asleep ...
N_TRX = fully on; default 12 units = 3 sectors x 4 carriers/chains). Power: a step plus a segment growing up to the
maximum (--power_model earth, the default, realistic: EARTH linear form with the Golard et al. 2024 ratios) or
proportional to the load from the origin (--power_model ideal).
    partial    levels --levels_partial       partial shutdown (default 1 ... N_TRX): the cell is never switched
                                             off, so it keeps coverage and no neighbour has to absorb its traffic
    on/off     levels (0, N_TRX)             global on/off, only with --with_onoff (it needs --sleep_frac)

Policies (causal, per cell; estimate = what the policy believes the activity of the next step will be). They
are listed in order of "progression": each one adds something to the previous.
    always on                  the highest level
    point (STID)               BASELINE: estimate = the plain STID forecast (ensemble mean), the cheapest level whose
                               capacity covers it. No parameter, no calibration, no time bands: what the forecaster
                               alone gives
    bound (scheduled margin)   OUR METHOD: estimate = forecast + ADDITIVE conformal margin of its predicted-level decile, with the
                               time-of-day schedule of schedule_conformal.py (the adopted method): margins calibrated
                               separately inside the window --day_start-- --day_end (default 9-18 h) at eps and
                               outside it at eps_out = eps * night_eps / day_eps (default ratio 0.25 / 0.10 = 2.5,
                               capped at EPS_OUT_MAX), so the two bands keep the coverage ratio of the adopted
                               schedule along the whole sweep; eps = day_eps (0.10) is the adopted 90 % / 75 % point.
                               Marginal coverage guarantee inside each band. A relative margin was tested and
                               discarded: see discarded/README.md
    optimal (oracle)           the best level sequence knowing the true activity, by dynamic programming:
                               a lower bound on the cost of ANY policy with the same levels and assumptions

HOW THE TWO ARE COMPARED. The baseline has no parameter, so it is ONE point; our method is swept over eps (eps in the
window, eps_out outside) and its adopted point is eps = day_eps (90 % / 75 %), fixed in advance (schedule_conformal.py)
and NOT chosen on the test set. The window / outside targets (target_% / target_out_% in energy_cell_coverage.csv,
the dotted line of its figure) are declared only by our method.
  - main comparison: STID against our method at the adopted point, printed as "adopted point" (energy, unmet,
    coverage overall / per band, per cell and per activity decile);
  - frontier (energy_frontier_h<min>.png): the STID point, our method along the eps grid with the adopted point
    highlighted, and the optimum;
  - per lam (summary table): the best eps of our method for J, chosen WITH HINDSIGHT on the test set (a best case),
    against STID (no choice) and the optimum.
Cost: J = lam * unmet_% + (1 - lam) * energy_% (see energy_model.py). Besides J, the summary gives the share of the achievable saving that a policy
obtains: (100 - energy_%) / (100 - energy_% of the optimum), which is easier to read than the gap in J.

Coverage columns of every policy (in energy_policies.csv): coverage_% over all values, coverage_window_% and
coverage_outside_% inside / outside the window, cell_cov_p10_% = 10th percentile over cells of the per-cell
coverage, busiest5_cov_% = mean coverage of the 5 busiest cells. eps_out is the eps used outside the window.

CHOICES (each one follows a rule, none is tuned; the options change them):
  - power: step + segment of EARTH (linear form) with the fixed / sleep shares 0.46 / 0.23 of Golard et al. 2024
    (P0 80 W, P_sleep 40 W per unit); the EARTH values (P0 130 W, P_sleep 75 W: 0.58 / 0.33) and a deeper sleep
    (P_sleep 24 W: 0.14) are --sensitivity variants; --power_model ideal is the limit case without fixed power;
  - levels: the cell is never switched off (partial shutdown), N_TRX = 12 units (3 sectors x 4 carriers or TRX
    chains; 6 and 24 are --sensitivity variants), capacity proportional to the active units;
  - capacity of a fully on cell = the maximum of its own activity on the calibration split (--cap_headroom 1.0 x
    the --cap_q 1.0 quantile): the cell is sized on its observed peak;
  - a wake-up costs the energy of the woken chains drawing FULL power for --wake_steps time steps (default 0.1: one
    minute, still far above the sub-second activation times of the sleep modes in Lopez-Perez et al. 2022, Fig. 17;
    not measured), charged per chain: raising the level by dk costs wake_steps x full power x step x dk / N_TRX.
    --kappa_wh overrides it; wakeups_day reports how often the level rises. --wake_steps 0 (free) and 1 (a whole
    10-min step, upper bound) are run as sensitivity variants;
  - activity is taken as proportional to load (the dataset has nothing else) and a cell is one macro site.
--sensitivity repeats the comparison for cap_headroom 1.2 / 1.5, wake_steps 0 / 1, n_trx 6 / 24, the EARTH ratios
and a deeper sleep, and writes energy_sensitivity.csv. The operating point is a LIMIT ON UNMET TRAFFIC read with
energy_budget.py, not a weight; lam only defines the optimum (it is its Lagrange multiplier).

Saved in --out_dir (default results/costs/energy for earth, results/costs/energy_ideal for ideal):
    energy_policies.csv          every policy and parameter: energy %, unmet %, switching, coverage, J for each lam
    energy_optimal.csv           the optimum for each lam
    energy_frontier_h<min>.png   unmet % vs energy %, one panel per scenario
    energy_cell_coverage.csv     coverage of EVERY cell (distribution and by activity decile of the cell) for the
                                 plain STID forecast and for the scheduled margin (eps 0.1, 0.05, 0.02 in the
                                 window). The per-cell distribution is computed on the WINDOW hours, where
                                 the target is 1 - eps; the *_out_% columns give the same outside the window
                                 (target 1 - eps_out)
    energy_cell_coverage_h<min>.png   per-cell coverage in the window by activity decile (adopted eps = day_eps)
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
from conformal_eval import N_BINS

FAMILIES = ("point (STID)", "bound (scheduled margin)")      # baseline (no parameter), our method (swept over eps)
COLORS = {FAMILIES[0]: "tab:orange", FAMILIES[1]: "tab:red", "optimal (oracle)": "black"}
EPS_OUT_MAX = 0.99      # cap of the eps outside the window (eps_out = eps * night_eps / day_eps)
# one-at-a-time variants of the assumptions: (option, value)
SENSITIVITY = [("cap_headroom", 1.2), ("cap_headroom", 1.5),
               ("wake_steps", 0.0), ("wake_steps", 1.0),
               ("n_trx", 6), ("n_trx", 24),               # coarser / finer levels, same ratios
               ("p0, p_sleep", (130.0, 75.0)),            # EARTH values: fixed share 0.58, sleep share 0.33
               ("p_sleep", 24.0)]                         # sleep share 0.14: survey sleep mode 3 (0.29 x P0), or
                                                          # Golard without the shared baseband link


def parse_all(argv=None):
    """Own options + every option of schedule_conformal.py."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--day_start", type=float, default=9.0,
                    help="start of the high-coverage window (adopted 9-18 h; overrides the 8-21 default of "
                         "schedule_conformal.py)")
    ap.add_argument("--day_end", type=float, default=18.0, help="end of the window (exclusive)")
    ap.add_argument("--out_dir", default=None,
                    help="default results/costs/energy (earth) or results/costs/energy_ideal (ideal)")
    ap.add_argument("--power_model", choices=["earth", "ideal"], default="earth",
                    help="earth: step + segment (EARTH form, Golard et al. 2024 ratios, realistic); ideal: power proportional to the load from "
                         "the origin (P0 = 0, P_sleep = 0). --n_trx, --p_max, --p0, --dp, --p_sleep set the values")
    ap.add_argument("--levels_partial", type=int, nargs="*", default=None,
                    help="levels (active units) of the partial scenario (default 1 ... n_trx); n_trx is added if "
                         "missing. The default never switches the whole cell off (it keeps coverage), so no neighbour absorbs its traffic")
    ap.add_argument("--with_onoff", action="store_true",
                    help="also run the global on/off scenario (levels 0 and n_trx): it needs --sleep_frac, the share of "
                         "the capacity that an asleep cell still serves (default 0: nothing, the neighbours are not assumed)")
    ap.add_argument("--n_trx", type=int, default=12,
                    help="shutdown units per cell (12 = 3 sectors x 4 carriers / TRX chains of a 4T4R macro site)")
    ap.add_argument("--p_max", type=float, default=20.0, help="W, max RF output power per chain")
    ap.add_argument("--p0", type=float, default=80.0,
                    help="W, active unit at zero load (fixed share 0.46, Golard et al. 2024; EARTH: 130)")
    ap.add_argument("--dp", type=float, default=4.7, help="slope of the load-dependent power")
    ap.add_argument("--p_sleep", type=float, default=40.0,
                    help="W, sleeping unit (sleep share 0.23, Golard et al. 2024; EARTH: 75)")
    ap.add_argument("--cap_q", type=float, default=1.0, help="quantile of the cell's activity (calibration split)")
    ap.add_argument("--cap_headroom", type=float, default=1.0, help="capacity of a fully on cell = headroom x quantile (1.0: sized on the observed peak)")
    ap.add_argument("--sleep_frac", type=float, default=0.0, help="capacity of an asleep cell / full capacity (only level 0)")
    ap.add_argument("--wake_steps", type=float, default=0.1,
                    help="wake-up cost: time steps during which the woken units draw full power (0.1 = one minute; "
                         "1 = a whole step, an upper bound of the transition time)")
    ap.add_argument("--kappa_wh", type=float, default=None,
                    help="Wh per full wake-up (all chains); overrides --wake_steps")
    ap.add_argument("--eps_grid", type=float, nargs="*",
                    default=[0.99, 0.95,0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005],
                    help="violation rates of the conformal margins (0.5 = median; the first run stopped at 0.5 and 0.01, "
                         "where the best value of several rows was)")
    ap.add_argument("--lams", type=float, nargs="*", default=[0.5, 0.8, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999],
                    help="weight of unmet in J (energy % is about 100 times larger than unmet %: lam must be high)")
    ap.add_argument("--sensitivity", action="store_true",
                    help="also repeat the comparison changing one assumption at a time (see SENSITIVITY)")
    ap.add_argument("--sens_lams", type=float, nargs="*", default=[0.9, 0.95, 0.99],
                    help="lam values of the sensitivity runs")
    own, rest = ap.parse_known_args(argv)
    args = sc.parse_args(rest)
    vars(args).update(vars(own))
    if not (0 < args.day_eps < 1 and 0 < args.night_eps < 1):
        raise SystemExit("--day_eps and --night_eps must be in (0, 1)")
    args.eps_grid = sorted(set(args.eps_grid) | {args.day_eps}, reverse=True)     # the adopted point is always run
    if args.out_dir is None:
        args.out_dir = "results/costs/energy" if args.power_model == "earth" else "results/costs/energy_ideal"
    return args


def make_power(args):
    if args.power_model == "ideal":
        return em.Power.ideal(n_trx=args.n_trx, p_max=args.p_max, dp=args.dp)
    return em.Power(args.n_trx, args.p_max, args.p0, args.dp, args.p_sleep)


def scenarios(args):
    partial = args.levels_partial if args.levels_partial is not None else range(1, args.n_trx + 1)
    out = {"partial": sorted(set(partial) | {args.n_trx})}
    if args.with_onoff:
        out = {"on/off": [0, args.n_trx], **out}
    return out


def eps_outside(eps, args):
    """eps outside the window for eps inside it: same ratio as the adopted schedule (night_eps / day_eps)."""
    return min(eps * args.night_eps / args.day_eps, EPS_OUT_MAX)


def scheduled_bound(c, pred, eps, args):
    """Forecast + conformal level margin calibrated per period: eps in the window, eps_outside(eps) outside."""
    q_in, q_out = c.table(eps, True), c.table(eps_outside(eps, args), False)
    return pred + np.where(c.day_e, q_in[c.lb_e], q_out[c.lb_e])


def policy_estimates(cal, ev, args):
    """(family, eps, eps outside the window, estimate [windows, cells]): the plain STID forecast once (no parameter),
    then our method (scheduled margin) for every eps of the grid."""
    c = sc.Calib(cal, ev, args)
    pred = ev["pred"]
    yield FAMILIES[0], "", "", pred
    for eps in args.eps_grid:
        yield FAMILIES[1], eps, eps_outside(eps, args), scheduled_bound(c, pred, eps, args)


def coverage_stats(truth, est, busiest, day):
    """Coverage of an estimate: overall, in / outside the window, 10th percentile over cells, busiest cells."""
    ok = truth <= est
    per_cell = ok.mean(axis=0)
    return {"coverage_%": 100 * float(ok.mean()), "coverage_window_%": 100 * float(ok[day].mean()),
            "coverage_outside_%": 100 * float(ok[~day].mean()),
            "cell_cov_p10_%": 100 * float(np.quantile(per_cell, 0.10)),
            "busiest5_cov_%": 100 * float(per_cell[busiest].mean())}


def cell_coverage_rows(cal, ev, args, eps_list=(0.1, 0.05, 0.02)):
    """Coverage of EVERY cell for the plain STID forecast and for our method at each eps of eps_list (eps in the
    window). The per-cell distribution is computed on the window hours (target of our method 1 - eps); the *_out_%
    columns repeat the main ones outside the window (target 1 - eps_out). Returns (rows, curves): rows summarise
    the distribution of the per-cell coverage, curves keep the per-cell coverage in the window of each policy with
    the activity decile of the cell (deciles of the mean activity on val)."""
    truth = ev["truth"]
    c = sc.Calib(cal, ev, args)
    pred = ev["pred"]
    day = c.day_e[:, 0]
    cell_mean = cal["truth"].mean(0)
    decile = np.searchsorted(np.quantile(cell_mean, np.linspace(0, 1, N_BINS + 1)[1:-1]), cell_mean, side="right")
    cases = [(FAMILIES[0], "", pred)] + [(FAMILIES[1], eps, scheduled_bound(c, pred, eps, args)) for eps in eps_list]
    rows, curves = [], []
    for fam, param, est in cases:
        target, target_out = (None, None) if param == "" else (1 - param, 1 - eps_outside(param, args))
        ok = truth <= est
        cov, cov_out = ok[day].mean(axis=0), ok[~day].mean(axis=0)     # coverage of each cell in / outside window
        row = {"family": fam, "param": param, "coverage_all_%": 100 * float(ok.mean()),
               "target_%": "" if target is None else 100 * target,
               "target_out_%": "" if target_out is None else 100 * target_out,
               "coverage_%": 100 * float(ok[day].mean()), "coverage_out_%": 100 * float(ok[~day].mean()),
               "cells": cov.size, "cell_cov_min_%": 100 * float(cov.min()),
               "cell_cov_min_out_%": 100 * float(cov_out.min())}
        for q_ in (1, 5, 10, 50):
            row[f"cell_cov_p{q_}_%"] = 100 * float(np.quantile(cov, q_ / 100))
        row["cell_cov_p10_out_%"] = 100 * float(np.quantile(cov_out, 0.10))
        if target is not None:
            row["cells_5pt_below_target_%"] = 100 * float(np.mean(cov < target - 0.05))
            row["cells_10pt_below_target_%"] = 100 * float(np.mean(cov < target - 0.10))
            row["cells_5pt_below_target_out_%"] = 100 * float(np.mean(cov_out < target_out - 0.05))
        for g in range(N_BINS):
            row[f"decile{g}_mean_cov_%"] = 100 * float(cov[decile == g].mean())
        rows.append(row)
        curves.append({"family": fam, "param": param, "target": target,
                       "mean": [100 * float(cov[decile == g].mean()) for g in range(N_BINS)],
                       "p10": [100 * float(np.quantile(cov[decile == g], 0.10)) for g in range(N_BINS)],
                       "p90": [100 * float(np.quantile(cov[decile == g], 0.90)) for g in range(N_BINS)]})
    return rows, curves


def print_cell_coverage(rows):
    print("\ncoverage of every cell in the WINDOW hours (deciles of the mean activity of the cell: 0 = quietest, "
          "9 = busiest; 'out' = outside the window)")
    print(f"{'policy':25s} {'param':>6s} {'target':>7s} {'all':>6s} {'min':>6s} {'p1':>6s} {'p10':>6s} "
          f"{'cells<-5pt':>11s} {'dec 0':>6s} {'dec 5':>6s} {'dec 9':>6s} {'out tgt':>8s} {'out all':>8s} "
          f"{'out p10':>8s}")
    for r in rows:
        base = r["target_%"] == ""
        tgt = "" if base else f"{r['target_%']:.0f}%"
        below = "" if base else f"{r['cells_5pt_below_target_%']:.1f}%"
        tgt_out = "" if base else f"{r['target_out_%']:.0f}%"
        print(f"{r['family']:25s} {str(r['param']):>6s} {tgt:>7s} {r['coverage_%']:5.1f}% {r['cell_cov_min_%']:5.1f}% "
              f"{r['cell_cov_p1_%']:5.1f}% {r['cell_cov_p10_%']:5.1f}% {below:>11s} "
              f"{r['decile0_mean_cov_%']:5.1f}% {r['decile5_mean_cov_%']:5.1f}% {r['decile9_mean_cov_%']:5.1f}% "
              f"{tgt_out:>8s} {r['coverage_out_%']:7.1f}% {r['cell_cov_p10_out_%']:7.1f}%")


def figure_cell_coverage(curves, path, args, eps):
    """Mean per-cell coverage in the window (band: 10th-90th percentile over the cells of the decile) by decile."""
    fig, ax = plt.subplots(figsize=(8, 5))
    xs = np.arange(N_BINS)
    for c in (c for c in curves if c["param"] == "" or abs(c["param"] - eps) < 1e-9):
        label = c["family"] if c["param"] == "" else f"{c['family']} (eps = {c['param']:g})"
        ax.plot(xs, c["mean"], "o-", color=COLORS[c["family"]], label=label)
        ax.fill_between(xs, c["p10"], c["p90"], color=COLORS[c["family"]], alpha=0.12)
    ax.axhline(100 * (1 - eps), color="black", ls=":", label=f"target of the margin {100 * (1 - eps):.0f}%")
    ax.set(xlabel="activity decile of the cell (0 = quietest, 9 = busiest)",
           ylabel=f"coverage of the cell, {args.day_start:g}-{args.day_end:g} h [%]",
           title="Per-cell coverage in the window by cell activity (line: mean, band: 10th-90th percentile)")
    ax.grid(alpha=0.3)
    fig.legend(loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    sc.prepare(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def cost_J(row, lam):
    return lam * row["unmet_%"] + (1 - lam) * row["energy_%"]


def run(cal, ev, args):
    """(policy rows, optimal rows). Each row is a dict with the metrics of energy_model.evaluate."""
    power = make_power(args)
    full_w = float(power.watts(power.n_trx, 1.0))
    kappa = args.kappa_wh if args.kappa_wh is not None else args.wake_steps * full_w * power.step_h
    print(em.describe(power, kappa))
    truth = ev["truth"]
    day = sc.in_window(ev["slot"], args.day_start, args.day_end)
    steps = ev["day"] * em.STEPS_PER_DAY + ev["slot"]
    consec = np.diff(steps) == 1
    cap_full = np.maximum(args.cap_headroom * np.quantile(cal["truth"], args.cap_q, axis=0), 1e-6)
    theta = args.sleep_frac * cap_full
    busiest = np.argsort(truth.mean(0))[-5:]
    estimates = [(fam, param, eps_out, est, coverage_stats(truth, est, busiest, day))
                 for fam, param, eps_out, est in policy_estimates(cal, ev, args)]
    pol_rows, opt_rows = [], []
    for scen, levels in scenarios(args).items():
        cap = em.capacities(levels, cap_full, theta, args.n_trx)
        energy, unmet = em.step_costs(truth, cap, levels, power)
        ev_ = lambda idx: em.evaluate(idx, energy, unmet, truth, levels, power, kappa, consec)
        pol_rows.append({"scenario": scen, "family": "always on", "param": "", "eps_out": "",
                         **ev_(np.full(truth.shape, len(levels) - 1))})
        for fam, param, eps_out, est, cov in estimates:
            pol_rows.append({"scenario": scen, "family": fam, "param": param, "eps_out": eps_out,
                             **ev_(em.choose_levels(est, cap)), **cov})
        for lam in args.lams:
            idx = em.optimal_levels(energy, unmet, truth, levels, power, kappa, consec, lam)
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


def adopted(rows, scen, fam, args):
    """The row of a family at the adopted point (the baseline has a single row)."""
    return next(r for r in rows if r["scenario"] == scen and r["family"] == fam
                and (r["param"] == "" or abs(r["param"] - args.day_eps) < 1e-9))


def print_adopted(pol_rows, args):
    """MAIN COMPARISON: plain STID against our method at the adopted point (nothing chosen on test)."""
    for scen in scenarios(args):
        print(f"\n=== adopted point, scenario {scen}: eps {args.day_eps:g} in {args.day_start:g}-{args.day_end:g} h "
              f"(target {100 * (1 - args.day_eps):.0f}%), eps_out {eps_outside(args.day_eps, args):g} outside "
              f"(target {100 * (1 - eps_outside(args.day_eps, args)):.0f}%) ===")
        print(f"{'policy':25s} {'energy%':>8s} {'unmet%':>7s} {'all':>6s} {'window':>7s} {'outside':>8s} "
              f"{'cell p10':>9s} {'busiest 5':>10s} {'wakeups/d':>10s}")
        for fam in FAMILIES:
            r = adopted(pol_rows, scen, fam, args)
            print(f"{fam:25s} {r['energy_%']:8.2f} {r['unmet_%']:7.3f} {r['coverage_%']:5.1f}% "
                  f"{r['coverage_window_%']:6.1f}% {r['coverage_outside_%']:7.1f}% {r['cell_cov_p10_%']:8.1f}% "
                  f"{r['busiest5_cov_%']:9.1f}% {r['wakeups_day']:10.2f}")


def figure(pol_rows, opt_rows, args, path):
    scens = list(scenarios(args))
    fig, axes = plt.subplots(1, len(scens), figsize=(6.5 * len(scens), 5), squeeze=False)
    for ax, scen in zip(axes[0], scens):
        for fam in FAMILIES:
            a = adopted(pol_rows, scen, fam, args)
            if a["param"] == "":
                ax.plot([a["unmet_%"]], [a["energy_%"]], "D", color=COLORS[fam], ms=11, mec="black", label=fam)
                continue
            sub = sorted((r for r in pol_rows if r["scenario"] == scen and r["family"] == fam),
                         key=lambda r: r["unmet_%"])
            ax.plot([r["unmet_%"] for r in sub], [r["energy_%"] for r in sub], "o-", color=COLORS[fam],
                    label=f"{fam}, eps grid")
            ax.plot([a["unmet_%"]], [a["energy_%"]], "D", color=COLORS[fam], ms=11, mec="black",
                    label=f"{fam}, adopted eps {args.day_eps:g}")
        sub = sorted((r for r in opt_rows if r["scenario"] == scen), key=lambda r: r["unmet_%"])
        ax.plot([r["unmet_%"] for r in sub], [r["energy_%"] for r in sub], "s--", color=COLORS["optimal (oracle)"],
                label="optimal (oracle), one point per lam")
        on = next(r for r in pol_rows if r["scenario"] == scen and r["family"] == "always on")
        ax.plot([on["unmet_%"]], [on["energy_%"]], "*", color="tab:blue", ms=14, label="always on")
        levels = scenarios(args)[scen]
        levels_label = f"[{min(levels)} - {max(levels)}]" if len(levels) > 2 else str(levels)
        ax.set(title=f"{scen}: levels {levels_label}", xlabel="unmet traffic [% of total activity]",
            ylabel="energy [% of always on, switching included]")
        ax.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, frameon=False)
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
            names = [n.strip() for n in name.split(",")]
            values = value if isinstance(value, tuple) else (value,)
            for n, v in zip(names, values):
                setattr(a, n, v)
        label = "base" if name == "base" else f"{name}=" + "/".join(f"{v:g}" for v in (value if isinstance(value, tuple) else (value,)))
        print(f"\n--- sensitivity variant: {label} ---")
        pol, opt = run(cal, ev, a)
        for scen in scenarios(a):
            for lam in a.lams:
                o = next(r for r in opt if r["scenario"] == scen and r["lam"] == lam)
                rows.append({"variant": label, "scenario": scen, "lam": lam, "family": "optimal (oracle)",
                             "param": "", "eps_out": "", "energy_%": o["energy_%"], "unmet_%": o["unmet_%"],
                             "J": cost_J(o, lam), "saving_obtained_%": 100.0})
                for fam in ("always on",) + FAMILIES:
                    r = best(pol, scen, fam, lam)
                    rows.append({"variant": label, "scenario": scen, "lam": lam, "family": fam,
                                 "param": r["param"], "eps_out": r["eps_out"], "energy_%": r["energy_%"], "unmet_%": r["unmet_%"],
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
          f"{ev['pred'].shape[0]} x {ev['pred'].shape[1]} cells | window {args.day_start:g}-{args.day_end:g} h, "
          f"eps_out = eps x {args.night_eps / args.day_eps:g} (adopted point eps {args.day_eps:g} / "
          f"{args.night_eps:g})")
    pol_rows, opt_rows = run(cal, ev, args)
    print_summary(pol_rows, opt_rows, args)
    print_adopted(pol_rows, args)
    figure(pol_rows, opt_rows, args, os.path.join(args.out_dir, f"energy_frontier_h{args.horizon * 10}.png"))
    save_csv(pol_rows, os.path.join(args.out_dir, "energy_policies.csv"))
    save_csv(opt_rows, os.path.join(args.out_dir, "energy_optimal.csv"))
    cov_rows, cov_curves = cell_coverage_rows(
        cal, ev, args, eps_list=tuple(sorted({args.day_eps, 0.1, 0.05, 0.02}, reverse=True)))
    print_cell_coverage(cov_rows)
    save_csv(cov_rows, os.path.join(args.out_dir, "energy_cell_coverage.csv"))
    figure_cell_coverage(cov_curves, os.path.join(args.out_dir, f"energy_cell_coverage_h{args.horizon * 10}.png"),
                         args, eps=args.day_eps)
    if args.sensitivity:
        rows = sensitivity(cal, ev, args)
        print_sensitivity(rows, args)
        save_csv(rows, os.path.join(args.out_dir, "energy_sensitivity.csv"))


if __name__ == "__main__":
    main()
