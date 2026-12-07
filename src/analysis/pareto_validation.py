"""
Point forecast (STID) vs conformal bound (ours): Pareto comparison, coverage of the margin, robustness.

Three checks in one script, all on the TEST split, with the parameters chosen on VAL where a choice is needed:

  1. PARETO COMPARISON   energy % (of always on) against EXCESS unmet % (unmet of the policy minus unmet of always on,
                         in % of the traffic) for the two families of energy_eval.py:
                             point / target         estimate = forecast / tau
                             bound (level margin)   estimate = forecast + additive conformal margin (eps)
                         - a-posteriori curves: energy of each family at fixed excess-unmet budgets (linear interpolation
                           along the non-dominated points of the swept grid), gain = E_point - E_bound (> 0: bound wins);
                         - a-priori points: tau / eps chosen on val (lowest energy that respects the budget on val),
                           applied unchanged to test (same rule as energy_apriori.py). Since the two families may land at
                           different unmet on test, the table shows the unmet of each: compare the energy only where unmet is
                           similar (the curve gain is the clean comparison, the a-priori one the honest one);
                         - uncertainty: BLOCK BOOTSTRAP BY TEST DAY (the independent unit is the day, not the (step, cell)
                           pair), paired: both families are recomputed on the same resampled days.
  2. COVERAGE OF THE MARGIN  coverage on test of the bound (eps list) and, for contrast, of the point rule (tau list):
                         overall, by activity decile of the cell, share of cells more than 5 points under the target, 1st
                         percentile and minimum over cells; every number with a day-bootstrap interval. It does not depend
                         on the power model.
  3. ROBUSTNESS          the comparison is repeated changing ONE assumption at a time (cap_q, cap_headroom, wake-up cost,
                         power model) and reports whether the sign of the gain survives, with its interval.
                         The horizon is not varied here (it needs another load of the checkpoints): run the script per horizon.

Excess unmet is used (not the absolute one) so that budgets mean the same in every variant: with cap_q < 1 even the
always-on cell has unmet traffic, which is not caused by the sleep decision.

Saved in --out_dir (default as energy_eval.py):
    pareto_gain_h<min>.csv       variant, kind (curve / apriori), budget, energies, unmet, gain with interval
    pareto_coverage_h<min>.csv   coverage checks with intervals
    pareto_validation_h<min>.png 2 x 2: frontiers, gain, coverage by decile, robustness (base variant in the first 3)

Own options (all the options of energy_eval.py / schedule_conformal.py are accepted too):
    --budgets    excess-unmet limits, % of the traffic (default 0.1 0.2 0.5)
    --n_boot     bootstrap resamples of the test days (default 1000)
    --ci         width of the interval in % (default 90 = 5th-95th percentile)
    --cov_eps    margins checked for coverage (default 0.1 0.05 0.02)
    --cov_tau    point-rule targets checked for coverage (default 1.0 0.8)
    --scenario   level set (default partial)
    --no_robust  only the base variant

Usage (from the repository root):
    python src/analysis/pareto_validation.py --horizon 1 \
        --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
"""
import argparse
import copy
import csv
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import energy_eval as ee
import energy_model as em
import schedule_conformal as sc
from conformal_eval import N_BINS

FAM_P, FAM_B = ee.FAMILIES
GRID = np.geomspace(0.05, 1.0, 10)         # excess-unmet budgets of the a-posteriori curve [% of the traffic]
# one-at-a-time variants of the assumptions: (label, {option: value})
VARIANTS = [("base", {}),
            ("cap_q=0.999", {"cap_q": 0.999}), ("cap_q=0.99", {"cap_q": 0.99}),
            ("cap_headroom=1.2", {"cap_headroom": 1.2}), ("cap_headroom=1.5", {"cap_headroom": 1.5}),
            ("wake_steps=0", {"wake_steps": 0.0}), ("wake_steps=0.25", {"wake_steps": 0.25}),
            ("wake_steps=3", {"wake_steps": 3.0}),
            ("power=ideal", {"power_model": "ideal"}),
            ("power=Golard 80/40", {"p0": 80.0, "p_sleep": 40.0}),
            ("p_sleep=52", {"p_sleep": 52.0})]


# ---------------------------------------------------------------------------------------------------------- options
def parse_all():
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--budgets", type=float, nargs="*", default=[0.1, 0.2, 0.5])
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--ci", type=float, default=90.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--cov_eps", type=float, nargs="*", default=[0.1, 0.05, 0.02])
    ap.add_argument("--cov_tau", type=float, nargs="*", default=[1.0, 0.8])
    ap.add_argument("--no_robust", action="store_true")
    own, rest = ap.parse_known_args()
    args = ee.parse_all(rest)
    vars(args).update({f"pv_{k}": v for k, v in vars(own).items()})
    return args


# ------------------------------------------------------------------------------------------ per-day cost tables
def setup(args, cal, levels):
    """Power model, wake-up cost and capacities [levels, cells] of one variant of the assumptions."""
    power = ee.make_power(args)
    full_w = float(power.watts(power.n_trx, 1.0))
    kappa = args.kappa_wh if args.kappa_wh is not None else args.wake_steps * full_w * power.step_h
    cap_full = np.maximum(args.cap_headroom * np.quantile(cal["truth"], args.cap_q, axis=0), 1e-6)
    cap = em.capacities(levels, cap_full, args.sleep_frac * cap_full, args.n_trx)
    return power, kappa, cap


def day_table(split, estimates, cap, levels, power, kappa):
    """Energy [Wh, switching included] and unmet [a.u.] of every policy, summed DAY BY DAY: arrays [days, policies].
    E_on / U_on: always-on cell; X: total traffic. Totals over any set of days give the same numbers as
    em.evaluate (rows must be in time order, as everywhere else)."""
    truth = split["truth"]
    steps = split["day"] * em.STEPS_PER_DAY + split["slot"]
    consec = np.diff(steps) == 1
    _, inv = np.unique(split["day"], return_inverse=True)
    nd = int(inv.max()) + 1
    lv = np.asarray(levels)
    energy, unmet = em.step_costs(truth, cap, levels, power)

    def per_day(v):
        return np.bincount(inv, weights=v, minlength=nd)

    def one(idx):
        take = lambda a: np.take_along_axis(a, idx[:, :, None], axis=2)[:, :, 0].sum(axis=1, dtype=np.float64)
        rise = np.maximum(np.diff(lv[idx], axis=0), 0) * consec[:, None]
        switch = np.concatenate([[0.0], kappa * rise.sum(axis=1) / power.n_trx])    # charged on the row of the rise
        return per_day(take(energy) + switch), per_day(take(unmet))

    e_on, u_on = one(np.full(truth.shape, len(levels) - 1))
    cols = [one(em.choose_levels(est, cap)) for _, _, est in estimates]
    return {"E": np.stack([c[0] for c in cols], 1), "U": np.stack([c[1] for c in cols], 1),
            "E_on": e_on, "U_on": u_on, "X": per_day(truth.sum(axis=1, dtype=np.float64)),
            "keys": [(f, p) for f, p, _ in estimates]}


def metrics(tab, w):
    """Energy % and EXCESS unmet % of every policy for day weights w [R, days] (bootstrap counts): arrays [R, policies]."""
    on = w @ tab["E_on"]
    x = w @ tab["X"]
    energy = 100 * (w @ tab["E"]) / on[:, None]
    excess = 100 * ((w @ tab["U"]) - (w @ tab["U_on"])[:, None]) / x[:, None]
    return energy, excess


def energy_at(unmet, energy, budgets):
    """Lowest energy reachable with excess unmet <= budget: linear interpolation along the non-dominated points of the
    swept grid. NaN below the smallest unmet of the grid (budget not reachable), the lowest energy beyond the largest."""
    o = np.argsort(unmet, kind="stable")
    u, e = unmet[o], energy[o]
    keep = e < np.minimum.accumulate(np.concatenate([[np.inf], e[:-1]]))
    return np.interp(budgets, u[keep], e[keep], left=np.nan, right=e[keep][-1])


def pct(a, ci):
    lo, hi = (100 - ci) / 2, 100 - (100 - ci) / 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanpercentile(a, lo, axis=0), np.nanpercentile(a, hi, axis=0)


def boot_weights(n_days, n_boot, rng):
    """Row 0 = the original sample (all days once), rows 1.. = bootstrap resamples of the days (counts)."""
    draw = rng.integers(0, n_days, size=(n_boot, n_days))
    w = np.stack([np.bincount(r, minlength=n_days) for r in draw]).astype(float)
    return np.vstack([np.ones((1, n_days)), w])


# --------------------------------------------------------------------------------------------- 1. comparison
def analyse(tab_v, tab_t, W, budgets, ci):
    """Curve gain (a posteriori) and chosen-on-val gain (a priori) with day-bootstrap intervals."""
    energy_t, unmet_t = metrics(tab_t, W)
    energy_v, unmet_v = metrics(tab_v, np.ones((1, tab_v["E"].shape[0])))
    idx = {f: [i for i, (g, _) in enumerate(tab_t["keys"]) if g == f] for f in ee.FAMILIES}
    pts = np.concatenate([GRID, budgets])
    curve = {f: np.array([energy_at(unmet_t[r, idx[f]], energy_t[r, idx[f]], pts) for r in range(W.shape[0])])
             for f in ee.FAMILIES}
    gain = curve[FAM_P] - curve[FAM_B]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p_better = np.nanmean(np.where(np.isnan(gain[1:]), np.nan, gain[1:] > 0), axis=0)
    res = {"pts": pts, "n_grid": len(GRID),
           "curve": {f: (curve[f][0], *pct(curve[f][1:], ci)) for f in ee.FAMILIES},
           "gain": (gain[0], *pct(gain[1:], ci), p_better),
           "raw": {f: (unmet_t[0, idx[f]], energy_t[0, idx[f]]) for f in ee.FAMILIES},
           "on_unmet_%": 100 * float(tab_t["U_on"].sum() / tab_t["X"].sum())}
    rows = []
    for b in budgets:
        pick = {}
        for f in ee.FAMILIES:
            ok = [i for i in idx[f] if unmet_v[0, i] <= b]
            pick[f] = min(ok, key=lambda i: energy_v[0, i]) if ok else None
        if None in pick.values():
            rows.append({"budget": b, "note": "no parameter respects the limit on val"})
            continue
        ip, ib = pick[FAM_P], pick[FAM_B]
        row = {"budget": b, "param_point": tab_t["keys"][ip][1], "param_bound": tab_t["keys"][ib][1]}
        for name, arr in (("E_point", energy_t[:, ip]), ("E_bound", energy_t[:, ib]), ("U_point", unmet_t[:, ip]),
                          ("U_bound", unmet_t[:, ib]), ("gain", energy_t[:, ip] - energy_t[:, ib])):
            lo, hi = pct(arr[1:], ci)
            row[name], row[name + "_lo"], row[name + "_hi"] = float(arr[0]), float(lo), float(hi)
        row["p_better"] = float(np.mean((energy_t[1:, ip] - energy_t[1:, ib]) > 0))
        rows.append(row)
    res["apriori"] = rows
    return res


def fmt(v, lo, hi, d=2):
    return "n/a" if np.isnan(v) else f"{v:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


def print_comparison(res, budgets, args):
    ci = args.pv_ci
    print(f"\n=== a-posteriori curves at fixed excess unmet (energy % of always on; gain = point - bound, "
          f"{ci:g}% interval over test days) ===")
    print(f"{'budget':>7s} {'E point':>8s} {'E bound':>8s} {'gain (>0: bound wins)':>26s} {'P(bound wins)':>14s}")
    for j, b in enumerate(budgets):
        k = res["n_grid"] + j
        g, lo, hi, pb = res["gain"][0][k], res["gain"][1][k], res["gain"][2][k], res["gain"][3][k]
        print(f"{b:7.2f} {res['curve'][FAM_P][0][k]:8.1f} {res['curve'][FAM_B][0][k]:8.1f} {fmt(g, lo, hi):>26s} "
              f"{pb:14.2f}")
    print(f"\n=== a-priori: parameter chosen on val, applied unchanged to test (excess unmet % / energy %) ===")
    print(f"{'budget':>7s} | {'point: param':>12s} {'unmet':>7s} {'energy':>8s} | {'bound: param':>12s} {'unmet':>7s} "
          f"{'energy':>8s} | {'gain (point - bound)':>24s} {'P(wins)':>8s}")
    for r in res["apriori"]:
        if "note" in r:
            print(f"{r['budget']:7.2f} | {r['note']}")
            continue
        print(f"{r['budget']:7.2f} | {r['param_point']:12g} {r['U_point']:7.3f} {r['E_point']:8.1f} | "
              f"{r['param_bound']:12g} {r['U_bound']:7.3f} {r['E_bound']:8.1f} | "
              f"{fmt(r['gain'], r['gain_lo'], r['gain_hi']):>24s} {r['p_better']:8.2f}")
    print("(a-priori gain is only comparable where the two unmet are similar; the unmet columns show it)")


# ---------------------------------------------------------------------------------------- 2. margin coverage
def coverage_check(cal, ev, args, W):
    """Per-day-resolved coverage on test of the bound (eps) and of the point rule (tau), with bootstrap intervals."""
    c = sc.Calib(cal, ev, args)
    truth, pred = ev["truth"], ev["pred"]
    cell_mean = cal["truth"].mean(0)
    decile = np.searchsorted(np.quantile(cell_mean, np.linspace(0, 1, N_BINS + 1)[1:-1]), cell_mean, side="right")
    _, inv = np.unique(ev["day"], return_inverse=True)
    nd = int(inv.max()) + 1
    n_win = np.bincount(inv, minlength=nd).astype(float)
    cases = [(FAM_B, eps, pred + c.table(eps)[c.lb_e], 1 - eps) for eps in args.pv_cov_eps]
    cases += [(FAM_P, tau, pred / tau, None) for tau in args.pv_cov_tau]
    out = []
    for fam, param, est, target in cases:
        ok_day = np.zeros((nd, truth.shape[1]))
        np.add.at(ok_day, inv, (truth <= est).astype(float))
        cell_cov = (W @ ok_day) / (W @ n_win)[:, None]                 # [R, cells]
        dec = np.stack([cell_cov[:, decile == g].mean(axis=1) for g in range(N_BINS)], axis=1)
        stat = {"overall": cell_cov.mean(axis=1), "decile_min": dec.min(axis=1), "decile_max": dec.max(axis=1),
                "cell_p1": np.quantile(cell_cov, 0.01, axis=1), "cell_min": cell_cov.min(axis=1)}
        if target is not None:
            stat["cells_5pt_below_%"] = 100 * (cell_cov < target - 0.05).mean(axis=1)
        row = {"family": fam, "param": param, "target": target, "decile_mean": dec[0], "dec_lo": None, "dec_hi": None}
        row["dec_lo"], row["dec_hi"] = pct(dec[1:], args.pv_ci)
        for k, v in stat.items():
            lo, hi = pct(v[1:], args.pv_ci)
            row[k] = (float(v[0]), float(lo), float(hi))
        out.append(row)
    return out


def print_coverage(cov, args):
    print(f"\n=== coverage on test (%, {args.pv_ci:g}% interval over test days) ===")
    print(f"{'policy':22s} {'param':>6s} {'target':>7s} {'overall':>20s} {'worst decile':>20s} {'cell p1':>8s} "
          f"{'cell min':>9s} {'cells <-5pt':>12s}")
    for r in cov:
        tgt = "" if r["target"] is None else f"{100 * r['target']:.0f}%"
        below = "" if "cells_5pt_below_%" not in r else f"{r['cells_5pt_below_%'][0]:.1f}%"
        f_ = lambda t: f"{100 * t[0]:5.1f} [{100 * t[1]:5.1f},{100 * t[2]:5.1f}]"
        print(f"{r['family']:22s} {r['param']:6g} {tgt:>7s} {f_(r['overall']):>20s} {f_(r['decile_min']):>20s} "
              f"{100 * r['cell_p1'][0]:7.1f}% {100 * r['cell_min'][0]:8.1f}% {below:>12s}")
    print("read: the bound must sit near its target in every decile and in the tail of the cells; the point rule has no target.")


# ----------------------------------------------------------------------------------------------- 3. robustness
def print_robust(results, budgets, args):
    print(f"\n=== robustness: gain = E_point - E_bound at fixed excess unmet (>0: bound wins), "
          f"{args.pv_ci:g}% interval; * = interval above 0 ===")
    head = " | ".join(f"{'budget ' + format(b, 'g'):^24s}" for b in budgets)
    print(f"{'variant':20s} {'always-on unmet%':>16s} | {head}")
    n_ok = 0
    for name, res in results:
        cells, all_ok = [], True
        for j in range(len(budgets)):
            k = res["n_grid"] + j
            g, lo, hi = res["gain"][0][k], res["gain"][1][k], res["gain"][2][k]
            good = (not np.isnan(lo)) and lo > 0
            all_ok &= good
            cells.append(f"{fmt(g, lo, hi, 1):>22s}{'*' if good else ' '} ")
        n_ok += all_ok
        print(f"{name:20s} {res['on_unmet_%']:16.3f} | " + " | ".join(cells))
    print(f"\nthe bound is distinguishably cheaper at ALL budgets in {n_ok} of {len(results)} variants "
          f"(n/a = budget below the smallest unmet reachable by a family)")


# ------------------------------------------------------------------------------------------------------ outputs
def save_gain_csv(results, path):
    rows = []
    for name, res in results:
        for j, b in enumerate(res["pts"]):
            rows.append({"variant": name, "kind": "curve", "budget_%": float(b),
                         "E_point": res["curve"][FAM_P][0][j], "E_bound": res["curve"][FAM_B][0][j],
                         "gain": res["gain"][0][j], "gain_lo": res["gain"][1][j], "gain_hi": res["gain"][2][j],
                         "p_bound_wins": res["gain"][3][j]})
        for r in res["apriori"]:
            rows.append({"variant": name, "kind": "apriori", "budget_%": r["budget"],
                         **{k: v for k, v in r.items() if k != "budget"}})
    sc.prepare(path)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {path}")


def save_cov_csv(cov, path):
    rows = []
    for r in cov:
        row = {"family": r["family"], "param": r["param"], "target": "" if r["target"] is None else r["target"]}
        for k in ("overall", "decile_min", "decile_max", "cell_p1", "cell_min", "cells_5pt_below_%"):
            if k in r:
                row[k], row[k + "_lo"], row[k + "_hi"] = r[k]
        for g in range(N_BINS):
            row[f"decile{g}"], row[f"decile{g}_lo"], row[f"decile{g}_hi"] = r["decile_mean"][g], r["dec_lo"][g], r["dec_hi"][g]
        rows.append(row)
    sc.prepare(path)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {path}")


def figure(base, apriori_budgets, cov, results, args, path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    n = base["n_grid"]
    grid = base["pts"][:n]
    # (a) frontiers
    ax = axes[0, 0]
    for fam in ee.FAMILIES:
        u, e = base["raw"][fam]
        ax.plot(u[u > 0], e[u > 0], ".", color=ee.COLORS[fam], alpha=0.35)
        med, lo, hi = (a[:n] for a in base["curve"][fam])
        ax.plot(grid, med, "-", color=ee.COLORS[fam], label=fam)
        ax.fill_between(grid, lo, hi, color=ee.COLORS[fam], alpha=0.15)
        for r in base["apriori"]:
            if "note" not in r:
                ax.plot(r["U_point" if fam == FAM_P else "U_bound"], r["E_point" if fam == FAM_P else "E_bound"],
                        "D", color=ee.COLORS[fam], mfc="white", ms=7)
    ax.plot([], [], "D", color="gray", mfc="white", label="a priori (parameter chosen on val)")
    ax.set(xscale="log", xlabel="excess unmet traffic [% of total]", ylabel="energy [% of always on]",
           title="frontiers on test (dots: swept parameters, band: day bootstrap)")
    ax.legend(fontsize=8)
    # (b) gain
    ax = axes[0, 1]
    g, lo, hi, _ = (a[:n] for a in base["gain"])
    ax.plot(grid, g, "-", color="tab:red", label="a posteriori (curves)")
    ax.fill_between(grid, lo, hi, color="tab:red", alpha=0.15)
    for r in base["apriori"]:
        if "note" not in r:
            ax.errorbar(r["U_bound"], r["gain"], yerr=[[r["gain"] - r["gain_lo"]], [r["gain_hi"] - r["gain"]]],
                        fmt="D", color="black", mfc="white", capsize=3)
    ax.errorbar([], [], yerr=[[0], [0]], fmt="D", color="black", mfc="white", label="a priori (x = unmet of the bound)")
    ax.axhline(0, color="black", ls=":")
    ax.set(xscale="log", xlabel="excess unmet traffic [% of total]", ylabel="energy saved by the bound [points of % always on]",
           title="gain of the bound over the point forecast (> 0: bound wins)")
    ax.legend(fontsize=8)
    # (c) coverage by decile
    ax = axes[1, 0]
    xs = np.arange(N_BINS)
    cmap = plt.get_cmap("tab10")
    bounds = [r for r in cov if r["family"] == FAM_B]
    for i, r in enumerate(bounds):
        m = 100 * np.asarray(r["decile_mean"])
        ax.errorbar(xs + 0.06 * (i - len(bounds) / 2), m, yerr=[m - 100 * np.asarray(r["dec_lo"]), 100 * np.asarray(r["dec_hi"]) - m],
                    fmt="o-", ms=4, capsize=2, color=cmap(i), label=f"bound eps = {r['param']:g}")
        ax.axhline(100 * r["target"], color=cmap(i), ls=":", lw=1)
    for r in (r for r in cov if r["family"] == FAM_P):
        ax.plot(xs, 100 * np.asarray(r["decile_mean"]), "s--", ms=4, color="gray", alpha=0.7,
                label=f"point tau = {r['param']:g}")
    ax.set(xlabel="activity decile of the cell (0 = quietest, 9 = busiest)", ylabel="coverage on test [%]",
           title="coverage by decile (dotted: targets)")
    ax.legend(fontsize=7, ncol=2)
    # (d) robustness at the middle budget
    ax = axes[1, 1]
    j = n + len(apriori_budgets) // 2
    labels, ys = [], np.arange(len(results))[::-1]
    for y, (name, res) in zip(ys, results):
        gg, l, h = res["gain"][0][j], res["gain"][1][j], res["gain"][2][j]
        if not np.isnan(gg):
            ax.errorbar(gg, y, xerr=[[gg - l], [h - gg]], fmt="o", color="tab:red", capsize=3)
        labels.append(name)
    ax.axvline(0, color="black", ls=":")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set(xlabel="gain at the middle budget [points of % always on]",
           title=f"robustness: gain at excess unmet {apriori_budgets[len(apriori_budgets) // 2]:g}%")
    for a in axes.ravel():
        a.grid(alpha=0.3)
    fig.tight_layout()
    sc.prepare(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


# --------------------------------------------------------------------------------------------------------- main
def main():
    args = parse_all()
    os.makedirs(args.out_dir, exist_ok=True)
    cal, ev = sc.load_cal_ev(args)
    h = args.horizon * 10
    scen_all = ee.scenarios(args)
    scen = args.pv_scenario or ("partial" if "partial" in scen_all else next(iter(scen_all)))
    levels = scen_all[scen]
    n_days = np.unique(ev["day"]).size
    print(f"\n##### horizon {h} min | {ev['members']} members | scenario {scen} {levels} | test windows "
          f"{ev['pred'].shape[0]} x {ev['pred'].shape[1]} cells | {n_days} test days")
    if n_days < 10:
        print(f"WARNING: only {n_days} test days: the bootstrap intervals are rough, read them as orders of magnitude")
    rng = np.random.default_rng(args.pv_seed)
    W = boot_weights(n_days, args.pv_n_boot, rng)              # the same resamples for every variant (paired)
    est_val = list(ee.policy_estimates(cal, cal, args))        # the estimates do not depend on the assumptions varied
    est_test = list(ee.policy_estimates(cal, ev, args))
    budgets = np.array(args.pv_budgets)

    results = []
    for name, mods in (VARIANTS[:1] if args.pv_no_robust else VARIANTS):
        a = copy.copy(args)
        for k, v in mods.items():
            setattr(a, k, v)
        if "wake_steps" in mods:
            a.kappa_wh = None                                  # kappa_wh would override wake_steps
        print(f"\n--- variant: {name} ---")
        power, kappa, cap = setup(a, cal, levels)
        print(em.describe(power, kappa))
        tab_v = day_table(cal, est_val, cap, levels, power, kappa)
        tab_t = day_table(ev, est_test, cap, levels, power, kappa)
        results.append((name, analyse(tab_v, tab_t, W, budgets, args.pv_ci)))
        if name == "base":
            print_comparison(results[0][1], budgets, args)

    cov = coverage_check(cal, ev, args, W)
    print_coverage(cov, args)
    if len(results) > 1:
        print_robust(results, budgets, args)

    save_gain_csv(results, os.path.join(args.out_dir, f"pareto_gain_h{h}.csv"))
    save_cov_csv(cov, os.path.join(args.out_dir, f"pareto_coverage_h{h}.csv"))
    figure(results[0][1], budgets, cov, results, args, os.path.join(args.out_dir, f"pareto_validation_h{h}.png"))


if __name__ == "__main__":
    main()
