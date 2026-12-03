"""
A-priori test: can the parameter be chosen on the calibration split (val) and still meet an unmet-traffic limit on test?

energy_eval.py / energy_budget.py pick the best parameter of each family WITH HINDSIGHT on the test set. Here, for each
limit on unmet traffic (% of the traffic), the parameter is chosen on val only (the lowest-energy tau or eps whose val
unmet respects the limit), then applied unchanged to the test set. Per family and limit it reports the unmet and the
energy obtained on test, and how far unmet is from the limit. A method whose parameter transfers lands near the limit
(or below it); one that does not lands above it.

Same options as energy_eval.py (data, checkpoints, power model, levels, wake-up cost), plus:
    --budgets        unmet limits, % of the traffic (default 0.05 0.1 0.15 0.2 0.3 0.5 1.0)

Saved in --out_dir (default as energy_eval.py): energy_apriori.csv and energy_apriori_h<min>.png
(left: unmet obtained on test against the limit, the diagonal is the limit; right: energy on test).

Usage (from the repository root):
    python src/analysis/energy_apriori.py --horizon 1 \
        --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import energy_eval as ee
import energy_model as em
import schedule_conformal as sc

BUDGETS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0]


def split_rows(split, estimates, cap_full, theta, power, kappa, args, scen_levels):
    """{(family, param): metrics} of every swept policy on one split, for one level set."""
    truth = split["truth"]
    steps = split["day"] * em.STEPS_PER_DAY + split["slot"]
    consec = np.diff(steps) == 1
    cap = em.capacities(scen_levels, cap_full, theta, args.n_trx)
    energy, unmet = em.step_costs(truth, cap, scen_levels, power)
    return {(fam, param): em.evaluate(em.choose_levels(est, cap), energy, unmet, truth, scen_levels, power, kappa, consec)
            for fam, param, est in estimates}


def run(cal, ev, args):
    power = ee.make_power(args)
    full_w = float(power.watts(power.n_trx, 1.0))
    kappa = args.kappa_wh if args.kappa_wh is not None else args.wake_steps * full_w * power.step_h
    print(em.describe(power, kappa))
    cap_full = np.maximum(args.cap_headroom * np.quantile(cal["truth"], args.cap_q, axis=0), 1e-6)
    theta = args.sleep_frac * cap_full
    # estimates on val use the margin calibrated on val itself (this is how eps is set); on test the same margins
    on_val = list(ee.policy_estimates(cal, cal, args))
    on_test = list(ee.policy_estimates(cal, ev, args))
    rows = []
    for scen, levels in ee.scenarios(args).items():
        val = split_rows(cal, on_val, cap_full, theta, power, kappa, args, levels)
        test = split_rows(ev, on_test, cap_full, theta, power, kappa, args, levels)
        for fam in ee.FAMILIES:
            keys = [k for k in val if k[0] == fam]
            for b in args.budgets:
                ok = [k for k in keys if val[k]["unmet_%"] <= b]
                row = {"scenario": scen, "family": fam, "budget_%": b}
                if ok:
                    k = min(ok, key=lambda k: val[k]["energy_%"])
                    row.update({"param": k[1], "val_unmet_%": val[k]["unmet_%"], "val_energy_%": val[k]["energy_%"],
                                "test_unmet_%": test[k]["unmet_%"], "test_energy_%": test[k]["energy_%"],
                                "test_minus_budget_%": test[k]["unmet_%"] - b})
                rows.append(row)
    return rows


def print_table(rows):
    for scen in dict.fromkeys(r["scenario"] for r in rows):
        print(f"\n== {scen}: parameter chosen on val, applied to test (unmet % of the traffic, energy % of always on)")
        print(f"{'limit':>6s} | {'point / target':^34s} | {'bound (level margin)':^34s}")
        print(f"{'':>6s} | {'param':>6s} {'unmet':>7s} {'energy':>8s} {'excess':>8s} | "
              f"{'param':>6s} {'unmet':>7s} {'energy':>8s} {'excess':>8s}")
        for b in dict.fromkeys(r["budget_%"] for r in rows if r["scenario"] == scen):
            cells = []
            for fam in ee.FAMILIES:
                r = next(x for x in rows if x["scenario"] == scen and x["family"] == fam and x["budget_%"] == b)
                cells.append("n/a".center(34) if "param" not in r else
                             f"{r['param']:6g} {r['test_unmet_%']:7.3f} {r['test_energy_%']:8.1f} "
                             f"{r['test_minus_budget_%']:+8.3f}")
            print(f"{b:6.2f} | {cells[0]} | {cells[1]}")
    print("\nexcess = unmet on test - limit: > 0 means the limit chosen on val is not respected on test.")


def figure(rows, path):
    scens = list(dict.fromkeys(r["scenario"] for r in rows))
    fig, axes = plt.subplots(len(scens), 2, figsize=(11, 4.6 * len(scens)), squeeze=False)
    for i, scen in enumerate(scens):
        a_un, a_en = axes[i]
        for fam in ee.FAMILIES:
            sub = [r for r in rows if r["scenario"] == scen and r["family"] == fam and "param" in r]
            x = [r["budget_%"] for r in sub]
            a_un.plot(x, [r["test_unmet_%"] for r in sub], "o-", color=ee.COLORS[fam], label=fam)
            a_en.plot(x, [r["test_energy_%"] for r in sub], "o-", color=ee.COLORS[fam], label=fam)
        lim = max(r["budget_%"] for r in rows)
        a_un.plot([0, lim], [0, lim], "k:", label="limit (parameter chosen on val)")
        a_un.set(title=f"{scen}: unmet on test", xlabel="limit on unmet traffic, chosen on val [%]",
                 ylabel="unmet traffic obtained on test [%]")
        a_en.set(title=f"{scen}: energy on test", xlabel="limit on unmet traffic, chosen on val [%]",
                 ylabel="energy [% of always on]")
        for a in (a_un, a_en):
            a.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    sc.prepare(path)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--budgets", type=float, nargs="*", default=BUDGETS)
    own, rest = ap.parse_known_args()
    args = ee.parse_all(rest)
    args.budgets = own.budgets
    os.makedirs(args.out_dir, exist_ok=True)
    cal, ev = sc.load_cal_ev(args)
    print(f"\n##### horizon {args.horizon * 10} min | {ev['members']} members | evaluation windows "
          f"{ev['pred'].shape[0]} x {ev['pred'].shape[1]} cells")
    rows = run(cal, ev, args)
    print_table(rows)
    ee.save_csv(rows, os.path.join(args.out_dir, "energy_apriori.csv"))
    figure(rows, os.path.join(args.out_dir, f"energy_apriori_h{args.horizon * 10}.png"))


if __name__ == "__main__":
    main()
