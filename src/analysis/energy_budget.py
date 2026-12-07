"""
Energy at a fixed QoS budget, from the CSV files of energy_eval.py (no data or checkpoints needed).

Instead of fixing the weight lam of J, fix the largest acceptable unmet traffic (% of the traffic) and report, for
each policy family, the lowest energy (% of always on) among the swept parameters that respect it. The optimum
comes only from the lam grid of energy_optimal.csv, so its energy is an upper bound on the true constrained
optimum. As in energy_eval.py the parameter is chosen with hindsight on the test set (a best case). For the
scheduled margin the parameter is eps inside the window (eps outside = column eps_out of energy_policies.csv); the
plain STID forecast has no parameter, so it is either within the limit or n/a.

    python src/analysis/energy_budget.py [--dir results/costs/energy] [--budgets 0.02 0.05 0.1 0.15 0.2 0.3 0.5 1]

Writes <dir>/energy_unmet_budget.csv and prints the table.
"""
import argparse
import csv
import os

FAMILIES = ("point (STID)", "bound (scheduled margin)")   # baseline and our method, as in energy_eval.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/costs/energy")
    ap.add_argument("--budgets", type=float, nargs="*", default=[0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0])
    args = ap.parse_args()
    if not args.budgets:
        raise SystemExit("--budgets needs at least one value")

    def read(name):
        with open(os.path.join(args.dir, name), newline="") as fh:
            return [{k: (float(v) if k in ("energy_%", "unmet_%") else v) for k, v in r.items()}
                    for r in csv.DictReader(fh)]

    pol, opt = read("energy_policies.csv"), read("energy_optimal.csv")
    missing = [f for f in FAMILIES if not any(r["family"] == f for r in pol)]
    if missing:
        raise SystemExit(f"families {missing} not in energy_policies.csv: rerun energy_eval.py")
    rows = []
    for scen in dict.fromkeys(r["scenario"] for r in pol):
        on = next(r for r in pol if r["scenario"] == scen and r["family"] == "always on")
        print(f"\n== {scen} (energy % of always on, parameter, unmet %; always on has {on['unmet_%']:.3f}% unmet)")
        print(f"{'unmet <=':>9s} {FAMILIES[0]:>26s} {FAMILIES[1]:>26s} {'optimum (lam grid)':>22s}")
        for b in args.budgets:
            cells = []
            for fam, src in [(f, [r for r in pol if r["family"] == f]) for f in FAMILIES] + [("optimum", opt)]:
                ok = [r for r in src if r["scenario"] == scen and r["unmet_%"] <= b]
                best = min(ok, key=lambda r: r["energy_%"]) if ok else None
                rows.append({"scenario": scen, "unmet_budget_%": b, "family": fam,
                             "energy_%": "" if best is None else best["energy_%"],
                             "unmet_%": "" if best is None else best["unmet_%"],
                             "param": "" if best is None else best.get("param", best.get("lam", ""))})
                cells.append("n/a" if best is None else f"{best['energy_%']:.1f} ({best.get('param', best.get('lam')):>5s}) {best['unmet_%']:.3f}"
                             if fam != "optimum" else f"{best['energy_%']:.1f} {best['unmet_%']:.3f}")
            print(f"{b:9.2f} {cells[0]:>26s} {cells[1]:>26s} {cells[2]:>22s}")
    path = os.path.join(args.dir, "energy_unmet_budget.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
