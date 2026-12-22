"""
Live demo of the SURE Twin bound on the real Milan traffic (2,500 cells) with the STID ensemble forecasts.
It uses only the project functions: load_cal_ev, conf_q, level_bound (conformal_eval.py), parse_args, Calib,
build_bounds, stats (schedule_conformal.py). Prints only, writes no file.

Needs (cluster): checkpoints/STID_MILAN, checkpoints_eval/MILAN_val, datasets/MILAN, datasets/MILAN_val.
Run from anywhere:  python demo.py            (add --checks to also print the loading checks of load_split)
"""
import contextlib
import io
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent                     # the script sits in the repo root
sys.path.insert(0, str(REPO / "src" / "analysis"))
from conformal_eval import conf_q, level_bound, load_cal_ev            # noqa: E402
from schedule_conformal import K_SCHED, Calib, build_bounds, parse_args, stats   # noqa: E402

os.chdir(REPO)                                              # checkpoint and dataset paths are relative to the repo
# adopted settings of the project (90% in 9-18 h, 75% outside, horizon 10 min); calibration = val split
show_checks = "--checks" in sys.argv
args = parse_args(["--horizon", "1", "--cal_data", "datasets/MILAN_val",
                   "--cal_ckpts", "checkpoints_eval/MILAN_val/seed*/*"] + [a for a in sys.argv[1:] if a != "--checks"])

# forecasts = mean of the 10 STID seeds; val = calibration, test = evaluation
# (load_split prints its loading checks: hidden unless --checks; errors are still raised)
print("loading the STID forecasts...")
with contextlib.redirect_stdout(sys.stdout if show_checks else io.StringIO()):
    val, test = load_cal_ev(args)
print(f"\nreal Milan traffic: {test['pred'].shape[1]} cells | STID ensemble ({test['members']} seeds), horizon 10 min | "
      f"{val['pred'].shape[0]} val and {test['pred'].shape[0]} test windows\n")

# 1) the forecast alone: true traffic below it only about half of the time
ok_point = test["truth"] <= test["pred"]
print(f"1) the forecast alone as a bound: coverage {ok_point.mean():.3f}  -> not a bound\n")

# 2) why groups: one margin for all (conf_q on every error) vs OUR margin per predicted-level group (level_bound)
res = val["truth"] - val["pred"]                            # validation errors, positive = under-estimation
up_global = test["pred"] + conf_q(res, 0.10)
up_level = level_bound(val, test, 0.10)                     # OUR APPROACH, without the time bands
quiet = test["pred"] < np.quantile(test["pred"], 0.1)       # quietest 10% of the forecasts
busy = test["pred"] > np.quantile(test["pred"], 0.9)        # busiest 10%
ok_g, ok_l = test["truth"] <= up_global, test["truth"] <= up_level
print("2) target 90%          coverage all | quiet | busy")
print(f"   one global margin       {ok_g.mean():.3f}   {ok_g[quiet].mean():.3f}   {ok_g[busy].mean():.3f}")
print(f"   margin per level group  {ok_l.mean():.3f}   {ok_l[quiet].mean():.3f}   {ok_l[busy].mean():.3f}\n")

# 3) the ADOPTED METHOD: groups by predicted level (Calib) + two margin tables, 9-18 h and other hours (build_bounds)
c = Calib(val, test, args)
bounds, (q_day, q_night), _ = build_bounds(c, test, args)
up = bounds[K_SCHED]                                        # OUR BOUND: the one passed to the digital twin
lvl = [test["pred"][c.lb_e == b].mean() for b in range(len(q_day))]
print("3) margin tables [a.u.] (one margin per predicted-level group)")
print("   group:         " + " ".join(f"{b:6d}" for b in range(len(q_day))))
print("   mean forecast: " + " ".join(f"{v:6.0f}" for v in lvl))
print(f"   9-18 h, {1 - args.day_eps:.0%}:   " + " ".join(f"{q:6.1f}" for q in q_day))
print(f"   other h, {1 - args.night_eps:.0%}:  " + " ".join(f"{q:6.1f}" for q in q_night))
day = c.day_e[:, 0]                                         # windows inside 9-18 h
cov_day, cov_out = stats(up, test, day)["cover"], stats(up, test, ~day)["cover"]
print(f"\n   coverage on test: 9-18 h {cov_day:.3f} (target {1 - args.day_eps:.2f}), "
      f"other hours {cov_out:.3f} (target {1 - args.night_eps:.2f})")

# 4) one forecast step by step: group of its level -> margin of its time band -> bound
t = int(np.flatnonzero(test["slot"] == 66)[0])              # 11:00 of the first forecast day, Tuesday (slot 66 = 11 h x 6)
cell = int(np.argmax(test["truth"].mean(0)))                # busiest cell
p, g, y = test["pred"][t, cell], c.lb_e[t, cell], test["truth"][t, cell]
print(f"\n4) busiest cell ({cell}) at 11:00: forecast {p:.0f} -> group {g} -> margin {q_day[g]:.0f} -> bound {up[t, cell]:.0f}"
      f" | true traffic {y:.0f} -> {'covered' if y <= up[t, cell] else 'NOT covered (one of the 10% allowed)'}")
