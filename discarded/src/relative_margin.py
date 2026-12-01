"""
Relative conformal margin (DISCARDED): a margin proportional to the forecast, instead of the additive margin per
predicted-level decile used by the adopted method (src/analysis/schedule_conformal.py, class Calib).

    score    s = (y - forecast) / max(forecast, floor)          relative error, floor in a.u. (default 1.0)
    margin   q(eps, decile of the forecast) = conformal quantile of s on the calibration split (val)
    bound    forecast + max(forecast, floor) * q

Same marginal coverage guarantee as the additive margin, with a margin that grows with the forecast of each cell.

Why it was discarded (details in discarded/README.md and results/RESULTS_ANALYSIS.md, section 10):
over all 2500 cells it covers like the additive margin (cells more than 5 points below the target: 2.7% with
both; 10th percentile of the per-cell coverage 92.8% with both) and it gives no robust gain in energy or unmet
traffic. It only fixes the 5 busiest cells (95.9% against 86.5% at eps 0.05).

The code is kept here for reproducibility. It was part of src/analysis/energy_eval.py as the family
"bound (relative margin)" (commit 35d602c and the outputs of the run in commit 0974bc7; in
discarded/results/costs/relative_margin/). To use it again, copy the two functions into a script that builds
the estimates of energy_eval.policy_estimates and add the family to FAMILIES.

Needs src/analysis (conformal_eval, schedule_conformal) on sys.path.
"""
import os
import sys

import numpy as np

# the scripts of src/analysis (schedule_conformal, conformal_eval, ...) are imported by bare name
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "analysis"))
from conformal_eval import N_BINS, conf_q


def relative_table(c, cal, eps, floor=1.0):
    """Per-decile conformal quantile of the relative error (y - forecast) / max(forecast, floor).
    c = schedule_conformal.Calib(cal, ev, args): it gives the residuals (c.res_c) and the decile of every
    calibration window (c.lb_c)."""
    rel = c.res_c / np.maximum(cal["pred"], floor)
    return np.array([conf_q(rel[c.lb_c == b], eps) for b in range(N_BINS)])


def relative_bound(c, cal, ev, eps, floor=1.0):
    """Upper bound [windows, cells] on the evaluation split with the relative margin."""
    q = relative_table(c, cal, eps, floor)
    return ev["pred"] + np.maximum(ev["pred"], floor) * q[c.lb_e]
