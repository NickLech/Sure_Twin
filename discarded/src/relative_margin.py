"""
Conformal margin proportional to the forecast, from the quantile of (y - forecast) / max(forecast, floor) per level decile.
Result: same coverage, energy and unmet traffic as the additive margin over all 2500 cells; it only fixes the 5 busiest cells (95.9% against 86.5% at eps 0.05).
Discarded: no robust gain over the additive margin per level decile of the adopted method. Needs src/analysis on sys.path.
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
