"""
Sleep-cost primitives from the activity index only: sleep decision (estimate below theta), sleep %, violation %, unmet % and wake-ups per cell-day.
Result: helper of the first sleep-cost layer, no results of its own.
Discarded: superseded on 3 Dec 2026 by the energy model (it assumes free absorption of the traffic by neighbouring cells and an unmeasured theta).
"""
import os
import sys

import numpy as np

# schedule_conformal, conformal_eval, analyse_result stay in src/analysis and are imported by bare name
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "analysis"))
from analyse_result import STEPS_PER_DAY


def sleep_decision(est, theta):
    """True where the cell sleeps: its estimate is below theta."""
    return est < theta


def sleep_cost(truth, asleep, theta):
    """Sleep rate and QoS cost of a sleep decision against the true activity."""
    violated = asleep & (truth >= theta)
    return {
        "sleep_%": 100 * asleep.mean(),
        "violation_%": 100 * violated.sum() / max(asleep.sum(), 1),
        "unmet_%": 100 * np.maximum(truth - theta, 0)[asleep].sum() / truth.sum(),
    }


def wakeups_per_cell_day(asleep, steps):
    """Asleep -> awake transitions between consecutive steps, per cell and per day.
    steps: absolute step index of each row (gaps between rows are not counted as transitions)."""
    consecutive = np.diff(steps) == 1
    woke = asleep[:-1] & ~asleep[1:] & consecutive[:, None]
    return woke.sum() / asleep.shape[1] / (len(steps) / STEPS_PER_DAY)
