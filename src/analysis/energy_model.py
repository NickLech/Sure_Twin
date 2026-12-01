"""
Energy model of a cell that can be asleep, partially shut down or fully on (numpy only, no data loading).

Each cell is modelled as one macro base station with N_TRX transceiver chains and the linear power model of
the EARTH project (Auer et al., deliverable D2.3, eq. 4-3 and table 8, macro row):

    active chain   P = P0 + dp * P_max * rho                    rho = load of the chain, in [0, 1]
    sleeping chain P = P_sleep
    macro values   N_TRX = 6, P_max = 20 W, P0 = 130 W, dp = 4.7, P_sleep = 75 W

A LEVEL k is the number of active chains (0 = the whole cell asleep, N_TRX = fully on). With k >= 1:

    power  = k * (P0 + dp * P_max * rho_k) + (N_TRX - k) * P_sleep,   rho_k = min(1, y / cap_k)
    cap_k  = cap_full * k / N_TRX          capacity [a.u.] of the level, in the units of the activity index y

Level 0 has power N_TRX * P_sleep and a residual capacity theta: its traffic is assumed to be absorbed by the
neighbouring cells up to theta (as in costs.py); the extra load of the neighbours is NOT charged (assumption).
Global on/off is the case with levels (0, N_TRX); partial shutdown has intermediate levels.

    unmet  = max(y - cap_k, 0)             traffic that the level cannot serve
    energy = power * step_h                [Wh] per cell and step
    switching: every increase of the level costs kappa_wh * (k_new - k_old) / N_TRX [Wh] (DeepBSC uses 100 Wh
    for a sleep -> active transition); decreases are free; a wake-up is instantaneous.

Assumptions that are NOT in the data and must be stated whenever results are shown:
  - a cell is one macro site (EARTH values), whatever its traffic;
  - cap_full and theta of each cell (the mapping from activity to load) are parameters, not measurements.

Cost used to compare policies (percentages, like the weighted cost J of schedule_final_metrics.py):
    J = lam * unmet_% + (1 - lam) * energy_%
    unmet_%  = 100 * sum(unmet) / sum(y)
    energy_% = 100 * (energy + switching) / energy of the always-on cell (every cell at level N_TRX)
Both terms are expressed relative to a reference, so the absolute scale of the power model matters little.
"""
from dataclasses import dataclass

import numpy as np

STEPS_PER_DAY = 144


@dataclass(frozen=True)
class Power:
    n_trx: int = 6
    p_max: float = 20.0        # W, maximum RF output power per chain
    p0: float = 130.0          # W, supply power of an active chain at zero load
    dp: float = 4.7            # slope of the load-dependent part
    p_sleep: float = 75.0      # W, supply power of a sleeping chain
    step_h: float = 10 / 60    # hours per time step


def capacities(levels, cap_full, theta, n_trx):
    """Capacity [levels, cells] in a.u.: level 0 -> theta, level k -> cap_full * k / n_trx."""
    cap = np.empty((len(levels), cap_full.size))
    for j, k in enumerate(levels):
        cap[j] = theta if k == 0 else cap_full * k / n_trx
    if np.any(np.diff(cap, axis=0) < 0):
        raise ValueError("capacities must not decrease with the level: lower theta or add levels in order")
    return cap


def step_costs(truth, cap, levels, power):
    """Energy [Wh] and unmet [a.u.] of every (step, cell, level), float32 arrays [T, cells, L]."""
    T, C = truth.shape
    energy = np.empty((T, C, len(levels)), np.float32)
    unmet = np.empty_like(energy)
    for j, k in enumerate(levels):
        unmet[:, :, j] = np.maximum(truth - cap[j], 0)
        if k == 0:
            energy[:, :, j] = power.n_trx * power.p_sleep * power.step_h
        else:
            rho = np.minimum(truth / np.maximum(cap[j], 1e-9), 1.0)
            watts = k * (power.p0 + power.dp * power.p_max * rho) + (power.n_trx - k) * power.p_sleep
            energy[:, :, j] = watts * power.step_h
    return energy, unmet


def choose_levels(est, cap):
    """Index of the lowest level whose capacity covers the estimate [T, cells] (the top level if none does)."""
    idx = (cap[None, :, :] < est[:, None, :]).sum(axis=1)
    return np.minimum(idx, cap.shape[0] - 1)


def evaluate(idx, energy, unmet, truth, levels, power, kappa_wh, consecutive):
    """Energy %, unmet % and switching of a level trajectory idx [T, cells].
    consecutive[t] is True when row t+1 follows row t in time (switching is not charged across gaps)."""
    t_ax, c_ax = np.arange(idx.shape[0])[:, None], np.arange(idx.shape[1])[None, :]
    e_run = float(energy[t_ax, c_ax, idx].sum(dtype=np.float64))
    miss = float(unmet[t_ax, c_ax, idx].sum(dtype=np.float64))
    k = np.asarray(levels)[idx]
    rise = np.maximum(np.diff(k, axis=0), 0) * consecutive[:, None]
    e_switch = kappa_wh * float(rise.sum()) / power.n_trx
    wakeups = int(((k[1:] > k[:-1]) & consecutive[:, None]).sum())
    e_on = float(energy[:, :, -1].sum(dtype=np.float64))                 # always-on reference (top level)
    return {
        "energy_%": 100 * (e_run + e_switch) / e_on,
        "unmet_%": 100 * miss / float(truth.sum()),
        "switching_%": 100 * e_switch / e_on,
        "wakeups_day": wakeups / idx.shape[1] / (idx.shape[0] / STEPS_PER_DAY),
        "active_trx_%": 100 * float(k.mean()) / power.n_trx,
    }


def optimal_levels(energy, unmet, truth, levels, power, kappa_wh, consecutive, lam):
    """Level trajectory of every cell that minimises J = lam * unmet_% + (1 - lam) * energy_% knowing the true y
    (dynamic programming; cells are independent). It is a lower bound on the cost of any causal policy that
    uses the same level set and the same assumptions."""
    e_on = float(energy[:, :, -1].sum(dtype=np.float64))
    a = (1 - lam) * 100 / e_on                 # cost per Wh
    b = lam * 100 / float(truth.sum())         # cost per a.u. of unmet traffic
    lv = np.asarray(levels)
    trans = a * kappa_wh * np.maximum(lv[None, :] - lv[:, None], 0) / power.n_trx     # [from, to]
    cost = a * energy.astype(np.float64) + b * unmet.astype(np.float64)                # [T, cells, L], float64
    T, C, L = cost.shape
    back = np.zeros((T, C, L), np.int8)
    best = cost[0].astype(np.float64)
    for t in range(1, T):
        move = best[:, :, None] + (trans[None] if consecutive[t - 1] else 0.0)         # [cells, from, to]
        back[t] = move.argmin(axis=1)
        best = cost[t] + move.min(axis=1)
    idx = np.zeros((T, C), np.int64)
    idx[-1] = best.argmin(axis=1)
    cells = np.arange(C)
    for t in range(T - 1, 0, -1):
        idx[t - 1] = back[t][cells, idx[t]]
    return idx
