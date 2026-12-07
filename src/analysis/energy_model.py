"""
What and why: power and cost model of a cell whose transceiver units can be put to sleep (numpy only, no data
loading), with the dynamic-programming optimum that knows the true activity, so that forecast-based decisions can
be turned into energy and unmet traffic and compared with the best achievable.

Results: none on its own; energy_eval.py uses it and writes results/costs/energy/ (energy % of always on, unmet %,
switching), which shows how close each policy gets to the optimum.

Run: not a script; import it (import energy_model as em), as energy_eval.py does.

Power (EARTH linear form, Auer et al. D2.3 eq. 4-3; eq. 3 of Lopez-Perez et al., IEEE COMST 2022; docs/LITERATURE.md):
    active unit    P = P0 + dp * P_max * rho          rho = load of the unit in [0, 1]
    sleeping unit  P = P_sleep
    defaults       N_TRX 12 (3 sectors x 4 carriers / TRX chains), P_max 20 W, dp 4.7, P0 80 W, P_sleep 40 W
                   -> 174 W per unit at full load, 2.1 kW per site (Golard et al. 2024, 3-sector 4T4R LTE site)
Only two ratios matter: the fixed share P0 / (P0 + dp P_max) = 0.46 and the sleep share P_sleep / (P0 + dp P_max)
= 0.23, computed from Golard et al. 2024 (eq. 4-12, Table II; 0.14 without the baseband link). EARTH (P0 130 W,
P_sleep 75 W: 0.58 / 0.33) is a sensitivity variant; Power.ideal() (P0 = P_sleep = 0) is the limit case in which
sleeping brings nothing beyond following the load. Not a massive MIMO model (64 antennas need eq. 5-8 of the survey).

Levels: level k = number of active units (0 = whole cell asleep, only with energy_eval.py --with_onoff).
    power  = k * (P0 + dp * P_max * rho_k) + (N_TRX - k) * P_sleep,   rho_k = min(1, y / cap_k)
    cap_k  = cap_full * k / N_TRX  [a.u. of the activity index y]; level 0 keeps a residual capacity theta
    unmet  = max(y - cap_k, 0); energy = power * step_h [Wh]
    switching: raising the level by dk costs kappa_wh * dk / N_TRX [Wh], lowering it is free. kappa_wh is NOT
    measured (energy_eval.py --wake_steps: default one minute at full power).
Cost: J = lam * unmet_% + (1 - lam) * energy_%, unmet_% = 100 sum(unmet) / sum(y), energy_% = 100 (energy +
switching) / energy of the always-on cell. Assumptions to state with every result: one macro site per cell, and
cap_full / theta (the mapping from activity to load) are parameters, not measurements.
"""
from dataclasses import dataclass

import numpy as np

STEPS_PER_DAY = 144


@dataclass(frozen=True)
class Power:
    n_trx: int = 12            # shutdown units (3 sectors x 4 carriers / TRX chains)
    p_max: float = 20.0        # W, maximum RF output power per unit (EARTH)
    p0: float = 80.0           # W, supply power of an active unit at zero load (fixed share 0.46, Golard 2024)
    dp: float = 4.7            # slope of the load-dependent part (EARTH)
    p_sleep: float = 40.0      # W, supply power of a sleeping unit (sleep share 0.23, Golard 2024)
    step_h: float = 10 / 60    # hours per time step

    def watts(self, k, rho):
        """Supply power [W] with k active chains at load rho (0 chains: all asleep). rho may be an array."""
        return k * (self.p0 + self.dp * self.p_max * rho) + (self.n_trx - k) * self.p_sleep

    @classmethod
    def ideal(cls, **kw):
        """Power proportional to the load from the origin (no fixed part, nothing drawn when asleep)."""
        return cls(p0=0.0, p_sleep=0.0, **kw)


def describe(power, kappa_wh):
    """One-line sanity summary of a power model: full load, no load, asleep, and kappa as minutes of full power."""
    full, idle, sleep = (float(power.watts(power.n_trx, 1.0)), float(power.watts(power.n_trx, 0.0)),
                         float(power.watts(0, 0.0)))
    kind = "ideal" if power.p0 == 0 and power.p_sleep == 0 else "realistic"
    return (f"{kind} power model: cell at full load {full:.0f} W, at no load {idle:.0f} W ({100 * idle / full:.0f}%), "
            f"asleep {sleep:.0f} W ({100 * sleep / full:.0f}%); kappa {kappa_wh:g} Wh = {60 * kappa_wh / full:.1f} min "
            f"of full power")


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
        rho = np.minimum(truth / np.maximum(cap[j], 1e-9), 1.0)
        energy[:, :, j] = power.watts(k, rho) * power.step_h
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
