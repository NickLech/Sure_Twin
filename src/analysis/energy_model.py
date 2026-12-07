"""
Energy model of a cell that can be asleep, partially shut down or fully on (numpy only, no data loading).

The power of a cell follows the shape agreed with the project supervisor: a STEP plus a SEGMENT that grows up to
the maximum (EARTH linear model). Two cases:
  - realistic (default): an active unit draws a fixed part P0 plus a part proportional to its load; a sleeping
    unit draws P_sleep;
  - ideal (`Power.ideal()`): power proportional to the load from the origin (P0 = 0, P_sleep = 0), the limit in which
    shutting down chains brings nothing beyond load following.
Only two ratios matter, the fixed share P0 / (P0 + dp P_max) and the sleep share P_sleep / (P0 + dp P_max).
Default: 0.46 and 0.23, computed from Golard et al. 2024 (eq. 4-12 and Table II, parameters fitted on 2023
equipment) for an LTE 4T4R RRU cell at 1.8 GHz, 20 MHz, 40 W per TX chain, FDD, with the baseband link share kept
on when asleep (without it the sleep share is 0.14). EARTH (Auer et al., D2.3, table 8, macro row: P0 130 W,
P_sleep 75 W, i.e. 0.58 and 0.33) is a sensitivity variant of `energy_eval.py --sensitivity`.

Each cell is modelled as one macro base station with N_TRX shutdown units (carriers of a sector, or TRX chains;
default 12 = 3 sectors x 4). The linear form is EARTH (D2.3, eq. 4-3), also eq. (3) of Lopez-Perez et al.,
IEEE COMST 2022 (see docs/LITERATURE.md):

    active unit    P = P0 + dp * P_max * rho                    rho = load of the unit, in [0, 1]
    sleeping unit  P = P_sleep
    default values N_TRX = 12, P_max = 20 W, dp = 4.7 (EARTH), P0 = 80 W, P_sleep = 40 W (Golard shares)
    -> 174 W per unit at full load, 2.1 kW per site: the value of Golard's 3-sector 4T4R LTE site (3 x 0.69 kW)

A LEVEL k is the number of active units (0 = the whole cell asleep, N_TRX = fully on). With k >= 1:

    power  = k * (P0 + dp * P_max * rho_k) + (N_TRX - k) * P_sleep,   rho_k = min(1, y / cap_k)
    cap_k  = cap_full * k / N_TRX          capacity [a.u.] of the level, in the units of the activity index y

Level 0 (only if requested, energy_eval.py --with_onoff) has power N_TRX * P_sleep and a residual capacity theta
(--sleep_frac x the full capacity, default 0): the part of its traffic above theta is counted as unmet; no neighbour
is assumed to absorb it. Global on/off is the case with levels (0, N_TRX); partial shutdown has intermediate levels.

    unmet  = max(y - cap_k, 0)             traffic that the level cannot serve
    energy = power * step_h                [Wh] per cell and step
    switching: every increase of the level costs kappa_wh * (k_new - k_old) / N_TRX [Wh]; decreases are free.
    kappa_wh is NOT measured. energy_eval.py sets it as the woken chains drawing FULL power for --wake_steps steps
    (default 0.1 = one minute: 35 Wh for a whole cell with the default values; 1 = a whole 10-min step, an upper
    bound; the activation times of the survey's sleep modes are below one second, Fig. 17);
    --kappa_wh overrides it. The level itself changes within the step (the transition time is paid only via kappa).

A unit is a carrier / TRX chain switched off for minutes (carrier shutdown, Lopez-Perez et al. 2022, Sect. VII;
deactivation of layers / bands, Golard et al. 2024, Sect. V, where the capacity is C = N_L x B, proportional to the
active layers). N_TRX only changes the granularity: with the same per-unit values both ratios are unchanged (6 and
24 are sensitivity variants). The per-unit ratios are those of a whole Golard cell, i.e. the shared parts (misc.
front-end, baseband) are spread over the units: an approximation. It is NOT a massive MIMO model (64 antennas),
which has a different power model (Lopez-Perez et al. 2022, eq. 5-8) and a rate that does not grow in proportion to
the active antennas. P_sleep / P0 = 0.5 lies between sleep modes 2 and 3 of that survey (eq. 37: 0.69 and 0.29).

Assumptions that are NOT in the data and must be stated whenever results are shown:
  - a cell is one macro cell with the parameters of the chosen power model, whatever its traffic;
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
    return (f"{type(power).__name__}: cell at full load {full:.0f} W, at no load {idle:.0f} W ({100 * idle / full:.0f}%), "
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
