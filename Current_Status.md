# Current status (1 Dec 2026, branch `restructure`)

Short summary of where the project stands. Details: [`README.md`](README.md), [`results/RESULTS_ANALYSIS.md`](results/RESULTS_ANALYSIS.md), [`discarded/README.md`](discarded/README.md).

**Goal:** forecast the activity of 2500 cells in Milan (10-minute steps) and build a calibrated upper bound on it, to decide safely when a cell can sleep. All quantities are in activity units [a.u.], not energy.

## 1. What has been done and why

| Step | Choice | Why |
|---|---|---|
| Forecast | Ensemble of 10 STID models (seeds 0-9), 24 h in, 2 h out | MAE 16.3 a.u. against 27.0 for the best naive baseline (-40%) |
| Uncertainty | Split conformal, calibrated on val, evaluated on test | The point forecast (coverage 52%) and the Gaussian bound from the ensemble spread (57-62%) are not safe upper bounds |
| Conditioning | One margin per decile of the predicted level (Mondrian) | A global margin covers 0.67 to 0.999 depending on the level; per decile it is uniform (0.905-0.924 at 90%) and cheaper at 95-99% |
| Time-of-day schedule | 90% coverage 9-18 h, 75% otherwise, margins calibrated **per period** | One policy that matches the best fixed level in each band; switching only eps on whole-day margins does not hold the target per band |
| Horizon and window | 10 min, 9-18 h | Horizon: clear-cut (J worse at 20 and 30 min). Window: marginal (differences ≤ 0.07 in J). Confirmed on val only with a 3-fold blocked selection (`schedule_select_val.py`, `results/final_metrics/selection_val/`) |
| Sleep-cost layer | Threshold rule `estimate < theta`, wake-ups, dwell time, wake-up cost kappa | Turns the bound into sleep rate vs unmet traffic. At theta = median: STID point sleeps 51.6% with 0.07% unmet; the level margin cuts unmet to 0.02% for about 4 points of sleep. STID switches about 2.5x less than naive predictors, so it gives the highest net sleep |
| Energy model and partial shutdown | EARTH macro power model; decision = number of active chains (on/off and partial); optimum by dynamic programming as reference; policies: utilisation target (reference) and the additive conformal level margin (**adopted**) | Partial shutdown saves far more than on/off (optimum about 80% of the always-on energy against 94-97%); at a limit of 0.15% unmet traffic (always on: 0.011%) the simple rules use about 83% of the always-on energy against 78.6% for the optimum, and the utilisation target and the conformal margin are within 0.7 points of each other (about 85% of the achievable saving at lam 0.9-0.95); the conformal margin covers every activity decile on average, the utilisation target does not (88.5% in the quietest decile), but it gives no energy advantage. Numbers of the previous configuration (asleep cell absorbed by neighbours at no charge, wake-up 100 Wh): the defaults were changed to levels 1-6, a wake-up that costs one step of full power per woken chain, and capacity = observed peak, and the run has to be repeated. Depends on unmeasured assumptions (section 10 of `results/RESULTS_ANALYSIS.md`); the result holds with the fixed/sleep power ratios measured on 2023 equipment (Golard et al. 2024) and disappears if power is proportional to the load (no fixed part): the saving comes from the gap between an idle and a sleeping chain |

Chosen configuration at 10 min, 9-18 h (test): unmet 1.06% / over-provisioning 16.6% in the window, 2.62% / 9.08% outside.

**Baseline at equal weight (λ = 0.5, ε = 0.5 everywhere; `results/final_metrics/baseline_5050_h10_w9-18/`, test, all hours):** unmet 5.0% / over-provisioning 3.7%, J = 4.37, the same for the point forecast, the constant margin, fixed 50% and the schedule (differences ≤ 0.001): at ε = 0.5 the conformal margin is about zero, so the bound is the point forecast. The margin pays only when unmet is weighted much more than waste: in the window the schedule is the cheapest for λ ≥ 0.92 (`lam_sweep_h10_w9-18/`). λ is therefore the assumption that decides the value of the method, and an energy model is needed to fix it.

## 2. What was discarded and why

In almost every case the extra complexity gave a negligible gain.

| Method | Outcome |
|---|---|
| Conformal divided by the ensemble spread | Wider margins, no better uniformity: the spread adds little beyond the level |
| Busy gate (margin only on busy cells) | Loses coverage on quiet cells; scaling all margins by a constant does better (14.4% vs 15.7% over-provisioning) |
| Finer bins on the busiest decile | Significant in 9 of 9 cases, but only about -2% of J in the window |
| Decision-margin conformal | About +0.1 points of net sleep; no significance test |
| Conformal risk control (CRC) | Same net sleep as the level margin at equal unmet; formal guarantee but with a heuristic bound |
| Net savings script | Redundant: the hysteresis script with dwell 1 gives the same net sleep (it lacks only the 20 min horizon, kappa = 0 and the constant-margin ablation) |
| Relative conformal margin (proportional to the forecast) | Same coverage over all cells as the additive margin (2.7% of the cells more than 5 points below the target with both) and the same energy and unmet traffic; it only fixes the 5 busiest cells |
| Margin scaled by the error of the cell / per-cell bias correction (code deleted) | Small gain on the 68 under-covered cells (88.8% -> 92.1% coverage) for 13% more margin, a worse quietest decile and a new tail of cells far below the target; no change in energy or unmet traffic |

## 3. Known problems

**Method**
- **Selection.** Horizon and window were first compared on test; the choice was then redone on val only (3 contiguous folds of about 1.6 days, margins calibrated on the other folds with a 24 h gap) and gave the same result, so the reported test numbers are not biased by it. Limits: with 3 short folds the window is not distinguishable from noise (9-19 and 8-21 are slightly cheaper in one fold); the λ sweep is descriptive, computed on test, and not used to choose.
- **Short test, dependent data.** About 4.9 days (Tue-Sat), no holidays or events; windows and cells are strongly correlated, so the conformal guarantee is only approximate and the 99% results rest on few tail events.
- **Marginal coverage only.** Checked per level, hour and day, not systematically per cell. The few cells plotted show under-coverage on the busiest ones with the additive margin; measured over all 2500 cells (`energy_eval.py`, eps 0.05, target 95%) the additive conformal margin is close to the target on average in every activity decile, but 2.7% of the cells (68) are more than 5 points below it and the worst cell covers 81%; the 5 busiest cells cover 0.57-0.76 in 9-18 h against a 0.90 target (`schedule_busiest.png`), 0.81-0.90 against 95%, and are below the nominal level at every level from 70% to 95% (`busiest_levels.png`), while the median and a quiet (5th percentile) cell are close to target (0.952 and 0.937 at 95%, `confident_pred.png`). The top level decile groups cells of very different activity, and the busiest cells are the most critical for QoS.
- **No measured energy.** The energy model (section 10 of `results/RESULTS_ANALYSIS.md`) rests on assumptions that are not in the data: EARTH parameters of a 2010 macro base station, one cell = one site, capacity of an asleep cell, no cost for the neighbours; sleep %, unmet and over-provisioning are proxies, and theta, kappa and lam are not measured.
- **Default λ in the window.** At λ = 0.90 fixed 90% is marginally cheaper than the schedule in the window (J 2.614 vs 2.618); the schedule wins there only from λ ≈ 0.92.

**Repository**
- `.git` is about 563 MB (large files committed in the past); check before sharing or cloning on the cluster.
- `scripts/git_update.sh` runs `git add -A` + commit "Update" + push: it stages everything not ignored.
- `datasets/MILAN/cell_ids.npy` is missing: `--exclude` then needs `milan_raw.csv`.
- `analyse_result.py` doubles as a script and as the shared library of every analysis script, and the discarded scripts reach `src/analysis/` through `sys.path`: works, but fragile if files move.

Fixed on 30 Nov 2026: all outputs now live under `results/` (and `discarded/results/` for the discarded methods), every script writes by default into the folder its committed results are in, the discarded scripts are documented in English, and the logs are in `results/logs/` and `discarded/results/logs/`.

## 4. Possible next steps

Ordinary days are assumed, so the stress test on modified days (burst, noise, time shift) is not planned.

1. **Energy:** a first model (EARTH macro, partial shutdown levels, optimum by dynamic programming) is done and shows a large potential for partial shutdown, but it rests on unmeasured assumptions (section 10 of `results/RESULTS_ANALYSIS.md`); find or build a real traffic-to-power model, so that sleep % and margins become energy; this also fixes realistic values of λ, theta and kappa; meanwhile results are also given at a fixed limit of unmet traffic (`energy_budget.py`), which needs no λ. The literature search on power models and partial sleep is done (EARTH D2.3 for the power model; DeepBSC and the Politecnico di Torino work for sleep control on the same dataset; carrier shutdown and antenna muting for partial shutdown): no paper gives numbers comparable with ours, so the comparison that holds is the one with the optimum of the energy model; a baseline of the two-threshold hysteresis kind (carrier shutdown) could still be added.
2. **Integrate the costs:** one cost combining the weighted cost J (unmet, over-provisioning) and the sleep-cost layer (power per level, switching cost kappa, unmet weight).
3. **Decide the operating point:** with an energy model, choose the operating point as a limit on unmet traffic (for example 0.15%, see `energy_budget.py`) or λ (or eps per band) from the real cost of unmet traffic against wasted capacity, and decide whether the margin is needed for the sleep decision at all (it costs about 4 points of sleep for 0.05 points of unmet; at λ = 0.5 it is not needed).
4. **Coverage per cell, over all cells (decided):** measured and diagnosed on 1 Dec (section 10.1 of `results/RESULTS_ANALYSIS.md`): 68 cells (2.7%) are more than 5 points below the 95% target; they have about twice the forecast error and a systematic under-forecast (+6% of their mean), the problem is persistent (val/test correlation 0.84) and spatially clustered (low-activity zones in the lower rows of the grid). A relative margin and a margin scaled by the error of the cell (with bias correction) were tested and not adopted; the additive margin stays in the schedule. Remaining options: more calibration days (not available) or a better forecast for those zones.
5. **Grids of `energy_eval.py` (done):** extended (tau up to 1.5, eps 0.002-0.9); the best parameter is still at the edge only at the extremes of lam (0.5 and >= 0.995).
6. **Later:** more data (holidays, events) and online recalibration against drift.
