# Current status (30 Nov 2026, branch `restructure`)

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

## 3. Known problems

**Method**
- **Selection.** Horizon and window were first compared on test; the choice was then redone on val only (3 contiguous folds of about 1.6 days, margins calibrated on the other folds with a 24 h gap) and gave the same result, so the reported test numbers are not biased by it. Limits: with 3 short folds the window is not distinguishable from noise (9-19 and 8-21 are slightly cheaper in one fold); the λ sweep is descriptive, computed on test, and not used to choose.
- **Short test, dependent data.** About 4.9 days (Tue-Sat), no holidays or events; windows and cells are strongly correlated, so the conformal guarantee is only approximate and the 99% results rest on few tail events.
- **Marginal coverage only.** Checked per level, hour and day, never per cell.
- **No energy.** Sleep %, unmet and over-provisioning are proxies; theta, kappa and the neighbour-absorption assumption are not measured.
- **Default λ in the window.** At λ = 0.90 fixed 90% is marginally cheaper than the schedule in the window (J 2.614 vs 2.618); the schedule wins there only from λ ≈ 0.92.

**Repository**
- `.git` is about 563 MB (large files committed in the past); check before sharing or cloning on the cluster.
- `scripts/git_update.sh` runs `git add -A` + commit "Update" + push: it stages everything not ignored.
- `datasets/MILAN/cell_ids.npy` is missing: `--exclude` then needs `milan_raw.csv`.
- `results/figures/schedule/schedule_summary.png` and `results/tables/schedule_margins.json` are not committed (created by `schedule_conformal.py`).
- `analyse_result.py` doubles as a script and as the shared library of every analysis script, and the discarded scripts reach `src/analysis/` through `sys.path`: works, but fragile if files move.

Fixed on 30 Nov 2026: all outputs now live under `results/` (and `discarded/results/` for the discarded methods), every script writes by default into the folder its committed results are in, the discarded scripts are documented in English, and the logs are in `results/logs/` and `discarded/results/logs/`.

## 4. Possible next steps

1. **Robustness:** stress test on modified days (burst, noise, time shift); coverage per cell or group of cells; check that excluding cells 858 and 808 does not change the conclusions.
2. **Energy:** find or build a traffic-to-power model so that sleep % and margins become energy; this also fixes realistic values of theta and kappa.
3. **Decide the operating point:** with an energy model, choose λ (or eps per band) from the real cost of unmet traffic against wasted capacity, and decide whether the margin is needed for the sleep decision at all (it costs about 4 points of sleep for 0.05 points of unmet).
4. **Later:** more data (holidays, events) and online recalibration against drift.
