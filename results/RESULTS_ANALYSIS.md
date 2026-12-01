# Results analysis (run of 14 Nov 2026; sections 8-9 updated 27-28 Nov 2026; sections 8.1-8.2 added 1 Dec 2026)
 
What the numbers printed by `analyse_result.py`, `plot_signed_error.py` and `conformal_eval.py` show, and what they do and do not prove.
 
Setup: 10 STID seeds, 2500 cells, test = 709 windows (about 4.9 days: Tue, Wed, Thu, Fri, partial Sat), calibration = val split (also 709 windows). All values are in the original activity-index scale [a.u.] (arbitrary units, see `docs/DATA_NOTES.md`); mean activity on the test is about 155 [a.u.] per cell and step.

 ---
 
## 1. Is the pipeline consistent?
 
| Check | Result | Reading |
|---|---|---|
| `max abs(targets - raw test)` | 0.0005 | The inverse z-score reproduces the raw data up to float32 rounding: the scaler is correct. |
| Windows evaluated | 709 of 709 | The last-batch fix dropped nothing. |
| Cells evaluated | 2500 of 2500 | No cell excluded. |
| Normalized MAE recomputed vs BasicTS | identical for all seeds | Predictions and targets loaded by our scripts are the ones BasicTS evaluated. |
 
Conclusion: the numbers below come from a consistent pipeline.
 
Calibration (val) vs evaluation (test) difficulty: the normalized MAE is about 0.296 on val against about 0.268 on test (about 10% higher). Val is therefore a harder split than test. This matters in section 5.
 
---
 
## 2. Forecast accuracy
 
| Model | MAE [a.u.] | RMSE [a.u.] | WAPE |
|---|---|---|---|
| last value | 27.04 | 65.71 | 0.173 |
| seasonal naive (24 h) | 28.61 | 73.49 | 0.183 |
| seeds 0-9 | 16.30 - 16.76 | 38.59 - 40.06 | 0.105 - 0.107 |
| ensemble mean | 16.32 | 38.84 | 0.105 |
 
What it shows
- STID beats the best naive baseline by about 40% in MAE (27.04 to 16.32), and the seasonal baseline by about 43%. The model learns something beyond persistence.
- The table is averaged over the 12 horizons (10 to 120 min). Per horizon (MAE in a.u., read from the "MAE per horizon" panel of `results/figures/accuracy/analysis.png`, approximate values): the ensemble goes from about 13.6 at 10 min to about 18.0 at 120 min; last value from about 16.7 to about 37; seasonal naive stays flat at about 28.5. The gain over last value is therefore about 19% at 10 min and about 51% at 120 min. Last value beats seasonal naive only up to about 70 min, which is why it looks better in the average.
- Seeds are consistent (MAE spread about 2.8%), with two groups: seeds 4, 5, 7, 9 are slightly worse (MAE 16.63 - 16.76 a.u.) than the rest (16.30 - 16.39 a.u.).
- The ensemble is about 1% better than the average member (average MAE of the seeds is 16.48 a.u.) but **not better than the best seed** (seed 6: MAE 16.30 a.u., RMSE 38.59 a.u.). Members differ only by initialization, so their errors are highly correlated and averaging gives little.
The conformal results below are at fixed horizons (10 and 30 min).
 
---
 
## 3. Where does the point forecast err?
 
From `plot_signed_error.py` (horizon 10 min, error = pred - true):
- Mean over all cells: bias -1.95 a.u., MAE of the cell-averaged error 2.32 a.u. The model **under-estimates on average** by about 2 a.u. (about 1 to 2% of mean activity). The 2.32 is the error of the average over cells, not the per-cell MAE (about 16 a.u.).
- Largest mean error by time of day (in a.u.): -6.82 at 11:10 (all days), -7.87 at 01:00 (weekdays only).
- These clock profiles are averages over only 4 to 5 days, so single points are noisy; read them as "under-estimation appears at some times of day", not as a stable pattern.
Link with section 4: the point forecast is under the truth only 48% of the time (coverage 0.518), yet the mean error is negative. The error distribution is therefore skewed: typical errors are small and balanced, but the rare large positive deviations (spikes) are under-estimated and pull the mean down. This is why a symmetric margin is not enough.
 
---
 
## 4. Can the point forecast or the ensemble be used as an upper bound?
 
Target coverage 90 / 95 / 99%, test set:
 
| Method | h = 10 min | h = 30 min |
|---|---|---|
| point (no margin) | 0.518 | 0.520 |
| gaussian ensemble (mean + z * std) | 0.566 / 0.578 / 0.601 | 0.575 / 0.590 / 0.616 |
 
- The point forecast is above the truth about half of the time, as expected: using it as a bound violates QoS in almost half of the cases.
- The Gaussian bound built on the ensemble spread is far from the target (57% when 90% is promised, 60% when 99% is promised). Its margin is tiny (1.6 to 4.1 a.u.) because the seeds agree with each other.
- The two-sided band mean +/- 1.645 std covers only 0.171 of the data (nominal 0.90). This is the clearest evidence: ensemble disagreement measures only the variability from initialization, not the real prediction uncertainty (noise, bursts), which all members miss in the same way.
Spread is weakly informative:
- Overall correlation between std and |error| is 0.375, but inside a predicted-level decile the Spearman correlation drops to 0.11 (10 min) and 0.15 (30 min). Most of the 0.375 comes from the level: busy cells have both larger spread and larger errors.
- Only the extreme deciles retain some signal (about 0.24 to 0.30 for the lowest and highest).
Conclusion: an uncalibrated bound is unsafe and the ensemble spread is not a reliable uncertainty measure. Calibration on held-out data is required.
 
---
 
## 5. Conformal upper bounds
 
### 5.1 Horizon 10 min
 
| Method | cover 90% | margin [a.u.] (% of mean) | cover 95% | margin [a.u.] (% of mean) | cover 99% | margin [a.u.] (% of mean) |
|---|---|---|---|---|---|---|
| conformal global | 0.917 | 23.5 (15.1%) | 0.961 | 49.1 (31.5%) | 0.993 | 144.0 (92.6%) |
| **conformal by level** | 0.918 | 27.5 (17.6%) | 0.963 | 41.6 (26.7%) | 0.993 | 85.6 (55.0%) |
| conformal / spread | 0.915 | 32.6 (20.9%) | 0.961 | 52.0 (33.4%) | 0.993 | 116.6 (74.9%) |
| conformal by level / spread | 0.914 | 34.7 (22.3%) | 0.960 | 54.0 (34.7%) | 0.993 | 114.9 (73.8%) |
 
### 5.2 Horizon 30 min
 
| Method | cover 90% | margin [a.u.] (% of mean) | cover 95% | margin [a.u.] (% of mean) | cover 99% | margin [a.u.] (% of mean) |
|---|---|---|---|---|---|---|
| conformal global | 0.919 | 26.5 (17.0%) | 0.962 | 55.3 (35.5%) | 0.993 | 160.4 (103.0%) |
| **conformal by level** | 0.919 | 30.8 (19.8%) | 0.962 | 46.9 (30.1%) | 0.994 | 96.0 (61.7%) |
| conformal / spread | 0.917 | 36.6 (23.5%) | 0.962 | 58.9 (37.8%) | 0.993 | 132.2 (84.9%) |
| conformal by level / spread | 0.917 | 38.0 (24.4%) | 0.962 | 59.4 (38.2%) | 0.993 | 126.1 (81.0%) |
 
### 5.3 What this shows
 
1. **Calibration on val transfers to test.** Every conformal method reaches at least the target on test. It slightly over-covers (for example 0.918 vs 0.90, 0.963 vs 0.95, 0.993 vs 0.99). This is the safe direction and is consistent with val being the harder split (section 1): the calibration errors are a bit larger than the test errors.
2. **The global margin hides a strong heterogeneity.** The overall coverage is right, but by predicted level it ranges from 0.666 to 0.999 at 90% (0.782 to 1.000 at 95%, 0.947 to 1.000 at 99%). A constant margin is far too large for low-activity predictions (coverage about 100%) and too small for high ones. Presumably the undercovered group is the highest-level cells, which are also the most critical for QoS. The extremes (min/max) are read from the table; the script does not say which decile is which.
3. **Level-conditional calibration fixes it.** `conformal by level` brings the level coverage to 0.905 - 0.924 (90%), 0.956 - 0.965 (95%) and 0.992 - 0.995 (99%), and also keeps the clock-block range (0.906 - 0.941 at 90%) and day range (0.912 - 0.926) narrow.
4. **It is also the cheapest among the uniform methods.** At 95% and 99% it has a smaller margin than the global one (41.6 vs 49.1 a.u.; 85.6 vs 144.0 a.u. at 10 min), because it does not waste margin on low-activity cells. At 90% the global margin is smaller (23.5 vs 27.5 a.u.), but only at the price of the 0.67 coverage in the top level.
5. **Dividing by the ensemble spread does not help.** Margins are larger (for example 52.0 and 54.0 vs 41.6 a.u. at 95%, 10 min) and uniformity is not better: the clock-block range gets wider (0.883 - 0.965 vs 0.906 - 0.941 at 90%). This is what section 4 predicted: spread carries little information beyond the level.
6. **The price of safety grows fast with the target.** At 10 min the margin is 17.6% of mean activity at 90%, 26.7% at 95% and 55.0% at 99%. At 30 min it is 19.8%, 30.1% and 61.7%. Going from 95% to 99% roughly doubles the margin: the error distribution has a heavy tail. The dependence on horizon is mild (about 12% more margin from 10 to 30 min).
7. **Per-day coverage is uniform, including Saturday.** At 95%, 10 min: Tue 0.960, Wed 0.957, Thu 0.965, Fri 0.969, Sat 0.963. Saturday has about 22% less activity (129 vs 166 a.u. on Tue) and lower MAE (11.9 vs 14.2 to 15.1 a.u.) and keeps the coverage. Per-day numbers at 30 min are equivalent (0.957 - 0.969).
---
 
## 6. What this does and does not prove
 
Supported
- The ensemble is clearly better than naive forecasts, and the pipeline is internally consistent.
- Neither the point forecast nor the ensemble spread gives a valid upper bound; a calibrated margin is necessary.
- With level-conditional conformal calibration on a held-out split, the empirical coverage on the test matches the target, uniformly across levels, hours of the day and days.
- The cost of the bound is quantified: about 18% to 20% extra over the prediction for 90%, 27% to 30% for 95%, 55% to 62% for 99%.
Not supported (limits)
- **Short test.** Only about 5 days, one partial weekend day, no holidays or events. Coverage on rare or anomalous days is not tested; a stress test with synthetic modified days (bursts, noise, time shift) is not part of the current repository.
- **Dependence.** Neighbouring windows and cells are strongly correlated, so the effective sample size is much smaller than the 709 x 2500 values; the finite-sample conformal guarantee assumes exchangeability, which does not hold exactly for time series. The 99% results in particular rely on few independent tail events.
- **Marginal, not per-cell.** Coverage is computed over all cells and windows together (with checks per level, hour and day). Individual cells were looked at only in the plots of a few cells, and they show the limit: the busiest cells are under-covered (at every nominal level from 70% to 95% the 5 busiest cells are below it, in `busiest_levels.png` they cover 0.81 - 0.90 against 95% and 0.60 - 0.89 over the levels 70 - 95%; 0.57 - 0.76 against 0.90 in 9-18 h in `schedule_busiest.png`), while the median cell (0.952) and a quiet one at the 5th percentile (0.937) are close to the 95% target in `confident_pred.png`. Overall coverage on all cells is on target (0.963 at 95%). Coverage over all the individual cells was not measured.
- **Distribution shift.** Here val is harder than test, which favours safety. If the shift went the other way (test harder than val), coverage would fall below target.
- **No energy metric yet.** The margin is a proxy expressed in activity units [a.u.], not in energy; converting it requires a traffic-to-power model. The sleep-mode decision rule (threshold on the bound) is simulated in section 9, but with an assumed threshold and wake-up cost, and its output is a sleep rate, not energy.
- **Configuration chosen on the test set (checked).** Horizon and window of the schedule (section 8) were first compared on the test set. The choice was then redone on val only (section 8.1) and gave the same result, so the test numbers are not biased by it. The λ sweep is descriptive, computed on the test set and not used to choose.
---
 
## 7. Suggested next steps
 
1. Express the results in energy: the schedule (section 8) gives unmet and over-provisioning percentages and section 9 gives sleep rates; a traffic-to-power model (with partial shutdown levels) is still needed to turn them into energy and to fix λ (section 8.2).
2. Integrate the sleep-cost layer (section 9) and the weighted cost J (section 8) in one cost.
3. If more data become available, extend the test (holidays, events) and consider an online/adaptive recalibration against drift. The stress test on modified days is not planned: ordinary days are assumed. Whether to quantify and fix the coverage of the busiest cells is an open decision (see `Current_Status.md`).

An up-to-date list of open problems and next steps is in [`Current_Status.md`](../Current_Status.md).

---

## 8. Time-of-day schedule (final configuration)

Instead of one coverage level for the whole day, the final approach uses **90% coverage inside a daytime window and 75% outside it**, with the margin calibrated separately per period and per predicted-level decile (`src/analysis/schedule_conformal.py`). The full comparison over horizons (10, 20, 30 min) and windows (8-21, 9-18, 9-19 h) is in [`final_metrics/horizons_windows/README.md`](final_metrics/horizons_windows/README.md) and `results/final_metrics/horizons_windows/schedule_final_metrics_all.csv`. The λ sweep (10 min, window 9-18 only) is in `results/final_metrics/lam_sweep_h10_w9-18/`.

Two metrics, both dimensionless percentages of the total activity on the test set:
- **unmet** = sum(max(true - bound, 0)) / sum(true): activity not covered (lower = safer);
- **over-provisioning** = sum(max(bound - true, 0)) / sum(true): capacity reserved but unused (lower = less waste).

Chosen configuration, horizon 10 min, window 9-18 h, scheduled and calibrated per period (test set):

| | Unmet (%) | Over-provisioning (%) |
|---|---|---|
| inside the window (9-18 h) | 1.06 | 16.60 |
| other hours | 2.62 | 9.08 |

Differences between the three windows are small (at most 0.55 percentage points in over-provisioning and 0.03 in unmet at 10 min), so the choice of the window is a marginal optimization; shorter horizons are clearly better. Note that the "window" and "other hours" metrics are computed on different sets of hours for each window, so the comparison between windows is not strictly like-for-like. These percentages are expressed in activity units, not in energy.

Refinements of the margin (busy gate, finer bins on the busiest decile) were tested and not adopted: see [`discarded/README.md`](../discarded/README.md).

Per-cell coverage: the targets (90% / 75%) hold on all cells and windows together and per level, hour and day, not per individual cell. `figures/schedule/schedule_busiest.png` shows it: the 5 busiest cells have a coverage of 0.57 - 0.76 in 9-18 h (target 0.90) and 0.72 - 0.77 outside (target 0.75). The guarantee is marginal, as stated in section 6, and the cells with the most traffic, which matter most for QoS, are the ones under-covered inside the window: the top decile of the predicted level groups cells with very different activity (from about 400 a.u. up to several thousand), so a single margin cannot fit all of them.

### 8.1 Choice of horizon and window on val only

`src/analysis/schedule_select_val.py` repeats the comparison on the val split only (3 contiguous folds of about 1.6 days; margins calibrated on the other folds, leaving a 24 h gap; the test set is not loaded). Outputs in `results/final_metrics/selection_val/`. Result: 10 min is the cheapest in every fold; 9-18 has the lowest mean J in both bands, but 9-19 and 8-21 are slightly cheaper in one fold, so the window is not distinguishable from noise and the reference is kept. Details and table: [`final_metrics/horizons_windows/README.md`](final_metrics/horizons_windows/README.md). J "all hours" is not used to compare windows, because a wider window puts more hours at λ = 0.90 and looks cheaper only for that reason.

### 8.2 Baseline at equal weight (50/50)

With λ = 0.5 the bound that minimises J is the median (ε = 0.5). Run with `--day_eps 0.5 --night_eps 0.5 --lam 0.5 --lam_night 0.5` (`results/final_metrics/baseline_5050_h10_w9-18/`, test, all hours):

| Approach | Unmet (%) | Over-provisioning (%) | J (λ = 0.5) |
|---|---|---|---|
| STID point | 5.00 | 3.75 | 4.375 |
| constant margin per period | 5.02 | 3.72 | 4.375 |
| fixed 50% | 5.05 | 3.69 | 4.374 |
| scheduled (ε = 0.5) | 5.05 | 3.69 | 4.374 |

- At equal weight all approaches coincide: the conformal margin is about zero and the ensemble mean is already calibrated at the median.
- The λ sweep (`lam_sweep_h10_w9-18/`, ε fixed at 90% / 75%) shows where the margin pays: the schedule is the cheapest in the window only for λ ≥ 0.92 and outside it for 0.67 ≤ λ ≤ 0.77; at λ = 0.5 the point forecast is the cheapest (J 4.38 against 7.34 for the schedule).
- The value of the method depends entirely on the relative cost of unmet and wasted capacity, which is not measured: it needs an energy model. 50/50 weights percentages of activity, not money or energy.

---

## 9. Sleep costs (run of 28 Nov 2026)

`src/analysis/schedule_costs.py` and `schedule_hysteresis.py`; outputs in `results/costs/sleep_costs/` and `hysteresis/` (the net sleep of the table below is the dwell 1 case of the hysteresis output; the earlier net-savings script was discarded). A cell sleeps when its estimate is below a threshold θ (quantile of y on val); its traffic is assumed to be absorbed by the neighbours. Horizon 10 min, θ = median (70 a.u.), level margin at ε = 0.10, test set:

| Estimate | sleep % | unmet % | wake-ups per cell and day | net sleep %, κ = 6 |
|---|---|---|---|---|
| oracle (true y) | 51.5 | 0 | 1.99 | 43.2 |
| STID point | 51.6 | 0.07 | 0.78 | 48.3 |
| STID + level margin | 47.8 | 0.02 | 0.79 | 44.5 |
| last value point | 51.5 | 0.08 | 1.99 | 43.2 |
| seasonal naive point | 50.6 | 0.17 | 1.97 | 42.4 |

What it shows
- With a threshold rule the unmet traffic is already small without a margin (0.07% of total activity). The level margin cuts it to 0.02% at the price of about 4 points of sleep: the margin is a QoS insurance whose value depends on the (unknown) cost of unmet traffic.
- STID switches about 2.5 times less than the naive predictors, so it gives the highest net sleep once a wake-up has a cost. With the same minimum dwell time for every predictor (dwell 3 steps) STID point still leads (48.7 against 45.5 for last value).
- The oracle is not an upper bound on net sleep when κ > 0: it follows every fluctuation and wakes up often.
- Sleep and risk are concentrated in medium-traffic cells (deciles 3-5 of the cell mean activity).
- At 30 min the results are the same within about 0.5 points.

Limits: θ, κ and the neighbour-absorption assumption are hypotheses; sleep % is a proxy, not energy. Decision-margin conformal and conformal risk control were tested on top of this layer and gave no meaningful gain (see [`discarded/README.md`](../discarded/README.md)).


---

## 10. Energy model and partial shutdown (run of 1 Dec 2026)

`src/analysis/energy_model.py`, `energy_eval.py`; outputs in `results/costs/energy/` (`energy_policies.csv`, `energy_optimal.csv`, `energy_sensitivity.csv`, `energy_cell_coverage.csv`, `energy_frontier_h10.png`; these files contain the adopted policies only) and logs `results/logs/energy_eval_h10_2026-12-01.txt` (original grids) and `energy_eval_h10_wide_grids_2026-12-01.txt` (wider grids, same numbers). An earlier run of the same day also contained a relative conformal margin, which was **discarded** (see below and [`discarded/README.md`](../discarded/README.md)); its full outputs are in `discarded/results/costs/relative_margin/`. Horizon 10 min, test set, all 2500 cells.

**Model.** Each cell is one macro base station with the EARTH linear power model (Auer et al., D2.3, table 8: 6 chains, `P0` 130 W, `dp` 4.7, `P_max` 20 W, `P_sleep` 75 W). A decision is a level = number of active chains. Scenarios: on/off (levels 0 and 6) and partial shutdown (0, 2, 4, 6). Cost `J = lam * unmet % + (1 - lam) * energy %`, energy relative to always on, switching included (100 Wh per full wake-up). The reference is the **optimum knowing the true activity** (dynamic programming); the best parameter of each policy at each `lam` is chosen with hindsight on the test set.

**Configuration changed (not run yet).** The numbers in this section come from the previous configuration (capacity of a fully on cell 1.2 x the maximum, asleep cell serving 10% of its capacity at no charge, wake-up 100 Wh, levels 0 2 4 6). The defaults of `energy_eval.py` are now: levels 1-6 (the cell is never switched off), capacity = 1.0 x the observed maximum, wake-up charged as the woken chains at full power for one 10-min step (`--wake_steps 1`, about 224 Wh per cell; the run of the logs `*_choices_*` still had it at 0 Wh), no on/off scenario unless `--with_onoff`. The operating point is a limit on unmet traffic (`energy_budget.py`). Results below must be replaced after the rerun on the cluster; expect smaller savings, because the free absorption by neighbours is gone.

**Power model.** The shape is the one agreed with the supervisor: a step plus a segment growing up to the maximum (EARTH); `--power_model ideal` is the limit case with power proportional to the load from the origin. The model is reduced to two ratios, the fixed share (EARTH 0.58) and the sleep share (0.33); Golard et al. (IEEE 2024, 2023 equipment) give about 0.46 and 0.23, run as sensitivity variants (`--p0 80 --p_sleep 40` together). The wake-up cost of 100 Wh is a placeholder, not a value taken from DeepBSC (whose cost is a penalty factor): about 4.5 min of full power. The numbers below are those of the base EARTH run.

**Assumptions that are not in the data:** a cell is a macro site; capacity of a fully on cell = 1.2 x the maximum of its activity on val; capacity of an asleep cell (traffic absorbed by the neighbours) = 10% of it; the neighbours are not charged for the extra load; wake-up is instantaneous.

Partial shutdown, `lam` = 0.95 (best parameter of each policy):

| Policy | param | energy % | unmet % | J | saving obtained |
|---|---|---|---|---|---|
| always on | | 100.00 | 0.011 | 5.010 | 0% |
| point / utilisation target tau | 0.8 | 82.97 | 0.146 | 4.287 | 85% |
| additive conformal margin (eps), adopted | 0.05 | 83.67 | 0.141 | 4.317 | 81% |
| optimum (true activity) | | 79.87 | 0.035 | 4.027 | 100% |

"Saving obtained" = (100 - energy %) / (100 - energy % of the optimum). On/off at the same `lam`: optimum 94.4% of the always-on energy, the simple rules 97.0% (54% of the achievable saving); the best rule there is the plain forecast (tau = 1, eps = 0.5), so the margin is not used.

What it shows
- **Partial shutdown has a much larger potential than on/off:** the optimum uses about 80% of the energy against 94% (lam 0.95), at about the same unmet traffic. The on/off figure depends strongly on the assumed capacity of an asleep cell (optimum 79-95% of the energy when it goes from 20% to 5% of the capacity, lam 0.9); the partial one is more stable (73-81% over all the sensitivity variants, lam 0.9).
- **The simple rules obtain most of the achievable saving:** 77-91% (lam 0.9), 76-87% (lam 0.95), 57-73% (lam 0.99) in the partial scenario over the 7 sensitivity variants (base, `sleep_frac` 0.05 / 0.2, `cap_headroom` 1.0 / 1.5, `kappa_wh` 0 / 300). The optimum knows the true activity of the next step, so the rest is mostly forecast error that no choice of margin removes.
- **The rules are close to each other:** at lam 0.9-0.95 in the base case the difference in J is within 0.7% and in saving obtained within 5 points (up to 7 points in some variants, for example `cap_headroom` 1.0), while the gap to the optimum is 15-20 points. The plain utilisation target is marginally the best in the base case; with `sleep_frac` = 0.2 the margins are marginally better. The conclusion does not change in the 7 variants, but the differences between the rules are of the size of the variation between variants. With the wider grids (tau up to 1.5, eps from 0.002 to 0.9) the partial results at lam 0.95-0.99 are unchanged, while in the on/off scenario at lam <= 0.95 the margins become marginally better than the target in several variants (for example `sleep_frac` 0.05, lam 0.95: 59% against 47%).
- **Energy at a fixed QoS budget** (`src/analysis/energy_budget.py`, from the CSV files, `results/costs/energy/energy_unmet_budget.csv`; no weight `lam` needed). Lowest energy (% of always on) with unmet traffic below a limit, partial scenario, parameters chosen with hindsight on test; the optimum comes from the `lam` grid only, so it is an upper bound:

| Unmet traffic <= | Utilisation target (STID point) | Additive conformal margin | Optimum |
|---|---|---|---|
| 0.05% | 87.4 | 89.6 | 79.9 |
| 0.10% | 85.0 | 85.7 | 79.9 |
| 0.15% | 83.0 | 83.7 | 78.6 |
| 0.30% | 83.0 | 82.4 | 78.6 |
| 0.50% | 81.4 | 80.8 | 78.6 |

  Always on has 0.011% unmet. The two rules are within 0.7 points of each other everywhere except at 0.05%, where the target is 2.2 points better; the margin is slightly better only above 0.3%, where its points also have more unmet traffic (0.21-0.44% against 0.15-0.30%), so it is not a clean win. The gap to the optimum is 4-5 points at 0.15%. On/off: 96.3 / 96.2 / 95.6 / 95.6 at 0.1 / 0.15 / 0.3 / 0.5%.
- **Shape of the power model (run of 1 Dec, logs `energy_eval_h10_ideal_2026-12-01.txt` and `energy_eval_h10_sens_ratios_2026-12-01.txt`).** The saving comes from the gap between the power of an idle chain and of a sleeping one, not from following the load:
  - *Ideal model* (power proportional to the load from the origin, `--power_model ideal`, outputs in `results/costs/energy_ideal/`): the energy depends on the traffic served, not on the number of chains, so shutting down brings nothing. The policies use 100.1-103% of the always-on energy (the wake-up cost) and the saving obtained is negative at lam >= 0.9; the optimum (92.6% at lam 0.95) saves only through the assumption that an asleep cell still serves 10% of its capacity at no charge (neighbours absorb it).
  - *Sleep share 0.23 instead of 0.33* (`--p_sleep 52`, fixed share unchanged): partial optimum 69-72% of the energy, simple rules 84-86% of the achievable saving at lam 0.9-0.95 (78% and 65% at lam 0.99): same conclusion as the base case, with a larger saving.
  - *`--p0 80` alone* (fixed share 0.46, sleep power unchanged so the sleep share rises to 0.43): the optimum rises to 97% of the energy and the rules obtain 13-41%. It is not a Golard-like case (the sleep power was not lowered with it); it shows that the result depends on how much a sleeping chain saves with respect to an idle one. The consistent variant `--p0 80 --p_sleep 40` (fixed share 0.46, sleep share 0.23, the Golard-like ratios) gives, in the partial scenario, an optimum of 76.1 / 78.3 / 79.4% of the energy (lam 0.9 / 0.95 / 0.99) against 78.6 / 79.9 / 80.6% in the base case, and the rules obtain 83 / 83-86 / 63-64% of the achievable saving against 81-87 / 81-85 / 64-65%: the base results hold with the ratios of the 2023 measurements. On/off: optimum 87.7 / 93.3 / 96.3% (base 90.6 / 94.4 / 96.7%), rules 32-38 / 48-51 / 55-56% of the saving.
- **A relative conformal margin (proportional to the forecast) was tested and discarded.** At the same eps it used about the same energy (83.49 against 83.67%) and unmet traffic (0.131 against 0.141%) and, over all cells, the same coverage; it only fixed the 5 busiest cells (95.9% against 86.5% at eps 0.05). It is not worth a second kind of margin: the additive margin per level stays (`discarded/README.md`).
- **Coverage of every cell** (eps 0.05, target 95%; deciles of the mean activity of the cell, 0 = quietest; the relative margin gave the same, see `discarded/results/costs/relative_margin/energy_cell_coverage.csv`):

| Policy | all values | worst cell | 1st percentile | 10th percentile | cells > 5 pt below target | decile 0 | decile 5 | decile 9 |
|---|---|---|---|---|---|---|---|---|
| additive margin | 96.3% | 81.2% | 88.1% | 92.8% | 2.7% | 95.2% | 96.4% | 96.0% |
| utilisation target (tau = 0.8) | 94.4% | 46.4% | 80.5% | 89.1% | - | 88.5% | 95.1% | 96.5% |

  The additive margin reaches the target on average in every activity decile, but about 2.7% of the cells (about 67) are more than 5 points below it and the worst cell covers 82%: the guarantee is marginal, not per cell. The utilisation target is much worse on the quiet cells (decile 0: 88.5%, worst cell 46%) because it has no floor for forecasts close to zero, which the conformal margins have (`--rel_floor`, and the additive margin is not proportional). On coverage the conformal margin is therefore clearly better than the plain target.
- **The utilisation target has no guarantee:** at its best parameter the coverage is 94.4% overall and 89.1% at the 10th percentile over cells.
- **At very high lam** (>= 0.995) the margins cannot reach the unmet traffic of the target rule (0.050 against 0.012% at lam 0.999, J 0.137 against 0.108): there the share of saving of the margins is higher but energy alone hides the cost in unmet traffic.

Limits: the assumptions above are not measured and sleep % / energy % are model outputs, not measurements; the best parameters are chosen with hindsight on the test set (4.9 days); the optimum has perfect foresight, so it is not reachable by any causal policy; with the wider grids the best parameter is at the edge only at the extremes of lam (lam 0.5: tau 1.5 and eps 0.9; lam >= 0.995: eps 0.002), outside the range of interest; only horizon 10 min was run.

### 10.1 Which cells are under-covered and why (`cell_diagnosis.py`, eps 0.05, run of 1 Dec 2026)

68 of the 2500 cells (2.7%) cover more than 5 points below the 95% target on test with the additive margin (the relative margin, discarded, had 68 too, 49 of them the same). Files: `results/costs/energy/cell_diagnosis_h10.csv` and `.png`, log `results/logs/cell_diagnosis_h10_additive_2026-12-01.txt` (run with the additive margin only; the earlier run of the same day, with both margins, is in `discarded/results/costs/relative_margin/`).

| | low cells (median) | other cells (median) | Spearman with the coverage of the cell |
|---|---|---|---|
| forecast error WAPE, test | 0.185 | 0.095 | -0.74 |
| under-forecast bias / mean, test | 0.060 | 0.013 | -0.72 |
| variability CV, test | 0.67 | 0.36 | -0.26 |
| burstiness (p99 / median), test | 3.2 | 1.9 | -0.46 |
| mean activity, test | 26.6 | 75.4 | +0.05 |

- **The problem is a property of the cell, not noise or a shift:** the coverage of a cell on val (calibration, in sample) and on test have a Spearman correlation of +0.84 (+0.83 with the discarded relative margin); the low cells already cover only 89% on val. The share of the misses by day of the test is the same as for the other cells.
- **Cause:** the low cells have about twice the forecast error of the other cells (WAPE 0.185 against 0.095) and a systematic under-forecast (a bias of +6% of their mean activity on test and +4% on val, against +1.3% for the other cells; 99% of them have a positive bias). The margin is calibrated per level decile, so it fits the typical cell of the decile and is too small for the cells with larger error. The activity level does not explain it (Spearman about 0.1): of the 68 low cells 23 are in the quietest decile, 16 in decile 2, 11 in the busiest (decile 9) and the rest in deciles 3-7.
- **They are clustered in space** (assuming that the columns are a 50 x 50 grid in row-major order, which is plausible: the log-activity of horizontal neighbours has correlation 0.93 against -0.04 for random pairs): 39% of the neighbours of a low cell are low, against 2.7% for all cells. The 68 cells form 24 clusters of 8 neighbours (largest sizes 12, 8, 7, 6; 11 isolated cells). 50 of them (74%) are in rows 35-49, which hold 30% of all the cells; they are only mildly more frequent within 3 cells of the border of the grid (32% against 23%), and sit at a median distance of 21 grid cells from the 10 busiest cells against 16 for all cells. They are low-activity zones in the lower part of the grid where the model under-forecasts; the reason (position, land use) is not verified.
- **Hours:** weak signal only: the misses of the low cells are slightly more frequent at 18-20 h and less at night than those of the other cells (5-6% per hour at most).

Consequence: calibrating by the level of the forecast is not enough for these zones. Fixes tested on 1 Dec 2026 (val cut in two halves in time: the first half gives the parameters of each cell, the second the conformal quantiles per level decile; the code and the outputs were deleted afterwards): a margin scaled by the error of the cell, a per-cell bias correction and both, each with and without shrinkage towards the activity decile. At eps 0.05 (target 95%), against the same calibration without per-cell parameters: the cells more than 5 points below the target go from 2.2% to 1.7% at best (scaled + bias), the 68 cells from 88.8% to 92.1% of coverage (still 3 points below), the 10th percentile of the per-cell coverage from 93.1% to 94.1%; but the mean margin grows by 13% (43.1 to 48.8 a.u.), the coverage of the quietest decile drops from 95.3% to 93.0%, and the cells more than 10 points below the target go from 0.1% to 0.7% (the error of a cell estimated on 2.4 days is noisy). At eps 0.02 the scaled margin is worse than the control. The bias correction alone has no effect, shrinkage (s = 0.5) is worse than none, and energy and unmet traffic in the energy model do not change (partial shutdown, lam 0.95: 83.7 against 83.8% of the energy, 0.14 against 0.12% unmet). Not adopted. The relative margin (discarded) does not solve it either. Remaining options, not tested: more calibration days (not available), or a better forecast for these zones.
