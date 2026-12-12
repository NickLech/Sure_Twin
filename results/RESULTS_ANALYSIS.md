# Results

Test split: 709 windows (about 4.9 days, Tue-Sat) x 2500 cells, horizon 10 min unless stated. Calibration: val split, same 10 checkpoints. Mean activity: about 155 [a.u.] per cell and step.

Each section gives the claim, the numbers behind it and the file that shows it. Every figure has a CSV with the same name (or the same prefix) next to it, holding the numbers quoted here.

---

## 1. The pipeline is consistent

- The inverse z-score reproduces the raw test data: max error 0.0005, which is float32 rounding.
- All 709 windows and 2500 cells are evaluated.
- The normalised MAE recomputed by our scripts equals the BasicTS one for every seed.

Data: [analysis_checks.csv](figures/accuracy/analysis_checks.csv), written by [analyse_result.py](../src/analysis/analyse_result.py); details in [DATA_NOTES.md](../docs/DATA_NOTES.md).

## 2. STID is a good forecaster, and the ensemble barely helps

| Model | MAE [a.u.] | RMSE [a.u.] | WAPE |
|---|---|---|---|
| last value | 27.04 | 65.71 | 0.173 |
| seasonal naive (24 h) | 28.61 | 73.49 | 0.183 |
| single seeds | 16.30 - 16.76 | 38.59 - 40.06 | 0.105 - 0.107 |
| **ensemble mean** | **16.32** | **38.84** | **0.105** |

- STID has about 40% less MAE than the naive baselines. The gain grows with the horizon: about 19% at 10 min and about 51% at 120 min, compared with last value.
- The ensemble is about 1% better than the average seed but not better than the best seed. The seeds make nearly the same errors.

Data: [analysis.csv](figures/accuracy/analysis.csv) (all horizons and MAE per horizon, `MAE_10min_au` ... `MAE_120min_au`).

![Learning curves, MAE per horizon, pred vs true, busiest/median/quiet cell, MAE by time of day, residuals](figures/accuracy/analysis.png)

*How to read it:*
- *Top centre:* the gap to the baselines grows with the horizon.
- *Bottom centre:* the error is largest in daytime.
- *Bottom right:* residuals are centred but have a long negative tail (spikes under-estimated), which section 3 builds on.

## 3. The forecast cannot be used as an upper bound

| Bound | coverage (target 90 / 95 / 99%) |
|---|---|
| point forecast | 0.52 |
| ensemble mean + z x std (Gaussian) | 0.57 / 0.58 / 0.60 |

- The forecast is above the truth only half of the time. The errors are skewed: they are small in general, but traffic spikes are under-estimated (mean bias -2 a.u.).
- The **spread of the ensemble is not an uncertainty measure**. The band mean +/- 1.645 std covers 17% of the data instead of 90%. Within a predicted-level decile, the Spearman correlation between spread and |error| is only 0.11, so the spread mostly encodes the level of the cell.

**Consequence:** the bound needs a margin calibrated on held-out data.

Evidence: [signed_error.png](figures/accuracy/signed_error.png). Data: coverage of the point forecast and of the Gaussian bound in [conformal_eval_h10.csv](figures/conformal/conformal_eval_h10.csv); the 17% band and the mean bias in [analysis_checks.csv](figures/accuracy/analysis_checks.csv); the Spearman correlation per decile in [conformal_eval_deciles_h10.csv](figures/conformal/conformal_eval_deciles_h10.csv).

## 4. A conformal margin per predicted level gives the target coverage everywhere

Horizon 10 min. "Range by level" = worst and best coverage over the 10 predicted-level deciles, at the 90% target.

| Method | coverage 90 / 95 / 99% | margin [a.u.] at 90 / 95 / 99% | range by level (90%) |
|---|---|---|---|
| conformal, global | 0.917 / 0.961 / 0.993 | 23.5 / 49.1 / 144.0 | 0.666 - 0.999 |
| **conformal, by level** | 0.918 / 0.963 / 0.993 | 27.5 / 41.6 / 85.6 | **0.905 - 0.924** |
| conformal / spread | 0.915 / 0.961 / 0.993 | 32.6 / 52.0 / 116.6 | wider |

- **Calibration transfers from val to test.** Coverage is on target or slightly above it, which is the safe direction: val is about 10% harder than test.
- **A global margin is right only on average.** It covers about 100% at low levels and 67% at the highest level, i.e. on the busiest cells, which matter most for QoS. The margin per level makes the coverage uniform across levels, 4-hour blocks (0.906 - 0.941) and days (0.912 - 0.926, Saturday included).
- **The margin per level is also cheaper at high targets:** 41.6 against 49.1 a.u. at 95%, 85.6 against 144.0 a.u. at 99%, because it wastes no margin on quiet cells.
- **Dividing by the spread costs more and gives no gain** (see section 3).
- **The price of safety grows fast.** The margin is 18%, 27% and 55% of mean activity at 90%, 95% and 99%: the errors have a heavy tail. At 30 min the margin is about 12% larger.

Evidence: [decile_representation.png](figures/conformal/decile_representation.png) (one cell per activity decile with its bound), [confident_pred.png](figures/conformal/confident_pred.png), [signed_error_conformal.png](figures/accuracy/signed_error_conformal.png).

Data, all written by [conformal_eval.py](../src/analysis/conformal_eval.py) into `figures/conformal/`:
- [conformal_eval_h10.csv](figures/conformal/conformal_eval_h10.csv): the table above, with the worst/best coverage over level deciles, 4-hour blocks and days for every method and target.
- [conformal_eval_deciles_h10.csv](figures/conformal/conformal_eval_deciles_h10.csv): coverage and margin of the global and by-level margins in each decile.
- [conformal_eval_days_h10.csv](figures/conformal/conformal_eval_days_h10.csv): per test day, plus the val and test totals (MAE, WAPE, normalised MAE, mean activity) behind "val is harder than test".
- `conformal_eval_h30.csv`: the same table at 30 min (run with `--horizon 3`), behind "about 12% larger".

**Limit: the guarantee is marginal, not per cell.** The 5 busiest cells cover 0.81 - 0.90 against the 95% target ([busiest_levels.png](figures/conformal/busiest_levels.png), data in [busiest_levels.csv](figures/conformal/busiest_levels.csv)): the top decile mixes cells from about 400 to several thousand a.u.

## 5. Time-of-day schedule: 90% in 9-18 h, 75% outside

**Rationale:** QoS matters most in business hours, while the night has little traffic and is where shutdown pays off. The margin is calibrated separately per period and per level decile ([schedule_conformal.py](../src/analysis/schedule_conformal.py)).

Horizon 10 min, test, values in % of true activity:

| Bound | unmet, all hours | unmet, 9-18 h | over-provisioning, all hours | over-provisioning, other hours |
|---|---|---|---|---|
| STID forecast | 5.0 | 4.9 | 3.8 | 4.0 |
| margin fixed at 90% all day | 1.1 | 1.1 | 17.5 | 18.7 |
| margin fixed at 75% all day | 2.5 | 2.4 | 8.6 | 9.2 |
| **scheduled 90 / 75** | 1.8 | **1.1** | 12.8 | **9.1** |

The schedule matches the 90% margin inside the window and the 75% margin outside it. Compared with a 90% margin all day, it cuts the night-time waste by half and keeps the same unmet traffic where it matters.

Data: [schedule_final_metrics_h10_w9-18.csv](final_metrics/horizons_windows/schedule_final_metrics_h10_w9-18.csv) (the table above, plus coverage per period); coverage and mean margin per period in [schedule_summary.csv](figures/schedule/schedule_summary.csv).

![STID, scheduled bound and fixed 90/75% margins: 50/50 average, unmet, over-provisioning, per time band](final_metrics/horizons_windows/schedule_final_metrics_h10_w9-18.png)

*Read the centre and right panels:*
- *In 9-18 h, blue (scheduled) has the same unmet as green (fixed 90%).*
- *In the other hours, blue has the same over-provisioning as yellow (fixed 75%).*
- *The left panel weighs the two metrics 50/50, which favours STID (see [horizons_windows/README.md](final_metrics/horizons_windows/README.md)).*

**Coverage per hour and per day.** The bound stays on its target in every clock hour of the window and on every test day.

![Scheduled bound: coverage and margin per clock hour, margin table, coverage per test day](figures/schedule/schedule_summary.png)

*How to read it:*
- *(a) Coverage per clock hour. Red (proposal) follows the dotted target: about 0.91 - 0.93 in 9-18 h, about 0.75 - 0.83 outside (highest at 3-6 h, about 0.745 at the lowest hour).*
- *(a-b) Grey dashed = a single whole-day margin table per target, switched by hour. On this data it is almost on top of red: 0.912 / 0.778 against 0.919 / 0.771 (window / other hours). Calibrating per period is kept because it makes the guarantee hold by construction in each period, not because it changes the result here.*
- *(b) Mean margin per hour: the schedule pays the 90% margin only in the window.*
- *(c) Margin table used by the schedule, per predicted-level decile.*
- *(d) Coverage per test day of the proposal: 0.911 - 0.931 in 9-18 h and 0.764 - 0.779 in the other hours, Saturday included. Every day is at or above its target.*

Data: [schedule_summary_hourly.csv](figures/schedule/schedule_summary_hourly.csv) (a-b), [schedule_summary_margins.csv](figures/schedule/schedule_summary_margins.csv) (c), [schedule_summary_days.csv](figures/schedule/schedule_summary_days.csv) (d, every approach).

**Horizon and window** (details in [horizons_windows/README.md](final_metrics/horizons_windows/README.md)):
- **10 min beats 20 and 30 min** on both unmet and over-provisioning, for every window and in every val fold.
- **The window is a trade-off:** a wider window gives less unmet and more over-provisioning. 9-18 h is a policy choice.
- The choice was repeated **on val only**, without loading the test set, and gives the same result ([selection_val.png](final_metrics/selection_val/selection_val.png)).

**Per-cell limit:** the 5 busiest cells cover 0.57 - 0.76 in 9-18 h against the 90% target ([schedule_busiest.png](figures/schedule/schedule_busiest.png), data in [schedule_busiest.csv](figures/schedule/schedule_busiest.csv)).

## 6. Energy: partial shutdown driven by the bound

### Model

Full model and sources: [energy_model.py](../src/analysis/energy_model.py), [LITERATURE.md](../docs/LITERATURE.md).

- **Units and levels.** One cell = one macro site with 12 units (3 sectors x 4 carriers / TRX chains). A level is the number of active units, from 1 to 12: the cell is never fully off, so it keeps its coverage.
- **Capacity.** It is proportional to the active units. A fully on cell has a capacity equal to its maximum activity on val.
- **Power.** EARTH linear form. An active unit draws `P0` + `dp` x `P_max` x load, a sleeping unit `P_sleep`. The fixed share is 0.46 and the sleep share 0.23, computed from Golard et al. 2024 (4T4R LTE).
- **Wake-up.** Raising the level costs the woken units at full power for 1 min. This value is not measured.
- **Policies.** STID uses the forecast as is. The proposal uses the scheduled bound and sweeps `eps` (`eps` in 9-18 h, 2.5 x `eps` outside; `eps` = 0.10 is the adopted point, fixed in advance). The **oracle** knows the true traffic and is solved by dynamic programming: it is a lower bound for any policy with the same levels.

### Results

Data: [energy_adopted.csv](costs/energy/energy_adopted.csv), [energy_policies.csv](costs/energy/energy_policies.csv), [energy_optimal.csv](costs/energy/energy_optimal.csv).

| Policy | energy % | unmet % | coverage (9-18 h / other hours) | oracle energy at the same unmet | share of the oracle saving |
|---|---|---|---|---|---|
| always on | 100.0 | 0.04 | - | - | - |
| STID forecast | 77.5 | 2.27 | 52% / 52% | 70.1 | 75% |
| **proposal, `eps` 0.10** | 79.7 | **0.91** | **92% / 77%** | 74.2 | 79% |
| proposal at the energy of STID (`eps` 0.28) | 77.5 | 2.38 | 74% / 30% | 69.9 | - |

"Share of the oracle saving" = (100 - energy) / (100 - oracle energy at the same unmet).

![Energy against unmet traffic: STID, the proposal swept over eps, the oracle](costs/energy/energy_frontier_h10.png)

*How to read it:*
- *The orange diamond (STID) lies on the red curve (proposal).*
- *The red diamond is the adopted `eps` 0.10.*
- *The vertical gap to the black oracle curve is the saving that no causal policy can reach with this forecast.*

What the results show:
- **No energy gain, no loss.** STID lies on the frontier of the proposal. At the same energy the two have practically the same unmet traffic (2.38 against 2.27%).
- **What the bound adds is control and a guarantee.** The operator chooses `eps`. At the adopted point, +2.1 energy points cut the unmet traffic from 2.27% to 0.91% (-60%), and the declared coverage holds in every activity decile (mean coverage per decile 90-93% in 9-18 h). STID has no parameter and covers about 50% in every decile.

![Per-cell coverage in 9-18 h by activity decile, STID against the bound](costs/energy/energy_cell_coverage_h10.png)

*Line = mean over the cells of the decile; band = 10th-90th percentile of the cells. The bound stays on the 90% target from the quietest to the busiest decile. The band shows that the guarantee is not per cell.*
- **Both are about 75-80% of the achievable saving.** The remaining gap to the oracle is forecast error, which no margin removes.
- **STID has less unmet here (2.27%) than as a bound (5.0%, section 5)** because levels are rounded up to whole units, which adds an implicit headroom.
- **The conclusion holds under the sensitivity variants** ([energy_sensitivity.csv](costs/energy/energy_sensitivity.csv)). The variants are capacity headroom 1.2 / 1.5, wake-up 0 / 10 min, 6 / 24 units, EARTH power values and deeper sleep. In all of them the proposal costs +1.5 to +2.8 energy points and has 58-62% less unmet traffic than STID. The absolute energy depends mostly on the gap between idle and sleeping power: STID ranges from 68.8% (deeper sleep) to 79.3% (6 units).
- **Per-cell limit, as in sections 4-5.** In 9-18 h the 10th percentile of cell coverage is 85.6% and 8.3% of the cells are more than 5 points below the 90% target ([energy_cell_coverage.csv](costs/energy/energy_cell_coverage.csv)).

## 7. Contribution and limits

**Contribution.** The proposal turns a light point forecaster into an upper bound with these properties:
1. **Declared and verified coverage**, uniform across activity levels, hours and days.
2. **Coverage spent where QoS matters**, through the time-of-day schedule.
3. **A single parameter** that moves along the energy / unmet frontier without leaving it.

The cost of this guarantee is small and explicit: about 2 energy points for -60% unmet traffic.

**Not claimed:** lower energy than the forecast at the same unmet traffic.

**Limits:**
- **Short test.** About 5 days, with no holidays or events. Windows and cells are correlated, so the effective sample size is small.
- **Marginal guarantee.** Coverage is guaranteed over all cells together, not per cell: the busiest cells are under-covered.
- **Exchangeability.** Conformal prediction assumes it, and time series satisfy it only approximately. Here val is harder than test, which helps; a shift in the other direction would reduce coverage.
- **Modelled energy.** Energy is a model output: activity is taken as proportional to load, capacity is sized on the val peak, and the wake-up cost is assumed. Only horizon 10 min was run, without the full on/off scenario.

**Next steps:**
- Risk control on unmet traffic. A first attempt was not adopted: see [discarded/README.md](../discarded/README.md).
- More baselines: conformal quantile regression, adaptive conformal inference.
- Bootstrap confidence intervals over days.
- A longer test period.

Methods that were tried and not adopted are in [discarded/README.md](../discarded/README.md).
