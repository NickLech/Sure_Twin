# Discarded methods

Methods that were implemented and evaluated but are **not part of the final pipeline**: the gain over the adopted approach was negligible or negative compared with the extra complexity. Code and results are kept together for reproducibility. All links are relative to this folder; the commands to rerun the scripts are at the end.

The adopted approach is the additive conformal margin per predicted-level decile, calibrated on val (horizon 10 min; schedule 90% in 9-18 h, 75% outside; energy model in `src/analysis/energy_*.py`), see [`../results/final_metrics/horizons_windows/README.md`](../results/final_metrics/horizons_windows/README.md) and section 10 of [`../results/RESULTS_ANALYSIS.md`](../results/RESULTS_ANALYSIS.md).

## Methods

### Conformal margin divided by the ensemble spread
**Goal:** make the margin larger where the 10 models disagree. **Result:** margins were wider (52.0 against 41.6 a.u. at 95%, 10 min) and coverage by clock block was less uniform, so it was dropped: the spread carries little information beyond the predicted level. Code: still printed as a comparison by [`../src/analysis/conformal_eval.py`](../src/analysis/conformal_eval.py). Numbers: [`../results/RESULTS_ANALYSIS.md`](../results/RESULTS_ANALYSIS.md), section 5.3 (point 5); there is no dedicated figure.

### Busy gate
**Goal:** add the margin only where a cell is busy (`prediction >= tau`), to save over-provisioning on quiet cells. **Result:** it loses coverage on quiet pairs, and scaling all margins by one constant gives less over-provisioning for the same unmet traffic (14.4% against 15.7% in the window, 10 min). Code: [`src/schedule_busy_gate.py`](src/schedule_busy_gate.py). Figures: [frontier](results/final_metrics/busy_gate/busy_gate_h10_w9-18_frontier.png) (the gate point lies on the curve of the constant-scaled schedule, not below it), [by cell tier](results/final_metrics/busy_gate/busy_gate_h10_w9-18_tiers.png).

### Finer bins on the busiest decile
**Goal:** split the busiest level decile into sub-bins to cover the critical cells better. **Result:** the gain is real but small, about -2% of J in the window and under -0.5% outside, in all 9 horizon x window combinations, for more bins and less data per bin. Code: [`src/schedule_adaptive_bins.py`](src/schedule_adaptive_bins.py), [`src/make_bins_table.py`](src/make_bins_table.py). Figures: [frontier](results/final_metrics/adaptive_bins_all/w9-18/adaptive_bins_h10_w9-18_frontier.png), [gain over the base schedule](results/final_metrics/adaptive_bins_all/w9-18/adaptive_bins_h10_w9-18_gain.png); all runs in [`results/final_metrics/adaptive_bins_all/README.md`](results/final_metrics/adaptive_bins_all/README.md).

### Decision-margin conformal
**Goal:** calibrate the margin on the quantity the decision uses (`theta - prediction`) instead of the level. **Result:** the net sleep gain over the level margin is about 0.1 points (10 min, theta = median, kappa = 6, eps = 0.10) and no significance test supports it, so the simpler level margin stays. Code: [`src/schedule_decision_conformal.py`](src/schedule_decision_conformal.py). Figure: [net sleep against unmet traffic: the level-margin and decision-margin curves overlap](results/costs/decision_conformal/decision_conformal_h10.png).

### Conformal risk control (CRC) on the sleep cost
**Goal:** get a formal guarantee on a risk of the sleep decision (unmet traffic) instead of on coverage. **Result:** at equal unmet traffic the net sleep equals the level margin; the guarantee needs a heuristic bound B and time-correlated windows, so it was not adopted. Worth reviving only if that guarantee is required, with unmet traffic as the loss inside the energy model. Code: [`src/schedule_crc.py`](src/schedule_crc.py). Figures: [frontier](results/costs/CRC/crc_frontier_h10.png) (same curve as the level margin), [unmet traffic obtained against the target: always below it, so conservative](results/costs/CRC/crc_control_h10.png).

### Net savings with a wake-up cost
**Goal:** net sleep after paying a wake-up cost kappa. **Result:** redundant, `schedule_hysteresis.py` with dwell 1 gives the same net sleep (450 rows compared, identical, horizons 10 and 30 min, kappa 3, 6, 12) and also covers the dwell time; only the 20 min horizon, kappa 0 and the constant-margin ablation were left out. Code: [`src/schedule_net_savings.py`](src/schedule_net_savings.py). Figure: [net sleep at 10 min](results/costs/net_savings/net_savings_h10.png).

### Relative conformal margin
**Goal:** make the margin proportional to the forecast (quantile of `(y - forecast) / max(forecast, floor)` per level decile) to help the busiest cells. **Result:** over all 2500 cells it covers the same as the additive margin (2.7% of cells more than 5 points below the 95% target with both) and uses the same energy and unmet traffic (83.49% and 0.131% against 83.67% and 0.141%, partial shutdown, lam 0.95, first configuration); it only fixes the 5 busiest cells (95.9% against 86.5% at eps 0.05). Code: [`src/relative_margin.py`](src/relative_margin.py) (functions only; it was a family of `energy_eval.py`, commit 35d602c). Figures: [coverage by activity decile](results/costs/relative_margin/energy_cell_coverage_h10.png), [cell diagnosis](results/costs/relative_margin/cell_diagnosis_h10.png), [frontier](results/costs/relative_margin/energy_frontier_h10.png).

### Margin scaled by the error of the cell, with bias correction
**Goal:** reduce the under-coverage of the 68 cells more than 5 points below the target. **Result:** small gain on those cells (88.8% to 92.1% coverage) for 13% more margin, a worse quietest decile and a new tail of cells far below target, with no change in energy or unmet traffic. The code was deleted; the diagnosis that motivated it is in section 10.1 of [`../results/RESULTS_ANALYSIS.md`](../results/RESULTS_ANALYSIS.md).

### First sleep-cost layer (superseded, not a failed method)
**Goal:** turn the bound into sleep rate, unmet traffic and wake-ups with a threshold `theta`. **Result:** replaced on 3 Dec 2026 by the energy model, because it assumes that a sleeping cell's traffic is absorbed by the neighbours at no charge and an unmeasured `theta`. Code: [`src/costs.py`](src/costs.py), [`src/schedule_costs.py`](src/schedule_costs.py), [`src/schedule_hysteresis.py`](src/schedule_hysteresis.py). Its outputs are no longer kept (rerunning the scripts regenerates them). They import the shared scripts of `src/analysis/` through `sys.path`; `src/metrics_common.py` is the helper of the adaptive-bins and busy-gate scripts.

Metrics of this layer: `theta` = sleep threshold [a.u.] (a cell sleeps when its estimate is below it; quantile of `y` on val); sleep % = sleeping cell-steps / all cell-steps; unmet % = sum(max(true - theta, 0)) over sleeping cell-steps / sum(true); wake-ups/day = asleep to awake transitions per cell per day; `kappa` = cost of one wake-up in cell-steps of sleep; net sleep % = sleep % - 100 x kappa x wake-ups/day / 144.
