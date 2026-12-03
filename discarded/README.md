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
**Goal:** turn the bound into sleep rate, unmet traffic and wake-ups with a threshold `theta`. **Result:** replaced on 3 Dec 2026 by the energy model, because it assumes that a sleeping cell's traffic is absorbed by the neighbours at no charge and an unmeasured `theta`. Code: [`src/costs.py`](src/costs.py), [`src/schedule_costs.py`](src/schedule_costs.py), [`src/schedule_hysteresis.py`](src/schedule_hysteresis.py). Figures: [sleep frontier](../results/costs/sleep_costs/sleep_frontier_h10.png), [net sleep with wake-up cost](../results/costs/hysteresis/hysteresis_h10.png). They import the shared scripts of `src/analysis/` through `sys.path`; `src/metrics_common.py` is the helper of the adaptive-bins and busy-gate scripts.

Logs of the runs are in [`results/logs/`](results/logs/); margin tables of earlier versions in [`results/tables/`](results/tables/).

## Running the scripts

Run from the repository root with the venv active. The scripts add `src/analysis/` to `sys.path`, so they still import `schedule_conformal`, `costs`, etc. Data and checkpoint options are the same as in `src/analysis/schedule_conformal.py`. Every script writes by default into its own folder under `discarded/results/`.

### Busy gate

```bash
python discarded/src/schedule_busy_gate.py --horizons 1 --day_start 9 --day_end 18 \
    --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
```
- What: the conformal margin is added only where a cell is **busy**, decided at prediction time as `prediction >= tau` (tau in [a.u.]; a cell can be busy at noon and quiet at night). Margins and deciles are calibrated only on busy calibration pairs; quiet pairs keep the point prediction.
- `tau`: `--busy_thr auto` (default) picks on **val** the largest tau such that the global unmet % grows by at most `--max_unmet_increase` pp (default 0.25) w.r.t. the ungated schedule; `--busy_thr 1000` fixes it by hand.
- Evaluation on **all cells** (test): global, by static tier of cells (`--tiers`), by dynamic state (busy / quiet), per-cell distribution of unmet %.
- Output (default `discarded/results/final_metrics/busy_gate/`): `busy_gate_metrics.csv`, `*_frontier.png`, `*_gain.png`, `*_threshold.png`.

### Finer bins on the busiest decile

```bash
for W in "9 18" "9 19" "8 21"; do
  set -- $W
  nohup python discarded/src/schedule_adaptive_bins.py --horizons 1 2 3 \
      --day_start $1 --day_end $2 \
      --n_bins_list 40 --top_splits 2 4 8 \
      --bootstrap_iters 200 \
      --out_dir discarded/results/final_metrics/adaptive_bins_all/w$1-$2 \
      --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*" \
      > discarded/results/logs/adaptive_bins_w$1-$2_<date>.txt 2>&1 &
done
python discarded/src/make_bins_table.py \
    "discarded/results/final_metrics/adaptive_bins_all/w*/adaptive_bins_metrics.csv" --variant deciles+top8
```
- `--top_splits K` keeps the first 9 deciles and splits the busiest one into K sub-bins (9 + K bins); `--n_bins_list N` uses N equal bins as a reference. One window per run (default output folder `discarded/results/final_metrics/adaptive_bins/`).
- Each variant is compared with the base schedule whose margins are scaled by a constant `alpha` (matched on over-provisioning or on unmet); 95% intervals from a block bootstrap on days (`--bootstrap_iters 0` disables it).
- `make_bins_table.py` prints the tables to the console. Do not pass `--out discarded/results/final_metrics/adaptive_bins_all/README.md`: it would overwrite that README, which contains more than the two tables.

### Decision-margin conformal and CRC

```bash
python discarded/src/schedule_decision_conformal.py --horizons 1 3 --kappas 3 6 12 --kappa 6 \
    --dwell 1 3 6 --n_bins 10 \
    --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
python discarded/src/schedule_crc.py --horizons 1 3 --risk unmet --kappas 3 6 12 --kappa 6 --dwell 1 3 6 \
    --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
```

Default output folders: `discarded/results/costs/decision_conformal/` and `discarded/results/costs/CRC/`.

### Relative conformal margin

`discarded/src/relative_margin.py` contains the two functions (`relative_table`, `relative_bound`) with the definition of the margin. It is not a stand-alone script: it was a family of `src/analysis/energy_eval.py`. To reproduce the discarded run, check out that script of commit 35d602c (`git show 35d602c:src/analysis/energy_eval.py`) and `cell_diagnosis.py` of commit 6ec04b2, and run them as in `README.md`, Step 8, with `--sensitivity`; the outputs are in `discarded/results/costs/relative_margin/`.
