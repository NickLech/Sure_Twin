# Discarded methods

Methods that were implemented and evaluated but are **not part of the final pipeline**, because the gain over the adopted approach is negligible or negative compared with the extra complexity. Code and results are kept together for reproducibility; the layout mirrors the main repository (`src/`, `results/final_metrics/`, `results/costs/`, `results/logs/`).

The adopted approach is *scheduled, calibrated per period* (horizon 10 min, window 9-18 h, 90% coverage in the window, 75% outside, margin per predicted-level decile); see [`../results/final_metrics/horizons_windows/README.md`](../results/final_metrics/horizons_windows/README.md). The first sleep-cost layer (`discarded/src/costs.py`, `schedule_costs.py`, `schedule_hysteresis.py`, moved here on 3 Dec 2026) was superseded by the energy model (`src/analysis/energy_*.py`): it assumes that a sleeping cell's traffic is absorbed by the neighbours at no charge and an unmeasured threshold `theta`. It still runs from here (it imports the shared scripts of `src/analysis/` through `sys.path`) and its results stay in `results/costs/sleep_costs/` and `results/costs/hysteresis/`.

All paths below are relative to the repository root.

| Method | Code | Results | Why discarded |
|---|---|---|---|
| Conformal divided by the ensemble spread (global and by level) | still printed by `src/analysis/conformal_eval.py` as a comparison | `results/RESULTS_ANALYSIS.md`, section 5 | Wider margins (for example 52.0 against 41.6 a.u. at 95%, 10 min) and no better uniformity: the spread carries little information beyond the level |
| Busy gate (margin only where `prediction >= tau`) | `discarded/src/schedule_busy_gate.py` | `discarded/results/final_metrics/busy_gate/`, `discarded/results/tables/busy_gate_margins_*.json` | Loses coverage on quiet pairs; for the same unmet, scaling all margins by a constant gives less over-provisioning (14.4% against 15.7% in the window, 10 min) |
| Finer bins on the busiest decile | `discarded/src/schedule_adaptive_bins.py`, `discarded/src/make_bins_table.py` | `discarded/results/final_metrics/adaptive_bins*/`, `discarded/results/tables/adaptive_margins_*.json`, `discarded/results/logs/` | Real but small gain: about -2% of J in the window, < -0.5% outside, in all 9 horizon x window combinations |
| Decision-margin conformal (Mondrian on `theta - prediction`) | `discarded/src/schedule_decision_conformal.py` | `discarded/results/costs/decision_conformal/` | Net sleep gain over the level margin about 0.1 points (10 min, theta = median, kappa = 6, eps = 0.10); no significance test run |
| Conformal risk control (CRC) on the sleep cost | `discarded/src/schedule_crc.py` | `discarded/results/costs/CRC/` | At equal unmet the net sleep equals the level margin; it adds a formal risk guarantee, but with a heuristic bound B and time-correlated windows. Worth reviving only if that guarantee is required |

| Net savings with a wake-up cost (`schedule_net_savings.py`) | `discarded/src/schedule_net_savings.py` | `discarded/results/costs/net_savings/` | Mostly redundant: `schedule_hysteresis.py` with dwell 1 gives the same net sleep (450 rows compared, identical) for horizons 10 and 30 min and `kappa` 3, 6, 12, and also covers the dwell time. What is only here: the 20 min horizon, `kappa = 0` (the plain sleep %, also in `schedule_costs.py`) and the net sleep of the constant-margin ablation; the latter can be recomputed from `wakeups_day` and `sleep_%` in `results/costs/sleep_costs/sleep_costs.csv` (net sleep = sleep % - 100 x kappa x wake-ups per day / 144). Moved on 1 Dec 2026 (decision of the project) |
| Relative conformal margin (margin proportional to the forecast: conformal quantile of `(y - forecast) / max(forecast, floor)` per level decile) | `discarded/src/relative_margin.py` (it was the family "bound (relative margin)" of `src/analysis/energy_eval.py`, commit 35d602c) | `discarded/results/costs/relative_margin/` (full outputs of the run of 1 Dec 2026, which also contain the adopted policies), logs in `discarded/results/logs/` (`energy_eval_h10_grids_2026-12-01.txt`, `energy_eval_h10_sensitivity_2026-12-01.txt`, `cell_diagnosis_h10_2026-12-01.txt`) | No gain over the adopted additive margin: over all 2500 cells it covers the same (2.7% of the cells more than 5 points below the 95% target with both, 10th percentile of the per-cell coverage 92.8% with both) and gives the same energy and unmet traffic within the variation between the 7 sensitivity variants (partial shutdown, lam 0.95: 83.49% of the always-on energy and 0.131% unmet against 83.67% and 0.141% with the additive margin). It only fixes the 5 busiest cells (coverage 95.9% against 86.5% at eps 0.05). Not worth a second kind of margin. Moved on 1 Dec 2026 (decision of the project) |

`discarded/src/metrics_common.py` is the shared helper of the adaptive-bins and busy-gate scripts.

Result folders:
- `results/final_metrics/adaptive_bins/`: first run, equal-size bins only (10 to 40), 3 horizons, window 9-18.
- `results/final_metrics/adaptive_bins_topsplit/`: first top-split run, 10 min, window 9-18.
- `results/final_metrics/adaptive_bins_all/`: final run, 3 horizons x 3 windows, with its own [README](results/final_metrics/adaptive_bins_all/README.md).
- `results/final_metrics/busy_gate/`: busy gate.
- `results/costs/decision_conformal/`, `results/costs/CRC/`: the two sleep-decision refinements.
- `results/costs/net_savings/`: net sleep with a wake-up cost, the earlier version of the hysteresis output.
- `results/costs/relative_margin/`: the complete run of 1 Dec 2026 of `energy_eval.py` and `cell_diagnosis.py` with the relative margin next to the adopted policies (always on, utilisation target, additive margin): `energy_policies.csv`, `energy_sensitivity.csv`, `energy_cell_coverage.csv`, `cell_diagnosis_h10.csv`, and the figures `energy_frontier_h10.png`, `energy_cell_coverage_h10.png`, `cell_diagnosis_h10.png`. The adopted rows alone are in `results/costs/energy/`.
- `results/tables/`: margin tables (JSON) of earlier versions of the adaptive-bins and busy-gate scripts.
- `results/logs/`: console output; `adaptive_bins_busy_gate_2026-11-26.txt` is the output of the earlier adaptive-bins and busy-gate runs, `adaptive_bins_w<window>_2026-11-27.txt` of the final adaptive-bins runs. The three `energy_eval_*` and `cell_diagnosis_*` logs of 1 Dec 2026 are the console output of the relative-margin run.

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
