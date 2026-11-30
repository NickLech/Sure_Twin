# Discarded methods

Methods that were implemented and evaluated but are **not part of the final pipeline**, because the gain over the adopted approach is negligible or negative compared with the extra complexity. Code and results are kept together for reproducibility.

The adopted approach is *scheduled, calibrated per period* (horizon 10 min, window 9-18 h, 90% coverage in the window, 75% outside, margin per predicted-level decile); see [`../final_metrics/schedule_fm_horizon_windows/README.md`](../final_metrics/schedule_fm_horizon_windows/README.md). The sleep-cost layer (`src/analysis/costs.py`, `schedule_costs.py`, `schedule_net_savings.py`, `schedule_hysteresis.py`) is part of the adopted pipeline and stays in `src/analysis/`.

All paths below are relative to the repository root.

| Method | Code | Results | Why discarded |
|---|---|---|---|
| Conformal divided by the ensemble spread (global and by level) | still printed by `src/analysis/conformal_eval.py` as a comparison | `results/RESULTS_ANALYSIS.md`, section 5 | Wider margins (for example 52.0 against 41.6 a.u. at 95%, 10 min) and no better uniformity: the spread carries little information beyond the level |
| Busy gate (margin only where `prediction >= tau`) | `discarded/src/schedule_busy_gate.py` | `discarded/final_metrics/busy_gate/`, `discarded/results/tables/busy_gate_margins_*.json` | Loses coverage on quiet pairs; for the same unmet, scaling all margins by a constant gives less over-provisioning (14.4% against 15.7% in the window, 10 min) |
| Finer bins on the busiest decile | `discarded/src/schedule_adaptive_bins.py`, `discarded/src/make_bins_table.py` | `discarded/final_metrics/adaptive_bins*/`, `discarded/results/tables/adaptive_margins_*.json`, `discarded/results/logs/` | Real but small gain: about -2% of J in the window, < -0.5% outside, in all 9 horizon x window combinations |
| Decision-margin conformal (Mondrian on `theta - prediction`) | `discarded/src/schedule_decision_conformal.py` | `discarded/results/costs/decision_conformal/` | Net sleep gain over the level margin about 0.1 points (10 min, theta = median, kappa = 6, eps = 0.10); no significance test run |
| Conformal risk control (CRC) on the sleep cost | `discarded/src/schedule_crc.py` | `discarded/results/costs/CRC/` | At equal unmet the net sleep equals the level margin; it adds a formal risk guarantee, but with a heuristic bound B and time-correlated windows. Worth reviving only if that guarantee is required |

`discarded/src/metrics_common.py` is the shared helper of the adaptive-bins and busy-gate scripts.

Folders:
- `final_metrics/adaptive_bins/`: first run, equal-size bins only (10 to 40), 3 horizons, window 9-18.
- `final_metrics/adaptive_bins_topsplit/`: first top-split run, 10 min, window 9-18.
- `final_metrics/adaptive_bins_all/`: final run, 3 horizons x 3 windows, with its own [README](final_metrics/adaptive_bins_all/README.md).
- `final_metrics/output adaptive bins e busy gate.txt`: console output of the earlier runs.

## Running the scripts

Run from the repository root with the venv active. The scripts add `src/analysis/` to `sys.path`, so they still import `schedule_conformal`, `costs`, etc. Data and checkpoint options are the same as in `src/analysis/schedule_conformal.py`.

### Busy gate

```bash
python discarded/src/schedule_busy_gate.py --horizons 1 --day_start 9 --day_end 18 \
    --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
```
- What: the conformal margin is added only where a cell is **busy**, decided at prediction time as `prediction >= tau` (tau in [a.u.]; a cell can be busy at noon and quiet at night). Margins and deciles are calibrated only on busy calibration pairs; quiet pairs keep the point prediction (`--quiet_eps` gives them a smaller coverage target instead).
- `tau`: `--busy_thr auto` (default) picks on **val** the largest tau such that the global unmet % grows by at most `--max_unmet_increase` pp (default 0.25) w.r.t. the ungated schedule; `--busy_thr 1000` fixes it by hand. `--spread_q 0.98` also marks as busy the pairs with a very high ensemble spread.
- Evaluation on **all cells** (test): global, by static tier of cells (`--tiers`), by dynamic state (busy / quiet), per-cell distribution of unmet %.
- Output (default `--out_dir discarded/final_metrics/busy_gate`): figures `*_tiers.png`, `*_threshold.png`, `busy_gate_all.json/.csv`, and `discarded/results/tables/busy_gate_margins_h<min>.json`.

### Finer bins on the busiest decile

```bash
for W in "9 18" "9 19" "8 21"; do
  set -- $W
  nohup python discarded/src/schedule_adaptive_bins.py --horizons 1 2 3 \
      --day_start $1 --day_end $2 \
      --n_bins_list 40 --top_splits 2 4 8 \
      --bootstrap_iters 200 \
      --out_dir discarded/final_metrics/adaptive_bins_all/w$1-$2 \
      --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*" \
      > discarded/results/logs/adaptive_bins_w$1-$2_<date>.txt 2>&1 &
done
python discarded/src/make_bins_table.py "discarded/final_metrics/adaptive_bins_all/w*/adaptive_bins_metrics.csv" --variant deciles+top8
```
- `--top_splits K` keeps the first 9 deciles and splits the busiest one into K sub-bins (9 + K bins); `--n_bins_list N` uses N equal bins as a reference. One window per run.
- Each variant is compared with the base schedule whose margins are scaled by a constant `alpha` (matched on over-provisioning or on unmet); 95% intervals from a block bootstrap on days (`--bootstrap_iters 0` disables it).
- `make_bins_table.py` prints the tables to the console. **Do not pass `--out discarded/final_metrics/adaptive_bins_all/README.md`** (as the docstring suggests): it would overwrite that README, which contains more than the two tables.

### Decision-margin conformal and CRC

```bash
python discarded/src/schedule_decision_conformal.py --horizons 1 3 --kappas 3 6 12 --kappa 6 \
    --dwell 1 3 6 --n_bins 10 --out_dir discarded/results/costs/decision_conformal \
    --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
python discarded/src/schedule_crc.py --horizons 1 3 --risk unmet --kappas 3 6 12 --kappa 6 --dwell 1 3 6 \
    --out_dir discarded/results/costs/CRC \
    --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
```

Both take `--out_dir` from `schedule_costs.py`, whose default is `results/costs`: always pass the `discarded/...` folder, otherwise the output lands in the main results.
