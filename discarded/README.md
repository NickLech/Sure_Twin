# Discarded methods

Methods that were implemented and evaluated but are **not part of the final pipeline**, either because they are no longer needed or because the gain over the adopted approach is negligible. Code and results are kept together for reproducibility.

The adopted approach is *scheduled, calibrated per period* (horizon 10 min, window 9-18 h, 90% coverage in the window, 75% outside); see `final_metrics/schedule_fm_horizon_windows/README.md`. The hysteresis and net-savings analyses (`src/analysis/schedule_hysteresis.py`, `schedule_net_savings.py`) are the sleep-cost layer and stay in `src/analysis/`.

| Method | Code | Results | Why discarded |
|---|---|---|---|
| Finer bins on the busiest decile | `src/schedule_adaptive_bins.py`, `src/make_bins_table.py` | `final_metrics/adaptive_bins*/`, `results/tables/adaptive_margins_*.json`, `results/logs/` | Small, consistent gain (about -2% of J in the window); not adopted as the proposal |
| Busy gate | `src/schedule_busy_gate.py` | `final_metrics/busy_gate/`, `results/tables/busy_gate_margins_*.json` | Loses coverage on quiet pairs; scaling all margins by a constant gives less over-provisioning at the same unmet (14.4% against 15.7% in the window, 10 min) |
| Decision-margin conformal (Mondrian on theta - prediction) | `src/schedule_decision_conformal.py` | `results/costs/decision_conformal/` | Net sleep gain over the level margin is about 0.1 points (10 min, theta = median, kappa = 6, eps = 0.10); no significance test run |
| Conformal risk control (CRC) on the sleep cost | `src/schedule_crc.py` | `results/costs/CRC/` | At equal unmet the net sleep equals the level margin; it adds a formal risk guarantee but with a heuristic bound B and time-correlated windows. Keep it if that guarantee is needed |

`src/metrics_common.py` is the shared helper of the adaptive-bins and busy-gate scripts.

## Running the scripts

Run from the repository root with the venv active. The scripts add `src/analysis/` to `sys.path`, so they still import `schedule_conformal`, `costs`, etc. For example:

```bash
python discarded/src/schedule_busy_gate.py --horizons 1 --day_start 9 --day_end 18 \
    --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
python discarded/src/schedule_crc.py --horizons 1 3 --risk unmet --kappas 3 6 12 --kappa 6 --dwell 1 3 6 \
    --out_dir discarded/results/costs/CRC \
    --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
```

`schedule_crc.py` and `schedule_decision_conformal.py` take `--out_dir` from `schedule_costs.py` (default `results/costs`): pass `discarded/results/costs/CRC` or `discarded/results/costs/decision_conformal` to keep their output here.
