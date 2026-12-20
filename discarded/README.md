# Discarded methods

These methods were implemented and evaluated but **not adopted**: each gain was negligible compared with the extra complexity, or the method relied on unmeasured assumptions. Code and results are kept for reproducibility.

The adopted method is described in [../results/RESULTS_ANALYSIS.md](../results/RESULTS_ANALYSIS.md): a conformal margin per level decile, a 90/75 time-of-day schedule and the energy model.

| Method | Goal | Why it was dropped | Evidence |
|---|---|---|---|
| Margin / ensemble spread | wider margin where the seeds disagree | larger margins (52.0 against 41.6 a.u. at 95%) and less uniform coverage; the spread only encodes the level | RESULTS section 4; printed by [conformal_eval.py](../src/analysis/conformal_eval.py) |
| Busy gate | margin only on busy cells (`pred >= tau`) | it loses coverage on quiet cells; scaling all margins by one constant gives less waste at the same unmet traffic (14.4 against 15.7%) | [frontier](results/final_metrics/busy_gate/busy_gate_h10_w9-18_frontier.png), [tiers](results/final_metrics/busy_gate/busy_gate_h10_w9-18_tiers.png), [code](src/schedule_busy_gate.py) |
| Finer bins on the busiest decile | better coverage of the busiest cells | real but small gain (about -2% of the weighted cost in the window, -0.5% outside), for 17 bins instead of 10 | [summary](results/final_metrics/adaptive_bins_all/README.md), [gain](results/final_metrics/adaptive_bins_all/w9-18/adaptive_bins_h10_w9-18_gain.png), [code](src/schedule_adaptive_bins.py) |
| Margin calibrated on the decision (`theta - pred`) | calibrate on what the decision uses | about +0.1 points of net sleep, not significant | [figure](results/costs/decision_conformal/decision_conformal_h10.png), [code](src/schedule_decision_conformal.py) |
| Conformal risk control on unmet traffic | a guarantee on unmet traffic instead of coverage | same frontier as the level margin; needs a heuristic bound and assumes independent windows | [frontier](results/costs/CRC/crc_frontier_h10.png), [control](results/costs/CRC/crc_control_h10.png), [code](src/schedule_crc.py) |
| Net savings with a wake-up cost | net sleep after wake-up costs | identical to the hysteresis script with dwell 1 (450 rows compared) | [figure](results/costs/net_savings/net_savings_h10.png), [code](src/schedule_net_savings.py) |
| Relative margin (proportional to the forecast) | help the busiest cells | same energy, unmet traffic and per-cell coverage as the additive margin (first energy configuration); only the 5 busiest cells improve | [coverage by decile](results/costs/relative_margin/energy_cell_coverage_h10.png), [cell diagnosis](results/costs/relative_margin/cell_diagnosis_h10.png), [code](src/relative_margin.py) |
| Margin scaled by the error of each cell | fix the cells more than 5 points below target | under-covered cells improve from 88.8 to 92.1% coverage, but the margin grows by 13%, the quietest decile gets worse, and energy is unchanged | code deleted |
| First sleep-cost model (threshold `theta`) | sleep rate and wake-ups from the bound | **superseded**, not failed: it assumed that neighbours absorb a sleeping cell's traffic for free, with an unmeasured threshold; replaced by the energy model. Code kept because other discarded methods import it | [costs.py](src/costs.py), [schedule_costs.py](src/schedule_costs.py), [schedule_hysteresis.py](src/schedule_hysteresis.py) |

## Rerun

The scripts in `src/` import the shared modules of `../src/analysis/` through `sys.path`, and they take the same `--cal_data` / `--cal_ckpts` arguments as the main scripts. For example:

```bash
python discarded/src/schedule_busy_gate.py --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
```

They write their outputs under `discarded/results/`. The outputs of the first sleep-cost model are not kept.
