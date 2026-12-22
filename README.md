# Sure_Twin: calibrated upper bounds on cell traffic for safe partial shutdown

Forecast the activity of every cell of a mobile network and put a **calibrated upper bound** on it, so that a base station can switch off part of its units without running out of capacity (input for a digital twin of a base-station grid).

## Key idea

1. **Forecast:** STID (BasicTS), an ensemble of 10 seeds, 24 h of input, 10 min ahead.
2. **Bound:** forecast + a split-conformal margin calibrated on the val split **per decile of the predicted level**, with a **time-of-day schedule**: 90% coverage in 9-18 h, 75% in the other hours.
3. **Decision:** each cell keeps the fewest active units (1-12) whose capacity covers the bound. A linear power model (EARTH form, Golard et al. 2024 ratios) turns the decisions into energy, and the energy is compared with an oracle that knows the true traffic.

**Main result** (test set, 2500 cells, [RESULTS_ANALYSIS.md](results/RESULTS_ANALYSIS.md)):

| | Energy (% of always on) | Unmet traffic (%) | Coverage in 9-18 h |
|---|---|---|---|
| STID forecast used as is | 77.5 | 2.27 | 52% |
| STID + scheduled conformal bound (proposal) | 79.7 | **0.91** | **92%** (target 90%) |

![Energy against unmet traffic: STID, the proposal swept over eps, the oracle](results/costs/energy/energy_frontier_h10.png)

*Energy against unmet traffic. Red: the proposal swept over `eps`. Diamonds: the plain STID forecast and the adopted point. Black: the oracle that knows the true traffic.*

**Contribution:** the bound does not save energy compared with the plain forecast: STID lies on the frontier of the proposal. What the bound adds is a **declared coverage that is verified on the test** and holds across activity levels, hours and days, plus a single parameter (`eps`) that sets the trade-off. At the adopted point, about +2 energy points cut the unmet traffic by 60%.

## Data

- Milan, November 2013: 2500 cells (50x50 grid), 10-min steps, split chronologically 60/20/20 into train / val / test. The test covers about 4.9 days (Tue-Sat).
- `y` is an **activity index** (Internet, calls and SMS) in arbitrary units [a.u.]: it is neither bytes nor power. More in [docs/DATA_NOTES.md](docs/DATA_NOTES.md).

## Metrics

| Metric | Definition |
|---|---|
| coverage | share of (window, cell) pairs with true <= bound |
| unmet % | sum(max(true - bound, 0)) / sum(true) |
| over-provisioning % | sum(max(bound - true, 0)) / sum(true) |
| energy % | energy of a policy (switching included) / energy of the always-on cell, from the power model |
| MAE, RMSE [a.u.], WAPE | point-forecast accuracy |

The two cost metrics (unmet and over-provisioning) are always reported separately, with no weight between them.

## Repository

```
demo.py          live demo of the adopted bound on the STID forecasts (prints only)
src/data/        convert_milan_to_basicts.py, make_split_view.py
src/training/    train_STID.py, eval_split.py
src/analysis/    analyse_result.py         accuracy and baselines
                 conformal_eval.py         conformal methods compared (global / by level / by spread)
                 schedule_conformal.py     adopted bound: by level + 90/75 schedule
                 schedule_final_metrics.py STID vs scheduled vs fixed 90/75, per horizon x window
                 schedule_select_val.py    horizon/window chosen on val only
                 energy_model.py, energy_eval.py   power model, policies, oracle
src/plotting/    figures in results/figures/
results/         RESULTS_ANALYSIS.md, figures/, final_metrics/, costs/energy/
discarded/       methods tried and not adopted (code + results), see discarded/README.md
docs/            SETUP.md, CLUSTER_GUIDE.md, DATA_NOTES.md, LITERATURE.md
```

## Run, step by step

Environment: Python 3.11, CUDA 12.4, UniTrento `baldo` SLURM cluster ([docs/SETUP.md](docs/SETUP.md), [docs/CLUSTER_GUIDE.md](docs/CLUSTER_GUIDE.md)).

```bash
./scripts/setup.sh && source .venv/bin/activate

# data (the conversion is needed only if milan_raw.csv is available; datasets/MILAN is the only copy otherwise)
python src/data/convert_milan_to_basicts.py
python src/data/make_split_view.py --split val                 # datasets/MILAN_val, used for calibration

# 10 seeds, then the same checkpoints on val
TRAIN=$(sbatch --parsable scripts/slurm/run_train.sh)
sbatch --dependency=afterok:$TRAIN scripts/slurm/run_eval.sh val
mkdir -p logs && mv out_*.log eval_*.log logs/

# analysis (bash array: keeps the quotes, so each script receives the glob, not 10 expanded paths)
CAL=(--cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*")
python src/analysis/analyse_result.py
python src/analysis/conformal_eval.py --horizon 1 "${CAL[@]}"
python src/analysis/conformal_eval.py --horizon 3 "${CAL[@]}"   # 30-min table, for the margin growth with the horizon
python src/analysis/schedule_conformal.py --horizon 1 "${CAL[@]}"
python src/analysis/schedule_final_metrics.py "${CAL[@]}"
python src/analysis/schedule_select_val.py --val_data datasets/MILAN_val --val_ckpts "checkpoints_eval/MILAN_val/seed*/*"
python src/analysis/energy_eval.py --horizon 1 --sensitivity "${CAL[@]}"
```

- `--horizon` is 1-based: 1 = 10 min.
- The calibration uses the **same** checkpoints run on the val split, so calibration and test share models and normalisation.
- Check after training: `analyse_result.py` must print `709 of 709` windows and `2500 of 2500` cells.
- Every script writes, next to each figure, a CSV with the numbers quoted in [RESULTS_ANALYSIS.md](results/RESULTS_ANALYSIS.md) (same name, or same prefix plus `_hourly`, `_days`, ...).

Figures: `src/plotting/*.py` (same `"${CAL[@]}"` arguments), output in `results/figures/`. `busiest_levels.py` and `decile_representation.py` also write a CSV and back numbers in section 4.

### Demo

```bash
python demo.py
```

Needs the trained checkpoints (`checkpoints/`, `checkpoints_eval/`) and `datasets/MILAN_val`, so it runs where training ran. It prints, without writing files:
1. the coverage of the forecast alone;
2. one global margin against the margin per predicted-level group;
3. the two margin tables of the adopted bound and their coverage on test (0.919 in 9-18 h, 0.771 in the other hours).

`python demo.py --checks` also prints the loading checks (runs, windows, MAE against BasicTS).
