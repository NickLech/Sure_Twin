# Sure_Twin: STID traffic forecasting with conformal upper bounds

Goal: forecast mobile-network activity per cell and build a **calibrated upper bound** on it, to decide safely when a cell can go to sleep (input for a digital twin of a base-station grid).

- **Data:** 2500 cells (50x50 grid, Milan, November 2013), 10-minute steps, split chronologically 60/20/20 (train/val/test). See [`docs/DATA_NOTES.md`](docs/DATA_NOTES.md).
- **Variable:** `y` is an aggregate **cell activity index** (Internet traffic, calls and SMS combined), in arbitrary units **[a.u.]**. It is **not** bytes and **not** power consumption.
- **Model:** STID (BasicTS), input 144 steps (24 h), output 12 steps (10 to 120 min ahead).
- **Ensemble:** 10 STID models, one per seed (0-9).
- **Evaluation:** in the ORIGINAL activity-index scale [a.u.] (de-normalized), on the test split (709 windows, about 4.9 days, Tue-Sat).

Short summary of where the project stands, open problems and next steps: [`Current_Status.md`](Current_Status.md).
Detailed interpretation of the results: [`results/RESULTS_ANALYSIS.md`](results/RESULTS_ANALYSIS.md).
Final configuration and its motivation: [`results/final_metrics/horizons_windows/README.md`](results/final_metrics/horizons_windows/README.md).
Methods tried and not adopted (code, results, reasons): [`discarded/README.md`](discarded/README.md).

### Metrics and units

| Quantity | Definition | Unit |
|---|---|---|
| `y`, prediction, true value | activity index of one cell in one 10-minute step | [a.u.] |
| MAE, RMSE | mean absolute / root-mean-square error, original scale | [a.u.] |
| bias | mean signed error (prediction - true); negative = under-estimate | [a.u.] |
| margin | upper bound - prediction | [a.u.] |
| `marg%` | mean margin / mean true activity | % |
| WAPE | sum of absolute errors / sum of true values | dimensionless |
| coverage (`cover`) | fraction of (window, cell) pairs with true value <= upper bound | dimensionless, 0-1 |
| unmet % | sum(max(true - bound, 0)) / sum(true) | % of total true activity |
| over-provisioning % | sum(max(bound - true, 0)) / sum(true) | % of total true activity |
| weighted cost J | `lam * unmet + (1 - lam) * over-provisioning`; `lam = 1` only QoS, `lam = 0` only energy. Default `lam = 1 - eps` per band (0.90 in the window, 0.75 outside) | % of total true activity |
| normalized MAE (BasicTS logs) | MAE on z-scored data | dimensionless |
| horizon | steps ahead x 10 min. `--horizon` is 1-based in every script (1 = 10 min, 3 = 30 min) | min |
| theta | sleep threshold: a cell sleeps when its estimate is below theta (quantile of `y` on val) | [a.u.] |
| sleep % | sleeping cell-steps / all cell-steps (first-order energy saving) | % of cell-steps |
| unmet % (sleep) | sum(max(true - theta, 0)) over sleeping cell-steps / sum(true) | % of total true activity |
| wake-ups/day | asleep -> awake transitions per cell per day | 1/day |
| kappa, net sleep % | kappa = cost of one wake-up in cell-steps of sleep; net sleep = sleep % - 100 * kappa * wake-ups/day / 144 | steps; % of cell-steps |

Plots show the activity index on the y axis as `activity [a.u.]` and errors or margins as `[a.u.]`. None of these quantities is power or energy (see [`docs/DATA_NOTES.md`](docs/DATA_NOTES.md)).

---

## 1. Pipeline at a glance

```
milan_raw.csv --(convert)--> datasets/MILAN --(train x10 seeds)--> checkpoints/
                                   |                                     |
                                   +--(make_split_view val)--> datasets/MILAN_val
                                                                         |
                                  checkpoints --(eval_split on val)--> checkpoints_eval/
                                                                         |
   checkpoints (test preds) + checkpoints_eval (val preds) --> analysis, plots, conformal bounds, schedule
```

Why a val view? The conformal margin must be calibrated on data the model did not use for the final test. The same 10 checkpoints are run on the val split (exposed as "test" in a view), so calibration and evaluation use the same models and the same z-score statistics.

---

## 2. Repository layout

```
Sure_Twin/
├── README.md                 this file
├── Current_Status.md         short status: what is done, problems, next steps
├── requirements.txt          direct dependencies
├── requirements.lock         pinned environment (used by scripts/setup.sh)
├── datasets/                 MILAN, MILAN_val (+ ETTh1 as format reference)
├── discarded/                methods tried and not adopted: src/ + results/ (same layout), see discarded/README.md
├── docs/
│   ├── SETUP.md              installation
│   ├── CLUSTER_GUIDE.md      UniTrento GPU cluster (SLURM)
│   └── DATA_NOTES.md         what the data is, checks and decisions
├── src/
│   ├── data/                 convert_milan_to_basicts.py, make_split_view.py
│   ├── training/             train_STID.py, eval_split.py
│   ├── analysis/             analyse_result.py, conformal_eval.py, schedule_conformal.py,
│   │                         schedule_final_metrics.py, schedule_select_val.py, energy_model.py, energy_eval.py,
│   │                         energy_budget.py, energy_apriori.py, cell_diagnosis.py
│   └── plotting/             plot_timeseries.py, plot_signed_error.py, plot_concentration.py,
│                             plot_confident.py, busiest_levels.py
├── scripts/
│   ├── setup.sh              create .venv and install dependencies
│   └── slurm/                run_train.sh, run_eval.sh (job arrays, seeds 0-9)
└── results/                  every output of the adopted pipeline
    ├── RESULTS_ANALYSIS.md   written interpretation of the results
    ├── final_metrics/        unmet / over-provisioning / weighted cost J of the schedule
    │   ├── horizons_windows/     3 horizons x 3 windows: chosen configuration, README
    │   └── selection_val/        choice of horizon and window on val only (3 folds)
    ├── costs/
    │   ├── energy/               power model, partial shutdown, distance from the optimum, a-priori test
    │   └── energy_ideal/         the same with power proportional to the load (policies and optimum only)
    └── figures/
        ├── accuracy/         point-forecast accuracy (analysis)
        ├── conformal/        upper-bound plots (busiest_levels, confident_pred)
        ├── schedule/         time-of-day schedule (schedule_summary, schedule_busiest)
        └── data/             data exploration (concentration)
```

Checkpoints (`checkpoints/`, `checkpoints_eval/`) and job logs (`out_*.log`, `eval_*.log`) are produced by the runs and are git-ignored. The scripts in `src/analysis/` create their output folders when missing.

---

## 3. Setup

Tested on the UniTrento `baldo` SLURM GPU cluster, Python 3.11, CUDA 12.4.

```bash
chmod +x scripts/setup.sh && ./scripts/setup.sh
source .venv/bin/activate
python -c "import torch, basicts; print(torch.cuda.is_available())"   # False on the login node is normal
```

Full instructions: [`docs/SETUP.md`](docs/SETUP.md). Cluster specifics: [`docs/CLUSTER_GUIDE.md`](docs/CLUSTER_GUIDE.md).

---

## 4. Step-by-step run

Run everything from the repository root (`~/Sure_Twin`) with the venv active.

### Step 0 - Clean previous runs (optional)

```bash
rm -rf checkpoints checkpoints_eval datasets/MILAN_val
rm -f out_*.log eval_*.log
```
**Do NOT delete `datasets/MILAN`** unless you still have `milan_raw.csv`: the `.npy` files there are the only copy of the data. Keep a backup (`cp -r datasets/MILAN ~/MILAN_backup`).

### Step 1 - Convert the data (only if you have the CSV)

```bash
python src/data/convert_milan_to_basicts.py
```
- What: pivots the CSV (`time, cell_id, y`) to `[T, N]`, fills missing timestamps and NaN with 0, builds 4 time features, splits 60/20/20.
- Output: `datasets/MILAN/{train,val,test}_{data,timestamps}.npy`, `meta.json` and `cell_ids.npy` (cell id of each column, needed by `--exclude`; it is **not** in the current copy of `datasets/MILAN`; without it `--exclude` falls back to reading `milan_raw.csv`). Printed: step of 10 min and the shapes of data `(T, 2500)` and timestamps `(T, 4)`.

### Step 2 - Create the val view

```bash
python src/data/make_split_view.py --split val
```
- Output: `datasets/MILAN_val`, and a line "`'test' of this view = original val split: ... steps`".

### Step 3 - Train the ensemble, then evaluate it on val

```bash
TRAIN=$(sbatch --parsable scripts/slurm/run_train.sh)
sbatch --dependency=afterok:$TRAIN scripts/slurm/run_eval.sh val
squeue -u $USER
```
- What: 10 independent trainings (best checkpoint = lowest validation MAE, early stopping, 100 epochs max), then the same checkpoints are evaluated on val.
- Output: `checkpoints/STID_MILAN/seed<k>/<run>/` (checkpoint + `test_results/{prediction,targets}.npy`) and `checkpoints_eval/MILAN_val/seed<k>/...`.
- Check:
```bash
ls checkpoints/STID_MILAN/seed*/*/STID_best_val_MAE.pt | wc -l                    # 10
ls checkpoints_eval/MILAN_val/seed*/*/test_results/prediction.npy | wc -l         # 10
```
- A single failed seed: read `out_<jobid>_<seed>.log`, rerun with `sbatch --array=<seed> scripts/slurm/run_train.sh`. If the checkpoint already existed, delete that seed's folder first, otherwise `eval_split.py` finds more than one.

### Step 4 - Accuracy analysis and plots

```bash
python src/analysis/analyse_result.py
python src/plotting/plot_timeseries.py        # add --horizon 6, --cells ..., --band 1.645 if needed
python src/plotting/plot_signed_error.py      # add --horizon 6, --cell 1800, --seed 0 if needed
```
- `analyse_result.py` prints sanity checks, then a table (MAE, RMSE, WAPE) of two baselines, each seed and the ensemble mean, then how informative the ensemble spread is. The learning-curve panel reads the training logs `logs/out_*.log` (`--logs` to change the pattern), one colour per seed.
- `plot_signed_error.py` also prints bias, MAE and the time of the largest mean error.
- Sanity checks that must pass: `max |targets - raw test|` about 0 (here 0.0005), `windows evaluated: 709 of 709`, `cells evaluated: 2500 of 2500`, and recomputed normalized MAE equal to the BasicTS one for every seed.

### Step 5 - Conformal upper bounds

```bash
python src/analysis/conformal_eval.py --horizon 1 \
    --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
python src/analysis/conformal_eval.py --horizon 3 \
    --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
```
`--horizon 1` = 10 min ahead, `3` = 30 min. Calibration = val split, evaluation = whole test.

Output, for target coverage 90 / 95 / 99%, one row per method:

| Column | Meaning | Good value |
|---|---|---|
| `cover` | fraction of (window, cell) pairs with truth <= bound (dimensionless) | about 1 - eps |
| `margin`, `marg%` | mean (bound - prediction), in [a.u.] and relative to mean activity | small at equal coverage (more energy saved) |
| `level / clock / day min/max` | worst and best coverage over predicted-level deciles, 4-hour blocks, days | min close to max |

Also printed: within-level Spearman between ensemble spread and |error|, and a per-day table (MAE, mean activity, coverage).

Methods: `point`, `gaussian ensemble (uncalibrated)`, `conformal global`, `conformal by level`, `conformal / spread`, `conformal by level / spread`.

### Step 6 - Time-of-day schedule and final metrics

```bash
python src/analysis/schedule_conformal.py --horizon 1 --day_start 9 --day_end 18 \
    --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
python src/analysis/schedule_final_metrics.py \
    --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
```
- `schedule_conformal.py`: coverage 90% inside a daytime window and 75% outside it, with margins calibrated separately per period and per predicted-level decile. Defaults: window 8-21 h, `--day_eps 0.10`, `--night_eps 0.25`; the command above uses the chosen window (section 5).
- `schedule_final_metrics.py`: repeats the comparison for 3 horizons x 3 windows (`--horizons`, `--windows` to restrict, for example `--horizons 1 --windows 9-18`) and writes the results to `results/final_metrics/horizons_windows/` (unmet activity % and over-provisioning %, both dimensionless percentages of total activity). The per-run options of `schedule_conformal.py` (`--horizon`, `--day_start`, `--day_end`) are overridden there.
- Weighted cost: `schedule_final_metrics.py` adds a third bar chart with `J = lam * unmet + (1 - lam) * over-provisioning` (`lam = 1` only QoS, `lam = 0` only energy) and a `cost_J` column in the CSV. `--lam` is the weight inside the window and `--lam_night` outside it, both in [0, 1]; defaults `1 - day_eps` (0.90) and `1 - night_eps` (0.75), the weights the schedule is calibrated for (a conformal bound at coverage `1 - eps` is the minimiser of J with `lam = 1 - eps`). For the same `lam` everywhere pass it twice, for example `--lam 0.8 --lam_night 0.8`. The cost of 'all hours' combines the two bands with their share of the true activity.
- Clean selection on val: `schedule_select_val.py` picks horizon and window without loading the test set (3 contiguous blocks of the val split, margins calibrated on the other blocks with a 24 h gap; options `--n_folds`, `--gap_steps`, `--ref_horizon`, `--ref_window`). A candidate replaces the reference only if it is cheaper in every fold. Run it on the cluster, where `MILAN_val` is a link to the data:
  ```bash
  python src/analysis/schedule_select_val.py \
      --val_data datasets/MILAN_val --val_ckpts "checkpoints_eval/MILAN_val/seed*/*"
  ```

### Step 7 - Sleep costs (first model, superseded by the energy model of Step 8)

The scripts of this step (`costs.py`, `schedule_costs.py`, `schedule_hysteresis.py`) were moved to `discarded/src/` on 3 Dec 2026: they assume that a sleeping cell's traffic is absorbed by the neighbours at no charge and a threshold `theta` that is not measured, assumptions removed from the energy model. Their outputs are no longer kept in `results/`; the scripts still run from `discarded/src/` (see [`discarded/README.md`](discarded/README.md)).

### Step 8 - Energy model, partial shutdown and distance from the optimum

```bash
python src/analysis/energy_eval.py --horizon 1 \
    --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
python src/analysis/energy_eval.py --horizon 1 --sensitivity --out_dir results/costs/energy_sensitivity \
    --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
```
Status: run on 1 Dec 2026 (horizon 10 min, wider grids, adopted policies only: always on, utilisation target, additive conformal margin, optimum): `results/costs/energy/` (`energy_policies.csv`, `energy_optimal.csv`, `energy_sensitivity.csv`, `energy_cell_coverage.csv`, `energy_frontier_h10.png`, `energy_cell_coverage_h10.png`, `cell_diagnosis_h10.csv` and `.png`). The numbers are identical to those of the first run of the same day (log `energy_eval_h10_2026-12-01.txt`, original grids). An earlier run with the wider grids that also contained a relative conformal margin was discarded: its full outputs and logs are in [`discarded/`](discarded/README.md). Results: section 10 of [`results/RESULTS_ANALYSIS.md`](results/RESULTS_ANALYSIS.md).
- `energy_model.py` (numpy only): each cell is one macro base station with the linear power model of the EARTH project (Auer et al., deliverable D2.3, eq. 4-3, table 8: 6 chains, `P_max` 20 W, `P0` 130 W, `dp` 4.7, `P_sleep` 75 W). A decision is a level = number of active chains (0 = asleep, 6 = fully on). Capacity of a level in a.u.; energy in Wh per step; an increase of the level costs the woken chains at full power for `--wake_steps` steps (default 1 = 224 Wh per whole cell; **not measured**, `--kappa_wh` overrides it; DeepBSC gives a switching-cost penalty factor, not a value in Wh). Power has the shape agreed with the supervisor: a step plus a segment growing up to the maximum (an active chain draws `P0` + a part proportional to its load; asleep, `P_sleep`). `--power_model ideal` gives the limit case, power proportional to the load from the origin (`P0` = `P_sleep` = 0), where partial shutdown brings nothing beyond load following. Only two ratios matter: the fixed share `P0 / (P0 + dp P_max)` (EARTH 0.58) and the sleep share (0.33); Golard et al. (IEEE 2024), who measured 2023 equipment, give about 0.46 and 0.23, which the sensitivity runs as variants (`--p0 80 --p_sleep 40`). Sources in [`docs/LITERATURE.md`](docs/LITERATURE.md).
- `energy_eval.py`: compares, in order of progression, always on; the point forecast with a utilisation target `tau` (the plain operator rule, no guarantee); the forecast + additive conformal level margin (`eps`, the adopted method); and the **optimum knowing the true activity** (dynamic programming, a lower bound for any policy with the same levels). A relative conformal margin was also tested and discarded (see [`discarded/README.md`](discarded/README.md)). It also reports the coverage of each policy (all values, 10th percentile over cells, 5 busiest cells) and the share of the achievable saving each policy obtains. Scenario: partial shutdown with levels 1-6 (`--levels_partial`; the cell is never switched off, so it keeps coverage and no neighbour absorbs its traffic); the global on/off scenario is only run with `--with_onoff`. The operating point is a **limit on unmet traffic** read with `energy_budget.py`; `lam` (`J = lam * unmet % + (1 - lam) * energy %`) only defines the optimum, which is the best sequence for that limit; the best parameter of each family is taken with hindsight on the test set (a best case, not a selection).
- Questions it answers: how far from the optimum are the simple rules, whether the conformal margin beats the plain utilisation target at the same energy, and whether the conclusions hold when the assumptions change (`--sensitivity` varies `--cap_headroom` 1.2 / 1.5, `--wake_steps` 0 / 0.25 and `--p_sleep` 52 one at a time, plus `--p0 80 --p_sleep 40` together (fixed share 0.46, sleep share 0.23), writes `energy_sensitivity.csv`).
- **Choices (each follows a rule; none is tuned):** a cell is one macro site and its activity is proportional to its load (the dataset has nothing else); capacity of a fully on cell = the maximum of its own activity on val (`--cap_headroom` 1.0 x the `--cap_q` 1.0 quantile: sized on its observed peak); capacity proportional to the active chains; the cell is never switched off; a wake-up costs the woken chains drawing full power for `--wake_steps` time steps (default 1: a whole 10-min step, an upper bound of the transition time, which is not measured), charged per chain (about 224 Wh for a whole EARTH cell); `--wake_steps 0` (free) and 0.25 are sensitivity variants, `--kappa_wh` overrides it, `wakeups_day` reports how often the level rises. Power: EARTH, with the Golard ratios as second anchor.
- `energy_budget.py` (reads the CSV files, no data needed): energy of each policy at a fixed unmet-traffic limit instead of a weight `lam`; writes `energy_unmet_budget.csv`.
- `energy_apriori.py`: for each unmet-traffic limit it chooses tau or eps **on val only** and applies it unchanged to the test, and reports the unmet traffic and energy obtained (`energy_apriori.csv`, `energy_apriori_h<min>.png`). Result (3 Dec): both rules respect the limit on test (conservatively, val is harder), so the conformal margin has no advantage in how its parameter is chosen; its advantage is the declared coverage per activity level, at an energy equivalent to the utilisation target (up to about 2 points more at the same unmet traffic).
  ```bash
  python src/analysis/energy_apriori.py --horizon 1 \n      --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
  ```
- Output: `results/costs/energy/` (`results/costs/energy_ideal/` with `--power_model ideal`; `energy_policies.csv`, `energy_optimal.csv`, `energy_frontier_h<min>.png`, `energy_cell_coverage.csv` and `energy_cell_coverage_h<min>.png` with the coverage of every one of the 2500 cells by activity decile, and `energy_sensitivity.csv` with `--sensitivity`).
- `cell_diagnosis.py`: which cells are under-covered and why. For the additive margin at `--eps` it lists the cells whose coverage on test is more than `--low_gap` (0.05) below the target and compares them with the others on activity, shift between val and test, forecast error (WAPE), bias, variability, zeros, burstiness, day and hour of the misses; it also measures whether the problem persists (coverage of the cell on val against test) and, with `--grid_side 50`, whether the low cells are next to each other (assumes a row-major square grid, not verified). Output: `results/costs/energy/cell_diagnosis_h<min>.csv` and `.png`.
  ```bash
  python src/analysis/cell_diagnosis.py --horizon 1 --eps 0.05 --grid_side 50 \
      --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
  ```
- Grids: `--tau_grid` goes from 0.2 to 1.5 and `--eps_grid` from 0.002 to 0.9 (the first run stopped at tau 1.0 and eps 0.5 / 0.01, where the best parameter of several rows was).
- Checked only on synthetic data: the dynamic programming matches a brute-force search and is never worse than any other policy (12 seeds x 3 level sets x 9 combinations of `lam` and `kappa`, with gaps in time).

### Discarded methods

Busy gate, finer bins on the busiest decile, decision-margin conformal, conformal risk control, the net-savings script and the relative conformal margin were implemented and evaluated but not adopted. Commands, outputs and the reasons are in [`discarded/README.md`](discarded/README.md).

### Optional plots

```bash
python src/plotting/plot_confident.py --horizon 1 --eps 0.05 \
    --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
python src/plotting/busiest_levels.py --horizon 1 \
    --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
```

### Where the outputs go

| Script | Output |
|---|---|
| `analyse_result.py` | `results/figures/accuracy/analysis.png` |
| `plot_confident.py` | `results/figures/conformal/confident_pred.png` |
| `busiest_levels.py` | `results/figures/conformal/busiest_levels.png` |
| `schedule_conformal.py` | `results/figures/schedule/schedule_summary.png`, `schedule_busiest.png` |
| `schedule_final_metrics.py` | `results/final_metrics/horizons_windows/` (`schedule_final_metrics_all.csv`, `.json`, the figure of the chosen configuration h10_w9-18, README) |
| `schedule_select_val.py` | `results/final_metrics/selection_val/` (`selection_val_folds.csv`, `selection_val_summary.csv`, `selection_val.json`) |
| `cell_diagnosis.py` | `results/costs/energy/cell_diagnosis_h<min>.csv`, `cell_diagnosis_h<min>.png` (run 1 Dec 2026 with the additive margin only; the files of the earlier run of the same day, which also had the discarded relative margin, are in `discarded/results/costs/relative_margin/`; results in section 10.1 of `results/RESULTS_ANALYSIS.md`) |
| `energy_eval.py` | `results/costs/energy/` (`energy_policies.csv`, `energy_optimal.csv`, `energy_frontier_h<min>.png`, `energy_cell_coverage.csv`, `energy_sensitivity.csv`); run 1 Dec 2026 |

`plot_timeseries.py`, `plot_signed_error.py` and `plot_concentration.py` write to `results/figures/accuracy/` and `results/figures/data/`; their outputs are not kept in the repository. These are the default output paths (`--out`, `--out_dir` to change them). The discarded scripts write under `discarded/results/`; see [`discarded/README.md`](discarded/README.md).

---

## 5. Chosen configuration

**Horizon 10 min, window 9-18 h** (90% coverage inside the window, 75% outside), approach *scheduled, calibrated per period*. Motivation, full table (unmet, over-provisioning and weighted cost J) and limitations: [`results/final_metrics/horizons_windows/README.md`](results/final_metrics/horizons_windows/README.md). Adding the weighted cost J does not change the choice. The choice was also checked on the val split only (3-fold blocked cross-validation, `schedule_select_val.py`, see step 6): same result.

---

## 6. Current state (run of 14 Nov 2026)

Full discussion in [`results/RESULTS_ANALYSIS.md`](results/RESULTS_ANALYSIS.md). Summary:

**Accuracy** (original scale, test, ensemble of 10; MAE and RMSE in [a.u.], WAPE dimensionless)

| | MAE [a.u.] | RMSE [a.u.] | WAPE |
|---|---|---|---|
| last value | 27.04 | 65.71 | 0.173 |
| seasonal naive (24 h) | 28.61 | 73.49 | 0.183 |
| single seeds | 16.30 - 16.76 | 38.59 - 40.06 | 0.105 - 0.107 |
| **ensemble mean** | **16.32** | **38.84** | **0.105** |

**Upper bound** (`conformal by level`, calibrated on val, evaluated on test)

| Horizon | Target | Coverage | Margin [a.u.] (% of mean activity) |
|---|---|---|---|
| 10 min | 90% | 0.918 | 27.5 (17.6%) |
| 10 min | 95% | 0.963 | 41.6 (26.7%) |
| 10 min | 99% | 0.993 | 85.6 (55.0%) |
| 30 min | 90% | 0.919 | 30.8 (19.8%) |
| 30 min | 95% | 0.962 | 46.9 (30.1%) |
| 30 min | 99% | 0.994 | 96.0 (61.7%) |

**Main takeaways**
- The ensemble cuts MAE by about 40% against the naive baselines.
- The point forecast and the Gaussian ensemble bound are not safe (coverage 52% to 62%). Ensemble spread underestimates uncertainty.
- Conformal calibrated on val reaches the target on test; level-conditional calibration is the best compromise (uniform coverage across levels, hours and days, smallest margin among the uniform methods).
- Scaling by ensemble spread does not help (wider margins, no better uniformity).

**Open points**
- The test covers only about 5 days (Tue-Sat, one partial weekend day): no holidays or events, so robustness to anomalous days is not tested.
- Coverage is marginal (over all cells and windows), not guaranteed per cell, and windows are strongly autocorrelated, so the finite-sample guarantee is only approximate.
- The margin and the over-provisioning / unmet percentages are expressed in activity units, not in energy. Turning them into power or energy requires a traffic-to-power model, which is not part of this dataset.

---

## 6b. Further results (27 Nov 2026)

**Finer bins on the busiest decile** (3 horizons x 3 windows; [`discarded/results/final_metrics/adaptive_bins_all/README.md`](discarded/results/final_metrics/adaptive_bins_all/README.md)): small, consistent gain (about -2% of J in the window), not adopted as the proposal.

---

## 6c. Sleep costs (first model, superseded)

The first sleep-cost model (threshold `theta`, neighbours absorbing the traffic of a sleeping cell at no charge) was replaced by the energy model of section 10; its scripts are in `discarded/src/` and its results are no longer kept.

---

## 7. Documentation index

| Document | Content |
|---|---|
| [`Current_Status.md`](Current_Status.md) | Short status: what is done and why, problems, next steps |
| [`docs/SETUP.md`](docs/SETUP.md) | Installation (automatic and manual) |
| [`docs/CLUSTER_GUIDE.md`](docs/CLUSTER_GUIDE.md) | UniTrento GPU cluster: SLURM, CUDA, job scripts |
| [`docs/DATA_NOTES.md`](docs/DATA_NOTES.md) | Meaning of the variable, data format, checks and decisions |
| [`results/RESULTS_ANALYSIS.md`](results/RESULTS_ANALYSIS.md) | Interpretation of accuracy, conformal, schedule and sleep-cost results |
| [`results/final_metrics/horizons_windows/README.md`](results/final_metrics/horizons_windows/README.md) | Choice of horizon and window for the schedule (with weighted cost J) |
| [`discarded/README.md`](discarded/README.md) | Methods not adopted: why, commands, outputs |
| [`discarded/results/final_metrics/adaptive_bins_all/README.md`](discarded/results/final_metrics/adaptive_bins_all/README.md) | Finer bins on the busiest decile: all horizons and windows, how they were produced |
