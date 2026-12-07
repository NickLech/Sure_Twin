# Sure_Twin: STID forecasting with conformal upper bounds

Forecast the activity of each cell of a mobile network and build a **calibrated upper bound** on it, to decide safely when a cell can reduce its power (input for a digital twin of a base-station grid).

- **Data:** 2500 cells (50x50 grid, Milan, November 2013), 10-minute steps, split chronologically 60/20/20 (train/val/test). Details: [`docs/DATA_NOTES.md`](docs/DATA_NOTES.md).
- **Variable:** `y` is a **cell activity index** (Internet, calls and SMS combined) in arbitrary units **[a.u.]**. It is not bytes and not power.
- **Model:** STID (BasicTS), input 144 steps (24 h), output 12 steps (10 to 120 min ahead); ensemble of 10 models, one per seed (0-9).
- **Evaluation:** original scale [a.u.], test split (709 windows, about 4.9 days, Tue-Sat).
- **Results:** [`results/RESULTS_ANALYSIS.md`](results/RESULTS_ANALYSIS.md) (accuracy, sections 2-3; conformal bounds, 4-6; schedule, 8; energy model, 10).
- **Methods not adopted:** [`discarded/README.md`](discarded/README.md).

## Metrics and units

| Quantity | Definition | Unit |
|---|---|---|
| `y`, prediction | activity index of one cell in one step | [a.u.] |
| MAE, RMSE, bias | absolute / root-mean-square / signed error (prediction - true) | [a.u.] |
| margin, `marg%` | upper bound - prediction; mean margin / mean true activity | [a.u.]; % |
| WAPE | sum of absolute errors / sum of true values | ratio |
| coverage | fraction of (window, cell) pairs with true <= bound | 0-1 |
| unmet % | sum(max(true - bound, 0)) / sum(true) | % of total activity |
| over-provisioning % | sum(max(bound - true, 0)) / sum(true) | % of total activity |
| weighted cost J | `lam * unmet + (1 - lam) * over-provisioning`; default `lam = 1 - eps` per band (0.90 in the window, 0.75 outside) | % of total activity |
| energy % | energy of a policy (switching included) / energy of the always-on cell, from the power model | % |
| horizon | steps x 10 min; `--horizon` is 1-based in every script (1 = 10 min, 3 = 30 min) | min |

Except `energy %`, which is a model output, no quantity is power or energy (see [`docs/DATA_NOTES.md`](docs/DATA_NOTES.md)). The metrics of the first sleep model (`theta`, sleep %, wake-ups/day, net sleep %) are in [`discarded/README.md`](discarded/README.md).

## Pipeline

```
milan_raw.csv --(convert)--> datasets/MILAN --(train x10 seeds)--> checkpoints/
                                   |                                     |
                                   +--(make_split_view val)--> datasets/MILAN_val
                                                                         |
                                  checkpoints --(eval_split on val)--> checkpoints_eval/
                                                                         |
   checkpoints (test preds) + checkpoints_eval (val preds) --> analysis, plots, conformal bounds, schedule, energy
```

The conformal margin must be calibrated on data the model did not use for the test. The same 10 checkpoints are therefore run on the val split (exposed as "test" in a view), so calibration and evaluation use the same models and z-score statistics.

## Repository layout

```
src/
  data/       convert_milan_to_basicts.py, make_split_view.py
  training/   train_STID.py, eval_split.py
  analysis/   analyse_result.py, conformal_eval.py, schedule_conformal.py, schedule_final_metrics.py,
              schedule_select_val.py, energy_model.py, energy_eval.py
  plotting/   plot_timeseries.py, plot_signed_error.py, plot_signed_error_conformal.py, plot_concentration.py,
              plot_confident.py, busiest_levels.py, decile_representation.py
scripts/      setup.sh (venv + dependencies), slurm/run_train.sh, run_eval.sh (job arrays, seeds 0-9)
docs/         SETUP.md, CLUSTER_GUIDE.md (UniTrento GPU cluster), DATA_NOTES.md, LITERATURE.md (sources of the energy model)
datasets/     MILAN, MILAN_val (+ ETTh1, format reference)
results/      RESULTS_ANALYSIS.md, final_metrics/ (schedule), costs/ (energy), figures/
discarded/    methods tried and not adopted: src/ and results/ with the same layout
requirements.lock   pinned environment (used by scripts/setup.sh)
```

Checkpoints (`checkpoints/`, `checkpoints_eval/`) and job logs (`out_*.log`, `eval_*.log`) are git-ignored. Analysis scripts create their output folders.

## Setup

Tested on the UniTrento `baldo` SLURM GPU cluster, Python 3.11, CUDA 12.4.

```bash
chmod +x scripts/setup.sh && ./scripts/setup.sh
source .venv/bin/activate
python -c "import torch, basicts; print(torch.cuda.is_available())"   # False on the login node is normal
```

More: [`docs/SETUP.md`](docs/SETUP.md), [`docs/CLUSTER_GUIDE.md`](docs/CLUSTER_GUIDE.md).

## Run, step by step

From the repository root with the venv active. Every analysis command takes the calibration data `--cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"`, abbreviated `CAL` below.

**0. Clean previous runs (optional)**
```bash
rm -rf checkpoints checkpoints_eval datasets/MILAN_val
rm -f out_*.log eval_*.log logs/*.log
```
Do **not** delete `datasets/MILAN` unless you still have `milan_raw.csv`: its `.npy` files are the only copy of the data (back up with `cp -r datasets/MILAN ~/MILAN_backup`).

**1. Convert the data (only with the CSV)**
```bash
python src/data/convert_milan_to_basicts.py
```
Pivots `time, cell_id, y` to `[T, N]`, fills missing timestamps and NaN with 0, builds 4 time features, splits 60/20/20. Writes `datasets/MILAN/{train,val,test}_{data,timestamps}.npy`, `meta.json` and `cell_ids.npy` (needed by `--exclude`; **missing** in the current copy, so `--exclude` reads `milan_raw.csv`).

**2. Create the val view**
```bash
python src/data/make_split_view.py --split val      # writes datasets/MILAN_val
```

**3. Train 10 seeds, then evaluate them on val**
```bash
TRAIN=$(sbatch --parsable scripts/slurm/run_train.sh)
sbatch --dependency=afterok:$TRAIN scripts/slurm/run_eval.sh val
squeue -u $USER
# when the jobs end, keep the logs where analyse_result.py reads them:
mkdir -p logs && mv out_*.log eval_*.log logs/
```
Each seed trains up to 100 epochs with early stopping; the best checkpoint has the lowest validation MAE. Output: `checkpoints/STID_MILAN/seed<k>/<run>/` (with `test_results/{prediction,targets}.npy`) and `checkpoints_eval/MILAN_val/seed<k>/...`. Check that both counts are 10:
```bash
ls checkpoints/STID_MILAN/seed*/*/STID_best_val_MAE.pt | wc -l
ls checkpoints_eval/MILAN_val/seed*/*/test_results/prediction.npy | wc -l
```
A failed seed: read `out_<jobid>_<seed>.log` and rerun `sbatch --array=<seed> scripts/slurm/run_train.sh`; if its checkpoint already existed, delete that seed's folder first, otherwise `eval_split.py` finds two.

**4. Accuracy and plots**
```bash
python src/analysis/analyse_result.py
python src/plotting/plot_timeseries.py        # --horizon 6, --cells ..., --band 1.645
python src/plotting/plot_signed_error.py      # --horizon 6, --cell 1800, --seed 0
```
`analyse_result.py` prints sanity checks, a table (MAE, RMSE, WAPE) of two baselines, each seed and the ensemble mean, and how informative the ensemble spread is; the learning curves read `logs/out_*.log` (`--logs`). `plot_signed_error.py` also prints bias, MAE and the time of the largest mean error. The checks must pass: `max |targets - raw test|` about 0 (here 0.0005), `windows evaluated: 709 of 709`, `cells evaluated: 2500 of 2500`, recomputed normalized MAE equal to BasicTS for every seed.

**5. Conformal upper bounds**
```bash
python src/analysis/conformal_eval.py --horizon 1 CAL      # 10 min; --horizon 3 for 30 min
```
Calibration is the val split, evaluation the whole test. For targets 90 / 95 / 99%, one row per method (`point`, `gaussian ensemble (uncalibrated)`, `conformal global`, `conformal by level`, `conformal / spread`, `conformal by level / spread`):

| Column | Meaning | Good value |
|---|---|---|
| `cover` | coverage over (window, cell) pairs | about 1 - eps |
| `margin`, `marg%` | mean (bound - prediction), in [a.u.] and relative | small at equal coverage |
| `level / clock / day min/max` | worst and best coverage over level deciles, 4-hour blocks, days | min close to max |

It also prints the within-level Spearman between ensemble spread and |error|, and a per-day table.

**6. Time-of-day schedule and final metrics**
```bash
python src/analysis/schedule_conformal.py --horizon 1 --day_start 9 --day_end 18 CAL
python src/analysis/schedule_final_metrics.py CAL
python src/analysis/schedule_select_val.py --val_data datasets/MILAN_val --val_ckpts "checkpoints_eval/MILAN_val/seed*/*"
```
- `schedule_conformal.py`: coverage 90% inside a daytime window and 75% outside, margins calibrated per period and per predicted-level decile (defaults: the adopted window 9-18 h, `--day_eps 0.10`, `--night_eps 0.25`; the other scripts import these defaults).
- `schedule_final_metrics.py`: unmet and over-provisioning for 3 horizons x 3 windows (`--horizons`, `--windows`, for example `--horizons 1 --windows 9-18`), with the weighted cost J. `--lam` (window) and `--lam_night` (outside) default to `1 - day_eps` and `1 - night_eps`, the weights the bound is calibrated for (a bound at coverage `1 - eps` minimises J with `lam = 1 - eps`); the cost of 'all hours' combines the bands by their share of the true activity.
- `schedule_select_val.py`: chooses horizon and window **without loading the test set** (3 contiguous blocks of val, margins calibrated on the others with a 24 h gap; `--n_folds`, `--gap_steps`, `--ref_horizon`, `--ref_window`). A candidate replaces the reference only if it is cheaper in every fold. Run it on the cluster, where `MILAN_val` is a link to the data.
- **Chosen configuration: horizon 10 min, window 9-18 h.** Motivation, table and limits: [`results/final_metrics/horizons_windows/README.md`](results/final_metrics/horizons_windows/README.md). Adding J and redoing the choice on val only give the same result.

**7. Energy model, partial shutdown, distance from the optimum**
```bash
python src/analysis/energy_eval.py --horizon 1 CAL               # add --sensitivity for the variants
```
*Model* (`energy_model.py`, numpy only). Each cell is one macro base station with 12 shutdown units (3 sectors x 4 carriers or TRX chains) and the linear power model of EARTH (Auer et al., D2.3; eq. (3) of the 5G energy survey of López-Pérez et al., IEEE COMST 2022), shaped as agreed with the supervisor: an active unit draws `P0` plus a part proportional to its load, a sleeping unit `P_sleep`. Only two ratios matter, the fixed share `P0 / (P0 + dp P_max)` and the sleep share `P_sleep / (P0 + dp P_max)`: the defaults (`P_max` 20 W, `dp` 4.7, `P0` 80 W, `P_sleep` 40 W) give 0.46 and 0.23, computed from the parametric model of Golard et al. (IEEE 2024, fitted on 2023 equipment) for a 4T4R LTE cell, and a 2.1 kW site as in that paper; the EARTH values (`P0` 130 W, `P_sleep` 75 W: 0.58 and 0.33, 2010 equipment) are a sensitivity variant. A decision is a **level** = number of active units (1 to 12; the cell is never switched off, so it keeps coverage and no neighbour absorbs its traffic); the capacity is proportional to the active units (carrier shutdown, survey Sect. VII; capacity proportional to the active layers in Golard et al.). `N_TRX` only changes the granularity (6 and 24 are variants); 64 antennas would need the massive MIMO model of the survey (eq. 5-8), not this one. `--power_model ideal` is the limit case with power proportional to the load from the origin, where shutting units down brings nothing. Sources: [`docs/LITERATURE.md`](docs/LITERATURE.md).

*Choices* (each follows a rule, none is tuned): activity proportional to load and one macro site per cell (the dataset has nothing else); capacity of a fully on cell = the maximum of its activity on val (`--cap_headroom` 1.0 x `--cap_q` 1.0); a wake-up costs the woken units at full power for `--wake_steps` steps (default 0.1 = one minute, 35 Wh per whole cell, still far above the sub-second activation times of the survey; **not measured**; `--kappa_wh` overrides it; 0 and 1 = a whole 10-min step are sensitivity variants); the global on/off scenario only with `--with_onoff`.

*Scripts*
- `energy_eval.py`: compares always on; the **baseline**, the plain STID forecast (no parameter, no calibration, no time bands); **our method**, the forecast + additive conformal level margin **with the adopted time-of-day schedule** (margins calibrated per period, window `--day_start`-`--day_end`, default 9-18 h: `eps` inside the window and `eps x night_eps / day_eps` outside, i.e. 2.5 x eps, so the two bands keep the 90 % / 75 % ratio along the sweep (eps above 0.396 would push eps outside past 0.99 and is dropped); `eps` = 0.10 is the adopted point); and the **optimum knowing the true activity** (dynamic programming, a lower bound for any policy with the same levels). It reports energy %, unmet %, switching, coverage (all values, 10th percentile over cells, 5 busiest cells) and the share of the achievable saving each policy obtains, against the optimum **at the same unmet traffic** (interpolated between its `lam` points; the optimum is also run at `lam` 0.1-0.7 so that its frontier reaches the unmet of STID). STID is one point; our method is swept over `eps`. Main comparison: STID against the adopted point `eps` 0.10, fixed in advance and not chosen on test (printed as "adopted point", diamonds in the frontier, the per-cell figure); the per-`lam` table gives the best `eps` of our method with hindsight on test (a best case). `lam` only defines the optimum (its Lagrange multiplier). `--sensitivity` varies `--cap_headroom` 1.2 / 1.5, `--wake_steps` 0 / 1, `--n_trx` 6 / 24, the EARTH values `--p0 130 --p_sleep 75` and a deeper sleep `--p_sleep 24`.
- Main comparison (`energy_adopted.csv`): STID, our method at the adopted point and our method **at the energy of STID** (metrics interpolated between the two `eps` around it), i.e. "same energy, which QoS?".
- Grid: `--eps_grid` 0.0005-0.39, denser at 0.2-0.3 where the energy of STID falls (eps inside the window; `day_eps` is always added). Coverage is reported over all values, inside and outside the window; the per-cell coverage (`energy_cell_coverage.csv`) is computed on the window hours, with the `*_out_%` columns for the other hours. The dynamic programming was checked against a brute-force search on synthetic data (12 seeds x 3 level sets x 9 combinations of `lam` and `kappa`, with gaps in time).

**Optional plots**
```bash
python src/plotting/plot_confident.py --horizon 1 --eps 0.05 CAL
python src/plotting/busiest_levels.py --horizon 1 CAL
python src/plotting/decile_representation.py --horizon 1 CAL       # one cell per activity decile, with the bound
python src/plotting/plot_signed_error_conformal.py --horizon 1 CAL # signed error of the conformal bound
python src/plotting/plot_concentration.py
```

## Where the outputs go

| Script | Output |
|---|---|
| `analyse_result.py` | `results/figures/accuracy/analysis.png` |
| `plot_confident.py`, `busiest_levels.py`, `decile_representation.py` | `results/figures/conformal/confident_pred.png`, `busiest_levels.png`, `decile_representation.png` |
| `plot_signed_error.py`, `plot_signed_error_conformal.py` | `results/figures/accuracy/signed_error.png`, `signed_error_conformal.png` |
| `schedule_conformal.py` | `results/figures/schedule/schedule_busiest.png` (kept) and `schedule_summary.png` (generated, not kept in the repository) |
| `schedule_final_metrics.py` | `results/final_metrics/horizons_windows/`: the CSV/JSON of all combinations and the figure of the chosen combination (`schedule_final_metrics_h10_w9-18.png`: per band, unmet vs over-provisioning with the iso-cost line of the proposal, and J of every approach) and `schedule_final_metrics_overview.png` (J by horizon and window); the figures of the other combinations are generated, not kept. `--from_json` redraws the figures without data |
| `schedule_select_val.py` | `results/final_metrics/selection_val/` |
| `energy_eval.py` | `results/costs/energy/` (`energy_policies.csv`, `energy_optimal.csv`, `energy_adopted.csv`, `energy_sensitivity.csv`, `energy_cell_coverage.csv`/`.png`, `energy_frontier_h10.png`); `results/costs/energy_ideal/` with `--power_model ideal` (only the CSV files are kept) |

`plot_timeseries.py` and `plot_concentration.py` write to `results/figures/accuracy/` and `results/figures/data/`; their outputs are not kept. Paths can be changed with `--out` / `--out_dir`. Discarded scripts write under `discarded/results/`.
