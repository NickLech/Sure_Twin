# Running the project from the released checkpoints

This guide runs the main parts of the project **without retraining**, using the dataset and the 10 STID checkpoints published in the [GitHub Releases](https://github.com/NickLech/Sure_Twin/releases) of the repository.

No GPU is needed: every step below runs on CPU.

---

## Requirements

- Linux x86_64 (tested on the UniTrento `baldo` cluster), with `git`, `curl` and `tar`
- about 12 GB of free disk (extracted files and `.venv` with PyTorch)
- several GB of RAM: the predictions of the 10 seeds are loaded together

Python 3.11 is installed automatically by `uv` in step 3; the system Python is not used.

> On a cluster, run steps 4-6 inside an interactive job (for example `srun --pty bash`), not on the login node.

---

## 1. Clone the repository

```bash
git clone https://github.com/NickLech/Sure_Twin
cd Sure_Twin
```

## 2. Download and extract the archives

From the [Releases page](https://github.com/NickLech/Sure_Twin/releases), download the three archives of the latest release and put them in the repository root (the `Sure_Twin` folder):

| Archive | Content |
|---|---|
| `sure_twin_dataset.tar.gz` | `datasets/MILAN/`: the Milan traffic data in BasicTS format |
| `sure_twin_ckpt_test.tar.gz` | `checkpoints/STID_MILAN/`: the 10 trained models and their predictions on the test split |
| `sure_twin_ckpt_val.tar.gz` | `checkpoints_eval/MILAN_val/`: the same models run on the val split, used for calibration |

Then extract them:

```bash
tar -xzf sure_twin_dataset.tar.gz
tar -xzf sure_twin_ckpt_test.tar.gz
tar -xzf sure_twin_ckpt_val.tar.gz
```

`datasets/`, `checkpoints/` and `checkpoints_eval/` must now sit next to `src/`.

## 3. Create the environment

```bash
./scripts/setup.sh
source .venv/bin/activate
```

`setup.sh` installs `uv`, creates `.venv` with Python 3.11 and installs the pinned packages of `requirements.lock` (including `torch==2.6.0+cu124` and BasicTS at a fixed commit). It ends with `Setup successfully completed.`; `CUDA available: False` is fine here. More details: [SETUP.md](SETUP.md).

## 4. Create the validation view of the dataset

```bash
python src/data/make_split_view.py --split val
```

It creates `datasets/MILAN_val`, the val split exposed as "test", so the same checkpoints predict it with the same normalisation. It is the calibration set of the conformal bound.

---

## 5. Demo

```bash
python demo.py
```

It prints, step by step, the idea of the project on the real Milan traffic (2,500 cells, ensemble of 10 STID seeds, 10 minutes ahead):

1. the forecast alone is not an upper bound: the true traffic is below it only about half of the time;
2. one global conformal margin covers on average but not on the busy cells, while one margin per predicted-level group does;
3. the adopted bound: the two margin tables (90% in 9-18 h, 75% in the other hours) and their coverage on test.

The last line should read:

```text
coverage on test: 9-18 h 0.919 (target 0.90), other hours 0.771 (target 0.75)
```

`python demo.py --checks` also prints the loading checks (runs found, windows, MAE against BasicTS).

---

## 6. Main scripts

Run them from the repository root. The calibration arguments are shared:

```bash
CAL=(--cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*")
```

(Keep the quotes around the glob: each script must receive the pattern, not 10 expanded paths.)

### Forecast accuracy

```bash
python src/analysis/analyse_result.py
```

Checks the saved predictions (709 of 709 windows, 2500 of 2500 cells) and compares the STID ensemble with the naive baselines (last value, seasonal). Prints MAE / RMSE / WAPE and writes **`results/figures/accuracy/analysis.png`**: MAE per horizon and per time of day, prediction vs truth, residuals.

The learning-curve panel needs the SLURM training logs, which are not distributed: the script prints a warning and leaves that panel empty.

### Conformal bound

```bash
python src/analysis/conformal_eval.py --horizon 1 "${CAL[@]}"
```

Compares the conformal methods (global margin, margin per predicted level, margin scaled by the ensemble spread) at several target coverages. Prints coverage and margin of each method, coverage per level, per hour and per test day; the tables are saved in `results/figures/conformal/`. Use `--horizon 3` for 30 minutes ahead.

### Adopted bound (the one passed to the digital twin)

```bash
python src/analysis/schedule_conformal.py --horizon 1 "${CAL[@]}"
```

Builds the adopted bound: forecast + conformal margin per time band and predicted level, 90% in 9-18 h and 75% outside. Writes:

- **`results/figures/schedule/schedule_summary.png`**: coverage and margin per clock hour, margin table, coverage per test day;
- **`results/figures/schedule/schedule_busiest.png`**: truth, forecast and bound over time on the busiest cells.

### Energy savings

```bash
python src/analysis/energy_eval.py --horizon 1 "${CAL[@]}"
```

Turns the bound into partial-shutdown decisions per cell and compares the plain STID forecast, the adopted bound and an oracle that knows the true traffic: energy against unmet traffic. Prints the main comparison and writes **`results/costs/energy/energy_frontier_h10.png`** and **`energy_cell_coverage_h10.png`**. Add `--sensitivity` to also test other power-model assumptions (slower).

### Figures of the bound on single cells

```bash
python src/plotting/plot_confident.py --horizon 1 --eps 0.05 "${CAL[@]}"
python src/plotting/busiest_levels.py --horizon 1 "${CAL[@]}"
```

- **`results/figures/conformal/confident_pred.png`**: truth, forecast and bound for the busiest, the median and a quiet cell;
- **`results/figures/conformal/busiest_levels.png`**: the bound at several target coverages (70-95%) on the 5 busiest cells, showing the limit of the marginal guarantee.

All the results are explained in [results/RESULTS_ANALYSIS.md](../results/RESULTS_ANALYSIS.md). The scripts overwrite the figures and tables committed in `results/`; `git checkout -- results/` restores them.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No run with test_results/prediction.npy matches: ...` | the archives were not extracted in the repository root |
| `FileNotFoundError: datasets/MILAN_val/...` | step 4 was skipped |
| `ModuleNotFoundError: basicts` or `torch` | `.venv` not active: `source .venv/bin/activate` |
| process killed | not enough RAM: run inside a job with more memory |

---

## Retraining from scratch (optional)

Retraining the 10 seeds needs a GPU and the SLURM scripts in `scripts/slurm/`. See the "Run, step by step" section of the [main README](../README.md#run-step-by-step) and the [Cluster Guide](CLUSTER_GUIDE.md).
