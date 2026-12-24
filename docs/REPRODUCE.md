# Running the project from the released checkpoints

This guide runs the main parts of the project **without retraining**, on **Linux, macOS, Windows or WSL**, using the dataset and the 10 STID checkpoints published in the [GitHub Releases](https://github.com/NickLech/Sure_Twin/releases) of the repository.

No GPU is needed: everything below runs on CPU and needs only `numpy` and `matplotlib`. Each script takes under a minute on a laptop (16 GB of RAM).

---

## 1. Clone the repository

```bash
git clone https://github.com/NickLech/Sure_Twin
cd Sure_Twin
```

> **WSL:** clone inside the Linux home (`cd ~` first), not under `/mnt/c/...`: it is much faster, and a Windows checkout has Windows line endings.

## 2. Download and extract the archives

From the [Releases page](https://github.com/NickLech/Sure_Twin/releases), download the three archives of the latest release into the repository root (the `Sure_Twin` folder):

| Archive | Content |
|---|---|
| `sure_twin_dataset.tar.gz` | `datasets/MILAN/`: the Milan traffic data in BasicTS format |
| `sure_twin_ckpt_test.tar.gz` | `checkpoints/STID_MILAN/`: the 10 trained models and their predictions on the test split |
| `sure_twin_ckpt_val.tar.gz` | `checkpoints_eval/MILAN_val/`: the same models run on the val split, used for calibration |

Extract them from the repository root. `tar` is available on Linux, macOS and Windows 10/11 (PowerShell or cmd):

```bash
tar -xzf sure_twin_dataset.tar.gz
tar -xzf sure_twin_ckpt_test.tar.gz
tar -xzf sure_twin_ckpt_val.tar.gz
```

`datasets/`, `checkpoints/` and `checkpoints_eval/` must now sit next to `src/`.

> Use `tar` as above. Graphical tools (Windows Explorer, 7-Zip, macOS Archive Utility, ...) usually add an extra folder named after the archive (e.g. `sure_twin_ckpt_test/checkpoints/...`), and the scripts would not find the files.

## 3. Create the environment

The environment is `requirements-analysis.txt`: Python 3.11 with pinned `numpy`, `matplotlib` and their dependencies.

### Option A: with `uv` (recommended, it also installs Python 3.11)

Install `uv`:

| OS | Command |
|---|---|
| Linux, macOS, WSL | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Windows (PowerShell) | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` |

Open a new terminal, go back to the `Sure_Twin` folder, then on every OS:

```bash
uv venv --python 3.11 .venv
uv pip install -r requirements-analysis.txt
```

### Option B: with an existing Python 3.11

```bash
python -m venv .venv          # python3 on Linux and macOS
```

Activate it (below), then `pip install -r requirements-analysis.txt`.

### Activate the environment

| OS / shell | Command |
|---|---|
| Linux, macOS, WSL | `source .venv/bin/activate` |
| Windows, PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows, cmd | `.venv\Scripts\activate.bat` |

If PowerShell refuses to run `Activate.ps1`, run once `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

All the commands below are the same on every OS, with the environment active.

## 4. Create the validation view of the dataset

```bash
python src/data/make_split_view.py --split val
```

It creates `datasets/MILAN_val`, the val split exposed as "test", so the same checkpoints predict it with the same normalisation. It is the calibration set of the conformal bound. Expected:

```text
created .../datasets/MILAN_val
'test' of this view = original val split: 864 steps = 6.0 days
```

---

## 5. Demo

```bash
python demo.py
```

It prints, step by step, the idea of the project on the real Milan traffic (2,500 cells, ensemble of 10 STID seeds, 10 minutes ahead):

1. the forecast alone is not an upper bound: the true traffic is below it only about half of the time (coverage 0.518);
2. one global conformal margin covers 90% on average but only 67% of the busiest forecasts, while one margin per predicted-level group covers about 92% everywhere;
3. the adopted bound: the two margin tables (90% in 9-18 h, 75% in the other hours) and their coverage on test.

The last line:

```text
coverage on test: 9-18 h 0.919 (target 0.90), other hours 0.771 (target 0.75)
```

`python demo.py --checks` also prints the loading checks: 10 runs per split, 709 of 709 windows, and the normalised MAE of each seed recomputed and compared with the one of BasicTS.

---

## 6. Main scripts

Run them from the repository root. Each command is one line; keep the quotes around `"checkpoints_eval/MILAN_val/seed*/*"`, so each script receives the pattern, not 10 expanded paths.

### Forecast accuracy

```bash
python src/analysis/analyse_result.py
```

Checks the saved predictions (709 of 709 windows, 2500 of 2500 cells) and compares the STID ensemble with the naive baselines (last value, seasonal). Prints MAE / RMSE / WAPE and writes **`results/figures/accuracy/analysis.png`**: MAE per horizon and per time of day, prediction vs truth, residuals.

It also prints `[warning] no log files match: logs/out_*.log`: the learning-curve panel is built from the SLURM training logs, which are not distributed, so that panel stays empty.

### Conformal bound

```bash
python src/analysis/conformal_eval.py --horizon 1 --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
```

Compares the conformal methods (global margin, margin per predicted level, margin scaled by the ensemble spread) at several target coverages: coverage and margin of each method, and how uniform the coverage is across levels, hours and test days. Use `--horizon 3` for 30 minutes ahead.

### Adopted bound (the one passed to the digital twin)

```bash
python src/analysis/schedule_conformal.py --horizon 1 --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
```

Builds the adopted bound: forecast + conformal margin per time band and predicted level, 90% in 9-18 h and 75% outside. Prints the coverage per test day and writes:

- **`results/figures/schedule/schedule_summary.png`**: coverage and margin per clock hour, margin table, coverage per test day;
- **`results/figures/schedule/schedule_busiest.png`**: truth, forecast and bound over time on the busiest cells.

### Energy savings

```bash
python src/analysis/energy_eval.py --horizon 1 --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
```

Turns the bound into partial-shutdown decisions per cell and compares the plain STID forecast, the adopted bound and an oracle that knows the true traffic: energy against unmet traffic. Prints the comparison and writes **`results/costs/energy/energy_frontier_h10.png`** and **`energy_cell_coverage_h10.png`**. Add `--sensitivity` to also test other power-model assumptions (slower).

### The bound on single cells

```bash
python src/plotting/plot_confident.py --horizon 1 --eps 0.05 --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
python src/plotting/busiest_levels.py --horizon 1 --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
```

- **`results/figures/conformal/confident_pred.png`**: truth, forecast and bound for the busiest, the median and a quiet cell;
- **`results/figures/conformal/busiest_levels.png`**: the bound at several target coverages (70-95%) on the 5 busiest cells, showing the limit of the marginal guarantee.

All the results are explained in [results/RESULTS_ANALYSIS.md](../results/RESULTS_ANALYSIS.md). The scripts overwrite the figures and tables committed in `results/`; `git checkout -- results/` restores them.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No run with test_results/prediction.npy matches: ...` | the archives were not extracted in the repository root (see step 2) |
| `FileNotFoundError: datasets/MILAN_val/...` | step 4 was skipped |
| `ModuleNotFoundError: numpy` or `matplotlib` | the environment is not active (step 3) |
| `cannot execute: required file not found` running a `.sh` file in WSL | the repository was cloned from Windows: clone it again inside WSL |
| process killed | not enough RAM: close other programs, or run on a machine with more memory |

---

## Retraining from scratch (optional, Linux + NVIDIA GPU)

Training needs the full environment of `requirements.lock` (PyTorch with CUDA 12.4, BasicTS), installed by `./scripts/setup.sh`, and the SLURM scripts in `scripts/slurm/`. See [SETUP.md](SETUP.md), the "Run, step by step" section of the [main README](../README.md#run-step-by-step) and the [Cluster Guide](CLUSTER_GUIDE.md).
