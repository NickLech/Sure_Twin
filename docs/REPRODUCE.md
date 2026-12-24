# Running the project from the released checkpoints

How to run the main parts of the project **without retraining**, on Linux, macOS, Windows or WSL, using the 10 STID checkpoints published in the [GitHub Releases](https://github.com/NickLech/Sure_Twin/releases). The dataset (`datasets/MILAN`) is already in the repository.

No GPU is needed: everything runs on CPU and needs only `numpy` and `matplotlib`.

---

## 1. Clone the repository

```bash
git clone https://github.com/NickLech/Sure_Twin
cd Sure_Twin
```

On WSL, clone inside the Linux home (`cd ~` first), not under `/mnt/c/...`.

## 2. Download the checkpoints

From the [Releases page](https://github.com/NickLech/Sure_Twin/releases), download:

| Archive | Content |
|---|---|
| `sure_twin_ckpt_test.tar.gz` | `checkpoints/`: the 10 trained models and their predictions on the test split |
| `sure_twin_ckpt_val.tar.gz` | `checkpoints_eval/`: the same models run on the val split, used for calibration |

Extract both archives. Each one contains a folder named after the archive with, inside it, the `checkpoints` or `checkpoints_eval` folder.

**Move `checkpoints` and `checkpoints_eval` into the root of the repository.** The final structure must be:

```text
Sure_Twin/
├── checkpoints/
│   └── STID_MILAN/seed0 ... seed9/
├── checkpoints_eval/
│   └── MILAN_val/seed0 ... seed9/
├── datasets/
│   └── MILAN/
├── src/
└── demo.py
```

The scripts look for `checkpoints/` and `checkpoints_eval/` only in the root: if they stay inside the extracted folders, nothing is found.

## 3. Create the environment

The environment is `requirements-analysis.txt`: Python 3.11 with pinned `numpy`, `matplotlib` and their dependencies.

**With `uv`** (it also installs Python 3.11). Install it:

| OS | Command |
|---|---|
| Linux, macOS, WSL | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Windows (PowerShell) | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` |

then, in a new terminal from the `Sure_Twin` folder:

```bash
uv venv --python 3.11 .venv
uv pip install -r requirements-analysis.txt
```

**Or with an existing Python 3.11:** `python -m venv .venv`, activate it, then `pip install -r requirements-analysis.txt`.

Activate the environment:

| OS / shell | Command |
|---|---|
| Linux, macOS, WSL | `source .venv/bin/activate` |
| Windows, PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows, cmd | `.venv\Scripts\activate.bat` |

The commands below are the same on every OS, run from the repository root with the environment active.

## 4. Create the validation view of the dataset

```bash
python src/data/make_split_view.py --split val
```

It creates `datasets/MILAN_val`, the calibration set of the conformal bound.

---

## 5. Demo

```bash
python demo.py
```

It shows the idea of the project on the real Milan traffic (2,500 cells, ensemble of 10 STID seeds, 10 minutes ahead):

1. the forecast alone is not an upper bound: the true traffic is below it only about half of the time;
2. one global conformal margin covers 90% on average but only 67% of the busiest forecasts, while one margin per predicted-level group covers about 92% everywhere;
3. the adopted bound: the margin tables (90% in 9-18 h, 75% in the other hours) and their coverage on test.

The last line:

```text
coverage on test: 9-18 h 0.919 (target 0.90), other hours 0.771 (target 0.75)
```

`python demo.py --checks` also prints the loading checks.

---

## 6. Main scripts

Keep the quotes around `"checkpoints_eval/MILAN_val/seed*/*"`.

### Forecast accuracy

```bash
python src/analysis/analyse_result.py
```

STID ensemble against the naive baselines (MAE / RMSE / WAPE). Writes `results/figures/accuracy/analysis.png`. The learning-curve panel stays empty: it needs the training logs, which are not distributed.

### Conformal bound

```bash
python src/analysis/conformal_eval.py --horizon 1 --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
```

Compares the conformal methods (global margin, margin per predicted level, margin scaled by the ensemble spread): coverage and margin of each, per level, hour and day. `--horizon 3` for 30 minutes ahead.

### Adopted bound

```bash
python src/analysis/schedule_conformal.py --horizon 1 --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
```

The bound passed to the digital twin: 90% in 9-18 h, 75% outside. Writes `results/figures/schedule/schedule_summary.png` (coverage and margin per hour, margin table, coverage per day) and `schedule_busiest.png` (truth, forecast and bound on the busiest cells).

### Energy savings

```bash
python src/analysis/energy_eval.py --horizon 1 --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
```

Turns the bound into partial-shutdown decisions and compares the STID forecast, the adopted bound and an oracle that knows the true traffic (energy against unmet traffic). Writes `results/costs/energy/energy_frontier_h10.png` and `energy_cell_coverage_h10.png`.

### The bound on single cells

```bash
python src/plotting/plot_confident.py --horizon 1 --eps 0.05 --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
python src/plotting/busiest_levels.py --horizon 1 --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
```

`results/figures/conformal/confident_pred.png`: the bound on the busiest, the median and a quiet cell. `busiest_levels.png`: the bound at several target coverages on the 5 busiest cells.

The results are explained in [results/RESULTS_ANALYSIS.md](../results/RESULTS_ANALYSIS.md).

---

## Retraining (optional, Linux + NVIDIA GPU)

Training needs the full environment of `requirements.lock`, installed by `./scripts/setup.sh`. See [SETUP.md](SETUP.md) and the [main README](../README.md#run-step-by-step).
