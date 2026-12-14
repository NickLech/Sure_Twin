"""
Checks the saved predictions and measures the accuracy of the 10-seed STID ensemble on the test split (MAE, RMSE, WAPE
against last value and seasonal naive), to show the forecaster is sound before a bound is built on it. It is also the
shared loader of the other analysis and plotting scripts.

Results: results/figures/accuracy/analysis.png (learning curves, MAE per horizon and per time of day, prediction vs
truth, residuals) and, next to it, analysis.csv (MAE / RMSE / WAPE of every model, all horizons and per horizon) and
analysis_checks.csv (sanity checks, BasicTS cross-check, ensemble spread diagnostics). RESULTS_ANALYSIS.md sections 1-3.

Run: python src/analysis/analyse_result.py      [--exclude 858 808: needs datasets/MILAN/cell_ids.npy or milan_raw.csv]
"""

import argparse
import csv
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

STEPS_PER_DAY = 144  # 10-minute slots
STEP_H = 24 / STEPS_PER_DAY  # hours per step
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", default="checkpoints/STID_MILAN/seed*/*",
                    help="glob of run directories containing test_results/")
    ap.add_argument("--logs", default="logs/out_*.log", help="glob of SLURM training logs (learning curves)")
    ap.add_argument("--data", default="datasets/MILAN")
    ap.add_argument("--input_len", type=int, default=144)
    ap.add_argument("--output_len", type=int, default=12)
    ap.add_argument("--out", default="results/figures/accuracy/analysis.png")
    ap.add_argument("--exclude", type=int, nargs="*", default=[],
                    help="cell_ids to exclude from evaluation (default: none)")
    ap.add_argument("--csv", default="milan_raw.csv",
                    help="raw csv, only used with --exclude if datasets/MILAN/cell_ids.npy is missing")
    return ap.parse_args()


def load_series(path):
    """Load [T, N] or [T, N, C] and return [T, N] (first feature)."""
    a = np.load(path)
    return a[..., 0] if a.ndim == 3 else a


def load_cell_ids(args):
    """cell_id of each dataset column (sorted, as written by the converter). No pandas needed."""
    f = Path(args.data) / "cell_ids.npy"
    if f.is_file():
        return np.load(f)
    if Path(args.csv).is_file():
        import csv
        with open(args.csv, newline="") as fh:
            reader = csv.reader(fh)
            col = next(reader).index("cell_id")
            return np.array(sorted({int(float(row[col])) for row in reader}))
    raise FileNotFoundError(
        f"Need {f} or {args.csv}. To create the first one, run where the csv lives:\n"
        "  python -c \"import pandas as pd, numpy as np; np.save('datasets/MILAN/cell_ids.npy', "
        "np.sort(pd.read_csv('milan_raw.csv', usecols=['cell_id']).cell_id.unique()))\""
    )


def kept_columns(args, n_cells):
    """Column indices of the cells to evaluate (all except --exclude)."""
    if not args.exclude:
        return np.arange(n_cells)
    ids = load_cell_ids(args)
    if len(ids) != n_cells:
        raise ValueError(f"{len(ids)} cell ids but the dataset has {n_cells} cells")
    unknown = set(args.exclude) - set(ids.tolist())
    if unknown:
        raise ValueError(f"cell_id not found: {sorted(unknown)}")
    return np.flatnonzero(~np.isin(ids, args.exclude))


def find_run_dirs(pattern):
    """Run directories matching the glob that contain test_results/prediction.npy (one per seed)."""
    dirs = sorted(d for d in glob.glob(pattern)
                  if (Path(d) / "test_results" / "prediction.npy").is_file())
    if not dirs:
        raise FileNotFoundError(f"No run with test_results/prediction.npy matches: {pattern}")
    seeds = [Path(d).parent.name for d in dirs]
    dup = sorted({s for s in seeds if seeds.count(s) > 1})
    if dup:  # duplicates would be counted twice in the ensemble
        raise ValueError(f"More than one run directory for: {dup}. Keep one per seed.")
    return dirs


def load_results(path, shape, mean, std):
    """Load a BasicTS results file (a .npy or a headerless float32 memmap) and de-normalise it."""
    with open(path, "rb") as f:
        has_header = f.read(6) == b"\x93NUMPY"
    a = np.load(path, mmap_mode="r") if has_header else np.memmap(path, dtype=np.float32, mode="r")
    a = np.asarray(a, dtype=np.float32)
    if a.size != int(np.prod(shape)):
        raise ValueError(f"{path}: got {a.size} values, expected {shape}")
    return a.reshape(shape) * std + mean


def fix_misplaced_last_batch(targets, preds, true, tol=1e-2):
    """Guard for a BasicTS bug that writes the last partial test batch at the wrong offset (head windows overwritten,
    garbage at the tail): moves the tail back and drops the lost windows. Not triggered by the current runs.
    Returns targets, preds, true on the valid windows and the kept-window mask."""
    keep = np.ones(true.shape[0], dtype=bool)
    bad = np.flatnonzero(np.abs(targets - true).max(axis=(1, 2)) > tol)
    if bad.size == 0:
        return targets, preds, true, keep

    head, tail = bad[: bad.size // 2], bad[bad.size // 2:]
    if bad.size % 2 or not np.allclose(targets[head], true[tail], atol=tol):
        raise RuntimeError(
            f"{bad.size} windows differ from the raw test data and do not match the "
            "last-batch pattern. Check that mean/std match the scaler used by BasicTS."
        )

    print(f"[fix] last batch misplaced: moving windows {head[0]}-{head[-1]} to "
          f"{tail[0]}-{tail[-1]}, dropping {head.size} lost windows")
    preds[:, tail] = preds[:, head]
    targets[tail] = targets[head]
    keep[head] = False
    return targets[keep], preds[:, keep], true[keep], keep


def save_csv(rows, path, digits=None):
    """Write a list of dicts as CSV (columns in order of first appearance); floats rounded to `digits` if given."""
    def fmt(v):
        if digits is not None and isinstance(v, (float, np.floating)):
            return round(float(v), digits)
        return v
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows({k: fmt(v) for k, v in r.items()} for r in rows)
    print(f"Saved {path}")


def metrics(pred, true):
    err = pred - true
    return {
        "MAE": np.abs(err).mean(),
        "RMSE": np.sqrt((err ** 2).mean()),
        "WAPE": np.abs(err).sum() / max(np.abs(true).sum(), 1e-12),
    }


def cross_check_with_basicts(run_dirs, preds, true, std):
    """Compare our normalised MAE (all horizons) with test_metrics.json of BasicTS.
    Returns [{"run", "mae_norm", "mae_norm_basicts"}] (BasicTS value NaN if its file is missing)."""
    print("\n[check] normalized MAE: recomputed vs BasicTS test_metrics.json")
    out = []
    for d, p in zip(run_dirs, preds):
        mine = float(np.abs((p - true) / std).mean())
        f = Path(d) / "test_metrics.json"
        if f.is_file():
            with open(f) as fh:
                ref = float(json.load(fh)["overall"]["MAE"])
            print(f"  {Path(d).parent.name}: {mine:.4f} vs {ref:.4f} (should agree within ~1%)")
        else:
            ref = float("nan")
            print(f"  {Path(d).parent.name}: {mine:.4f} (test_metrics.json not found)")
        out.append({"run": Path(d).parent.name, "mae_norm": mine, "mae_norm_basicts": ref})
    return out


def clock_axis(ax, x, tod0, dow0):
    """Clock-time tick labels (step adapts to the span), plus a dotted line and weekday at each midnight.
    x in hours; tod0 = clock hour at x[0]; dow0 = weekday index at x[0] (0 = Mon)."""
    span = x[-1] - x[0] if len(x) > 1 else 1
    step = next((s for s in (1, 2, 3, 6, 12, 24) if span / s <= 24), 24)
    first = np.ceil(tod0 / step - 1e-6) * step - tod0
    pos = np.arange(first, x[-1] + 1e-9, step)
    clock = tod0 + pos
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{c % 24:02.0f}:00" for c in clock], fontsize=8)
    ax.tick_params(axis="x", labelbottom=True)
    for p, c in zip(pos, clock):
        if np.isclose(c % 24, 0):
            ax.axvline(p, color="gray", ls=":", lw=1)
            ax.text(p, 1.0, WEEKDAYS[int(dow0 + np.floor(c / 24 + 1e-6)) % 7],
                    transform=ax.get_xaxis_transform(), ha="left", va="bottom", fontsize=8)
    ax.set_xlim(x[0], x[-1])


def plot_learning_curves(ax, pattern):
    """Train loss and val MAE per epoch, one colour per seed, parsed from the SLURM logs."""
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"[warning] no log files match: {pattern}")
    cmap = plt.get_cmap("tab10")
    for i, f in enumerate(files):
        txt = Path(f).read_text(errors="replace")
        train = [float(x) for x in re.findall(r"train/loss: ([\d.eE+-]+)", txt)]
        val = [float(x) for x in re.findall(r"val/MAE: ([\d.eE+-]+)", txt)]
        m = re.search(r"_(\d+)$", Path(f).stem)          # out_<jobid>_<seed>
        label = f"seed {m.group(1)}" if m else Path(f).stem
        color = cmap(i % 10)                              # one colour per seed, same for train and val
        if train:
            ax.plot(train, "--", color=color, alpha=0.6)
        if val:
            ax.plot(val, color=color, label=label)
    ax.set(title="train loss (--) vs val MAE (-), normalized", xlabel="epoch")
    if files:
        ax.legend(fontsize=7, ncol=2)


def main():
    args = parse_args()
    IN, OUT = args.input_len, args.output_len
    if IN < STEPS_PER_DAY:
        raise ValueError("input_len must cover at least one day for the seasonal baseline")
    data = Path(args.data)

    train = load_series(data / "train_data.npy")
    test = load_series(data / "test_data.npy")
    test_ts = np.load(data / "test_timestamps.npy")
    mean, std = train.mean(0), train.std(0) + 1e-8  # per-node z-score (norm_each_channel=True)
    N = test.shape[1]
    S_all = test.shape[0] - IN - OUT + 1
    if S_all <= 0:
        raise ValueError("Test series shorter than input_len + output_len")

    win = sliding_window_view(test, IN + OUT, axis=0)  # [S, N, IN+OUT]
    true = win[:, :, IN:].transpose(0, 2, 1)           # [S, OUT, N]

    run_dirs = find_run_dirs(args.ckpts)
    print(f"Found {len(run_dirs)} run(s): " + ", ".join(Path(d).parent.name for d in run_dirs))
    shape = (S_all, OUT, N)
    targets = load_results(Path(run_dirs[0]) / "test_results" / "targets.npy", shape, mean, std)
    preds = np.stack([load_results(Path(d) / "test_results" / "prediction.npy", shape, mean, std)
                      for d in run_dirs])  # [M, S, OUT, N]

    print(f"[check] max |targets - raw test| = {np.abs(targets - true).max():.4g} (should be ~0)")
    targets, preds, true, keep = fix_misplaced_last_batch(targets, preds, true)
    S = true.shape[0]
    max_err = float(np.abs(targets - true).max())
    print(f"[check] windows evaluated: {S} of {S_all}; max |targets - raw test| = {max_err:.4g}")

    basicts = cross_check_with_basicts(run_dirs, preds, true, std)
    cols = kept_columns(args, N)
    true, preds = true[..., cols], preds[..., cols]
    print(f"[check] cells evaluated: {len(cols)} of {N}")
    checks = [
        {"check": "max |targets - raw test| [a.u.]", "value": max_err, "expected": "~0 (float32 rounding)"},
        {"check": "windows evaluated", "value": S, "expected": S_all},
        {"check": "cells evaluated", "value": len(cols), "expected": N},
    ]
    for b in basicts:
        checks.append({"check": f"normalised MAE, {b['run']} (ours)", "value": b["mae_norm"],
                       "expected": b["mae_norm_basicts"]})
    N = len(cols)

    last = np.repeat(win[:, cols, IN - 1][keep][:, None, :], OUT, axis=1)        # last observed value
    s0 = IN - STEPS_PER_DAY
    seasonal = win[:, cols, s0:s0 + OUT][keep].transpose(0, 2, 1)                # same slots, 24 h earlier

    ens_mean, ens_std = preds.mean(0), preds.std(0)
    rows = {"last value": last, "seasonal naive (24h)": seasonal}
    rows.update({Path(d).parent.name: p for d, p in zip(run_dirs, preds)})
    if len(preds) > 1:
        rows["ensemble mean"] = ens_mean

    print(f"\n{'model':24s}{'MAE':>10s}{'RMSE':>10s}{'WAPE':>10s}   (original scale: MAE, RMSE in a.u.; WAPE dimensionless)")
    acc = []
    for name, p in rows.items():
        m = metrics(p, true)
        print(f"{name:24s}{m['MAE']:10.3f}{m['RMSE']:10.3f}{m['WAPE']:10.3f}")
        row = {"model": name, "MAE_au": m["MAE"], "RMSE_au": m["RMSE"], "WAPE": m["WAPE"]}
        row.update({f"MAE_{(h + 1) * 10}min_au": v for h, v in enumerate(np.abs(p - true).mean((0, 2)))})
        acc.append(row)

    if len(preds) > 1:                                   # is the ensemble spread informative about the error?
        err = np.abs(ens_mean - true)
        corr = np.corrcoef(ens_std.ravel()[::50], err.ravel()[::50])[0, 1]
        cov = (err <= 1.645 * ens_std).mean()
        print(f"\n[ensemble] corr(std, |err|) = {corr:.3f} (>0 = spread is informative)")
        print(f"[ensemble] coverage of mean +/- 1.645 std = {cov:.3f} (nominal 0.90)")
        checks += [{"check": "ensemble: Pearson corr(std, |error|), all horizons", "value": corr, "expected": "> 0"},
                   {"check": "ensemble: coverage of mean +/- 1.645 std, all horizons", "value": cov,
                    "expected": 0.90}]

    best = ens_mean if len(preds) > 1 else preds[0]
    fig, ax = plt.subplots(2, 3, figsize=(20, 9))

    plot_learning_curves(ax[0, 0], args.logs)

    for name, p in rows.items():
        if not name.startswith("seed"):
            ax[0, 1].plot(range(1, OUT + 1), np.abs(p - true).mean((0, 2)), marker="o", label=name)
    ax[0, 1].set(title="MAE per horizon", xlabel="horizon (x10 min)", ylabel="MAE [a.u.]")
    ax[0, 1].legend(fontsize=7)

    idx = np.random.default_rng(0).choice(S * N, min(20000, S * N), replace=False)
    t1, p1 = true[:, 0].ravel()[idx], best[:, 0].ravel()[idx]
    lim = [min(0, t1.min(), p1.min()), max(t1.max(), p1.max())]
    ax[0, 2].scatter(t1, p1, s=2, alpha=0.3)
    ax[0, 2].plot(lim, lim, "r-")
    ax[0, 2].set(title="pred vs true (h=1)", xlabel="true [a.u.]", ylabel="pred [a.u.]")

    xh = np.flatnonzero(keep) * STEP_H            # hours since the first window; dropped windows stay as gaps
    tod0 = round(test_ts[IN, 0] * 24 * 6) / 6
    dow0 = int(round(test_ts[IN, 1] * 7)) % 7
    order = np.argsort(true[:, 0].mean(0))
    # 5th percentile instead of the quietest cell, which has no traffic at all
    for node, label in [(order[-1], "busiest"), (order[N // 2], "median"), (order[int(0.05 * N)], "quiet (p5)")]:
        ax[1, 0].plot(xh, true[:, 0, node], label=f"true {label}")
        ax[1, 0].plot(xh, best[:, 0, node], "--", label=f"pred {label}")
    ax[1, 0].set_ylabel("activity [a.u.]")
    ax[1, 0].set_title("h=1, all evaluated windows", pad=14)
    ax[1, 0].set_xlabel("time (clock)")
    clock_axis(ax[1, 0], xh, tod0, dow0)
    ax[1, 0].tick_params(axis="x", labelrotation=90)
    ax[1, 0].legend(fontsize=6)

    slot = ((test_ts[IN:IN + S_all, 0] * STEPS_PER_DAY).round().astype(int) % STEPS_PER_DAY)[keep]
    mae_step = np.abs(best[:, 0] - true[:, 0]).mean(1)
    ax[1, 1].plot([mae_step[slot == s].mean() if (slot == s).any() else np.nan
                   for s in range(STEPS_PER_DAY)])
    ax[1, 1].set(title="MAE by time of day (h=1)", xlabel="time of day", ylabel="MAE [a.u.]")
    ax[1, 1].set_xticks(range(0, STEPS_PER_DAY, 18))
    ax[1, 1].set_xticklabels([f"{s * 10 // 60:02d}:00" for s in range(0, STEPS_PER_DAY, 18)])

    res_all = (best[:, 0] - true[:, 0]).ravel()
    checks.append({"check": "mean residual pred - true at 10 min [a.u.]", "value": res_all.mean(),
                   "expected": "~0 (< 0 = under-estimation)"})
    ax[1, 2].hist(res_all[idx], bins=100, log=True)     # same subsample as the scatter
    ax[1, 2].set(title=f"residuals h=1 (mean over all values = {res_all.mean():.2f} a.u.)",
                 xlabel="pred - true [a.u.]", ylabel="count (log scale)")

    plt.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=130)
    print(f"\nSaved {args.out}")
    base = Path(args.out).with_suffix("")
    save_csv(acc, f"{base}.csv", digits=4)
    save_csv(checks, f"{base}_checks.csv", digits=6)


if __name__ == "__main__":
    main()
