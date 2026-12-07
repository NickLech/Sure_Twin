# Finer bins on the busiest decile (not adopted)

**Question:** does splitting the busiest predicted-level decile into sub-bins improve the scheduled bound (10 equal deciles)?

**Answer:** yes, but only a little, so the 10 deciles stay.

## Variants compared

- **deciles+topK:** the busiest decile is split into K sub-bins, for 11, 13 or 17 bins in total.
- **40 bins:** 40 equal bins, as a reference.

## Summary

Range over the 9 combinations of horizon (10, 20, 30 min) and window (8-21, 9-18, 9-19 h), test set. Negative = better than the base.

- ΔJ = relative change of the weighted cost J = λ · unmet + (1 − λ) · over-provisioning, with λ = 1 − ε in each band.
- "At equal ..." = difference in percentage points from the base schedule with all its margins scaled by a constant.

| Variant | Bins | ΔJ window | ΔJ other hours | Δ unmet at equal over-prov. | Δ over-prov. at equal unmet | 95% CI excludes 0 |
|---|---|---|---|---|---|---|
| deciles+top2 | 11 | -1.2 to -1.5% | -0.1 to -0.3% | -0.03 | -0.24 to -0.31 | 9 of 9 |
| deciles+top4 | 13 | -1.7 to -2.1% | -0.2 to -0.4% | -0.05 | -0.34 to -0.45 | 9 of 9 |
| deciles+top8 | 17 | -2.1 to -2.5% | -0.3 to -0.5% | -0.05 | -0.40 to -0.53 | 9 of 9 |
| 40 bins | 40 | -2.0 to -2.4% | -0.3 to -0.5% | -0.06 | -0.44 to -0.57 | 9 of 9 |

## Reading

- **The gain is consistent and statistically significant:** in all 9 combinations the bootstrap CI over days excludes 0.
- **The gain is small:** less than 0.06 points of unmet traffic and about 0.5 points of over-provisioning.
- **It comes entirely from the busiest forecasts.** With top8 the busiest 3% of cells go from 0.85 to about 0.91 coverage (10 min, 9-18 h).
- **Limit:** J uses the loss the schedule is designed for, so it is not an independent validation.

## Data and reproduction

- One folder per window: `w<window>/`, with `adaptive_bins_metrics.csv`, the frontier figures and the gain figures, e.g. [w9-18 gain](w9-18/adaptive_bins_h10_w9-18_gain.png).
- Tables per combination: `python discarded/src/make_bins_table.py "discarded/results/final_metrics/adaptive_bins_all/w*/adaptive_bins_metrics.csv" --variant deciles+top8`. Do not use `--out` on this file: it would overwrite it.
- Runs: [schedule_adaptive_bins.py](../../../src/schedule_adaptive_bins.py), one run per window:
  ```bash
  python discarded/src/schedule_adaptive_bins.py --horizons 1 2 3 --day_start 9 --day_end 18 \
      --n_bins_list 40 --top_splits 2 4 8 --bootstrap_iters 200 \
      --out_dir discarded/results/final_metrics/adaptive_bins_all/w9-18 \
      --cal_data datasets/MILAN_val --cal_ckpts "checkpoints_eval/MILAN_val/seed*/*"
  ```
