# Choice of horizon and window: 10 min, 9-18 h

**Adopted:** horizon 10 min, 90% coverage in 9-18 h and 75% outside, with margins calibrated per period and per level decile. No weight between unmet traffic and over-provisioning is used to make the choice.

## Rule

A candidate replaces the reference only if it has **lower unmet and lower over-provisioning** (all hours). Both metrics are % of the true activity.

## Test set (scheduled bound, all hours)

| Horizon | Window | Unmet (%) | Over-provisioning (%) |
|---|---|---|---|
| **10 min** | 8-21 | 1.56 | 14.64 |
| **10 min** | **9-18** | **1.84** | **12.84** |
| **10 min** | 9-19 | 1.77 | 13.32 |
| 20 min | 8-21 / 9-18 / 9-19 | 1.69 / 1.98 / 1.91 | 15.84 / 13.93 / 14.43 |
| 30 min | 8-21 / 9-18 / 9-19 | 1.73 / 2.04 / 1.96 | 16.44 / 14.47 / 14.98 |

- **Horizon:** 10 min is better on both metrics for every window, so it is better under any weight.
- **Window:** a wider window gives less unmet and more over-provisioning. No window dominates the others, so the window is a policy choice; 9-18 h is kept.

Evidence: `schedule_final_metrics_h<min>_w<start>-<end>.png` in this folder, one figure per combination, each with a CSV of the same name holding its values plus the coverage. Each compares STID, the scheduled bound and the margins fixed at 90% and at 75%, for all hours, window hours and other hours (for example [schedule_final_metrics_h10_w9-18.png](schedule_final_metrics_h10_w9-18.png) and [schedule_final_metrics_h10_w9-18.csv](schedule_final_metrics_h10_w9-18.csv)).

## Confirmation on val only

[schedule_select_val.py](../../../src/analysis/schedule_select_val.py) repeats the choice without loading the test set:
- the val windows are cut into 3 contiguous blocks;
- in each fold, the margins are calibrated on the other two blocks, leaving a 24 h gap;
- the same rule is applied.

Mean over the folds:

| Horizon | Window | Unmet (%) | Over-provisioning (%) |
|---|---|---|---|
| 10 min | 8-21 | 2.19 | 14.23 |
| **10 min** | **9-18** | **2.54** | **12.49** |
| 10 min | 9-19 | 2.44 | 12.96 |
| 20 min | 9-18 | 2.76 | 13.42 |
| 30 min | 9-18 | 2.86 | 13.86 |

The result is the same: 10 min wins in every fold, and the windows show the same trade-off. Per-fold values: [selection_val.csv](../selection_val/selection_val.csv).

![Horizon and window chosen on val only: mean over folds, whisker = fold range](../selection_val/selection_val.png)

*How to read it:*
- *Within each window colour, the bars rise from 10 to 30 min in both the unmet and the over-provisioning panels.*
- *Within 10 min, blue (8-21 h) has the least unmet and the most over-provisioning: this is the window trade-off.*

## How to read the figures

- **"Window" and "other hours" panels** cover different hours for each window. Only the "all hours" numbers compare windows like-for-like.
- **The 50/50 panel** is itself a weight (equal cost for unmet and for waste). Under it the STID forecast looks best, because it aims at the centre of the distribution. The bound is designed for the case where unmet traffic costs more than waste, so read the unmet and over-provisioning panels separately.
- **These are activity percentages, not energy.** For energy, see section 6 of [RESULTS_ANALYSIS.md](../../RESULTS_ANALYSIS.md).
