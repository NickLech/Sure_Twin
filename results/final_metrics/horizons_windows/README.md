# Choice of horizon and window: horizon 10 min, window 9-18 h

**Chosen configuration: horizon 10 min, window 9-18 h** (90% coverage in the window, 75% outside), approach *scheduled, calibrated per period*. No weight between unmet traffic and over-provisioning is used to make the choice.

Figures: one per combination, `schedule_final_metrics_h<min>_w<start>-<end>.png` (for example [`schedule_final_metrics_h10_w9-18.png`](schedule_final_metrics_h10_w9-18.png)). Each compares STID, the scheduled bound and the margin fixed at 90% / 75% on three panels: the 50 / 50 average of unmet and over-provisioning, unmet only, over-provisioning only, for all hours, window hours and other hours.

## Metrics

Percentages of the true activity of the period (activity units, not energy):
- **unmet** = sum(max(true - bound, 0)) / sum(true): activity not covered (lower = safer);
- **over-provisioning** = sum(max(bound - true, 0)) / sum(true): capacity reserved but unused (lower = less waste).

## Test set, scheduled bound, all hours

| Horizon | Window | Unmet (%) | Over-provisioning (%) |
|---|---|---|---|
| **10 min** | 8-21 | 1.56 | 14.64 |
| **10 min** | **9-18** | **1.84** | **12.84** |
| **10 min** | 9-19 | 1.77 | 13.32 |
| 20 min | 8-21 | 1.69 | 15.84 |
| 20 min | 9-18 | 1.98 | 13.93 |
| 20 min | 9-19 | 1.91 | 14.43 |
| 30 min | 8-21 | 1.73 | 16.44 |
| 30 min | 9-18 | 2.04 | 14.47 |
| 30 min | 9-19 | 1.96 | 14.98 |

- **Horizon.** For every window, 10 min has both less unmet and less over-provisioning than 20 and 30 min: it is better whatever the weight between the two.
- **Window.** A wider window covers more hours at 90%, so it has less unmet and more over-provisioning (8-21: 1.56 / 14.64; 9-18: 1.84 / 12.84). No window is better on both metrics: the choice is a trade-off that only a weight could settle, i.e. a policy choice on which hours need the higher coverage. 9-18 is the reference and is kept.

## Confirmation on val only (clean selection)

The table above was computed on the test set. `src/analysis/schedule_select_val.py` repeats the comparison on the **val split only**, in a blocked cross-validation (the test set is never loaded): the val windows are cut into 3 contiguous blocks; in each fold one block is the selection set and the margins are calibrated on the other two, leaving out the windows within 24 h of it. Rule fixed beforehand: a candidate replaces 10 min / 9-18 h only if it has lower unmet **and** lower over-provisioning (all hours) in every fold. Figure: [`../selection_val/selection_val.png`](../selection_val/selection_val.png).

Scheduled bound, all hours, mean over the 3 folds:

| Horizon | Window | Unmet (%) | Over-provisioning (%) |
|---|---|---|---|
| 10 min | 8-21 | 2.19 | 14.23 |
| **10 min** | **9-18** | **2.54** | **12.49** |
| 10 min | 9-19 | 2.44 | 12.96 |
| 20 min | 9-18 | 2.76 | 13.42 |
| 30 min | 9-18 | 2.86 | 13.86 |

Result: **10 min and 9-18 h are confirmed** without the test set. 10 min has lower unmet and lower over-provisioning than 20 and 30 min in every fold; between windows there is the same trade-off as on the test (wider window: less unmet, more over-provisioning), so the reference window is kept.

## Limitations

- The window is a policy choice, not a result: the data only show the trade-off it controls.
- The "window" and "other hours" figures are computed on different hours for each window, so only the "all hours" numbers compare windows like-for-like.
- The 50 / 50 average in the figures is itself a weight (equal cost of unmet and wasted capacity); with it the plain STID forecast, which aims at the centre of the distribution, looks best. The bound is designed for the case where unmet traffic costs more than wasted capacity; read unmet and over-provisioning separately.
- Costs are percentages of the activity index (arbitrary units), not energy: energy is in `results/costs/energy/`.
