# Configuration choice with weighted cost J: horizon 10 min, window 9-18 h

**The choice does not change when the cost is added: horizon = 10 min, window = 9-18 h** (90% in window, 75% outside window), approach *scheduled, calibrated per period*.

Figures: [`schedule_final_metrics_h10_w9-18.png`](schedule_final_metrics_h10_w9-18.png) (chosen combination: per band, unmet vs over-provisioning of every approach with the iso-cost line of the proposal, and J of every approach) and [`schedule_final_metrics_overview.png`](schedule_final_metrics_overview.png) (J of the proposal by horizon and window).

## Criterion

Same as the previous table (unmet and over-provisioning per time band), plus the weighted cost of each band:

J = λ · unmet + (1 − λ) · over-provisioning

with λ = 0.90 in the window and λ = 0.75 outside the window (λ = 1 − ε, the weights the schedule is calibrated for; λ = 1: only QoS, λ = 0: only energy). Lower J is better. Values computed on the test set (`schedule_final_metrics_all.csv`, column `cost_J`), *scheduled* approach.

## Results

| Horizon | Window | Unmet window | Unmet other hours | Over-prov. window | Over-prov. other hours | J window (λ=0.90) | J other hours (λ=0.75) |
|---|---|---|---|---|---|---|---|
| **10 min** | **9-18** | **1.06** | **2.62** | **16.60** | 9.08 | **2.62** | **4.23** |
| 10 min | 9-19 | 1.06 | 2.65 | 16.72 | 9.09 | 2.63 | 4.26 |
| 10 min | 8-21 | 1.08 | 2.65 | 17.14 | 9.01 | 2.68 | 4.24 |
| 20 min | 9-18 | 1.14 | 2.83 | 18.09 | 9.76 | 2.83 | 4.56 |
| 20 min | 9-19 | 1.13 | 2.86 | 18.19 | 9.77 | 2.84 | 4.59 |
| 20 min | 8-21 | 1.16 | 2.88 | 18.60 | 9.66 | 2.90 | 4.57 |
| 30 min | 9-18 | 1.17 | 2.90 | 18.77 | 10.17 | 2.93 | 4.72 |
| 30 min | 9-19 | 1.17 | 2.94 | 18.85 | 10.20 | 2.94 | 4.75 |
| 30 min | 8-21 | 1.19 | 2.96 | 19.27 | 10.09 | 3.00 | 4.74 |

## Why horizon 10 min

With the window held fixed, going from 10 to 20 or 30 min worsens J in both bands (with 9-18: J window 2.62 → 2.83 → 2.93, J other hours 4.23 → 4.56 → 4.72). The same holds for the other two windows.

## Why window 9-18

At every horizon, 9-18 has the lowest J in both bands (at 10 min: J window 2.62 against 2.63 for 9-19 and 2.68 for 8-21; J other hours 4.23 against 4.26 and 4.24). Adding the cost therefore confirms the choice made on unmet and over-provisioning alone.

## Confirmation on val only (clean selection)

The table above was computed on the test set, so the choice was made while looking at the test. To check it without the test, `src/analysis/schedule_select_val.py` repeats the comparison on the **val split only**, in a blocked cross-validation (output: [`../selection_val/`](../selection_val/)):

- the val windows (709, about 4.9 days) are cut into 3 contiguous blocks; in each fold one block is the selection set and the margins are calibrated on the other two, leaving out the windows within 24 h of the selection block;
- same pipeline and same λ (0.90 in the window, 0.75 outside) as above; the test set is never loaded;
- rule fixed beforehand: horizon chosen at the reference window on J "all hours" (comparable there); window judged on the two bands, because J "all hours" is not comparable across windows (see Limitations). A candidate replaces 10 min / 9-18 only if it is cheaper in every fold (for the window: in both bands).

J of the scheduled approach on the selection blocks (mean over the 3 folds; per-fold values in `selection_val_folds.csv`):

| Horizon | Window | J window (λ=0.90) | J other hours (λ=0.75) |
|---|---|---|---|
| **10 min** | **9-18** | **2.980** | **4.820** |
| 10 min | 9-19 | 2.989 | 4.847 |
| 10 min | 8-21 | 3.047 | 4.848 |
| 20 min | 9-18 | 3.215 | 5.192 |
| 30 min | 9-18 | 3.316 | 5.369 |

Result: **10 min and 9-18 h are confirmed** on data that the test set did not influence.

- Horizon: 10 min is the cheapest in every fold and at every window (J all hours at 9-18: 3.93 at 10 min, 4.24 at 20 min, 4.38 at 30 min).
- Window: 9-18 has the lowest mean J in both bands, but in the third fold 9-19 and 8-21 are slightly cheaper in the window band (3.408 and 3.419 against 3.438). With 3 folds of about 1.6 days the window differences are not distinguishable from noise, so the reference is kept. As on the test, the window is a marginal choice.
- The test numbers in the table above are therefore not biased by the selection.

## Limitations

- The differences between the three windows are very small (≤ 0.07 in J at 10 min; 9-18 and 9-19 are practically tied in the window band). The choice of 9-18 is a marginal optimization; the choice of horizon 10 min is clear-cut.
- J for "all hours" is not shown on purpose: it is not comparable across windows, because changing the window also changes which hours are weighted with λ = 0.90 and which with λ = 0.75 (a wider window looks cheaper only for this reason).
- λ = 1 − ε is the loss the schedule is designed to minimise, so this comparison is consistent with the method but is not an independent validation.
- Costs are percentages of the total true activity index (arbitrary units, [a.u.]); they are not energy.
