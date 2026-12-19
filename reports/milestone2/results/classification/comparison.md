# Verified classification development comparison

The positive class is `IsCanceled=1`. A probability at or above 0.5 predicts cancellation.
CV values come from the five frozen training folds and use the population standard deviation.
Validation values describe 12,087 retained development bookings.

| Family | Variant | Accuracy | Precision | Recall | F1 | ROC-AUC | AP | CV ROC-AUC mean ± SD | TN / FP / FN / TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy majority | reference | 0.533218 | 0.000000 | 0.000000 | 0.000000 | 0.500000 | 0.466782 | 0.500000 ± 0.000000 | 6445 / 0 / 5642 / 0 |
| Logistic Regression | baseline | 0.721767 | 0.722255 | 0.656328 | 0.687715 | 0.807118 | 0.799289 | 0.802613 ± 0.010156 | 5021 / 1424 / 1939 / 3703 |
| Logistic Regression | tuned | 0.721767 | 0.722255 | 0.656328 | 0.687715 | 0.807118 | 0.799289 | 0.802613 ± 0.010156 | 5021 / 1424 / 1939 / 3703 |
| Random Forest | baseline | 0.690742 | 0.687919 | 0.617689 | 0.650915 | 0.750581 | 0.740957 | 0.730367 ± 0.013004 | 4864 / 1581 / 2157 / 3485 |
| Random Forest | tuned | 0.724249 | 0.757643 | 0.601737 | 0.670750 | 0.811915 | 0.808965 | 0.802215 ± 0.012349 | 5359 / 1086 / 2247 / 3395 |
| HistGradientBoosting | baseline | 0.737900 | 0.792159 | 0.594470 | 0.679222 | 0.817731 | 0.813821 | 0.800643 ± 0.012131 | 5565 / 880 / 2288 / 3354 |
| HistGradientBoosting | tuned | 0.737983 | 0.800000 | 0.584899 | 0.675745 | 0.817373 | 0.814626 | 0.807995 ± 0.012392 | 5620 / 825 / 2342 / 3300 |

## Interpretation

The provisional lead by grouped CV ROC-AUC is **HistGradientBoosting** (0.807995).

- **Logistic Regression** had a grouped CV ROC-AUC change of +0.000000. Development validation changes were ROC-AUC +0.000000, AP +0.000000, F1 +0.000000, recall +0.000000. The search selected the baseline configuration.
- **Random Forest** had a grouped CV ROC-AUC change of +0.071848. Development validation changes were ROC-AUC +0.061334, AP +0.068008, F1 +0.019835, recall -0.015952.
- **HistGradientBoosting** had a grouped CV ROC-AUC change of +0.007352. Development validation changes were ROC-AUC -0.000358, AP +0.000804, F1 -0.003478, recall -0.009571.
- **Dummy majority** had accuracy 0.533218 and cancellation recall 0.000000. It provides a reference for the retained class balance.

The matched HistGradientBoosting baseline and selected fit use `early_stopping=False`. The earlier Phase 1D HistGradientBoosting reference used automatic internal early stopping.

## Durations in seconds

| Family | Baseline or reference fit | Fit source | Search wall time | Selected pipeline fit | New selected fit |
|---|---:|---|---:|---:|---:|
| Dummy majority | 1.316 | 20261213-151025-1486fd59 | n/a | n/a | n/a |
| Logistic Regression | 1.709 | 20261213-151025-1486fd59 | 8.011 | 1.709 | 0.000 |
| Random Forest | 2.832 | 20261213-151025-1486fd59 | 37.862 | 1.874 | 1.874 |
| HistGradientBoosting | 1.001 | phase3_fit | 21.160 | 0.944 | 0.944 |

Phase 1D fit times were measured during the earlier run. Search time includes all five folds for each candidate, preprocessing and scoring. A reused selected pipeline adds zero new fitting time.
