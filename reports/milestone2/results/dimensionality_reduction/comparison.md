# Phase 5 development comparison

This report uses the five frozen grouped folds and the separate development validation partition.
The original classifier in the representation comparison is Logistic Regression. The HistGradientBoosting incumbent is included for model selection.

## Regression

| Representation | Grouped CV RMSE mean ± SD | Development validation RMSE | Outer dimensions | Retained PCA variance |
|---|---:|---:|---:|---:|
| original | 21.880541 ± 0.604099 | 22.329867 | 54 → 54 | — |
| pca | 25.767914 ± 0.818556 | 25.713992 | 54 → 15 | 90.20% |

- PCA worsened mean held-fold RMSE by a signed difference of +3.887373 versus the same original estimator. It scored better on 0/5 folds.
- The grouped CV rule recommends hist gradient boosting with original features. Change from incumbent in RMSE is +0.000000.

## Classification

| Representation | Grouped CV ROC_AUC mean ± SD | Development validation ROC_AUC | Outer dimensions | Retained PCA variance |
|---|---:|---:|---:|---:|
| original | 0.802613 ± 0.010156 | 0.807118 | 56 → 56 | — |
| pca | 0.768110 ± 0.014192 | 0.767126 | 56 → 15 | 90.00% |
| lda | 0.802432 ± 0.009347 | 0.808126 | 56 → 1 | — |
| incumbent original | 0.807995 ± 0.012392 | 0.817373 | 56 → 56 | — |

- PCA worsened mean held-fold ROC_AUC by a signed difference of -0.034503 versus the same original estimator. It scored better on 0/5 folds.
- LDA worsened mean held-fold ROC_AUC by a signed difference of -0.000180 versus the same original estimator. It scored better on 2/5 folds.
- The grouped CV rule recommends hist gradient boosting with original features. Change from incumbent in ROC_AUC is +0.000000.

Timing compares the full fitted prediction pipelines on the same validation rows, with a warmed median of three runs. Historical fit times provide context across sessions.
PCA retains training predictor variance. LDA uses fitting labels to learn one axis. Neither quantity directly measures predictive accuracy. The LDA figure describes the validation projection using class labels for display.

[Fold metrics](fold-metrics.csv) · [Paired differences](paired-metric-deltas.csv) · [Grouped summaries](grouped-cv-comparison.csv) · [Development validation](validation-comparison.csv) · [Dimensions](dimensions.csv) · [Explained variance](pca-explained-variance.csv) · [Computational cost](computational-cost.csv)
