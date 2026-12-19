# Phase 2 ADR regression development results

All rows use the frozen confirmation-v1 development evaluation. Linear Regression is the verified Phase 1D reference. Final holdout scoring is outside this phase.

## Development validation

| Model | Configuration | MAE | MSE | RMSE | R² |
|---|---|---:|---:|---:|---:|
| linear_regression | reference | 17.5804 | 619.9748 | 24.8993 | 0.6069 |
| ridge | baseline | 17.5776 | 619.9603 | 24.8990 | 0.6069 |
| ridge | tuned | 17.5605 | 620.3098 | 24.9060 | 0.6067 |
| random_forest | baseline | 15.4537 | 561.4741 | 23.6954 | 0.6440 |
| random_forest | tuned | 15.0068 | 536.8904 | 23.1709 | 0.6596 |
| hist_gradient_boosting | baseline | 14.6764 | 500.8255 | 22.3791 | 0.6825 |
| hist_gradient_boosting | tuned | 14.6804 | 498.6229 | 22.3299 | 0.6838 |

## Five grouped training folds

The table shows equally weighted fold means and population standard deviations.

| Model | Configuration | MAE | MSE | RMSE | R² |
|---|---|---:|---:|---:|---:|
| linear_regression | reference | 17.8645 ± 0.4447 | 615.4969 ± 43.7032 | 24.7935 ± 0.8817 | 0.6131 ± 0.0290 |
| ridge | baseline | 17.8621 ± 0.4461 | 615.3970 ± 43.7453 | 24.7915 ± 0.8826 | 0.6131 ± 0.0290 |
| ridge | tuned | 17.8553 ± 0.4600 | 615.2877 ± 43.9597 | 24.7891 ± 0.8878 | 0.6133 ± 0.0284 |
| random_forest | baseline | 15.3597 ± 0.2640 | 519.6133 ± 22.7362 | 22.7896 ± 0.4992 | 0.6732 ± 0.0203 |
| random_forest | tuned | 15.1006 ± 0.3416 | 509.0916 ± 24.7006 | 22.5564 ± 0.5472 | 0.6799 ± 0.0189 |
| hist_gradient_boosting | baseline | 15.1339 ± 0.5293 | 487.4573 ± 31.0500 | 22.0671 ± 0.7062 | 0.6938 ± 0.0168 |
| hist_gradient_boosting | tuned | 15.0414 ± 0.4108 | 479.1230 ± 26.4796 | 21.8805 ± 0.6041 | 0.6991 ± 0.0135 |

## Duration in seconds

| Model | Baseline or reference fit | Grid search | Tuned fit |
|---|---:|---:|---:|
| linear_regression | 0.864 | — | — |
| ridge | 0.230 | 3.985 | 0.205 |
| random_forest | 3.415 | 65.342 | 4.234 |
| hist_gradient_boosting | 2.249 | 18.458 | 1.270 |

## Interpretation

- **ridge** raised development validation RMSE by 0.0070. Mean grouped CV RMSE change was -0.0024.
- **random_forest** lowered development validation RMSE by 0.5245. Mean grouped CV RMSE change was -0.2331.
- **hist_gradient_boosting** lowered development validation RMSE by 0.0493. Mean grouped CV RMSE change was -0.1866.
- Lowest mean grouped CV RMSE was 21.8805 for hist_gradient_boosting (tuned).

Residuals are actual ADR minus predicted ADR. Positive residuals indicate underprediction. See the residual table for signed bias, spread and the central 90% of errors. Compare the residual density across fitted rates for changes in spread or bias.

The candidate and fold CSVs contain the complete search evidence. The plots show the six Phase 2 fits.
