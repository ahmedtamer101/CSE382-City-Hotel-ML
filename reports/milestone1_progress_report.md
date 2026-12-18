# CSE382 — Milestone 1 Progress Report
**City Hotel Booking Demand (H2): data preparation and initial baseline experiments**

Repository: https://github.com/ahmedtamer101/CSE382-City-Hotel-ML · Seed: 42 · Model scoring: historical development splits. The historical archive records earlier descriptive holdout access.

---

## 1. Completed work

| Milestone 1 requirement | Status | Where |
|---|---|---|
| GitHub repository, members and accounts, modular structure, setup and run instructions | Done | `README.md`, `src/` |
| Load and verify H2.csv; EDA covering missing values, duplicates, types, unusual values, distributions and plots | Done | `src/data/eda.py`, `reports/eda.md`, `outputs/eda/` |
| Prediction point, task-specific features, leakage risks for all three tasks | Done | `src/features/feature_sets.py`, `reports/leakage_audit.md` |
| Reproducible train/validation/test + CV strategy | Done | `src/preprocessing/split.py`, `configs/preprocessing.yaml` |
| Reusable preprocessing pipelines fitted on training data only | Done | `src/preprocessing/pipelines.py`, `tests/test_preprocessing.py` |
| Untuned baselines: ≥1 regression, ≥1 classification, ≥1 clustering | Done | `src/regression/`, `src/classification/`, `src/clustering/` |
| Progress report (this file) | Done | `reports/milestone1_progress_report.md` |

The baseline audit recorded 80 passes and one Windows symlink skip.

## 2. Data understanding (summary of `reports/eda.md`)

- 79,330 rows × 31 columns; cancellation rate ≈ 42 %, so accuracy alone is not a sufficient metric.
- Missing values: `Company` 95.35 % (`NULL`), `Agent` 10.25 % (`NULL`), `Country` 24 rows, `Children` 4 rows.
- 25,902 rows (32.65 %) match another complete record. Booking identity is unverified. Historical grouping retained them.
- Unusual values: 167 zero-guest bookings, 331 zero-night stays, one extreme `ADR` of 5,400, and a spike of `ADR = 0` (complimentary stays).
- Skewed variables: `LeadTime`, `DaysInWaitingList` (zero-inflated), stay-night counts and previous-booking counts. These are `log1p`-transformed before scaling.

## 3. Data preparation

**Cleaning (deterministic, before the split):** strip text and convert `NULL` to missing; drop `ADR > 1000` (1 row) and zero-guest bookings (167 rows). This leaves 79,162 rows. For regression only, the 264 zero-night stays are also dropped because ADR is undefined for them.

**Feature engineering (row-wise, no learned statistics):** `TotalNights`, `TotalGuests`, `WeekendNightRatio`, cyclical month (`ArrivalMonthSin/Cos`), `ArrivalDayOfWeek`, `HasKids`, `HasAgent`, `HasCompany`.

**Split:** a stratified, **grouped** 60 / 20 / 20 split on `IsCanceled` (`StratifiedGroupKFold`, seed 42). The historical group key includes outcomes. Historical development partitions shared 491 regression and 681 default classification predictor vectors. CV inside the training data uses `StratifiedGroupKFold` with the same groups.

| Split | Rows | Cancel rate | Mean ADR |
|---|---:|---:|---:|
| train | 47,719 | 42.02 % | 105.89 |
| val | 15,814 | 42.73 % | 104.12 |

**Preprocessing pipeline** (`build_preprocessor(task)`): median imputation → (`log1p` for skewed columns) → `StandardScaler`; binary flags passed through; categoricals go through constant "Unknown" imputation, then one-hot encoding with categories below 0.5 % of training rows grouped as "infrequent". Unseen categories at inference time are handled. Everything is fitted on the training split only, and the fitted preprocessors are saved with `joblib` for inference.

Encoded sizes: regression 104 features, classification 82, clustering 32 in the shared contract (the clustering module's own design yields 45, see Section 5).

The classification module (`src/classification/preprocessing.py`) was checked against the shared preprocessor on the validation split. It produces an identical 15,814 × 82 matrix (corrected comparison replay max absolute difference 8.88e-16 on validation).

## 4. Initial (untuned) results — validation split only

### 4.1 Regression — target `ADR`
| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 15.28 | 21.75 | 0.686 |

The linear baseline explains about 69 % of ADR variance. The RMSE exceeds the MAE. Residual-level evidence would be needed to infer how much total error comes from the largest residuals.

### 4.2 Classification — target `IsCanceled`
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision | 5-fold grouped CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority class (reference) | 0.573 | 0.000 | 0.000 | 0.000 | 0.500 | 0.427 | – |
| Logistic Regression | 0.810 | 0.854 | 0.670 | 0.751 | 0.859 | 0.864 | 0.867 ± 0.006 |
| Random Forest (200 trees) | 0.823 | 0.857 | 0.704 | 0.773 | 0.881 | 0.880 | 0.882 ± 0.007 |
| HistGradientBoosting | 0.827 | 0.866 | 0.704 | 0.777 | 0.886 | 0.888 | 0.894 ± 0.006 |

All models beat the majority baseline by about 24 accuracy points. Precision is higher than recall at the 0.5 threshold, so about 30 % of cancellations are missed. Threshold selection and class weighting are planned. Confusion matrices and ROC curves are in `reports/classification/figures/`.

### 4.3 Clustering — unsupervised booking segments
K-Means (k = 3, k-means++, n_init = 10, seed 42) on all 79,330 rows with 15 booking attributes (45 encoded features).

| Metric | Value |
|---|---:|
| Silhouette (3,000-row stratified sample) | 0.185 |
| Davies–Bouldin (all rows) | 2.005 |
| Cluster sizes | 24.8 % / 68.4 % / 6.8 % |

Interpretation:
- **Cluster 0:** short lead time (median 8 days), short stays.
- **Cluster 1:** the dominant advance-planning TA/TO bookings (median lead time 104 days, 3 nights).
- **Cluster 2:** a small long-lead group/repeat-guest segment (median lead time 239 days, 54 % Groups).

The weak silhouette shows that k = 3 is not yet justified. Choosing k is part of Milestone 2.

## 5. Preliminary leakage audit (full detail: `reports/leakage_audit.md`, `reports/classification/leakage_audit.md`)

**Prediction point (both supervised tasks):** booking confirmation, before arrival, with the final outcome unknown. **Clustering:** descriptive attributes of the booking, with no outcome.

| Risk | Decision |
|---|---|
| `ReservationStatus`, `ReservationStatusDate` — direct copies of the outcome | Removed from every task |
| `AssignedRoomType`, `BookingChanges`, `RequiredCarParkingSpaces` — set or updated after confirmation; strongly linked to "did not cancel" in train (e.g. 0 % cancellations when parking > 0) | Removed from every task |
| `IsCanceled` — future outcome for regression, label for clustering | Removed from regression and clustering |
| `Country` — often confirmed only at check-in (PRT 65 % cancelled vs 27 % otherwise) | Removed from classification, kept for regression |
| `DepositType` — "Non Refund" is 99.8 % cancelled | Retained historically in both supervised tasks. Historical classifier ablation gives ROC-AUC 0.886 → 0.881. Excluded from dedicated K-Means and the proposed supervised contract |
| `ADR`, `TotalOfSpecialRequests`, `DaysInWaitingList` — may be revised after booking | Kept and flagged. The strict ablation without them and `DepositType` gives ROC-AUC 0.835 |
| Predictor vectors across splits | Historical grouping allowed shared model inputs. The proposed grouped development protocol isolates identical normalized vectors. |
| Preprocessing leakage | All learned statistics are fitted on training data inside the pipeline. A test checks the scaler means |
| Test-set reuse | Prior descriptive access exists. Baseline model scoring used development files |

**Open issue, to be resolved first in Milestone 2:** the clustering module uses its own, more conservative feature set. It also excludes `ADR` and `DaysInWaitingList` as possibly outcome-conditioned, and it keeps the 167 zero-guest rows. The supervised tasks keep those features. The corrected workflow preserves the dedicated K-Means representation. Any shared interface requires agreement on lineage and task-specific eligibility.

## 6. Member contributions (commit history on `main`)

| Member | GitHub | Milestone 1 contribution |
|---|---|---|
| Mohamed Basyouni | `mohamedbasyouni16` | EDA notebook, reproducible EDA module and tests, `reports/eda.md`, EDA tables and figures |
| Islam Amir | `islamamir-1` | Cleaning, feature engineering, grouped split, reusable preprocessing pipelines, preprocessing and leakage tests, `preprocessing_contract.md`, `leakage_audit.md`, Milestone 1 integration (this report, README, classification integration) |
| Youssef Soliman | `youssefsoliman15` | ADR Linear Regression baseline, metrics table, `reports/regression.md` |
| Youssef Ahmed | `youssef-ahmed63` | Classification EDA, 3 baselines with grouped CV, metrics and figures, leakage ablation, inference module |
| Ahmed Tamer | `ahmedtamer101` | Repository and CLI skeleton, clustering features, K-Means baseline, evaluation, PCA visualisation, cluster profiles, leakage correction, PR reviews and merges |

## 7. Plan for Milestone 2 (due Friday 11 December 2026)

Full task split with owners and estimates: [`docs/milestone2_task_plan.md`](../docs/milestone2_task_plan.md).

- **Regression and classification:** at least 3 model families each (including Random Forest and a gradient-boosted model), each with baseline and tuned results. Tuning uses grouped CV on train (+ val) with documented search spaces and metrics. The test split is scored once, for the final table.
- **PCA / LDA:** explained-variance analysis and the number of components kept; at least 2 supervised models with and without PCA; original vs PCA vs LDA for one classifier. All of them run as pipeline steps.
- **Clustering:** K-Means, Agglomerative (with a sampled dendrogram) and DBSCAN/GMM, each as baseline and optimised using silhouette and Davies–Bouldin only; k selection; 2-D PCA plot; interpretation.
- **Application:** `main.py` commands (`analyze`, `train`, `tune`, `evaluate`, `cluster`, `predict`) plus an optional Streamlit UI. Predictions load the saved fitted pipelines and never retrain.
- **Final report** with the complete leakage audit, comparison tables (including training times) and reproduction commands.
