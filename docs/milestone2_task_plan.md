# Milestone 2 — Task Plan

**Deadline:** Friday 11 December 2026 (ZIP submission). **Discussions:** 18–24 December, live demo and individual questions.
Every member must be able to explain the whole workflow, and each member's GitHub commits must show their own work.

## 1. Workload comparison

| Member | Responsibility | Estimated time | Difficulty | Relative workload |
|---|---|---|---|---|
| 1 — Mohamed Basyouni | End-to-end application (CLI + UI) and dataset analysis views | 12–16 hours | Medium–High | 19% |
| 2 — Islam Amir | PCA & LDA, shared inference/leakage alignment, final leakage audit and report assembly | 14–18 hours | High | 22% |
| 3 — Youssef Soliman | Regression: 3+ models, baseline vs tuned, final test evaluation | 12–16 hours | Medium–High | 19% |
| 4 — Youssef Ahmed | Classification: 3+ models, baseline vs tuned, final test evaluation | 12–16 hours | Medium–High | 19% |
| 5 — Ahmed Tamer | Clustering: 3+ algorithms, baseline vs optimised, shared tuning/results protocol, integration | 13–17 hours | High | 21% |

## 2. Tasks per member

### Member 1 — Mohamed Basyouni · Application (technical: app & inference 3%, EDA 5%)
- [ ] Replace the placeholder commands in `main.py` with working commands: `analyze`, `train --task --model`, `tune --task --model`, `evaluate --task --model all`, `cluster --algorithm`, `predict --task regression|classification`.
- [ ] `analyze`: dataset info (shape, types, missing values, duplicates) plus the saved EDA tables and figures.
- [ ] `predict`: accept booking details (interactive prompts or `--input file.csv/json`), call `prepare_inference_frame` (Member 2), **load the saved pipelines from `artifacts/`**, and print the ADR / cancellation prediction and probability. No retraining at startup.
- [ ] Views for model comparison tables, tuning results (best parameters and search space), the selected model and its metrics, and clustering results.
- [ ] Optional: a Streamlit front end on the same functions (`streamlit run app.py`).
- [ ] Tests: CLI smoke tests in `tests/test_cli.py`. Report section: application and how to run it, with screenshots.

### Member 2 — Islam Amir · PCA/LDA and experimental integrity (PCA & LDA 4%, leakage 4%, preprocessing 5%)
- [ ] **First, by Mon 7 Dec:** agree on one position per disputed feature (`ADR`, `DaysInWaitingList`, `DepositType`, zero-guest rows) with Member 5. Move clustering onto the shared cleaning and feature contract, or document why it differs.
- [ ] PCA: fit on the scaled training features; explained-variance and cumulative-variance plots; justify the number of components (e.g. 95 % variance).
- [ ] Compare at least 2 supervised models with and without PCA (e.g. Logistic Regression and the regression model from Member 3), using `Pipeline(prep → PCA → model)` so PCA is fitted on training folds only.
- [ ] LDA for classification: compare **original vs PCA vs LDA** features on at least one classifier, with grouped CV and identical metrics.
- [ ] `src/inference/`: one helper that loads the saved artifacts for each task and turns raw H2-style input into model input (reusing `prepare_inference_frame`). The app (Member 1) and both model owners use it.
- [ ] Final **Leakage Audit** section covering regression, classification and clustering, why each kept feature is valid at the prediction point, and how preprocessing, feature engineering, PCA/LDA, tuning and test evaluation are kept separate.
- [ ] Assemble the final report from everyone's sections.

### Member 3 — Youssef Soliman · Regression (regression 6%)
- [ ] Rewrite the baseline as `Pipeline(build_preprocessor("regression") → model)` trained on the raw task CSVs, not the pre-transformed ones, so the saved artifact works for inference.
- [ ] At least 3 model families, **each with baseline and tuned results**: Linear Regression (baseline; tune with Ridge alpha), Random Forest, and HistGradientBoosting or XGBoost. Optional fourth: KNN or SVR (RBF, on a sample).
- [ ] Tuning with `RandomizedSearchCV` or Optuna, using grouped CV (`GroupKFold` on `GroupId`) on train + val. Record the search space, the metric (e.g. neg-RMSE), the best parameters and the training time.
- [ ] Metrics: MAE, RMSE, R² for CV and final test. Score the test split **once**, at the end, for the final table only.
- [ ] Pick the deployed model with a stated criterion (e.g. lowest CV RMSE) and save it to `artifacts/regression/`.
- [ ] Figures: predicted vs actual, residuals, feature importance. Report section: regression.

### Member 4 — Youssef Ahmed · Classification (classification 6%)
- [ ] Keep the 3 Milestone 1 baselines (Logistic Regression, Random Forest, HistGradientBoosting) and add tuned versions of each. Optional extras: XGBoost, an SVM with an RBF kernel (on a sample), or Gaussian Naive Bayes.
- [ ] Tuning with grouped `StratifiedGroupKFold` CV on train + val. Record the search space, the metric (ROC-AUC or F1), the best parameters and the training time.
- [ ] Choose a decision threshold on validation/CV, never on test. Try class weighting to improve recall.
- [ ] Metrics: accuracy, precision, recall, F1, confusion matrix, ROC-AUC, PR-AUC, CV results, final test results (scored once).
- [ ] Keep the `DepositType` ablation, using the final leakage decision from Member 2.
- [ ] Save the selected pipeline to `artifacts/classification/` and give Member 2 the LDA/PCA comparison model. Report section: classification.

### Member 5 — Ahmed Tamer · Clustering and protocol (clustering 5%, optimisation & comparison 5%)
- [ ] **First, by Mon 7 Dec:** define the shared results-log format in `src/evaluation/` (task, model, feature representation, params, CV metrics, test metrics, fit time) and the tuning helper in `src/tuning/`, so all comparison tables match.
- [ ] At least 3 algorithms, **each with baseline and optimised settings**: K-Means (full data), Agglomerative (justified sample, with a dendrogram) and DBSCAN or GMM.
- [ ] Systematic search: k from 2 to 10 for K-Means, Agglomerative and GMM (elbow, silhouette, Davies–Bouldin, BIC for GMM); eps / min_samples for DBSCAN (k-distance plot). **No labels are used** to choose parameters.
- [ ] 2-D PCA plot of the clusters, cluster profiles and a business interpretation of the final segments.
- [ ] Final comparison across the clustering algorithms. Merge everyone's PRs and run the full pipeline from a clean clone before submission. Report section: clustering.

## 3. Timeline

| Day | Goal |
|---|---|
| Sun 6 Dec | Plan agreed; Milestone 1 corrections merged |
| Mon 7 Dec | Leakage decisions fixed (M2 + M5); shared results-log and tuning helpers merged (M5); everyone's baselines run inside pipelines |
| Tue 8 Dec | Tuning running for all models; PCA analysis done; CLI skeleton calling real modules |
| Wed 9 Dec | Tuning finished; best configs saved; artifacts saved; `predict` works end to end; LDA comparison done |
| Thu 10 Dec | One final test-set evaluation per supervised task; all report sections handed to Member 2; app connected to the final results |
| Fri 11 Dec | Full run from a clean clone; README updated with the final commit SHA; ZIP **without** data or artifacts; submit |

## 4. Shared rules
- Use only the official splits from `python -m src.preprocessing.run`. Never re-split the data.
- Pass `groups=GroupId` to every CV object. Put preprocessing, PCA and LDA **inside** the pipeline.
- The test split is used once per supervised task, by its owner, on Thursday.
- Fixed seed 42. Every result goes in the shared results log, including training time.
- Work on your own branch, push from your own account, open a PR, and get one review.
- Before the discussion, everyone regenerates `artifacts/` locally and checks that the app loads them.
