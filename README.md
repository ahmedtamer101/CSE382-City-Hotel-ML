# CSE382 — City Hotel Booking Demand (H2)

End-to-end project for **CSE382 — Introduction to Machine Learning** on City Hotel bookings (**H2.csv**: 79,330 bookings, 31 source variables, July 2015 – August 2017). It covers three tasks: `ADR` regression, `IsCanceled` classification and retrospective booking clustering, plus a PCA/LDA comparison and an application (CLI and Streamlit dashboard).

- **GitHub repository:** https://github.com/ahmedtamer101/CSE382-City-Hotel-ML
- **Milestone 2 submitted commit SHA:** `919e65fcd4b4ee66eddc09bb8892fed47d378950`
- **Milestone 1 submitted commit SHA:** `f15ca0437714828306b57b4ef2d8f20e0f36354b`

## Team

| Member | Responsibility | GitHub |
|---|---|---|
| Mohamed Basyouni | Data preparation | [`mohamedbasyouni16`](https://github.com/mohamedbasyouni16) |
| Youssef Soliman | ADR regression | [`youssefsoliman15`](https://github.com/youssefsoliman15) |
| Youssef Ahmed | Cancellation classification | [`youssef-ahmed63`](https://github.com/youssef-ahmed63) |
| Islam Amir | Clustering | [`islamamir-1`](https://github.com/islamamir-1) |
| Ahmed Tamer | PCA/LDA, application, integration | [`ahmedtamer101`](https://github.com/ahmedtamer101) |

## Environment setup

Use **Python 3.14.7**. The saved artifacts only load with their recorded package versions (including scikit-learn 1.9.1). Run all commands from the repository root (PowerShell shown).

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-application.txt
```

For EDA and data work, download [H2.csv](https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv) to `data/H2.csv` (git-ignored). Variable definitions: [António et al. (2019)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/).

## Run commands

```powershell
python -B main.py --help

python -B main.py analyze                                     # saved EDA
python -B main.py analyze --data data\H2.csv --out <new-dir>  # new structural EDA
# prepare needs an external dev.json manifest (not in the repo) and prints nothing on success
python -B main.py prepare --task classification --manifest <dev.json> --output-dir <new-dir>
python -B main.py compare --task all                          # regression | classification | clustering | all
python -B main.py evaluate --task regression                  # regression | classification | clustering
python -B main.py cluster --algorithm kmeans                  # kmeans | agglomerative | gmm
python -B main.py tune --task classification                  # saved search results; no refitting
python -B main.py predict --task regression --booking booking.json   # or classification
python -B main.py preflight                                   # checks evidence, artifacts, inference

python -B -m streamlit run app.py                             # dashboard
python -B -m pytest -q -p no:cacheprovider                    # tests
```

`booking.json` for `predict` holds one booking. `Agent` (a numeric ID) is optional.

```json
{"LeadTime": 14, "ArrivalDateYear": 2017, "ArrivalDateMonth": "August", "ArrivalDateDayOfMonth": 1,
 "Meal": "BB", "MarketSegment": "Direct", "DistributionChannel": "Direct", "ReservedRoomType": "A"}
```

## Saved evidence and fitted artifacts

The verified evidence folders and fitted pipelines are **not in the repository or the submission ZIP**; they are kept outside it. Read-only copies of the aggregate results are in [`reports/milestone2/results/`](reports/milestone2/results/). The saved-result views, `predict`, `preflight` and the dashboard's result and prediction pages need them. By default they are looked up beside the repository folder, and fitted pipeline paths come from the representation manifest. To point elsewhere, set the variables below. The application verifies published SHA-256 values. See the [application guide](docs/application.md).

| Variable | Points to |
|---|---|
| `CSE382_STRUCTURAL_EDA` | structural EDA directory |
| `CSE382_BASELINE_REVIEW` | `corrected-run-review.json` |
| `CSE382_REGRESSION_RESULTS` | regression aggregate directory |
| `CSE382_CLASSIFICATION_RESULTS` | classification aggregate directory |
| `CSE382_CLUSTERING_RESULTS` | clustering aggregate directory |
| `CSE382_REPRESENTATION_MANIFEST` | PCA/LDA `application-manifest.json` |
| `CSE382_FINAL_HOLDOUT_RESULTS` | approved `aggregate-final-holdout` directory |
| `CSE382_REGRESSION_ARTIFACT` | tuned regression `hist_gradient_boosting.joblib` |
| `CSE382_CLASSIFICATION_ARTIFACT` | tuned classification `hist_gradient_boosting.joblib` |

Final holdout results appear **only when `CSE382_FINAL_HOLDOUT_RESULTS` is set**; otherwise only development evidence is shown.

## Regenerating experiments

Run each as `python -B -m <module> <stage>`; `--help` lists the options.

| Module | Stages | Needs |
|---|---|---|
| `src.regression.experiment` | preflight, baseline, tune, verify | `--manifest`, `--assignments`, `--reference-review`; `--run-dir` after preflight |
| `src.classification.experiment` | preflight, baseline, tune, verify | `--manifest`, `--assignments`; also `--run-dir`, `--reference-dir`, `--reference-review`, `--aggregate-dir` depending on stage |
| `src.clustering.comparison` | preflight, init, baseline, optimize, verify | hash-checked `data/H2.csv`; `--run-id` after preflight |
| `src.dimensionality_reduction.comparison` | preflight, references, compare, verify | frozen development data and references under `%LOCALAPPDATA%`; `--run-id` and an existing run directory after preflight |

The supervised and PCA/LDA experiments need the **hash-pinned development data**, which is also outside the repository. Use Python 3.14.7 and scikit-learn 1.9.1 for anything involving the saved artifacts. Newly generated binaries need independent verification and an updated publication record before the application will use them.

### Final holdout record

`src/evaluation/` holds the code used for the final holdout run: `holdout_isolation.py` and `quarantine.py` removed development rows whose predictors also appear in the holdout, and `final_holdout.py` (with `final_protocol.py` and `final_evidence.py`) scored it. Its settings are in `configs/final-evaluation-v1.json`. The only change since the run is two renamed imports.

The scoring command is locked to the original branch, source files and local results, so it will not re-run from this repository.

The historical train/validation/test split, whose test part is the final holdout, needs **scikit-learn 1.7.2**. Version 1.9.1 produces different split sizes.

## Repository structure

```text
├── main.py, app.py                # CLI and Streamlit entry points
├── config.yaml, configs/          # project and preprocessing settings
├── constraints/                   # pinned versions used for verification
├── src/
│   ├── data/                      # EDA
│   ├── preprocessing/             # cleaning, grouped splits, pipelines
│   ├── features/                  # engineered features and task feature sets
│   ├── regression/                # ADR models
│   ├── classification/            # cancellation models and leakage audit
│   ├── clustering/                # clustering comparison and evaluation
│   ├── dimensionality_reduction/  # PCA/LDA comparison
│   └── application/               # CLI commands, inference, dashboard
├── tests/                         # pytest suite
├── docs/                          # application guide
├── reports/                       # written reports
├── outputs/                       # committed EDA and baseline tables and figures
├── notebooks/                     # exploration only
└── data/, artifacts/              # local data and fitted files (git-ignored)
```

## Reports

The final project report is **`reports/final_report.pdf`**.

In [`reports/`](reports/):

- [`milestone1_progress_report.md`](reports/milestone1_progress_report.md), [`eda.md`](reports/eda.md), [`preprocessing_contract.md`](reports/preprocessing_contract.md), [`leakage_audit.md`](reports/leakage_audit.md), [`regression.md`](reports/regression.md)
- [`clustering_milestone1.md`](reports/clustering_milestone1.md), [`clustering_design.md`](reports/clustering_design.md), [`clustering_baseline.md`](reports/clustering_baseline.md), [`clustering_evaluation.md`](reports/clustering_evaluation.md)
- [`classification/`](reports/classification/): baseline metrics, EDA summary, leakage audit and ablation, figures

In [`reports/milestone2/`](reports/milestone2/):

- [`data_preparation.md`](reports/milestone2/data_preparation.md), [`booking_clustering.md`](reports/milestone2/booking_clustering.md)

## Git workflow

Create a short branch per change and open a pull request. The Milestone 2 task pull requests went into `milestone2/integration`; the final integration and documentation pull requests went into `main`. Nobody pushes to `main` directly. Never commit datasets, environments, trained models or secrets.
