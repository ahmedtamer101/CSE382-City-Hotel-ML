# CSE382 — City Hotel Booking Demand (H2)

End-to-end machine-learning project for **CSE382 — Introduction to Machine Learning**: regression of `ADR`, classification of `IsCanceled`, and unsupervised clustering of City Hotel bookings.

- **GitHub repository:** https://github.com/ahmedtamer101/CSE382-City-Hotel-ML
- **Current milestone:** Milestone 2 (model tuning and comparison, dimensionality reduction, CLI and Streamlit application).
- **Milestone 2 submitted commit SHA:** `919e65fcd4b4ee66eddc09bb8892fed47d378950`
- **Milestone 1 submitted commit SHA:** `f15ca0437714828306b57b4ef2d8f20e0f36354b`
- **Historical Milestone 2 planning record:** [`docs/milestone2_task_plan.md`](docs/milestone2_task_plan.md).
- **Milestone 1 progress report:** [`reports/milestone1_progress_report.md`](reports/milestone1_progress_report.md)

## Team

| # | Member | GitHub account | Milestone 1 responsibility | Milestone 2 closeout |
|---|---|---|---|---|
| 1 | Mohamed Basyouni | [`mohamedbasyouni16`](https://github.com/mohamedbasyouni16) | Data understanding and EDA | Review H2 preparation, features, grouping and leakage |
| 2 | Islam Amir | [`islamamir-1`](https://github.com/islamamir-1) | Preprocessing, feature design, split strategy, leakage audit | Review clustering evidence and integration |
| 3 | Youssef Soliman | [`youssefsoliman15`](https://github.com/youssefsoliman15) | ADR regression baseline | Review ADR tuning and evaluation |
| 4 | Youssef Ahmed | [`youssef-ahmed63`](https://github.com/youssef-ahmed63) | IsCanceled classification baseline | Review cancellation tuning and evaluation |
| 5 | Ahmed Tamer | [`ahmedtamer101`](https://github.com/ahmedtamer101) | Clustering baseline, repository setup and integration | Review PCA/LDA and integrate the CLI and Streamlit app |

## Dataset

City Hotel **H2.csv** only (79,330 bookings, 31 source variables, arrivals July 2015 – August 2017). H1 is not used.

- Download: https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv
- Authoritative variable definitions: António, Almeida & Nunes (2019), https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/

Place the file at **`data/H2.csv`**. Datasets, processed splits and fitted artifacts are git-ignored and should be excluded from course submission ZIPs. The preserved historical supervised holdout belongs to a separate evaluation procedure. Source labels from the specification are used unchanged as column names; engineered columns (e.g. `TotalNights`, `HasAgent`) are listed with their definitions in [`reports/preprocessing_contract.md`](reports/preprocessing_contract.md).

## Environment setup

Python 3.12 or newer (required by the pinned NumPy). Verified with Python 3.14.7.

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1      Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-application.txt
```

If PowerShell blocks activation: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

## Command-line interface

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B main.py --help

# Saved EDA tables, or a new structural EDA run
& $py -B main.py analyze
& $py -B main.py analyze --data data\H2.csv --out <new-directory>

# Development preprocessing from an attested manifest (--task regression or classification)
& $py -B main.py prepare --task classification --manifest <development.json> --output-dir <new-directory>

# Saved results (--task regression, classification, clustering; compare also accepts all)
& $py -B main.py compare --task all
& $py -B main.py evaluate --task regression
& $py -B main.py cluster --algorithm kmeans

# Score one booking with a verified fitted pipeline, and check the application setup
& $py -B main.py predict --task classification --booking <booking.json>
& $py -B main.py preflight
```

`compare`, `evaluate`, `cluster`, `predict` and `preflight` need the saved evidence and fitted pipelines, which are kept outside the repository. The [application guide](docs/application.md) lists the environment variables that point to them and the booking fields that `predict` expects.

Start the dashboard with `& $py -B -m streamlit run app.py`.

## Development workflow

The Milestone 2 SHA above is the integrated main commit that this README update follows; the Milestone 1 SHA identifies the earlier submission. The corrected development workflows use the approved confirmation-v1 feature contract and predictor-groups-v1 grouping. Reproduction uses attested task inputs. Earlier reports document the original experiments and their limitations.

Use the existing environment and run from the repository root. The corrected development workflow was verified with Python 3.14.7, scikit-learn 1.9.1, pandas 3.1.0, NumPy 2.5.4 and SciPy 1.18.1. Clustering pins are recorded in `constraints/clustering-milestone1.txt`.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m pytest -q -p no:cacheprovider
& $py -B -m src.preprocessing.run --help
& $py -B -m src.regression.regression_baseline --help
& $py -B -m src.classification.train_baseline --help
& $py -B -m src.clustering.experiment --help
```

Pass an attested task-specific `--manifest` and a new `--output-dir` to use corrected supervised entry points. Raw H2 EDA projects structural columns by default. Dedicated K-Means reads its retrospective fitting columns and the post-fit DepositType profile field. Use separate output directories and reference directories for clustering reproduction. See the [preprocessing contract](reports/preprocessing_contract.md) for scope, compatibility and exact CLI options. Use the [application guide](docs/application.md) for CLI evidence views, saved-pipeline inference and the Streamlit launch. Final supervised evidence requires separate publication approval for the intended audience and destination.

## Repository structure

```text
├── main.py                     # CLI entry point
├── app.py                      # Streamlit entry point
├── config.yaml                 # project paths, seed, logging
├── configs/preprocessing.yaml  # cleaning, split and encoding settings
├── constraints/                # pinned versions used for verification
├── data/                       # H2.csv + generated splits (git-ignored)
├── src/
│   ├── data/                   # loading, validation, EDA            (Member 1)
│   ├── preprocessing/          # cleaning, split, pipelines, run      (Member 2)
│   ├── features/               # engineered features, task contracts (Member 2)
│   ├── regression/             # ADR models                           (Member 3)
│   ├── classification/         # IsCanceled models, audit, inference  (Member 4)
│   ├── clustering/             # features, K-Means, evaluation, plots (Member 5)
│   ├── dimensionality_reduction/  # PCA and LDA comparison          (Member 5)
│   ├── application/            # CLI commands, inference, dashboard  (Member 5)
├── artifacts/                  # fitted pipelines (git-ignored, regenerated)
├── outputs/                    # result tables and figures
├── reports/                    # milestone report, per-task reports, leakage audit
├── docs/                       # application guide, task plan
├── notebooks/                  # optional exploration only (not the solution)
└── tests/                      # pytest suite
```

## Reports

| Report | Content |
|---|---|
| [`reports/milestone1_progress_report.md`](reports/milestone1_progress_report.md) | **Milestone 1 submission report** — completed work, results, preliminary leakage audit, contributions, plan |
| [`reports/eda.md`](reports/eda.md) | Data quality, distributions, outliers, cancellation patterns |
| [`reports/preprocessing_contract.md`](reports/preprocessing_contract.md) | Hand-off: files, column groups, rules for model owners |
| [`reports/leakage_audit.md`](reports/leakage_audit.md) | Prediction points and feature-by-feature leakage decisions |
| [`reports/regression.md`](reports/regression.md) | ADR baseline |
| [`reports/classification/`](reports/classification/) | Classification baseline, EDA summary, leakage ablation, figures |
| [`reports/clustering_milestone1.md`](reports/clustering_milestone1.md) | Clustering baseline (design, evaluation and baseline details in the other `clustering_*.md`) |

## Git workflow

1. Pull the target branch (`milestone2/integration` during Milestone 2), then create a short branch per task (`feature/regression-tuning`, `fix/...`).
2. Small, focused commits with imperative messages, **from your own GitHub account**.
3. Never commit datasets, environments, trained models or secrets.
4. Open a pull request into the target branch; at least one teammate reviews; tests must pass before merging.
