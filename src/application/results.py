"""Read published aggregate results for the dashboard and CLI."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
SUPERVISED_TASKS = ("regression", "classification")
TASKS = (*SUPERVISED_TASKS, "clustering")
HOLDOUT_STATUS = "Final supervised holdout results verified."
HOLDOUT_UNAVAILABLE = "Verified final supervised holdout results are unavailable."
FINAL_RUN = "phase7-final-holdout-v1"
REPRESENTATION_RUN = "phase5-dimensionality-reduction-20261213-204111-bd54b747"
DEFAULT_REPRESENTATION_MANIFEST = (
    f"CSE382-Phase5-Dimensionality-Reduction/runs/{REPRESENTATION_RUN}/application-manifest.json"
)

# These published indexes anchor the closeout files and permitted aggregate contents.
# Configuration changes their location while preserving the exact verified run.
PUBLICATIONS = {
    "regression": (
        "CSE382_REGRESSION_RESULTS", "CSE382-Phase2-Regression/evidence/20261213-184120-bba5c427",
        "SHA256SUMS.txt", "63de61735c52ce4d75ad46b7491de4010fbd69de42fd93d5940e987845d9f373",
    ),
    "classification": (
        "CSE382_CLASSIFICATION_RESULTS",
        "CSE382-Phase3-Classification/runs/phase3-classification-20261213-172424-b5675e40",
        "verification.json", "f262bdd3db8a09d543c7a914d828c272946351c45e35094087b8f7ae9b896eb4",
    ),
    "clustering": (
        "CSE382_CLUSTERING_RESULTS",
        "CSE382-Phase4-Clustering/runs/phase4-clustering-20261213-200512-fcb95643",
        "manifest.json", "107b35f3d7cb9791b9311ab68a4499b69564dbd35c7e25d0ff9fd7666f560f9b",
    ),
    "reduction": (
        "CSE382_REPRESENTATION_MANIFEST", DEFAULT_REPRESENTATION_MANIFEST,
        "verification.json", "3c67ff31dcf6e29622fe57c30e25bf203167c0474a0ee6e3690a0fe1fd34e113",
    ),
    "final": (
        "CSE382_FINAL_HOLDOUT_RESULTS", "CSE382-Phase7-Final-Evaluation/aggregate-final-holdout",
        "verification.json", "0d71689491f42389e987969ec44d09129a482f045b1813514611ab4ae2e60422",
    ),
}

FINAL_METRICS = {
    "regression": {"rmse": "RMSE", "mae": "MAE", "mse": "MSE", "r2": "R²",
                   "mean_residual_actual_minus_predicted": "Mean residual",
                   "median_residual_actual_minus_predicted": "Median residual",
                   "residual_population_sd": "Residual SD"},
    "classification": {"roc_auc": "ROC-AUC", "average_precision": "Average precision",
                       "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1",
                       "tn": "TN", "fp": "FP", "fn": "FN", "tp": "TP"},
}

SUPERVISED_FILES = {
    "regression": {
        "cv": "grouped-cv-comparison.csv", "validation": "validation-comparison.csv",
        "search": "search-candidates.csv", "timing": "durations.csv",
        "figures": ("actual-vs-predicted.png", "residuals.png"),
    },
    "classification": {
        "cv": "grouped_cv_comparison.csv", "validation": "validation_comparison.csv",
        "search": "search_candidates.csv", "timing": "durations.csv",
        "figures": ("confusion_matrices.png", "roc_curves.png", "precision_recall_curves.png"),
    },
}

STRUCTURAL_TABLES = {
    "column_profile.csv": "Source field types and cardinality",
    "quality_checks.csv": "Booking quality checks",
    "text_missing.csv": "Text-based missing values",
    "iqr_screening.csv": "Numerical outlier screening",
    "pearson_correlations.csv": "Structural Pearson correlations",
}
STRUCTURAL_FIGURES = ("numerical_distributions.png", "categorical_distributions.png",
                      "correlation_heatmap.png")
HISTORICAL_EDA = ("ArrivalDateMonth", "CustomerType", "DepositType", "MarketSegment")


class ApplicationError(ValueError):
    """A configuration, evidence or booking error suitable for the UI."""


# Existing workspace settings remain readable; new settings take precedence.
LEGACY_SETTINGS = {
    "CSE382_BASELINE_REVIEW": "CSE382_PHASE1D_REVIEW",
    "CSE382_REGRESSION_RESULTS": "CSE382_PHASE2_RESULTS",
    "CSE382_CLASSIFICATION_RESULTS": "CSE382_PHASE3_RESULTS",
    "CSE382_CLUSTERING_RESULTS": "CSE382_PHASE4_RESULTS",
    "CSE382_REPRESENTATION_MANIFEST": "CSE382_PHASE5_MANIFEST",
    "CSE382_FINAL_HOLDOUT_RESULTS": "CSE382_PHASE7_RESULTS",
}


def configured_value(variable):
    legacy = LEGACY_SETTINGS.get(variable)
    return os.environ.get(variable) or (os.environ.get(legacy) if legacy else None)


def configured_path(variable, default):
    return Path(configured_value(variable) or default).expanduser()


def read_bytes(path, setting, digest=None):
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ApplicationError(f"Cannot read {path}. Check the file and {setting}.") from exc
    if digest and sha256(data).hexdigest() != digest:
        raise ApplicationError(f"SHA-256 mismatch for {path}. Restore the verified file or correct {setting}.")
    return data


def load_csv(data):
    """Parse an aggregate CSV for both presentation layers."""
    try:
        return pd.read_csv(BytesIO(data))
    except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ApplicationError("The aggregate CSV is invalid. Restore the published result file.") from exc


def load_json(data):
    try:
        result = json.loads(data)
        if isinstance(result, dict):
            return result
    except (ValueError, UnicodeError) as exc:
        raise ApplicationError("Invalid JSON. Restore the verified project file.") from exc
    raise ApplicationError("Expected a JSON object. Restore the verified project file.")


@dataclass(frozen=True)
class Publication:
    directory: Path
    setting: str
    files: dict
    metadata: dict
    application_manifest: str | None

    def read(self, name):
        if name not in self.files:
            raise ApplicationError(f"{name} is outside the verified aggregate index for {self.setting}.")
        return read_bytes(self.directory / name, self.setting, self.files[name])

    def table(self, name):
        table = load_csv(self.read(name))
        if name == "computational-cost.csv":
            table = table.rename(columns={
                "phase5_fit_and_evaluation_wall_seconds": "comparison_fit_and_evaluation_wall_seconds",
            })
        return table

    def json(self, name):
        return load_json(self.read(name))

    def figures(self, prefix=""):
        return [name for name in self.files if name.startswith(prefix) and name.endswith(".png")]


def publication(task):
    variable, relative, index, digest = PUBLICATIONS[task]
    path = configured_path(variable, ROOT.parent / relative).resolve()
    directory = path.parent if task == "reduction" else path
    data = read_bytes(directory / index, variable, digest)
    if task == "regression":
        files = {name: checksum for checksum, name in
                 (line.split(maxsplit=1) for line in data.decode("utf-8-sig").splitlines())}
        metadata = load_json(read_bytes(directory / "verification.json", variable, files["verification.json"]))
    else:
        metadata = load_json(data)
        files = metadata["aggregate_files" if task == "clustering" else "aggregate_sha256"]
    return Publication(directory, variable, files, metadata, path.name if task == "reduction" else None)


def final_publication():
    variable = PUBLICATIONS["final"][0]
    if not configured_value(variable):
        return None
    try:
        result = publication("final")
    except ApplicationError:
        raise ApplicationError(f"Final holdout verification failed. Check {variable}.") from None
    if result.metadata.get("run_id") != FINAL_RUN or result.metadata.get("status") != "verified":
        raise ApplicationError(f"Expected the verified final holdout aggregate release. Check {variable}.")
    return result


def final_comparison(task, evidence):
    table = evidence.table(f"{task}-comparison.csv")
    primary, label = next(iter(FINAL_METRICS[task].items()))
    names = {"configuration": "Configuration", "representation": "Representation",
             "selected_for_application": "Selected by grouped CV"}
    partition = names | {
        f"development_grouped_cv_{primary}_mean": f"Grouped CV {label} mean",
        f"development_grouped_cv_{primary}_std": f"Grouped CV {label} SD",
        f"development_validation_{primary}": f"Development validation {label}",
        f"final_holdout_{primary}": f"Final holdout {label}",
    }
    holdout = names | {"final_holdout_rows": "Bookings"} | {
        f"final_holdout_{metric}": title for metric, title in FINAL_METRICS[task].items()
    }
    return table[list(partition)].rename(columns=partition), table[list(holdout)].rename(columns=holdout)


def representation_manifest():
    evidence = publication("reduction")
    manifest = evidence.json(evidence.application_manifest)
    if manifest.get("schema") != "cse382-phase5-v1" or manifest.get("run_id") != REPRESENTATION_RUN:
        raise ApplicationError("Unsupported verified application manifest. Check CSE382_REPRESENTATION_MANIFEST.")
    return manifest


def supervised_search(task, evidence):
    """Normalize the two search records to one presentation schema."""
    if task == "regression":
        searches = evidence.json("tuned-manifest.json")["searches"]
        fields = ("search_space", "selection_criterion", "selected_id", "selected_parameters", "search_seconds")
    else:
        searches = evidence.json("search_results.json")
        fields = ("grid", "selection", "selected_candidate", "selected_parameters", "seconds")
    labels = ("Search space", "Selection criterion", "Selected candidate", "Selected parameters", "Search seconds")
    return {family: {label: search[key] for label, key in zip(labels, fields, strict=True)}
            for family, search in searches.items()}


def structural_read(name):
    if name not in (*STRUCTURAL_TABLES, *STRUCTURAL_FIGURES):
        raise ApplicationError(f"Unrecognized structural result {name}.")
    setting = "CSE382_STRUCTURAL_EDA"
    default = ROOT.parent / "CSE382-Phase1C-Corrections/verification/h2-structural-eda"
    directory = configured_path(setting, default)
    manifest = load_json(read_bytes(
        directory / "manifest.json", setting,
        "90c19f4e86a2973232c11a57a4a0ecffaf1cf13e193051e764b5dd6ecfe293dd",
    ))
    if manifest["scope"] != "structural-only":
        raise ApplicationError("Expected the verified structural-only EDA directory.")
    return read_bytes(directory / name, setting)


def historical_eda(name):
    if name not in ("quality_checks.csv", *(f"cancel_by_{field}.csv" for field in HISTORICAL_EDA)):
        raise ApplicationError(f"Unrecognized historical EDA result {name}.")
    return load_csv(read_bytes(OUTPUTS / "eda" / name, "the repository's saved historical EDA"))


def corrected_baselines():
    variable = "CSE382_BASELINE_REVIEW"
    default = (ROOT.parent / "CSE382-Phase1D-Baseline-Validation/evidence/final-closeout"
               / "corrected-run-review.json")
    return load_json(read_bytes(
        configured_path(variable, default), variable,
        "ec7844972bf0dcf120b8edeeef792784e9b2001d4a1c52a7150c910285acff22",
    ))["tasks"]


def baseline_metrics():
    tasks = corrected_baselines()
    validation = {"linear_regression": tasks["regression"]["validation"],
                  **tasks["classification"]["validation"]}
    return pd.DataFrame.from_dict(validation, orient="index").rename_axis("family").reset_index()
