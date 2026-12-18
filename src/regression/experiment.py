"""Fit, tune and verify ADR regressors on the approved development snapshot."""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.features.feature_sets import CONFIRMATION_V1
from src.preprocessing.development import SEED
from src.preprocessing.io import file_sha256, publish_run, read_development_csv
from src.preprocessing.pipelines import build_preprocessor, prepare_inference_frame
from src.regression import experiment_data
from src.regression.experiment_data import INPUT_COLUMNS, confirm_hash, load_frozen, load_reference
from src.regression.regression_baseline import TARGET, regression_metrics

SCHEMA = "regression-phase2-v1"
SELECTION = "Lowest unweighted mean held-fold RMSE. Exact ties use the first grid candidate."
THREAD_LIMITS = {"cv_jobs": 1, "forest_jobs": 2, "forest_native_threads": 1,
                 "native_threads": 2, "prediction_jobs": 1}
SCORERS = {
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}
FAMILIES = {
    "ridge": (
        Ridge, {"alpha": 1.0},
        {"alpha": [0.1, 1.0, 10.0, 100.0]},
    ),
    "random_forest": (
        RandomForestRegressor,
        {"n_estimators": 120, "max_depth": 12, "min_samples_leaf": 1,
         "random_state": SEED, "n_jobs": THREAD_LIMITS["forest_jobs"]},
        {"max_depth": [12, 24], "min_samples_leaf": [1, 4]},
    ),
    "hist_gradient_boosting": (
        HistGradientBoostingRegressor,
        {"max_iter": 100, "learning_rate": 0.1, "early_stopping": False, "random_state": SEED},
        {"max_iter": [100, 200], "learning_rate": [0.05, 0.1]},
    ),
}
PREPROCESSING = {"min_frequency": 0.005, "scale": True}


def pipeline(family: str, settings: dict) -> Pipeline:
    estimator, baseline, _ = FAMILIES[family]
    return Pipeline([
        ("preprocess", build_preprocessor("regression", version=CONFIRMATION_V1, **PREPROCESSING)),
        ("model", estimator(**(baseline | settings))),
    ])


def metrics(actual, prediction) -> dict:
    return regression_metrics(actual, prediction) | {"mse": mean_squared_error(actual, prediction)}


def predict(model: Pipeline, inputs) -> np.ndarray:
    # A fixed tree accumulation order makes forest predictions and CV ties repeatable.
    with joblib.parallel_config(backend="sequential"):
        return model.predict(inputs)


def cv_scores(model: Pipeline, inputs, actual) -> dict:
    values = metrics(actual, predict(model, inputs))
    return {scorer: values[metric] * (-1 if scorer.startswith("neg_") else 1)
            for metric, scorer in SCORERS.items()}


def search_family(frozen, family: str) -> dict:
    _, baseline, grid = FAMILIES[family]
    search = GridSearchCV(
        pipeline(family, {}), {f"model__{key}": values for key, values in grid.items()},
        scoring=cv_scores, cv=frozen.cv, refit=False, n_jobs=THREAD_LIMITS["cv_jobs"],
        error_score="raise", verbose=2,
    )
    start = time.perf_counter()
    search.fit(frozen.data.X.iloc[frozen.train], frozen.data.y[frozen.train])
    seconds = time.perf_counter() - start
    results = search.cv_results_
    candidates = []
    for index, params in enumerate(results["params"]):
        settings = {key.removeprefix("model__"): value for key, value in params.items()}
        folds = []
        for fold, held_rows in enumerate(frozen.snapshot.held_rows):
            scores = {
                metric: float(results[f"split{fold}_test_{scorer}"][index])
                * (-1 if scorer.startswith("neg_") else 1)
                for metric, scorer in SCORERS.items()
            }
            folds.append({"fold": fold + 1, "held_rows": held_rows, **scores})
        candidates.append({
            "id": index + 1,
            "parameters": baseline | settings,
            "is_baseline": all(baseline[key] == value for key, value in settings.items()),
            "rank_rmse": int(results["rank_test_neg_root_mean_squared_error"][index]),
            "folds": folds,
            "cv_mean": {metric: float(np.mean([row[metric] for row in folds])) for metric in SCORERS},
            "cv_std": {metric: float(np.std([row[metric] for row in folds])) for metric in SCORERS},
            "mean_fit_seconds": float(results["mean_fit_time"][index]),
            "std_fit_seconds": float(results["std_fit_time"][index]),
            "mean_score_seconds": float(results["mean_score_time"][index]),
        })
    selected = min(candidates, key=lambda row: row["cv_mean"]["rmse"])
    return {
        "search_space": grid,
        "selection_criterion": SELECTION,
        "search_seconds": seconds,
        "selected_id": selected["id"],
        "selected_parameters": selected["parameters"],
        "candidates": candidates,
    }


def fit_model(frozen, family: str, settings: dict, stage: Path) -> dict:
    model = pipeline(family, settings)
    data, train, validation = frozen.data, frozen.train, frozen.validation
    start = time.perf_counter()
    model.fit(data.X.iloc[train], data.y[train])
    seconds = time.perf_counter() - start
    predictions = predict(model, data.X.iloc[validation])
    artifact_file = stage / f"{family}.joblib"
    predictions_file = stage / f"{family}-validation.csv"
    joblib.dump(model, artifact_file, compress=3)
    data.origin.iloc[validation].assign(ADR=data.y[validation], prediction=predictions).to_csv(
        predictions_file, index=False,
    )
    return {
        "estimator": type(model["model"]).__name__,
        "parameters": model["model"].get_params(deep=False),
        "fit_seconds": seconds,
        "validation": metrics(data.y[validation], predictions),
        "artifact": {"file": artifact_file.name, "sha256": file_sha256(artifact_file)},
        "predictions": {"file": predictions_file.name, "sha256": file_sha256(predictions_file)},
    }


def run_metadata(frozen) -> dict:
    metadata = frozen.metadata()
    metadata["versions"].update(python=platform.python_version(), joblib=joblib.__version__)
    return metadata | {"schema_version": SCHEMA, "preprocessing": PREPROCESSING,
                       "parallelism": THREAD_LIMITS}


def write_json(path: Path, payload: dict):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_run(path: Path) -> dict:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("schema_version") != SCHEMA or manifest.get("scope") != "development-only"
            or manifest.get("features") != CONFIRMATION_V1
            or manifest.get("input_columns") != INPUT_COLUMNS
            or manifest.get("target") != TARGET
            or manifest.get("stage") not in {"baseline", "tuned"}):
        raise ValueError("Expected a versioned regression experiment manifest")
    return manifest


def checked_run(path: Path, frozen, stage: str) -> dict:
    manifest = read_run(path)
    if (manifest["stage"] != stage
            or any(manifest.get(key) != value for key, value in run_metadata(frozen).items())
            or set(manifest["models"]) != set(FAMILIES)):
        raise ValueError(f"{stage} run does not match the current frozen protocol and environment")
    return manifest


def load_pipeline(run_dir: Path, family: str) -> Pipeline:
    """Load a fitted pipeline from a trusted local regression experiment stage."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown model family {family!r}")
    manifest = read_run(run_dir)
    model = manifest["models"][family]
    path = run_dir / f"{family}.joblib"
    if model["artifact"]["file"] != path.name:
        raise ValueError(f"Unexpected artifact filename for {family}")
    confirm_hash(path, model["artifact"]["sha256"])
    return joblib.load(path)


def run_stage(frozen, run_dir: Path, stage: str):
    if stage == "tuned":
        baseline_dir = run_dir / "baseline"
        baseline = checked_run(baseline_dir, frozen, "baseline")
        for family, info in baseline["models"].items():
            if info["parameters"] != pipeline(family, {})["model"].get_params(deep=False):
                raise ValueError(f"Saved baseline settings differ for {family}")

    with publish_run(run_dir / stage) as output:
        result = run_metadata(frozen) | {"stage": stage, "models": {}}
        if stage == "tuned":
            result["baseline_manifest_sha256"] = file_sha256(baseline_dir / "manifest.json")
            result["searches"] = {}
        for family in FAMILIES:
            native_threads = THREAD_LIMITS["forest_native_threads" if family == "random_forest"
                                           else "native_threads"]
            with threadpool_limits(limits=native_threads):
                settings = {}
                if stage == "tuned":
                    print(f"Searching {family} on five frozen folds", flush=True)
                    search = search_family(frozen, family)
                    result["searches"][family] = search
                    settings = search["selected_parameters"]
                    print(f"Selected {settings} in {search['search_seconds']:.2f} s", flush=True)
                print(f"Fitting {family} ({stage}) on the frozen training partition", flush=True)
                fitted = fit_model(frozen, family, settings, output)
                result["models"][family] = fitted
                print(f"{family}: fit {fitted['fit_seconds']:.2f} s, "
                      f"development validation RMSE {fitted['validation']['rmse']:.4f}", flush=True)
        write_json(output / "manifest.json", result)
    print(f"Saved {stage} stage to {run_dir / stage}", flush=True)


def verify_model(path: Path, frozen, family: str, fitted: dict, settings: dict) -> np.ndarray:
    prediction_path = path / f"{family}-validation.csv"
    if fitted["predictions"]["file"] != prediction_path.name:
        raise ValueError(f"Unexpected prediction filename for {family}")
    confirm_hash(prediction_path, fitted["predictions"]["sha256"])
    saved = read_development_csv(prediction_path)
    data, val = frozen.data, frozen.validation
    pd.testing.assert_frame_equal(
        saved[list(data.origin)].reset_index(drop=True), data.origin.iloc[val].reset_index(drop=True),
    )
    np.testing.assert_allclose(saved[TARGET], data.y[val], atol=1e-12, rtol=0)
    prediction = saved["prediction"].to_numpy()
    recalculated = metrics(data.y[val], prediction)
    np.testing.assert_allclose(
        [fitted["validation"][key] for key in SCORERS], [recalculated[key] for key in SCORERS],
        atol=1e-10, rtol=1e-12,
    )

    model = load_pipeline(path, family)
    expected = pipeline(family, settings)["model"]
    if (list(model.feature_names_in_) != INPUT_COLUMNS
            or type(model["model"]) is not type(expected)
            or model["model"].get_params(deep=False) != expected.get_params(deep=False)
            or fitted["parameters"] != expected.get_params(deep=False)):
        raise ValueError(f"Saved pipeline schema or parameters differ for {family}")
    if family == "hist_gradient_boosting" and model["model"].n_iter_ != expected.max_iter:
        raise ValueError("Saved boosting model did not fit the configured iteration count")

    native_threads = THREAD_LIMITS["forest_native_threads" if family == "random_forest"
                                   else "native_threads"]
    with threadpool_limits(limits=native_threads):
        reloaded = predict(model, data.X.iloc[val])
        np.testing.assert_allclose(reloaded, prediction, atol=1e-10, rtol=1e-12)
        records = [
            {"LeadTime": 14, "ArrivalDateYear": 2017, "ArrivalDateMonth": "August",
             "ArrivalDateDayOfMonth": 1, "Meal": "BB", "MarketSegment": "Direct",
             "DistributionChannel": "Direct", "ReservedRoomType": "A", "Agent": None},
            {"LeadTime": 0, "ArrivalDateYear": 2017, "ArrivalDateMonth": "January",
             "ArrivalDateDayOfMonth": 2, "Meal": "SC", "MarketSegment": "Online TA",
             "DistributionChannel": "TA/TO", "ReservedRoomType": "D", "Agent": "9"},
        ]
        raw_batch = predict(model, prepare_inference_frame(records, "regression", version=CONFIRMATION_V1))
        raw_single = predict(model, prepare_inference_frame(records[0], "regression", version=CONFIRMATION_V1))
        if raw_batch.shape != (2,) or not np.isfinite(raw_batch).all():
            raise ValueError(f"Raw booking inference failed for {family}")
        np.testing.assert_allclose(raw_single, raw_batch[:1], atol=1e-10, rtol=1e-12)
    return prediction


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["preflight", "baseline", "tune", "verify"],
                        help="verify reloads trusted joblib artifacts and writes aggregate results")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--assignments", required=True, type=Path)
    parser.add_argument("--reference-review", required=True, type=Path)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args(argv)
    if args.command != "preflight" and args.run_dir is None:
        parser.error("--run-dir is required for baseline, tune and verify")
    if platform.python_version() != "3.14.7" or sklearn.__version__ != "1.9.1":
        parser.error("Use the verified Python 3.14.7 and scikit-learn 1.9.1 virtual environment")
    frozen = load_frozen(args.manifest, args.assignments, experiment_data.APPROVED)
    reference = load_reference(args.reference_review, frozen.snapshot)
    if args.command == "preflight":
        print(json.dumps(run_metadata(frozen) | {"verified_reference_run": experiment_data.REFERENCE_ID},
                         indent=2))
    elif args.command == "verify":
        from src.regression.experiment_report import verify_and_report

        verify_and_report(frozen, reference, args.run_dir)
    else:
        run_stage(frozen, args.run_dir, "baseline" if args.command == "baseline" else "tuned")


if __name__ == "__main__":
    main()
