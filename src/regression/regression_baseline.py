"""Fit the existing Linear Regression baseline on explicit development data."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src.features.feature_sets import CONFIRMATION_V1
from src.preprocessing.development import CV_FOLDS, grouped_folds, load_development
from src.preprocessing.io import file_sha256, development_path, publish_run, read_development_csv
from src.preprocessing.pipelines import build_preprocessor

TARGET = "ADR"
EXCLUDED_MATRIX_COLUMNS = {"IsCanceled", "ReservationStatus", "ReservationStatusDate", "GroupId",
                           "Split", "SourceRow", "SourceSplit"}


def regression_metrics(actual, predictions):
    return {"mae": mean_absolute_error(actual, predictions),
            "rmse": mean_squared_error(actual, predictions) ** 0.5,
            "r2": r2_score(actual, predictions)}


def fit_transformed(train: pd.DataFrame, validation: pd.DataFrame):
    """Preserve the original fit on named, already transformed matrices."""
    for label, part in (("train", train), ("validation", validation)):
        if (not part.columns.is_unique or TARGET not in part or len(part) < 2
                or part.shape[1] < 2):
            raise ValueError(f"{label} needs unique features, ADR and at least two rows")
        if EXCLUDED_MATRIX_COLUMNS.intersection(part.columns):
            raise ValueError(f"{label} matrices must exclude booking outcomes and split metadata")
        if not np.isfinite(part.apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)).all():
            raise ValueError(f"{label} features and ADR must be finite")
    columns = train.columns.drop(TARGET)
    missing = columns.difference(validation.columns).tolist()
    extra = validation.columns.difference(train.columns).tolist()
    if missing or extra:
        raise ValueError(f"Validation feature mismatch; missing={missing}, extra={extra}")
    model = LinearRegression().fit(train[columns], train[TARGET])
    return model.predict(validation[columns])


def _fit_corrected(data, train, validation):
    model = Pipeline([
        ("preprocess", build_preprocessor("regression", version=CONFIRMATION_V1)),
        ("model", LinearRegression()),
    ])
    start = time.perf_counter()
    model.fit(data.X.iloc[train], data.y[train])
    seconds = time.perf_counter() - start
    return model, model.predict(data.X.iloc[validation]), seconds


def run_corrected(manifest, output_dir, cv_folds=CV_FOLDS):
    with publish_run(output_dir) as stage:
        data = load_development(manifest, "regression")
        train, validation = data.split("regression")
        folds = grouped_folds("regression", data.y[train], data.groups[train], folds=cv_folds) if cv_folds else []
        model, predictions, seconds = _fit_corrected(data, train, validation)
        metrics = regression_metrics(data.y[validation], predictions)
        rows = []
        for i, (a, b) in enumerate(folds, start=1):
            _, predicted, fit_seconds = _fit_corrected(data, train[a], train[b])
            rows.append({"fold": i, "fit_seconds": fit_seconds, **regression_metrics(data.y[train[b]], predicted)})
        if rows:
            pd.DataFrame(rows).to_csv(stage / "cv_metrics.csv", index=False)
        data.assignments(train, validation, folds).to_csv(stage / "assignments.csv", index=False)
        data.origin.iloc[validation].assign(ADR=data.y[validation], prediction=predictions).to_csv(
            stage / "validation_predictions.csv", index=False,
        )
        joblib.dump(model, stage / "linear_regression.joblib", compress=3)
        (stage / "manifest.json").write_text(
            json.dumps(data.metadata() | {"model": "LinearRegression", "cv_folds": cv_folds,
                                           "fit_seconds": seconds, "validation": metrics}, indent=2,
                       allow_nan=False), encoding="utf-8",
        )
    return metrics


def run_transformed(train_path, validation_path, output_dir=None):
    train_path, validation_path = map(development_path, (train_path, validation_path))
    if train_path == validation_path:
        raise ValueError("Train and validation must be different files")
    train = read_development_csv(train_path)
    validation = read_development_csv(validation_path)
    predictions = fit_transformed(train, validation)
    metrics = regression_metrics(validation[TARGET], predictions)
    if output_dir is not None:
        with publish_run(output_dir) as stage:
            pd.DataFrame({"SourceRow": np.arange(len(validation)), TARGET: validation[TARGET],
                          "prediction": predictions}).to_csv(stage / "validation_predictions.csv", index=False)
            (stage / "manifest.json").write_text(
                json.dumps({"scope": "historical-development", "validation": metrics,
                            "train_sha256": file_sha256(train_path),
                            "validation_sha256": file_sha256(validation_path),
                            "input_columns": train.columns.drop(TARGET).tolist()}, indent=2),
                encoding="utf-8",
            )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="Provisional confirmation-v1 development manifest")
    parser.add_argument("--train", type=Path, help="Historical transformed training CSV")
    parser.add_argument("--validation", type=Path, help="Historical transformed validation CSV")
    parser.add_argument("--cv-folds", type=int, default=CV_FOLDS)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.manifest and args.output_dir and not (args.train or args.validation):
        metrics = run_corrected(args.manifest, args.output_dir, args.cv_folds)
    elif args.train and args.validation and not args.manifest:
        metrics = run_transformed(args.train, args.validation, args.output_dir)
    else:
        parser.error("Provide --manifest and --output-dir, or both --train and --validation")
    print(f"MAE: {metrics['mae']}\nRMSE: {metrics['rmse']}\nR²: {metrics['r2']}")


if __name__ == "__main__":
    main()
