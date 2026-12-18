"""Fit the existing cancellation baselines on attested development inputs."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone

from src.features.feature_sets import CONFIRMATION_V1
from src.preprocessing.development import CV_FOLDS, grouped_folds, load_development
from src.preprocessing.io import publish_run
from .evaluate import compute_metrics, plot_confusion_matrices, plot_roc_curves
from .models import get_baseline_models
from .predict import THRESHOLD, cancellation_decisions, positive_probability
from .preprocessing import build_pipeline


def _evaluate(pipe, X, y, train, validation):
    start = time.perf_counter()
    pipe.fit(X.iloc[train], y[train])
    fit_seconds = time.perf_counter() - start
    probability = positive_probability(pipe, X.iloc[validation])
    predictions = cancellation_decisions(probability)
    return {"metrics": compute_metrics(y[validation], predictions, probability),
            "y_pred": predictions, "y_proba": probability, "fit_seconds": fit_seconds}


def run_baselines(manifest: Path, output_dir: Path, *, cv_folds=CV_FOLDS, jobs=2):
    with publish_run(output_dir) as stage:
        data = load_development(manifest, "classification")
        train, validation = data.split("classification")
        folds = grouped_folds("classification", data.y[train], data.groups[train],
                              folds=cv_folds) if cv_folds else []
        data.assignments(train, validation, folds).to_csv(stage / "assignments.csv", index=False)

        results, validation_rows, cv_rows = {}, [], []
        (stage / "artifacts").mkdir()
        (stage / "figures").mkdir()
        for name, model in get_baseline_models(jobs).items():
            pipe = build_pipeline(model, version=CONFIRMATION_V1)
            result = _evaluate(pipe, data.X, data.y, train, validation)
            results[name] = result
            validation_rows.append({"model": name, "fit_seconds": result["fit_seconds"], **result["metrics"]})
            data.origin.iloc[validation].assign(
                IsCanceled=data.y[validation], cancel_probability=result["y_proba"],
                predicted_canceled=result["y_pred"],
            ).to_csv(stage / f"validation_predictions_{name}.csv", index=False)
            for fold, (a, b) in enumerate(folds, start=1):
                score = _evaluate(clone(pipe), data.X, data.y, train[a], train[b])
                cv_rows.append({"model": name, "fold": fold, "fit_seconds": score["fit_seconds"],
                                **score["metrics"]})
            joblib.dump(pipe, stage / "artifacts" / f"{name}.joblib", compress=3)
        pd.DataFrame(validation_rows).to_csv(stage / "validation_metrics.csv", index=False)
        if cv_rows:
            cv = pd.DataFrame(cv_rows)
            cv.to_csv(stage / "cv_metrics.csv", index=False)
            cv.groupby("model")[["accuracy", "f1", "roc_auc", "average_precision"]].agg(
                ["mean", lambda values: values.std(ddof=0)],
            ).rename(columns={"<lambda_0>": "std"}).to_csv(stage / "cv_summary.csv")
        plot_confusion_matrices(results, data.y[validation], stage / "figures" / "confusion_matrices.png")
        plot_roc_curves(results, data.y[validation], stage / "figures" / "roc_curves.png")
        metadata = data.metadata() | {"job_limit": jobs, "cv_folds": cv_folds, "threshold": THRESHOLD,
                                      "threshold_rule": "greater than or equal",
                                      "validation": validation_rows}
        (stage / "manifest.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    return validation_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cv-folds", type=int, default=CV_FOLDS, help="0 disables CV")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    rows = run_baselines(args.manifest, args.output_dir, cv_folds=args.cv_folds, jobs=args.jobs)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
