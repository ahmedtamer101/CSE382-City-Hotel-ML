"""Resolve the approved data and verified original-feature regression and classification pipelines."""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np

from src.classification import experiment as classification_experiment
from src.classification import experiment_data as classification_data
from src.preprocessing.io import development_path, file_sha256
from src.regression import experiment as regression_experiment
from src.regression import experiment_data as regression_data

from .models import HGB, LOGISTIC, check_pipeline, preprocessed_width, raw_probe

REPO = Path(__file__).resolve().parents[2]
ISOLATION = "isolation-20261213-052542-eccf35e7"
REGRESSION_ID = "phase2-regression-20261213-184120-bba5c427"
CLASSIFICATION_ID = "phase3-classification-20261213-172424-b5675e40"
REGRESSION_VERIFY = "22e6baa635a97f61537146d0bd2cfdf322a202ba9683da0f4bfbf61f6b22a40d"
CLASSIFICATION_VERIFY = "f262bdd3db8a09d543c7a914d828c272946351c45e35094087b8f7ae9b896eb4"
REGRESSION_FILES = {"train": "91272576cc7cd4db867583294a736f82a88c19e7ce70fe2869c5d4e7af9d59aa",
                    "val": "a8ee704c851629f1a691ac5ac3d126f29b0249d6b867c0310fb790b988eb0ed4"}


def local_root():
    return Path(os.environ["LOCALAPPDATA"])


def frozen_inputs():
    isolation = local_root() / "CSE382-Phase1D" / ISOLATION
    reg = isolation / "regression-development"
    clf = isolation / "classification-development"
    for split, digest in REGRESSION_FILES.items():
        regression_data.confirm_hash(development_path(reg / f"{split}.csv"), digest)
    return {"regression": regression_data.load_frozen(reg / "dev.json", reg / "assignments.csv", regression_data.APPROVED),
            "classification": classification_data.load_frozen(clf / "dev.json", clf / "assignments.csv")}


def checked_json(path, digest):
    regression_data.confirm_hash(path, digest)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_record(path):
    return {"path": str(path.resolve()), "sha256": file_sha256(path)}


def trusted_pipeline(record):
    path = Path(record["path"])
    regression_data.confirm_hash(path, record["sha256"])
    return joblib.load(path)


def reference_entry(task, frozen, folder, family, entry, folds, cv_timing, *, score_development):
    artifact = folder / f"{family}.joblib"
    predictions = folder / f"{family}-validation.csv"
    for name, path in (("artifact", artifact), ("predictions", predictions)):
        if entry[name]["file"] != path.name:
            raise ValueError(f"Unexpected {name} filename for {family}")
        regression_data.confirm_hash(path, entry[name]["sha256"])
    record = {"path": str(artifact.resolve()), "sha256": entry["artifact"]["sha256"]}
    model = trusted_pipeline(record)
    parameters = entry["parameters"]
    check_pipeline(model, task, "original", parameters, frozen.data.X.columns.tolist(), family=family)
    probe = raw_probe(model, task)
    width = preprocessed_width(model, task)
    if "transformed_width" in entry and entry["transformed_width"] != width:
        raise ValueError(f"Saved original width differs for {family}")
    classification_experiment.check_seconds(entry["fit_seconds"])
    if score_development:
        if task == "regression":
            regression_experiment.verify_model(folder, frozen, family, entry, parameters)
        else:
            observed, saved = classification_experiment.saved_validation(frozen, predictions)
            np.testing.assert_allclose(list(observed.values()),
                                       [entry["validation"][key] for key in observed], atol=1e-12, rtol=0)
            classification_experiment.check_reload(model, frozen.data.X.iloc[frozen.validation], saved)

    return {"family": family, "parameters": parameters, "pipeline": record,
            "reference_predictions": {"path": str(predictions.resolve()), "sha256": entry["predictions"]["sha256"]},
            "folds": [{"fold": row["fold"], "held_rows": row["held_rows"],
                       "metrics": {key: row[key] for key in entry["validation"]},
                       "fit_seconds": row.get("fit_seconds")} for row in folds],
            "outer": {"metrics": entry["validation"], "fit_seconds": entry["fit_seconds"],
                      "fit_rows": len(frozen.train), "original_features": width, "model_features": width},
            "raw_probe": probe, "historical_cv_timing": cv_timing}


def regression_reference(frozen, *, score_development):
    root = local_root() / "CSE382-Phase1D" / ISOLATION / REGRESSION_ID
    verified_path = root / "aggregate" / "verification.json"
    verified = checked_json(verified_path, REGRESSION_VERIFY)
    stage = root / "tuned"
    stage_path = stage / "manifest.json"
    checked_json(stage_path, verified["tuned_manifest_sha256"])
    manifest = regression_experiment.checked_run(stage, frozen, "tuned")
    if verified["validation_alignment_metrics_and_trusted_reload"] != "passed":
        raise ValueError("Regression verification must have passed")
    search = manifest["searches"][HGB]
    selected = next(row for row in search["candidates"] if row["id"] == search["selected_id"])
    entry = manifest["models"][HGB]
    expected = regression_experiment.pipeline(HGB, selected["parameters"])["model"].get_params(deep=False)
    folds = selected["folds"]
    if (selected["parameters"] != search["selected_parameters"] or entry["parameters"] != expected
            or [(row["fold"], row["held_rows"]) for row in folds]
            != list(enumerate(frozen.snapshot.held_rows, 1))):
        raise ValueError("Regression original settings or frozen held folds differ")
    np.testing.assert_allclose(np.mean([row["rmse"] for row in folds]), selected["cv_mean"]["rmse"])
    timing = {key: selected[key] for key in ("mean_fit_seconds", "std_fit_seconds", "mean_score_seconds")}
    return reference_entry("regression", frozen, stage, HGB, entry, folds, timing,
                           score_development=score_development) | {
        "source_run": REGRESSION_ID, "verification": file_record(verified_path),
        "stage_manifest": file_record(stage_path)}


def classification_references(frozen, *, score_development):
    root = local_root() / "CSE382-Phase3" / CLASSIFICATION_ID
    evidence = REPO.parent / "CSE382-Phase3-Classification" / "runs" / CLASSIFICATION_ID
    verified_path = evidence / "verification.json"
    verified = checked_json(verified_path, CLASSIFICATION_VERIFY)
    baseline_path, tuned_path = (root / stage / "manifest.json" for stage in ("baseline", "tuned"))
    baseline = checked_json(baseline_path, verified["baseline_manifest_sha256"])
    tuned = checked_json(tuned_path, verified["tuned_manifest_sha256"])
    aggregate_searches = checked_json(evidence / "search_results.json", verified["aggregate_sha256"]["search_results.json"])
    if (verified["status"] != "verified" or baseline["stage"] != "baseline" or tuned["stage"] != "tuned"
            or tuned["baseline_manifest_sha256"] != verified["baseline_manifest_sha256"]
            or baseline["run"] != verified["run"] or tuned["run"] != verified["run"]
            or verified["run"] != classification_experiment.run_metadata(frozen)
            or tuned["models"][LOGISTIC] != {"source": "matched_baseline"}
            or tuned["searches"] != aggregate_searches):
        raise ValueError("Classification reference differs from the verified run or current contract")
    references = []
    for family, stage, path in ((LOGISTIC, baseline, baseline_path), (HGB, tuned, tuned_path)):
        search = tuned["searches"][family]
        selected = next(row for row in search["candidates"] if row["candidate"] == search["selected_candidate"])
        entry = stage["models"][family]
        if selected["parameters"] != search["selected_parameters"] or entry["parameters"] != selected["parameters"]:
            raise ValueError(f"Selected configuration differs from original {family}")
        classification_experiment.check_folds(frozen, selected["folds"])
        if selected["summary"] != classification_experiment.summarize(selected["folds"]):
            raise ValueError(f"Grouped CV summary differs for {family}")
        timing = {name: selected["summary"][key][stat] for name, key, stat in
                  (("mean_fit_seconds", "fit_seconds", "mean"), ("std_fit_seconds", "fit_seconds", "std"),
                   ("mean_score_seconds", "score_seconds", "mean"))}
        references.append(reference_entry("classification", frozen, path.parent, family, entry,
                                          selected["folds"], timing, score_development=score_development) | {
            "source_run": CLASSIFICATION_ID, "verification": file_record(verified_path),
            "stage_manifest": file_record(path), "cv_manifest": file_record(tuned_path)})
    return references


def inspect_references(frozen, *, score_development=False):
    reg = regression_reference(frozen["regression"], score_development=score_development)
    logistic, incumbent = classification_references(frozen["classification"], score_development=score_development)
    return {"regression": reg, "classification": logistic, "classification_incumbent": incumbent}

