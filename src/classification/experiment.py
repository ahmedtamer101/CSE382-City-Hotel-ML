"""Fit, tune and verify cancellation classifiers on the frozen development snapshot."""
from __future__ import annotations

import argparse
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import ParameterGrid, cross_validate
from threadpoolctl import threadpool_limits

from src.features.feature_sets import CONFIRMATION_V1
from src.preprocessing.io import file_sha256, publish_run, read_development_csv
from src.preprocessing.pipelines import prepare_inference_frame

from . import baseline_reference as prior
from .config import ROOT, TARGET
from .evaluate import compute_metrics
from .models import get_baseline_models
from .experiment_data import COORDINATES, INPUT_COLUMNS, confirm_hash, load_frozen
from .predict import THRESHOLD, cancellation_decisions, load_model, positive_probability, predict_frame
from .preprocessing import build_pipeline

SCHEMA = "classification-phase3-v1"
EXPERIMENT_FIT_SOURCE = "phase3_fit"  # Value recorded in the published run manifests.
METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision")
COUNTS = ("tn", "fp", "fn", "tp")
DUMMY = "dummy_majority"
HGB = "hist_gradient_boosting"
FOREST = "random_forest"
SELECTION = "Highest unweighted mean held-fold ROC-AUC. Exact ties use the first candidate (baseline first)."
GRIDS = {
    "logistic_regression": {"C": [0.01, 0.1, 1.0, 10.0]},
    FOREST: {"max_depth": [None, 24], "min_samples_leaf": [1, 4]},
    HGB: {"max_iter": [100, 200], "learning_rate": [0.05, 0.1]},
}
THREADS = {"concurrent_cv_fits": 1, "forest_fit_workers": 2, "forest_native_threads": 1,
           "native_threads": 2, "prediction_workers": 1}
SOURCE_FILES = (
    "src/classification/experiment.py", "src/classification/experiment_data.py", "src/classification/experiment_report.py",
    "src/classification/baseline_reference.py", "src/classification/config.py", "src/classification/models.py",
    "src/classification/preprocessing.py", "src/classification/evaluate.py", "src/classification/predict.py",
    "src/preprocessing/cleaning.py", "src/preprocessing/development.py", "src/preprocessing/io.py",
    "src/preprocessing/pipelines.py", "src/features/engineering.py", "src/features/feature_sets.py",
)
PREDICTION_COLUMNS = ("cancel_probability", "predicted_canceled")


def pipeline(family: str, settings: dict):
    estimator = get_baseline_models(THREADS["forest_fit_workers"])[family]
    estimator.set_params(**settings)
    if family == HGB:
        estimator.set_params(early_stopping=False)
    return build_pipeline(estimator, version=CONFIRMATION_V1)


def candidate_settings(family: str) -> list[dict]:
    grid = GRIDS[family]
    defaults = pipeline(family, {})["clf"].get_params(deep=False)
    baseline = {key: defaults[key] for key in grid}
    settings = list(ParameterGrid(grid))
    settings.remove(baseline)  # Fail if a future grid drops the baseline.
    return [baseline, *settings]


def native_threads(family: str) -> int:
    return THREADS["forest_native_threads" if family == FOREST else "native_threads"]


def probabilities(model, inputs) -> np.ndarray:
    # Accumulate forest probabilities in a fixed tree order while keeping fit parallelism.
    with joblib.parallel_config(backend="sequential"):
        return positive_probability(model, inputs)


def scored(actual, probability) -> dict:
    values = compute_metrics(actual, cancellation_decisions(probability), probability)
    return {key: values[key] for key in (*METRICS, *COUNTS)}


def cv_scores(model, inputs, actual) -> dict:
    return scored(actual, probabilities(model, inputs))


def check_seconds(seconds) -> None:
    if not np.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid recorded duration")


def check_folds(frozen, folds: list[dict], *, reused=False) -> None:
    expected = frozen.snapshot.held_counts
    if len(folds) != len(expected):
        raise ValueError("Incorrect number of held-fold results")
    for fold, (row, (n, p)) in enumerate(zip(folds, expected), 1):
        counts = [row[key] for key in COUNTS]
        tn, fp, fn, tp = counts
        if (row["fold"] != fold or row["held_rows"] != n
                or any(type(count) is not int or count < 0 for count in counts)
                or tn + fp != n - p or fn + tp != p
                or not all(0 <= row[key] <= 1 for key in METRICS)):
            raise ValueError(f"Invalid scores, counts or alignment for held fold {fold}")
        threshold_metrics = [(tn + tp) / n, tp / (tp + fp) if tp + fp else 0, tp / p,
                             2 * tp / (2 * tp + fp + fn)]
        np.testing.assert_allclose([row[key] for key in METRICS[:4]], threshold_metrics, rtol=0, atol=1e-12)
        check_seconds(row["fit_seconds"])
        if reused:
            if row["score_seconds"] is not None:
                raise ValueError("Unexpected baseline-reference scoring duration")
        else:
            check_seconds(row["score_seconds"])


def summarize(folds: list[dict]) -> dict:
    columns = (*METRICS, *COUNTS, "fit_seconds", "score_seconds")
    observed = {key: [row[key] for row in folds] for key in columns if folds[0][key] is not None}
    return {key: {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=0))}
            for key, values in observed.items()}


def search_family(frozen, family: str) -> dict:
    candidates = []
    settings = candidate_settings(family)
    inputs, actual = frozen.data.X.iloc[frozen.train], frozen.data.y[frozen.train]
    start = time.perf_counter()
    with threadpool_limits(limits=native_threads(family)):
        for number, params in enumerate(settings, 1):
            print(f"{family} candidate {number}/{len(settings)} {params}", flush=True)
            model = pipeline(family, params)
            result = cross_validate(model, inputs, actual, cv=frozen.cv, scoring=cv_scores,
                                    n_jobs=THREADS["concurrent_cv_fits"], error_score="raise", verbose=2)
            folds = [{"fold": i + 1, "held_rows": n, "fit_seconds": float(result["fit_time"][i]),
                      "score_seconds": float(result["score_time"][i]),
                      **{key: float(result[f"test_{key}"][i]) for key in METRICS},
                      **{key: int(result[f"test_{key}"][i]) for key in COUNTS}}
                     for i, (n, _) in enumerate(frozen.snapshot.held_counts)]
            check_folds(frozen, folds)
            candidates.append({"candidate": number, "parameters": model["clf"].get_params(deep=False),
                               "is_baseline": number == 1, "folds": folds, "summary": summarize(folds)})
    chosen = max(candidates, key=lambda row: row["summary"]["roc_auc"]["mean"])
    return {"grid": GRIDS[family], "selection": SELECTION, "seconds": time.perf_counter() - start,
            "selected_candidate": chosen["candidate"], "selected_parameters": chosen["parameters"],
            "candidates": candidates}


def validate_search(frozen, family: str, result: dict) -> dict:
    settings = candidate_settings(family)
    candidates = result["candidates"]
    if (result["grid"] != GRIDS[family] or result["selection"] != SELECTION or len(candidates) != len(settings)):
        raise ValueError(f"Search protocol differs for {family}")
    check_seconds(result["seconds"])
    for number, (candidate, params) in enumerate(zip(candidates, settings), 1):
        check_folds(frozen, candidate["folds"])
        if (candidate["candidate"] != number or candidate["is_baseline"] != (number == 1)
                or candidate["parameters"] != pipeline(family, params)["clf"].get_params(deep=False)
                or candidate["summary"] != summarize(candidate["folds"])):
            raise ValueError(f"Invalid candidate result for {family}, candidate {number}")
    selected = max(candidates, key=lambda row: row["summary"]["roc_auc"]["mean"])
    if (result["selected_candidate"], result["selected_parameters"]) != (selected["candidate"], selected["parameters"]):
        raise ValueError(f"Incorrect selected candidate for {family}")
    return selected


def fit_model(frozen, folder: Path, family: str, settings: dict) -> float:
    model = pipeline(family, settings)
    data = frozen.data
    train, validation = frozen.train, frozen.validation
    with threadpool_limits(limits=native_threads(family)):
        start = time.perf_counter()
        model.fit(data.X.iloc[train], data.y[train])
        fit_seconds = time.perf_counter() - start
        probability = probabilities(model, data.X.iloc[validation])
    scored(data.y[validation], probability)
    joblib.dump(model, folder / f"{family}.joblib", compress=3)
    data.origin.iloc[validation].assign(**{
        TARGET: data.y[validation], "cancel_probability": probability,
        "predicted_canceled": cancellation_decisions(probability),
    }).to_csv(folder / f"{family}-validation.csv", index=False)
    return fit_seconds


def saved_validation(frozen, path: Path) -> tuple[dict, np.ndarray]:
    saved = read_development_csv(path, dtype={"cancel_probability": "string"})
    data, validation = frozen.data, frozen.validation
    if set(saved) != {*COORDINATES, TARGET, *PREDICTION_COLUMNS}:
        raise ValueError(f"Unexpected predictions schema in {path.name}")
    pd.testing.assert_frame_equal(saved[COORDINATES], data.origin.iloc[validation][COORDINATES].reset_index(drop=True))
    actual = data.y[validation]
    np.testing.assert_array_equal(saved[TARGET], actual)
    # Python float preserves the exact binary value of a round-trip score decimal.
    probability = np.fromiter(map(float, saved["cancel_probability"]), dtype=float, count=len(saved))
    metrics = scored(actual, probability)
    np.testing.assert_array_equal(saved["predicted_canceled"], cancellation_decisions(probability))
    return metrics, probability


def check_reload(model, inputs, saved_probability) -> float:
    reloaded = probabilities(model, inputs)
    np.testing.assert_allclose(reloaded, saved_probability, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(cancellation_decisions(reloaded), cancellation_decisions(saved_probability))
    return float(np.max(np.abs(reloaded - saved_probability)))


def verify_raw(model, folder: Path, family: str) -> None:
    example = {"LeadTime": 14, "ArrivalDateYear": 2017, "ArrivalDateMonth": "July",
               "ArrivalDateDayOfMonth": 9, "Meal": "BB", "MarketSegment": "Direct",
               "DistributionChannel": "Direct", "ReservedRoomType": "A"}
    raw = [example | {"Agent": 9}, example, example | {"Agent": "NULL", "Company": 35}]
    engineered = prepare_inference_frame(raw, "classification", version=CONFIRMATION_V1)
    expected = probabilities(model, engineered)
    with joblib.parallel_config(backend="sequential"):
        batch = predict_frame(raw, family, artifact_dir=folder, raw=True)
        singles = [predict_frame(booking, family, artifact_dir=folder, raw=True).iloc[0] for booking in raw]
    np.testing.assert_allclose(batch["cancel_probability"], expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(pd.DataFrame(singles), batch, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(batch["predicted_canceled"], cancellation_decisions(expected))
    np.testing.assert_allclose(batch.iloc[1], batch.iloc[2], rtol=0, atol=1e-12)


def parameter_signature(value):
    """Compare estimator settings independently of fitted state and object identity."""
    if isinstance(value, BaseEstimator):
        return type(value), parameter_signature(value.get_params(deep=False))
    if isinstance(value, dict):
        return {key: parameter_signature(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value), tuple(map(parameter_signature, value))
    return type(value), repr(value)


def verify_model(frozen, folder: Path, family: str, settings: dict, entry: dict) -> tuple[np.ndarray, float]:
    paths = {"artifact": folder / f"{family}.joblib", "predictions": folder / f"{family}-validation.csv"}
    for key, path in paths.items():
        if entry[key]["file"] != path.name:
            raise ValueError(f"Unexpected {key} name for {family}")
        confirm_hash(path, entry[key]["sha256"])
    metrics, saved_probability = saved_validation(frozen, paths["predictions"])
    for key in METRICS:
        np.testing.assert_allclose(metrics[key], entry["validation"][key], rtol=0, atol=1e-12)
    if any(metrics[key] != entry["validation"][key] for key in COUNTS):
        raise ValueError(f"Stored confusion matrix differs for {family}")
    check_seconds(entry["fit_seconds"])

    model = load_model(family, artifact_dir=folder)
    expected = pipeline(family, settings)
    clf = model["clf"]
    if (type(clf) is not type(expected["clf"]) or entry["estimator"] != type(clf).__name__
            or clf.get_params(deep=False) != expected["clf"].get_params(deep=False)
            or entry["parameters"] != clf.get_params(deep=False) or list(model.feature_names_in_) != INPUT_COLUMNS
            or list(model.classes_) != [0, 1]
            or len(model["cols"].get_feature_names_out()) != entry["transformed_width"]):
        raise ValueError(f"Reloaded classifier configuration, classes or input schema differ for {family}")
    if parameter_signature(model[:-1]) != parameter_signature(expected[:-1]):
        raise ValueError(f"Reloaded preprocessing configuration differs for {family}")
    if family == HGB and (clf.early_stopping is not False or clf.do_early_stopping_ or clf.n_iter_ != clf.max_iter):
        raise ValueError("HistGradientBoosting must finish its explicit iterations without internal early stopping")
    with threadpool_limits(limits=native_threads(family)):
        delta = check_reload(model, frozen.data.X.iloc[frozen.validation], saved_probability)
        verify_raw(model, folder, family)
    return saved_probability, delta


def model_record(frozen, folder: Path, family: str, settings: dict, fit_seconds: float,
                 *, source: str, reviewed: dict | None = None) -> dict:
    artifact, predictions = folder / f"{family}.joblib", folder / f"{family}-validation.csv"
    expected = pipeline(family, settings)["clf"]
    validation, _ = saved_validation(frozen, predictions)
    if reviewed is not None:
        recorded = reviewed["validation"][family]
        np.testing.assert_allclose([validation[key] for key in METRICS], [recorded[key] for key in METRICS],
                                   rtol=0, atol=1e-12)
        if any(validation[key] != recorded[key] for key in COUNTS):
            raise ValueError(f"Baseline-reference confusion matrix differs for {family}")
        # Keep the verified historical metric values and byte-identical scores.
        validation = {key: recorded[key] for key in (*METRICS, *COUNTS)}
        width = reviewed["artifacts"][family]["transformed_width"]
    else:
        width = len(load_model(family, artifact_dir=folder)["cols"].get_feature_names_out())
    return {"source": source, "fit_seconds": fit_seconds, "validation": validation,
            "estimator": type(expected).__name__, "parameters": expected.get_params(deep=False),
            "transformed_width": width, "artifact": {"file": artifact.name, "sha256": file_sha256(artifact)},
            "predictions": {"file": predictions.name, "sha256": file_sha256(predictions)}}


def run_metadata(frozen) -> dict:
    metadata = frozen.metadata()
    metadata["versions"].update(python=platform.python_version(), joblib=joblib.__version__)
    metadata["versions"].update({name: version(name) for name in ("scipy", "threadpoolctl", "matplotlib")})
    return metadata | {"schema_version": SCHEMA, "class_order": [0, 1], "positive_class": 1,
                       "threshold": THRESHOLD, "threshold_rule": "cancel_probability >= 0.5",
                       "prediction_point": "booking confirmation", "selection": SELECTION,
                       "parallelism": THREADS, "preprocessing": {"min_frequency": 0.005, "scale": True},
                       "source_sha256": {name: file_sha256(ROOT / name) for name in SOURCE_FILES}}


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_stage(folder: Path, frozen, stage: str) -> dict:
    record = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if record["stage"] != stage or record["run"] != run_metadata(frozen):
        raise ValueError(f"{stage} outputs differ from the current source, environment or approved development run")
    return record


def baseline_stage(frozen, run_dir: Path, reference_dir: Path, review: Path) -> None:
    reference = prior.inspect_reference(reference_dir, review, frozen)
    with publish_run(run_dir / "baseline") as folder:
        models = {}
        for family in (DUMMY, *GRIDS):
            if family in prior.SCORE_HASHES:
                print(f"Reusing verified reference fit for {family}", flush=True)
                prior.copy_reference(reference_dir, folder, family, reference)
                models[family] = model_record(frozen, folder, family, {},
                                              reference["validation"][family]["fit_seconds"],
                                              source=prior.REFERENCE_ID, reviewed=reference)
            else:
                print(f"Fitting matched baseline for {family}", flush=True)
                seconds = fit_model(frozen, folder, family, {})
                models[family] = model_record(frozen, folder, family, {}, seconds, source=EXPERIMENT_FIT_SOURCE)
            verify_model(frozen, folder, family, {}, models[family])
        folds = prior.dummy_folds(reference_dir, frozen, METRICS, COUNTS)
        check_folds(frozen, folds, reused=True)
        for key, stats in reference["cv_metrics"][DUMMY].items():
            actual = summarize(folds)[key]
            np.testing.assert_allclose([actual["mean"], actual["std"]], [stats["mean"], stats["std_ddof_0"]],
                                       rtol=0, atol=1e-12)
        write_json(folder / "manifest.json", {"stage": "baseline", "run": run_metadata(frozen),
                   "reference_review_sha256": prior.REVIEW_SHA256, "models": models, "dummy_folds": folds})


def check_baseline(frozen, folder: Path) -> tuple[dict, dict]:
    baseline = read_stage(folder, frozen, "baseline")
    if set(baseline["models"]) != {DUMMY, *GRIDS} or baseline["reference_review_sha256"] != prior.REVIEW_SHA256:
        raise ValueError("Unexpected baseline model inventory or review digest")
    check_folds(frozen, baseline["dummy_folds"], reused=True)
    verified = {}
    for family, entry in baseline["models"].items():
        source = prior.REFERENCE_ID if family in prior.SCORE_HASHES else EXPERIMENT_FIT_SOURCE
        if entry["source"] != source:
            raise ValueError(f"Unexpected baseline source for {family}")
        verified[family] = verify_model(frozen, folder, family, {}, entry)
    return baseline, verified


def tune_stage(frozen, run_dir: Path) -> None:
    baseline_dir = run_dir / "baseline"
    check_baseline(frozen, baseline_dir)
    baseline_hash = file_sha256(baseline_dir / "manifest.json")
    with publish_run(run_dir / "tuned") as folder:
        searches, models = {}, {}
        # Complete and validate every selection on training folds before any tuned validation scoring.
        for family in GRIDS:
            searches[family] = search_family(frozen, family)
            validate_search(frozen, family, searches[family])
        for family, search in searches.items():
            if search["selected_candidate"] == 1:
                print(f"{family} selected its baseline; reusing the fitted pipeline and scores", flush=True)
                models[family] = {"source": "matched_baseline"}
            else:
                print(f"Fitting selected {family} candidate {search['selected_candidate']}", flush=True)
                settings = search["selected_parameters"]
                seconds = fit_model(frozen, folder, family, settings)
                models[family] = model_record(frozen, folder, family, settings, seconds, source=EXPERIMENT_FIT_SOURCE)
                verify_model(frozen, folder, family, settings, models[family])
        write_json(folder / "manifest.json", {"stage": "tuned", "run": run_metadata(frozen), "models": models,
                   "baseline_manifest_sha256": baseline_hash, "searches": searches})


def verify_and_report(frozen, run_dir: Path, aggregate_dir: Path) -> None:
    from .experiment_report import create_report

    baseline_dir, tuned_dir = run_dir / "baseline", run_dir / "tuned"
    baseline, verified = check_baseline(frozen, baseline_dir)
    tuned = read_stage(tuned_dir, frozen, "tuned")
    confirm_hash(baseline_dir / "manifest.json", tuned["baseline_manifest_sha256"])
    if set(tuned["searches"]) != set(GRIDS) or set(tuned["models"]) != set(GRIDS):
        raise ValueError("Unexpected tuned model inventory")

    comparisons, saved_scores = [], {}

    def add_result(family, variant, entry, checked, folds, candidate, fit_reused):
        probability, delta = checked
        key = (family, variant)
        saved_scores[key] = probability
        comparisons.append({"family": family, "variant": variant, "candidate": candidate,
                            "parameters": entry["parameters"], "fit_source": entry["source"],
                            "fit_reused": fit_reused, "fit_seconds": entry["fit_seconds"],
                            "validation": entry["validation"], "cv": summarize(folds),
                            "reload_max_abs_probability_delta": delta})

    add_result(DUMMY, "reference", baseline["models"][DUMMY], verified[DUMMY], baseline["dummy_folds"], None, True)
    for family in GRIDS:
        search = tuned["searches"][family]
        selected = validate_search(frozen, family, search)
        base_entry = baseline["models"][family]
        add_result(family, "baseline", base_entry, verified[family], search["candidates"][0]["folds"], 1,
                   base_entry["source"] != EXPERIMENT_FIT_SOURCE)
        entry = tuned["models"][family]
        reused = selected["candidate"] == 1
        if reused:
            if entry != {"source": "matched_baseline"}:
                raise ValueError(f"Expected a baseline reuse record for {family}")
            entry, checked = base_entry | {"source": "matched_baseline"}, verified[family]
        else:
            if entry["source"] != EXPERIMENT_FIT_SOURCE:
                raise ValueError(f"Expected a new selected fit for {family}")
            checked = verify_model(frozen, tuned_dir, family, selected["parameters"], entry)
        add_result(family, "tuned", entry, checked, selected["folds"], selected["candidate"], reused)

    with publish_run(aggregate_dir) as folder:
        create_report(folder, frozen.data.y[frozen.validation], comparisons, saved_scores, tuned["searches"],
                      baseline["dummy_folds"])
        write_json(folder / "verification.json", {
            "run": baseline["run"], "baseline_manifest_sha256": tuned["baseline_manifest_sha256"],
            "tuned_manifest_sha256": file_sha256(tuned_dir / "manifest.json"),
            "reference_review_sha256": baseline["reference_review_sha256"],
            "status": "verified", "validation": comparisons,
            "aggregate_sha256": {path.name: file_sha256(path) for path in sorted(folder.iterdir())},
        })


def main(argv=None) -> None:

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "baseline", "tune", "verify"))
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--assignments", required=True, type=Path)
    parser.add_argument("--run-dir", type=Path, help="Local directory for restricted run artifacts")
    parser.add_argument("--reference-dir", type=Path, help="Trusted local fitted reference classifier directory")
    parser.add_argument("--reference-review", type=Path, help="Verified corrected-run-review.json for the baseline")
    parser.add_argument("--aggregate-dir", type=Path, help="New output directory for aggregate evidence")
    args = parser.parse_args(argv)
    if args.stage != "preflight" and args.run_dir is None:
        parser.error("--run-dir is required for baseline, tune and verify")
    if args.stage in {"preflight", "baseline"} and (args.reference_dir is None or args.reference_review is None):
        parser.error("--reference-dir and --reference-review are required for preflight and baseline")
    if args.stage == "verify" and args.aggregate_dir is None:
        parser.error("--aggregate-dir is required for verify")
    if args.aggregate_dir and args.run_dir:
        aggregate, restricted = args.aggregate_dir.resolve(), args.run_dir.resolve()
        if aggregate.is_relative_to(restricted) or restricted.is_relative_to(aggregate):
            parser.error("Aggregate evidence and restricted run directories must be separate")
    frozen = load_frozen(args.manifest, args.assignments)
    if args.stage == "preflight":
        prior.inspect_reference(args.reference_dir, args.reference_review, frozen)
        print(json.dumps(run_metadata(frozen), indent=2, allow_nan=False), flush=True)
    elif args.stage == "baseline":
        baseline_stage(frozen, args.run_dir, args.reference_dir, args.reference_review)
    elif args.stage == "tune":
        tune_stage(frozen, args.run_dir)
    else:
        verify_and_report(frozen, args.run_dir, args.aggregate_dir)
    print(f"Classification experiment {args.stage} passed", flush=True)


if __name__ == "__main__":
    main()
