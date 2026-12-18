"""Exercise the classification experiment with synthetic bookings and locally generated test artifacts."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_validate

from src.classification import experiment, experiment_data, baseline_reference
from src.classification.predict import cancellation_decisions, positive_probability
from src.features.feature_sets import CONFIRMATION_V1
from src.preprocessing.development import PROTOCOL, load_development
from src.preprocessing.io import DEVELOPMENT_SCOPE, file_sha256
from src.preprocessing.pipelines import prepare_inference_frame


@pytest.fixture
def inputs(tmp_path):
    group = np.arange(60)
    raw = pd.DataFrame({"LeadTime": group * 3, "ArrivalDateYear": 2017, "ArrivalDateMonth": "July",
                        "ArrivalDateDayOfMonth": group % 28 + 1, "Meal": np.where(group % 5 == 4, "HB", "BB"),
                        "MarketSegment": "Direct", "DistributionChannel": "Direct", "ReservedRoomType": "A",
                        "Agent": np.where(group % 6 > 1, 9, np.nan)})
    engineered = prepare_inference_frame(raw, "classification", version=CONFIRMATION_V1)
    engineered["IsCanceled"] = (group % 7 < 3).astype(int)
    engineered["ADR"] = 123.0  # Shared predictor projection must ignore this column.
    entries = {}
    for name in ("train", "val"):
        csv = tmp_path / f"{name}.csv"
        engineered.to_csv(csv, index=False)
        entries[name] = {"path": csv.name, "sha256": file_sha256(csv)}
    manifest = tmp_path / "dev.json"
    manifest.write_text(json.dumps({"scope": DEVELOPMENT_SCOPE, "task": "classification",
                                    "representation": "engineered", "contract": CONFIRMATION_V1,
                                    "protocol": PROTOCOL, "isolation_run_id": experiment_data.ISOLATION_ID,
                                    "files": entries}), encoding="utf-8")
    data = load_development(manifest, "classification")
    # Equal predictor groups occur in both source files. Frozen evaluation membership is separate.
    ids = pd.factorize(data.groups)[0]
    is_validation = ids >= 50
    fold = np.where(is_validation, -1, ids % 5 + 1)
    stored = data.origin.assign(GroupId=data.groups, Split=np.where(is_validation, "val", "train"), CVFold=fold)
    assignments = tmp_path / "assignments.csv"
    stored.sample(frac=1, random_state=42).to_csv(assignments, index=False)
    counts = lambda mask: (int(mask.sum()), int(data.y[mask].sum()))
    snapshot = experiment_data.Snapshot(file_sha256(manifest), file_sha256(assignments),
                                    tuple(entry["sha256"] for entry in entries.values()),
                                    (counts(~is_validation), counts(is_validation)),
                                    tuple(counts(fold == i) for i in range(1, 6)))
    return manifest, assignments, snapshot, stored


def test_frozen_assignments_drive_training_and_skip_metadata(inputs):
    manifest, assignments, snapshot, stored = inputs
    frozen = experiment_data.load_frozen(manifest, assignments, snapshot)
    assert frozen.data.X.columns.tolist() == experiment_data.INPUT_COLUMNS
    np.testing.assert_array_equal(frozen.train, np.flatnonzero(stored.Split.eq("train")))
    np.testing.assert_array_equal(frozen.validation, np.flatnonzero(stored.Split.eq("val")))
    assert set(frozen.data.origin.iloc[frozen.train].SourceSplit) == {"train", "val"}
    assert not set(frozen.data.groups[frozen.train]) & set(frozen.data.groups[frozen.validation])
    for number, (fit, held) in enumerate(frozen.cv.split(), 1):
        np.testing.assert_array_equal(frozen.train[held], np.flatnonzero(stored.CVFold.eq(number)))
        assert not set(frozen.data.groups[frozen.train[fit]]) & set(frozen.data.groups[frozen.train[held]])


@pytest.mark.parametrize("kind", ["manifest", "assignments", "train", "val"])
def test_reject_changed_input_bytes(inputs, kind):
    manifest, assignments, snapshot, _ = inputs
    path = {"manifest": manifest, "assignments": assignments}.get(kind, manifest.parent / f"{kind}.csv")
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        experiment_data.load_frozen(manifest, assignments, snapshot)


@pytest.mark.parametrize("issue", ["source_row", "fingerprint", "duplicate", "validation_fold", "crossing"])
def test_reject_attested_but_misaligned_assignments(inputs, issue):
    manifest, assignments, snapshot, stored = inputs
    first = stored.index[stored.CVFold.eq(1)][0]
    second = stored.index[stored.CVFold.eq(2)][0]
    val = stored.index[stored.CVFold.eq(-1)][0]
    if issue == "source_row":
        stored.loc[first, "SourceRow"] = 1000
    elif issue == "fingerprint":
        stored.loc[first, "GroupId"] = "incorrect"
    elif issue == "duplicate":
        stored.loc[first, experiment_data.COORDINATES] = stored.loc[second, experiment_data.COORDINATES]
    elif issue == "validation_fold":
        stored.loc[val, "CVFold"] = 1
    else:
        stored.loc[[first, second], "CVFold"] = [2, 1]
    stored.to_csv(assignments, index=False)
    attested = replace(snapshot, assignments_sha256=file_sha256(assignments))
    with pytest.raises(ValueError, match="coordinates|fingerprints|not unique|fold IDs|crosses"):
        experiment_data.load_frozen(manifest, assignments, attested)


def test_configurations_and_scoring():
    assert experiment.candidate_settings("logistic_regression") == [{"C": c} for c in (1.0, 0.01, 0.1, 10.0)]
    forest = experiment.pipeline(experiment.FOREST, {})["clf"]
    assert (forest.n_estimators, forest.max_depth, forest.min_samples_leaf, forest.n_jobs) == (200, None, 1, 2)
    assert {(settings["max_depth"], settings["min_samples_leaf"])
            for settings in experiment.candidate_settings(experiment.FOREST)} == {(None, 1), (None, 4), (24, 1), (24, 4)}
    hist = [experiment.pipeline(experiment.HGB, params)["clf"] for params in experiment.candidate_settings(experiment.HGB)]
    assert {(model.max_iter, model.learning_rate) for model in hist} == {(100, 0.1), (100, 0.05), (200, 0.1), (200, 0.05)}
    assert all(model.early_stopping is False and model.random_state == 42 for model in hist)
    logistic = experiment.pipeline("logistic_regression", {})["clf"]
    assert (logistic.C, logistic.max_iter, logistic.random_state) == (1.0, 1000, 42)

    probability = np.array([0.1, 0.5, 0.4, 0.9])
    reversed_classes = SimpleNamespace(classes_=[1, 0], predict_proba=lambda _: np.c_[probability, 1 - probability])
    np.testing.assert_array_equal(positive_probability(reversed_classes, None), probability)
    np.testing.assert_array_equal(cancellation_decisions(np.array([np.nextafter(0.5, 0), 0.5, 0.9])), [0, 1, 1])
    assert experiment.scored([0, 0, 1, 1], probability) == pytest.approx({
        "accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1": 0.5, "roc_auc": 0.75,
        "average_precision": 5 / 6, "tn": 1, "fp": 1, "fn": 1, "tp": 1,
    })
    with pytest.raises(ValueError, match="finite probability"):
        experiment.scored([0, 1], [0.1, np.nan])


def test_saved_scores_remain_authoritative_when_reload_breaks_ties():
    saved = np.array([0.6, 0.6])
    reloaded = np.array([0.6, np.nextafter(0.6, 1.0)])
    model = SimpleNamespace(classes_=[0, 1], predict_proba=lambda _: np.c_[1 - reloaded, reloaded])
    assert experiment.check_reload(model, None, saved) > 0
    assert experiment.scored([0, 1], saved)["roc_auc"] == 0.5
    assert experiment.scored([0, 1], reloaded)["roc_auc"] == 1.0
    saved[0] = 0.4
    with pytest.raises(AssertionError):
        experiment.check_reload(model, None, saved)


def make_reference(frozen, assignments, root, monkeypatch):
    root.mkdir()
    (root / "artifacts").mkdir()
    artifacts, validation, score_hashes = {}, {}, {}
    for family in baseline_reference.SCORE_HASHES:
        seconds = experiment.fit_model(frozen, root, family, {})
        entry = experiment.model_record(frozen, root, family, {}, seconds, source=baseline_reference.REFERENCE_ID)
        artifacts[family] = {"sha256": entry["artifact"]["sha256"], "transformed_width": entry["transformed_width"]}
        validation[family] = entry["validation"] | {"fit_seconds": seconds}
        (root / entry["artifact"]["file"]).rename(root / "artifacts" / f"{family}.joblib")
        scores = root / f"validation_predictions_{family}.csv"
        (root / entry["predictions"]["file"]).rename(scores)
        score_hashes[family] = file_sha256(scores)

    train = frozen.train
    result = cross_validate(experiment.pipeline(experiment.DUMMY, {}), frozen.data.X.iloc[train], frozen.data.y[train],
                            cv=frozen.cv, scoring=experiment.cv_scores, error_score="raise")
    folds = pd.DataFrame({"model": experiment.DUMMY, "fold": np.arange(1, 6), "fit_seconds": result["fit_time"],
                          **{key: result[f"test_{key}"] for key in (*experiment.METRICS, *experiment.COUNTS)}})
    folds.to_csv(root / "cv_metrics.csv", index=False)
    manifest = root / "manifest.json"
    experiment.write_json(manifest, frozen.metadata() | {"job_limit": 2, "threshold": 0.5,
                      "threshold_rule": "greater than or equal", "cv_folds": 5})
    (root / "assignments.csv").write_bytes(assignments.read_bytes())
    summary = {key: {"mean": float(folds[key].mean()), "std_ddof_0": float(folds[key].std(ddof=0))}
               for key in ("accuracy", "f1", "roc_auc", "average_precision", "fit_seconds")}
    review = root / "review.json"
    experiment.write_json(review, {"run_id": baseline_reference.REFERENCE_ID, "verified_without_fitting": True,
                     "tasks": {"classification": frozen.metadata() | {"artifacts": artifacts, "validation": validation,
                               "cv_metrics": {experiment.DUMMY: summary}}}})
    monkeypatch.setattr(baseline_reference, "REVIEW_SHA256", file_sha256(review))
    monkeypatch.setattr(baseline_reference, "FILE_HASHES", {name: file_sha256(root / name) for name in
                                                          ("manifest.json", "cv_metrics.csv")})
    monkeypatch.setattr(baseline_reference, "SCORE_HASHES", score_hashes)
    return review


def test_staged_workflow_fits_only_frozen_rows_and_verifies_outputs(inputs, tmp_path, monkeypatch):
    manifest, assignments, snapshot, _ = inputs
    frozen = experiment_data.load_frozen(manifest, assignments, snapshot)
    monkeypatch.setattr(experiment, "load_frozen", lambda manifest, assignments: frozen)
    reference, local, aggregate = (tmp_path / name for name in ("reference", "local", "aggregate"))
    review = make_reference(frozen, assignments, reference, monkeypatch)
    args = ["--manifest", str(manifest), "--assignments", str(assignments), "--reference-dir", str(reference),
            "--reference-review", str(review), "--run-dir", str(local), "--aggregate-dir", str(aggregate)]

    seen = []
    fit_transform = ColumnTransformer.fit_transform

    def spy(transformer, frame, y=None, **kwargs):
        seen.append(frame.index.tolist())
        assert frame.columns.tolist() == experiment_data.INPUT_COLUMNS
        np.testing.assert_array_equal(y, frozen.data.y[frame.index])
        return fit_transform(transformer, frame, y, **kwargs)

    monkeypatch.setattr(ColumnTransformer, "fit_transform", spy)
    experiment.main(["preflight", *args])
    assert not local.exists() and not seen
    experiment.main(["baseline", *args])
    for family, digest in baseline_reference.SCORE_HASHES.items():
        assert file_sha256(local / "baseline" / f"{family}-validation.csv") == digest
    experiment.main(["tune", *args])
    experiment.main(["verify", *args])
    tuned = experiment.read_stage(local / "tuned", frozen, "tuned")
    new_fits = sum(entry["source"] == experiment.EXPERIMENT_FIT_SOURCE for entry in tuned["models"].values())
    assert new_fits and new_fits < 3  # Fixture exercises both new and reused selections.
    folds = [frozen.train[fit].tolist() for fit, _ in frozen.cv.split()]
    assert seen == [frozen.train.tolist()] + folds * 12 + [frozen.train.tolist()] * new_fits

    for filename, rows in {"validation_comparison": 7, "grouped_cv_comparison": 7, "search_candidates": 12,
                           "fold_metrics": 65, "durations": 4}.items():
        frame = pd.read_csv(aggregate / f"{filename}.csv")
        assert len(frame) == rows and not {*experiment_data.COORDINATES, "cancel_probability", "GroupId"} & set(frame)
    for name in ("confusion_matrices.png", "roc_curves.png", "precision_recall_curves.png"):
        assert (aggregate / name).read_bytes().startswith(b"\x89PNG")
    evidence = json.loads((aggregate / "verification.json").read_text(encoding="utf-8"))
    assert evidence["status"] == "verified" and evidence["run"]["positive_class"] == 1
    assert evidence["run"]["threshold_rule"] == "cancel_probability >= 0.5"
    for name, digest in evidence["aggregate_sha256"].items():
        assert file_sha256(aggregate / name) == digest

    previous = tuned["searches"][experiment.FOREST]
    repeated = experiment.search_family(frozen, experiment.FOREST)
    assert previous["selected_candidate"] == repeated["selected_candidate"]
    for first, second in zip(previous["candidates"], repeated["candidates"]):
        assert {key: first["summary"][key] for key in experiment.METRICS} == {
            key: second["summary"][key] for key in experiment.METRICS}
    with pytest.raises(FileExistsError, match="Choose a new run directory"):
        experiment.main(["baseline", *args])
    artifact = local / "baseline" / f"{experiment.HGB}.joblib"
    artifact.write_bytes(artifact.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        experiment.verify_and_report(frozen, local, tmp_path / "failed")
    assert not (tmp_path / "failed").exists()
