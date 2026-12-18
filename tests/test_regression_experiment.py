"""Exercise the grouped regression entry point on synthetic bookings only."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from threadpoolctl import threadpool_limits

from src.features.feature_sets import CONFIRMATION_V1
from src.preprocessing.development import PROTOCOL, load_development
from src.preprocessing.io import DEVELOPMENT_SCOPE, file_sha256
from src.preprocessing.pipelines import prepare_inference_frame
from src.regression import experiment, experiment_data
from tests.conftest import make_fake_h2


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    raw = make_fake_h2(81).iloc[1:81].reset_index(drop=True)
    engineered = prepare_inference_frame(raw, "regression", version=CONFIRMATION_V1)
    engineered["ADR"] = 45 + raw["LeadTime"] * 0.19 + np.arange(len(raw)) % 6
    manifest = tmp_path / "dev.json"
    entries = {}
    # Each artificial predictor group has one row in each source file.
    for split in ("train", "val"):
        path = tmp_path / f"{split}.csv"
        part = engineered.copy()
        if split == "val":
            part["ADR"] += 2
        part.to_csv(path, index=False)
        entries[split] = {"path": path.name, "sha256": file_sha256(path)}
    declaration = {
        "scope": DEVELOPMENT_SCOPE, "task": "regression", "representation": "engineered",
        "contract": CONFIRMATION_V1, "protocol": PROTOCOL,
        "isolation_run_id": experiment_data.ISOLATION_ID, "files": entries,
    }
    manifest.write_text(json.dumps(declaration), encoding="utf-8")

    data = load_development(manifest, "regression")
    group_order = pd.factorize(data.groups)[0]
    is_validation = group_order % 4 == 3
    fold = np.where(is_validation, -1, group_order % 5 + 1)
    stored = data.origin.assign(GroupId=data.groups, Split=np.where(is_validation, "val", "train"),
                                CVFold=fold)
    assignments = tmp_path / "assignments.csv"
    stored.sample(frac=1, random_state=42).to_csv(assignments, index=False)
    snapshot = experiment_data.Snapshot(
        file_sha256(manifest), file_sha256(assignments), (int(sum(~is_validation)), int(sum(is_validation))),
        tuple(int(sum(fold == value)) for value in range(1, 6)),
    )
    monkeypatch.setattr(experiment_data, "APPROVED", snapshot)
    return manifest, assignments, snapshot, raw, stored


def test_frozen_assignment_alignment(inputs):
    manifest, assignments, snapshot, _, stored = inputs
    frozen = experiment_data.load_frozen(manifest, assignments, snapshot)
    assert frozen.data.X.columns.tolist() == experiment_data.INPUT_COLUMNS
    assert frozen.train.tolist() == np.flatnonzero(stored["Split"].eq("train")).tolist()
    assert frozen.validation.tolist() == np.flatnonzero(stored["Split"].eq("val")).tolist()
    assert set(frozen.data.origin.iloc[frozen.train]["SourceSplit"]) == {"train", "val"}
    assert not set(frozen.data.groups[frozen.train]) & set(frozen.data.groups[frozen.validation])
    for i, (train, held) in enumerate(frozen.cv.split(), 1):
        assert held.tolist() == np.flatnonzero(stored.iloc[frozen.train]["CVFold"].eq(i)).tolist()
        assert not set(frozen.data.groups[frozen.train[train]]) & set(frozen.data.groups[frozen.train[held]])


@pytest.mark.parametrize("file", ["manifest", "assignments", "train", "val"])
def test_inputs_fail_closed_on_modified_bytes(inputs, file):
    manifest, assignments, snapshot, _, _ = inputs
    path = {"manifest": manifest, "assignments": assignments,
            "train": manifest.parent / "train.csv", "val": manifest.parent / "val.csv"}[file]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        experiment_data.load_frozen(manifest, assignments, snapshot)


@pytest.mark.parametrize("issue", ["coordinate", "duplicate", "group", "invalid_fold", "outer_group", "cv_group"])
def test_attested_assignments_still_require_semantic_alignment(inputs, issue):
    manifest, assignments, snapshot, _, stored = inputs
    first = stored.index[stored["CVFold"].eq(1)][0]
    other = stored.index[stored["CVFold"].eq(2)][0]
    val = stored.index[stored["CVFold"].eq(-1)][0]
    error = "Frozen"
    if issue == "coordinate":
        stored.loc[first, "SourceRow"] = 5000
    elif issue == "duplicate":
        stored.loc[first, experiment_data.COORDINATES] = stored.loc[other, experiment_data.COORDINATES]
        error = "not unique"
    elif issue == "group":
        stored.loc[first, "GroupId"] = stored.loc[other, "GroupId"]
    elif issue == "invalid_fold":
        stored.loc[val, "CVFold"] = 1
        error = "Only outer training"
    else:
        pair = [first, val if issue == "outer_group" else other]
        stored.loc[pair, ["Split", "CVFold"]] = stored.loc[pair[::-1], ["Split", "CVFold"]].to_numpy()
        error = "Predictor group crosses"
    stored.to_csv(assignments, index=False)
    changed = replace(snapshot, assignments_sha256=file_sha256(assignments))
    with pytest.raises(ValueError, match=error):
        experiment_data.load_frozen(manifest, assignments, changed)


def test_metrics_and_locked_configurations():
    assert experiment.metrics([1, 4, 7], [2, 2, 8]) == pytest.approx(
        {"mae": 4 / 3, "mse": 2, "rmse": np.sqrt(2), "r2": 2 / 3},
    )
    ridge = experiment.pipeline("ridge", {})["model"]
    forest = experiment.pipeline("random_forest", {})["model"]
    hist = experiment.pipeline("hist_gradient_boosting", {})["model"]
    assert ridge.alpha == 1.0
    assert (forest.n_estimators, forest.max_depth, forest.min_samples_leaf, forest.random_state,
            forest.n_jobs) == (120, 12, 1, 42, 2)
    assert (hist.max_iter, hist.learning_rate, hist.early_stopping, hist.random_state) == (100, 0.1, False, 42)
    assert experiment.FAMILIES["ridge"][2] == {"alpha": [0.1, 1.0, 10.0, 100.0]}
    assert experiment.FAMILIES["random_forest"][2] == {"max_depth": [12, 24], "min_samples_leaf": [1, 4]}
    assert experiment.FAMILIES["hist_gradient_boosting"][2] == {"max_iter": [100, 200], "learning_rate": [0.05, 0.1]}


def test_cli_fits_only_frozen_training_rows_and_publishes_results(inputs, tmp_path, monkeypatch):
    manifest, assignments, snapshot, raw, _ = inputs
    frozen = experiment_data.load_frozen(manifest, assignments, snapshot)
    review = tmp_path / "reference-review.json"
    sample_metric = dict(mae=1, mse=1, rmse=1, r2=0)
    review.write_text(json.dumps({
        "run_id": experiment_data.REFERENCE_ID, "verified_without_fitting": True,
        "tasks": {"regression": {
            "development_manifest_sha256": snapshot.manifest_sha256,
            "fixed_assignments_sha256": snapshot.assignments_sha256,
            "outer_rows": dict(zip(("train", "val"), snapshot.rows)),
            "input_columns": experiment_data.INPUT_COLUMNS,
            "validation": sample_metric | {"fit_seconds": 0.01},
            "cv_folds": [{"fold": i, "fit_seconds": 0.01, **sample_metric} for i in range(1, 6)],
            "cv_metrics": {key: {"mean": value, "std_ddof_0": 0} for key, value in sample_metric.items()},
        }},
    }), encoding="utf-8")
    monkeypatch.setattr(experiment_data, "REFERENCE_SHA256", file_sha256(review))
    run = tmp_path / "results"
    options = ["--manifest", str(manifest), "--assignments", str(assignments),
               "--reference-review", str(review), "--run-dir", str(run)]
    fitted_rows = []
    fit_transform = ColumnTransformer.fit_transform

    def observe_fit(transformer, frame, y=None, **kwargs):
        fitted_rows.append(frame.index.tolist())
        assert frame.columns.tolist() == experiment_data.INPUT_COLUMNS
        np.testing.assert_array_equal(y, frozen.data.y[frame.index])
        return fit_transform(transformer, frame, y, **kwargs)

    monkeypatch.setattr(ColumnTransformer, "fit_transform", observe_fit)
    experiment.main(["preflight", *options])
    assert not fitted_rows
    experiment.main(["baseline", *options])
    experiment.main(["tune", *options])
    experiment.main(["verify", *options])
    outer_rows = [frozen.train.tolist()]
    fold_rows = [frozen.train[train].tolist() for train, _ in frozen.cv.split()]
    assert fitted_rows == outer_rows * 3 + (fold_rows * 4 + outer_rows) * 3

    baseline, tuned = [experiment.read_run(run / name) for name in ("baseline", "tuned")]
    assert tuned["baseline_manifest_sha256"] == file_sha256(run / "baseline/manifest.json")
    for family, search in tuned["searches"].items():
        assert len(search["candidates"]) == 4
        fixed = [row for row in search["candidates"] if row["is_baseline"]]
        assert len(fixed) == 1
        selected = min(search["candidates"], key=lambda row: row["cv_mean"]["rmse"])
        assert selected["parameters"] == search["selected_parameters"]
        assert selected["id"] == search["selected_id"]
        for row in search["candidates"]:
            assert [fold["held_rows"] for fold in row["folds"]] == list(snapshot.held_rows)
        if family == "hist_gradient_boosting":
            assert all(row["parameters"]["early_stopping"] is False for row in search["candidates"])

        raw_subset = prepare_inference_frame(raw.iloc[:5], "regression", version=CONFIRMATION_V1)
        with threadpool_limits(limits=1):
            reloaded = experiment.load_pipeline(run / "tuned", family)
            duplicate = experiment.pipeline(family, search["selected_parameters"])
            duplicate.fit(frozen.data.X.iloc[frozen.train], frozen.data.y[frozen.train])
            np.testing.assert_allclose(reloaded.predict(raw_subset), duplicate.predict(raw_subset),
                                       atol=1e-10, rtol=1e-12)
        assert set(baseline["models"][family]["validation"]) == set(experiment.SCORERS)
        assert set(tuned["models"][family]["validation"]) == set(experiment.SCORERS)

    rows_by_table = {
        "validation-comparison": 7, "grouped-cv-comparison": 7, "comparison-folds": 35,
        "search-candidates": 12, "search-folds": 60, "durations": 4, "residual-summary": 6,
    }
    for name, count in rows_by_table.items():
        table = pd.read_csv(run / "aggregate" / f"{name}.csv")
        assert len(table) == count
        assert "SourceRow" not in table and "GroupId" not in table
    for name in ("actual-vs-predicted", "residuals"):
        assert (run / "aggregate" / f"{name}.png").read_bytes().startswith(b"\x89PNG")
    with threadpool_limits(limits=1):
        repeated = experiment.search_family(frozen, "random_forest")
    previous = tuned["searches"]["random_forest"]
    assert repeated["selected_id"] == previous["selected_id"]
    assert [(row["rank_rmse"], row["folds"]) for row in repeated["candidates"]] == [
        (row["rank_rmse"], row["folds"]) for row in previous["candidates"]
    ]
    with pytest.raises(FileExistsError, match="Choose a new run directory"):
        experiment.main(["baseline", *options])
    artifact = run / "tuned/ridge.joblib"
    artifact.write_bytes(artifact.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        experiment.load_pipeline(run / "tuned", "ridge")
