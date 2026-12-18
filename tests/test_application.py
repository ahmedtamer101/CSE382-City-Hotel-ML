"""Focused tests for verified evidence and booking inference."""

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline

from src.application import inference, results
from src.application.commands import register_commands
from src.classification.predict import cancellation_decisions
from src.dimensionality_reduction.models import RAW_EXAMPLES
from src.dimensionality_reduction.references import trusted_pipeline
from src.features.feature_sets import CONFIRMATION_V1
from src.preprocessing.pipelines import prepare_inference_frame


@pytest.fixture
def manifest():
    for task, (env, relative, _, _) in results.PUBLICATIONS.items():
        if task == "final":
            continue
        if not results.configured_path(env, results.ROOT.parent / relative).exists():
            pytest.skip(f"Verified local publication is unavailable for {env}")
    return results.representation_manifest()


def test_publication_contents_and_scope(manifest):
    for task in results.PUBLICATIONS:
        if task == "final":
            continue
        evidence = results.publication(task)
        for name in evidence.files:
            evidence.read(name)
    for task in results.SUPERVISED_TASKS:
        evidence = results.publication(task)
        files = results.SUPERVISED_FILES[task]
        validation = evidence.table(files["validation"])
        assert set(validation["variant"]) == {"reference", "baseline", "tuned"}
        assert len(evidence.table(files["search"])) == 12
        assert len(results.supervised_search(task, evidence)) == 3
        assert len(evidence.table(files["timing"])) == 4
    assert len(results.baseline_metrics()) == 5
    cluster = results.publication("clustering")
    matches = cluster.table("matched-algorithm-comparison.csv")
    leader = matches.loc[matches["role"].eq("selected")].nlargest(1, "silhouette").iloc[0]
    assert (leader["group"], leader["fit_rows"], leader["evaluation_rows"], leader["k"]) == (
        "matched-ward", 3000, 3000, 2)
    assert cluster.metadata["artifacts"]["matched-ward"]["selected"]["native_predict"] is False
    assert cluster.metadata["artifacts"]["full-kmeans"]["selected"]["native_predict"] is True
    full = cluster.table("full-kmeans-comparison.csv").query("role == 'selected'").iloc[0]
    assert (full["fit_rows"], full["evaluation_rows"], full["full_h2_davies_bouldin_rows"]) == (
        79330, 3000, 79330)
    assert cluster.metadata["representation"]["matrix"]["columns"] == 45
    assert cluster.table("cluster-sizes.csv").query(
        "group == 'full-kmeans' and role == 'selected'")["count"].sum() == 79330
    reduced = results.publication("reduction")
    outer = reduced.table("dimensions.csv").query("partition == 'outer_train'")
    assert outer.query("representation == 'pca'")["model_features"].tolist() == [15, 15]
    assert outer.query("representation == 'lda'")["model_features"].tolist() == [1]
    assert len(reduced.figures()) == 5
    assert manifest["development_recommendations"]["regression"]["recommended"] == "original"
    assert manifest["development_recommendations"]["classification"]["recommended"] == "incumbent_original"


def test_final_release_is_verified_and_matches_the_selected_artifacts(monkeypatch):
    evidence = results.final_publication()
    if evidence is None:
        pytest.skip("Verified final holdout aggregate publication is unavailable")

    def guard_private_reads(original):
        def guarded(path, *args, **kwargs):
            assert "phase7-final-holdout-v1" not in path.parts
            assert path.suffix != ".npz"
            assert path.name not in {"H2.csv", "test.csv", "authorization-scope.json"}
            return original(path, *args, **kwargs)
        return guarded

    monkeypatch.setattr(Path, "open", guard_private_reads(Path.open))
    monkeypatch.setattr(Path, "read_bytes", guard_private_reads(Path.read_bytes))
    assert len(evidence.files) == 19
    for name in evidence.files:
        evidence.read(name)
    for filename in ("scores.npz", "roster-target.npz", "user-approval.json"):
        with pytest.raises(results.ApplicationError, match="outside the verified aggregate index"):
            evidence.read(filename)

    records = results.representation_manifest()
    for task in results.SUPERVISED_TASKS:
        table = evidence.table(f"{task}-comparison.csv")
        assert table["final_holdout_rows"].nunique() == 1
        assert table["final_holdout_rows"].gt(0).all()
        selected = table.loc[table["selected_for_application"]]
        assert selected["pipeline_sha256"].tolist() == [inference.selected_entry(task, records)["pipeline"]["sha256"]]
        partitions, final = results.final_comparison(task, evidence)
        assert len(partitions) == len(final) == len(table)
        assert final["Selected by grouped CV"].sum() == 1


def test_descriptive_evidence_setting_takes_precedence(tmp_path, monkeypatch):
    setting = "CSE382_REGRESSION_RESULTS"
    old_location = tmp_path / "previous"
    new_location = tmp_path / "current"
    monkeypatch.delenv(setting, raising=False)
    monkeypatch.setenv(results.LEGACY_SETTINGS[setting], str(old_location))
    assert results.configured_path(setting, tmp_path) == old_location
    monkeypatch.setenv(setting, str(new_location))
    assert results.configured_path(setting, tmp_path) == new_location


def test_final_release_requires_explicit_opt_in(tmp_path, monkeypatch):
    for setting in ("CSE382_FINAL_HOLDOUT_RESULTS",
                    results.LEGACY_SETTINGS["CSE382_FINAL_HOLDOUT_RESULTS"]):
        monkeypatch.delenv(setting, raising=False)
    monkeypatch.setattr(results, "ROOT", tmp_path / "checkout")
    publication = tmp_path / results.PUBLICATIONS["final"][1]
    publication.mkdir(parents=True)
    (publication / "verification.json").write_text("{}", encoding="utf-8")
    assert results.final_publication() is None


@pytest.mark.parametrize("setting", ["CSE382_FINAL_HOLDOUT_RESULTS",
                                     results.LEGACY_SETTINGS["CSE382_FINAL_HOLDOUT_RESULTS"]])
def test_final_release_rejects_unverified_index(tmp_path, monkeypatch, setting):
    monkeypatch.delenv("CSE382_FINAL_HOLDOUT_RESULTS", raising=False)
    monkeypatch.setenv(setting, str(tmp_path))
    (tmp_path / "verification.json").write_text('{"status":"verified"}', encoding="utf-8")
    with pytest.raises(results.ApplicationError, match="Final holdout verification failed"):
        results.final_publication()


@pytest.mark.parametrize("task", results.SUPERVISED_TASKS)
def test_prediction_matches_verified_pipeline_without_fitting(task, manifest, monkeypatch):
    inferred = inference.selected_entry(task, manifest)
    record = inferred["pipeline"].copy()
    setting = f"CSE382_{task.upper()}_ARTIFACT"
    record["path"] = str(results.configured_path(setting, record["path"]).resolve())
    if not Path(record["path"]).is_file():
        pytest.skip(f"Verified local fitted pipeline unavailable for {task}")

    def fail_fit(*args, **kwargs):
        pytest.fail("Inference called fit or fit_transform.")

    for estimator in (Pipeline, ColumnTransformer, HistGradientBoostingRegressor,
                      HistGradientBoostingClassifier):
        monkeypatch.setattr(estimator, "fit", fail_fit)
    monkeypatch.setattr(Pipeline, "fit_transform", fail_fit)
    monkeypatch.setattr(ColumnTransformer, "fit_transform", fail_fit)

    def aggregate_only(original):
        def guarded(path, *args, **kwargs):
            assert path.name not in {"H2.csv", "train.csv", "val.csv", "test.csv", "assignments.csv"}
            assert "holdout" not in str(path).lower()
            return original(path, *args, **kwargs)
        return guarded

    monkeypatch.setattr(Path, "read_bytes", aggregate_only(Path.read_bytes))
    monkeypatch.setattr(Path, "open", aggregate_only(Path.open))
    reference = trusted_pipeline(record)
    inference.clear_loaded_models()
    model = inference.load_selected(task)
    assert inference.load_selected(task) is model
    assert type(model[-1]) is (HistGradientBoostingRegressor if task == "regression"
                               else HistGradientBoostingClassifier)
    assert model[-1].max_iter == (200 if task == "regression" else 100)
    assert model[-1].learning_rate == 0.05 and model[-1].early_stopping is False
    assert "Direct" in inference.booking_categories(task, model)["MarketSegment"]
    for booking in (*RAW_EXAMPLES, RAW_EXAMPLES[0] | {"Agent": "",
                                                       "MarketSegment": "Unseen demo segment"}):
        inputs = prepare_inference_frame(booking, task, version=CONFIRMATION_V1)
        result = inference.score_booking(task, model, booking)
        if task == "regression":
            assert result["predicted_adr"] == pytest.approx(reference.predict(inputs)[0], abs=1e-10)
        else:
            index = list(reference.classes_).index(1)
            expected = reference.predict_proba(inputs)[0][index]
            assert result["cancel_probability"] == pytest.approx(expected, abs=1e-12)
            assert result["predicted_canceled"] == int(expected >= 0.5)


def test_inclusive_threshold_through_booking_score(monkeypatch):
    for value, expected in ((np.nextafter(0.5, 0), 0), (0.5, 1), (np.nextafter(0.5, 1), 1)):
        probability = np.array([value])
        monkeypatch.setattr("src.dimensionality_reduction.models.score_values", lambda *_: probability)
        result = inference.score_booking("classification", None, RAW_EXAMPLES[0])
        assert result["cancel_probability"] == value
        assert result["predicted_canceled"] == expected
        assert cancellation_decisions(probability)[0] == expected


@pytest.mark.parametrize(("override", "message"), [
    ({"Meal": ""}, "Meal is required"),
    ({"ADR": 199}, "Unsupported booking fields"),
    ({"LeadTime": -1}, "LeadTime must be between"),
    ({"LeadTime": 1.5}, "whole number"),
    ({"ArrivalDateYear": None}, "ArrivalDateYear is required"),
    ({"ArrivalDateMonth": "August", "ArrivalDateDayOfMonth": 32}, "invalid booking"),
    ({"ArrivalDateMonth": "February", "ArrivalDateDayOfMonth": 30}, "Invalid arrival date"),
    ({"ArrivalDateMonth": "Smarch"}, "English month"),
    ({"Agent": "A-1"}, "nonnegative integer"),
])
def test_invalid_bookings(override, message):
    with pytest.raises(results.ApplicationError, match=message):
        inference.score_booking("regression", None, RAW_EXAMPLES[0] | override)


def test_media_index_and_corrupt_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("CSE382_CLUSTERING_RESULTS", str(tmp_path))
    with pytest.raises(results.ApplicationError, match="manifest.json.*CSE382_CLUSTERING_RESULTS"):
        results.publication("clustering")
    (tmp_path / "manifest.json").write_text("broken JSON", encoding="utf-8")
    with pytest.raises(results.ApplicationError, match="SHA-256 mismatch"):
        results.publication("clustering")


def test_missing_and_changed_evidence(manifest, tmp_path, monkeypatch):
    source = results.publication("classification")
    (tmp_path / "verification.json").write_bytes((source.directory / "verification.json").read_bytes())
    monkeypatch.setenv("CSE382_CLASSIFICATION_RESULTS", str(tmp_path))
    evidence = results.publication("classification")
    with pytest.raises(results.ApplicationError, match="outside the verified aggregate index"):
        evidence.table("row-predictions.csv")
    with pytest.raises(results.ApplicationError, match="Cannot read.*CSE382_CLASSIFICATION_RESULTS"):
        evidence.table("validation_comparison.csv")
    (tmp_path / "validation_comparison.csv").write_text("unexpected,columns", encoding="utf-8")
    with pytest.raises(results.ApplicationError, match="SHA-256 mismatch"):
        evidence.table("validation_comparison.csv")


def test_missing_and_untrusted_artifacts(manifest, tmp_path, monkeypatch):
    path = tmp_path / "artifact.joblib"
    monkeypatch.setenv("CSE382_REGRESSION_ARTIFACT", str(path))
    with pytest.raises(results.ApplicationError, match="CSE382_REGRESSION_ARTIFACT"):
        inference.load_selected("regression")
    path.write_bytes(b"substituted file")
    monkeypatch.setattr("joblib.load", lambda *args: pytest.fail("Unchecked artifact was deserialized."))
    with pytest.raises(results.ApplicationError, match="SHA-256 mismatch"):
        inference.load_selected("regression")
    assert len(results.publication("regression").table("validation-comparison.csv")) == 7


def test_incompatible_environment_and_schema(manifest, monkeypatch):
    monkeypatch.setattr(inference, "python_version", lambda: "0.0")
    with pytest.raises(results.ApplicationError, match="require python .*found 0.0"):
        inference.load_selected("classification")
    incompatible = manifest | {"inference": manifest["inference"] | {"feature_contract": "other"}}
    with pytest.raises(results.ApplicationError, match="Unsupported booking schema"):
        inference.selected_entry("classification", incompatible)


def test_cluster_and_training_cli_render_without_launching_training(capsys, monkeypatch):
    from argparse import ArgumentParser

    from src.application import commands

    parser = ArgumentParser()
    register_commands(parser.add_subparsers(dest="command"))
    monkeypatch.setattr(commands, "run_module", lambda *args: pytest.fail("Training started automatically."))
    training = parser.parse_args(["train", "--task", "regression"])
    assert training.handler(training) == 0
    assert "src.regression.experiment --help" in capsys.readouterr().out
    monkeypatch.setattr(commands, "clustering_results", lambda algorithm: print(algorithm))
    cluster = parser.parse_args(["cluster", "--view", "--algorithm", "agglomerative"])
    assert cluster.handler(cluster) == 0
    assert capsys.readouterr().out.strip() == "agglomerative"


def test_scoring_cli_and_legacy_results(manifest, tmp_path, capsys):
    from main import main

    booking = tmp_path / "booking.json"
    booking.write_text(json.dumps(RAW_EXAMPLES[0]), encoding="utf-8-sig")
    for task in results.SUPERVISED_TASKS:
        record = inference.selected_entry(task, manifest)["pipeline"]
        path = results.configured_path(f"CSE382_{task.upper()}_ARTIFACT", record["path"])
        if not path.is_file():
            pytest.skip(f"Verified local fitted pipeline unavailable for {task}")
        assert main(["predict", "--task", task, "--booking", str(booking)]) == 0
        assert json.loads(capsys.readouterr().out) == inference.score_booking(
            task, inference.load_selected(task), RAW_EXAMPLES[0]
        )
    old = tmp_path / "clustering"
    old.mkdir()
    (old / "evaluation_metrics.json").write_text('{"silhouette_score": 0.25}', encoding="utf-8")
    assert main(["cluster", "--view", "--outputs", str(tmp_path)]) == 0
    assert "silhouette_score" in capsys.readouterr().out
