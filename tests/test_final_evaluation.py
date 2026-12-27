"""Exercise Phase 7 with synthetic archives only."""

import json
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from src.classification.experiment import pipeline as classification_pipeline
from src.dimensionality_reduction.models import RAW_EXAMPLES
from src.evaluation import final_evidence as ev
from src.evaluation import final_holdout as final
from src.evaluation import final_protocol as protocol
from src.features import feature_columns
from src.preprocessing.development import fingerprints
from src.preprocessing.io import file_sha256
from src.preprocessing.pipelines import prepare_inference_frame
from src.regression.experiment import pipeline as regression_pipeline


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    local = tmp_path / "private"
    local.mkdir()
    reports = tmp_path / "reports"
    manifest_path = tmp_path / "manifest.json"
    monkeypatch.setattr(protocol, "REPORTS", reports)
    monkeypatch.setattr(protocol, "MANIFEST", manifest_path)
    monkeypatch.setattr(protocol, "account", lambda: "synthetic\\operator")
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    isolation = protocol.isolation_root(local)
    isolation.mkdir(parents=True)
    workspace = isolation / protocol.RUN_ID
    folder, run = workspace / "authorization", workspace / "run"
    manifest = {
        "schema": protocol.RUN_ID, "native_threads": 1, "grouping": "predictor-groups-v1",
        "tasks": {}, "artifacts": {}, "evidence_sha256": {}, "reporting": [],
        "figures": {"adr_boundaries": [0, 25, 100], "residual_boundaries": [-10, 0, 10],
                    "minimum_display_cell": 2, "curve_steps": 10},
    }
    bookings = [dict(RAW_EXAMPLES[i % 2], LeadTime=i * 7) for i in range(6)]
    groups = ["old-a", "old-a", "old-b", "old-c", "old-c", "old-d"]
    targets = {"regression": [0.0, 22.75, 30.0, 75.0, 100.0, 17.0],
               "classification": [0, 1, 0, 0, 1, 1]}
    for task, target in protocol.TASKS.items():
        engineered = prepare_inference_frame(bookings, task, version="confirmation-v1")
        engineered["GroupId"] = groups
        engineered[target] = targets[task]
        archive = local / f"synthetic-{task}.csv"
        engineered.to_csv(archive, index=False)
        archive_stat = archive.stat()
        archive_attestation = {
            "scope": "predictor-only-holdout-isolation", "task": task, "run_id": protocol.ISOLATION,
            "contract": "confirmation-v1", "protocol": "predictor-groups-v1", "custodian": "Mohamed",
            "holdout_path": str(archive), "holdout_size_bytes": archive_stat.st_size,
            "holdout_mtime_ns": archive_stat.st_mtime_ns, "holdout_rows": len(groups),
            "holdout_roster_sha256": final.sequence_digest(f"{i}:{g}" for i, g in enumerate(groups)),
            "membership_attestation_ref": "synthetic attestation",
        }
        old_approval = isolation / f"{task}-approved-isolation.json"
        final.write_json(old_approval, archive_attestation)
        old_integrity = isolation / f"{task}-isolation" / "custodian-only-integrity.json"
        old_integrity.parent.mkdir()
        final.write_json(old_integrity, {
            "approval_sha256": file_sha256(old_approval), "roster_sha256": archive_attestation["holdout_roster_sha256"],
            "ordered_holdout_projection_sha256": final.sequence_digest(fingerprints(engineered, task)),
        })
        fields = feature_columns(task, "confirmation-v1")
        manifest["tasks"][task] = {
            "rows": len(groups), "training_rows": len(groups), "validation_rows": 2, "columns": fields,
            "prior_approval_sha256": file_sha256(old_approval), "prior_integrity_sha256": file_sha256(old_integrity),
        }
        family = "ridge" if task == "regression" else "logistic_regression"
        build = regression_pipeline if task == "regression" else classification_pipeline
        model = build(family, {}).fit(engineered[fields], targets[task])
        path = local / f"{family}.joblib"
        joblib.dump(model, path)
        manifest["artifacts"][family] = {
            "id": family, "task": task, "label": family, "family": family, "identity": protocol.pipeline_identity(model),
            "path": path.name, "sha256": file_sha256(path),
        }
        manifest["reporting"].append({
            "artifact": family, "label": family, "representation": "Original", "selected_for_application": True,
            "fit_seconds": 0, "cv": {"metric_mean": 0.5}, "validation": {"metric": 0.4},
        })
    manifest["reporting"].append(manifest["reporting"][-1] | {"label": "identical alias"})
    final.write_json(manifest_path, manifest)
    manifest["manifest_sha256"] = file_sha256(manifest_path)
    monkeypatch.setattr(protocol, "load_protocol", lambda: manifest)
    return local, manifest, folder, run


def write_approvals(folder, roles=("user", "custodian")):
    scope_hash = file_sha256(folder / "authorization-scope.json")
    for role in roles:
        final.write_json(folder / f"{role}-approval.json", {
            "role": role, "approver": "Fixture user" if role == "user" else "Mohamed",
            "scope_sha256": scope_hash, "written_record_ref": f"synthetic reference for {role}",
            "statement": protocol.STATEMENT,
        })


def request():
    return final.main(["request", "--operator", "Fixture operator", "--recipients", "Fixture recipient"])


@pytest.mark.parametrize("present", [(), ("user",), ("custodian",)])
def test_each_missing_approval_stops_before_reading_archives(scenario, monkeypatch, capsys, present):
    _, _, folder, run = scenario
    assert request() == 0
    write_approvals(folder, present)

    def unexpected(*args, **kwargs):
        pytest.fail("No archive projection or scoring is allowed before both approvals")

    monkeypatch.setattr(final, "projected_archive", unexpected)
    assert final.main(["initialize"]) == 1
    assert final.main(["score"]) == 1
    expected = "user" if "user" not in present else "custodian"
    assert f"Missing written {expected} approval" in capsys.readouterr().err
    assert not run.exists()


def test_wrong_account_and_substituted_approval_are_rejected(scenario, monkeypatch):
    _, _, folder, _ = scenario
    assert request() == 0
    write_approvals(folder)
    monkeypatch.setattr(protocol, "account", lambda: "another-account")
    assert final.main(["authorize"]) == 1
    monkeypatch.setattr(protocol, "account", lambda: "synthetic\\operator")
    path = folder / "custodian-approval.json"
    entry = protocol.read_json(path)
    entry["written_record_ref"] = "synthetic reference for user"
    path.write_text(json.dumps(entry), encoding="utf-8")
    assert final.main(["authorize"]) == 1


def test_correct_artifact_load_and_integrity(scenario, monkeypatch):
    local, manifest, _, _ = scenario
    record = manifest["artifacts"]["ridge"]
    fields = manifest["tasks"]["regression"]["columns"]
    assert isinstance(protocol.load_pipeline(local, record, fields), Pipeline)
    changed_identity = record["identity"] | {"preprocessed_width": 999}
    with pytest.raises(ValueError, match="preprocessing"):
        protocol.load_pipeline(local, record | {"identity": changed_identity}, fields)

    def unexpected(*args, **kwargs):
        pytest.fail("Unverified bytes must never be deserialized")

    monkeypatch.setattr(joblib, "load", unexpected)
    with pytest.raises(ValueError, match="Missing fitted artifact"):
        protocol.load_pipeline(local, record | {"path": "missing.joblib"}, fields)
    with (local / record["path"]).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        protocol.load_pipeline(local, record, fields)


def test_regression_metrics():
    values = ev.evaluate("regression", np.array([0.0, 2.0, 4.0]), np.array([1.0, 2.0, 3.0]))
    assert values["mae"] == pytest.approx(2/3)
    assert values["mse"] == pytest.approx(2/3)
    assert values["rmse"] == pytest.approx(np.sqrt(2/3))
    assert values["r2"] == pytest.approx(0.75)
    assert values["mean_residual_actual_minus_predicted"] == 0


def test_positive_class_probability_and_inclusive_threshold():
    class Reversed:
        classes_ = [1, 0]

        def predict_proba(self, frame):
            positive = np.array([0.1, 0.5, 0.9, 0.4])
            return np.column_stack((positive, 1 - positive))

    probability = ev.score_pipeline("classification", Reversed(), pd.DataFrame(index=range(4)))
    np.testing.assert_array_equal(probability, [0.1, 0.5, 0.9, 0.4])
    np.testing.assert_array_equal(ev.private_decisions("classification", probability), [0, 1, 1, 0])
    values = ev.evaluate("classification", np.array([0, 0, 1, 1]), probability)
    for key in ("accuracy", "precision", "recall", "f1"):
        assert values[key] == pytest.approx(0.5)
    assert values["roc_auc"] == pytest.approx(0.75)
    assert values["average_precision"] == pytest.approx(5/6)
    assert [values[key] for key in ("tn", "fp", "fn", "tp")] == [1, 1, 1, 1]


def test_constant_score_curve_uses_grouped_threshold_points():
    actual = np.array([0, 1, 0, 0])
    probability = np.full(4, 0.3)
    fpr, recall, precision = ev.classification_curves(actual, probability, [1, 0.5, 0.3, 0])
    np.testing.assert_array_equal(fpr, [0, 0, 0, 1, 1])
    np.testing.assert_array_equal(recall, fpr)
    np.testing.assert_array_equal(precision, [1, 1, 1, 0.25, 0.25])


@pytest.mark.parametrize(("task", "actual", "scores"), [
    ("regression", [0, 1], [1]),
    ("regression", [-1, 1], [1, 1]),
    ("regression", [0, 1], [np.nan, 1]),
    ("classification", [0, 1], [0.4, 1.1]),
    ("classification", [0, 2], [0.4, 0.8]),
    ("classification", [0, 0], [0.4, 0.8]),
])
def test_invalid_labels_or_prediction_output(task, actual, scores):
    with pytest.raises(ValueError):
        ev.evaluate(task, np.array(actual), np.array(scores))


def test_archive_order_and_schema_fail_closed(scenario):
    local, manifest, _, _ = scenario
    record = protocol.archive_attestations(local, manifest)["regression"]
    fields = manifest["tasks"]["regression"]["columns"]
    frame, groups, actual = final.projected_archive(record, "regression", fields, target="ADR")
    assert frame.columns.tolist() == fields and frame.index.equals(pd.RangeIndex(6))
    assert groups[0] == groups[1]
    assert actual.tolist()[:2] == [0.0, 22.75]
    with pytest.raises(ValueError, match="attestation failed"):
        final.projected_archive(record | {"holdout_roster_sha256": "0" * 64}, "regression", fields)
    with pytest.raises(ValueError, match="attestation failed"):
        final.projected_archive(record | {"projection_sha256": "0" * 64}, "regression", fields)
    with pytest.raises(ValueError, match="attestation failed"):
        final.projected_archive(record, "regression", [*fields, "missing field"])
    with pytest.raises(ValueError, match="positions changed"):
        ev.score_pipeline("regression", None, frame.iloc[::-1])


def test_no_targets_requested_until_both_predictor_projections_pass(scenario, monkeypatch):
    local, manifest, _, _ = scenario
    attestations = protocol.archive_attestations(local, manifest)
    seen = []

    def fail_on_second(attestation, task, columns, *, target=None):
        assert target is None
        seen.append(task)
        if task == "classification":
            raise ValueError("synthetic mismatch")

    monkeypatch.setattr(final, "projected_archive", fail_on_second)
    with pytest.raises(ValueError, match="synthetic mismatch"):
        final.authorized_inputs({"archive_attestations": attestations}, manifest)
    assert seen == ["regression", "classification"]


def test_synthetic_end_to_end_uses_no_fit_and_publishes_only_aggregate(scenario, monkeypatch):
    _, _, folder, run = scenario
    assert request() == 0
    write_approvals(folder)
    assert final.main(["initialize"]) == 0

    def unexpected(*_args, **_kwargs):
        pytest.fail("Final scoring must never fit a model or transformer")

    for cls in (Pipeline, ColumnTransformer):
        monkeypatch.setattr(cls, "fit", unexpected)
        monkeypatch.setattr(cls, "fit_transform", unexpected)
    for cls in (Ridge, LogisticRegression, SimpleImputer):
        monkeypatch.setattr(cls, "fit", unexpected)
    assert final.main(["score"]) == 0
    assert final.main(["score"]) == 1
    monkeypatch.setattr(final, "authorized_inputs", unexpected)
    assert final.main(["verify"]) == 0
    assert final.main(["publish"]) == 0
    destination = protocol.REPORTS / "aggregate-final-holdout"
    assert {f.name for f in destination.iterdir()} == {
        "classification-comparison.csv", "regression-comparison.csv", "metrics.json",
        "logistic_regression.png", "ridge.png", "verification.json",
    }
    values = protocol.read_json(destination / "metrics.json")["comparison"]
    assert "final_holdout_rmse" in values[0]
    assert values[1]["final_holdout_roc_auc"] == values[2]["final_holdout_roc_auc"]
    assert "group_id" not in json.dumps(values) and "old-a" not in json.dumps(values)
    assert (run / "cohorts/classification/roster-target.npz").is_file()
    assert (run / "predictions/logistic_regression/scores.npz").is_file()
    (destination / "metrics.json").write_text("{}", encoding="utf-8")
    assert final.main(["publish"]) == 1


def test_failed_attempt_resumes_only_missing_predictions(scenario, monkeypatch):
    _, _, folder, run = scenario
    assert request() == 0
    write_approvals(folder)
    assert final.main(["initialize"]) == 0
    real_score = ev.score_pipeline
    attempts = []

    def interrupt(task, *args):
        attempts.append(task)
        if attempts == ["regression", "classification"]:
            raise ValueError("synthetic interrupted prediction")
        return real_score(task, *args)

    monkeypatch.setattr(ev, "score_pipeline", interrupt)
    assert final.main(["score"]) == 1
    assert final.main(["score"]) == 1
    assert attempts == ["regression", "classification"]
    receipt = folder / "recovery-0001.json"
    final.write_json(receipt, {
        "custodian": "Mohamed", "statement": protocol.RECOVERY_STATEMENT,
        "scope_sha256": file_sha256(folder / "authorization-scope.json"),
        "failed_attempt_sha256": file_sha256(run / "attempts/attempt-0001.json"),
        "failure": "synthetic interrupted prediction", "written_record_ref": "synthetic recovery reference",
    })
    assert final.main(["score", "--recovery-record", str(receipt)]) == 0
    assert attempts == ["regression", "classification", "classification"]
    assert final.main(["verify"]) == 0
    with (run / "predictions/ridge/scores.npz").open("ab") as stream:
        stream.write(b"changed")
    assert final.main(["verify"]) == 1
