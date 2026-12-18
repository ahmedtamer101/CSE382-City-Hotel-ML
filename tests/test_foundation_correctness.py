"""Independent fixtures for the confirmation-time contracts and executable boundaries."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from src.classification.check_against_transformed import compare_transforms
from src.classification.data import load_split, split_xy
from src.classification.evaluate import compute_metrics
from src.classification.models import get_baseline_models
from src.classification.predict import cancellation_decisions, positive_probability, predict_frame
from src.classification.preprocessing import build_pipeline, prepare_frame
from src.features import add_features, feature_columns
from src.features.feature_sets import CONFIRMATION_V1
from src.preprocessing import build_preprocessor, prepare_inference_frame
from src.preprocessing.cleaning import clean_training_data, load_raw, standardize, validate_schema
from src.preprocessing.development import confirmation_inputs, fingerprints, grouped_folds, load_development
from src.preprocessing.io import DEVELOPMENT_SCOPE, file_sha256, publish_run, read_manifest
from src.preprocessing.run import export_development
from src.preprocessing.split import split_summary
from src.regression.regression_baseline import fit_transformed, regression_metrics, run_corrected, run_transformed
from tests.test_classification import _fake_task_frame


def _manifest(root, task, parts, representation="engineered"):
    files = {}
    for name, frame in parts.items():
        path = root / f"{name}.csv"
        frame.to_csv(path, index=False)
        files[name] = {"path": path.name, "sha256": file_sha256(path)}
    manifest = root / "dev.json"
    manifest.write_text(json.dumps({"scope": DEVELOPMENT_SCOPE, "task": task,
                                    "representation": representation, "files": files}),
                        encoding="utf-8")
    return manifest


@pytest.mark.parametrize("marker", [None, np.nan, pd.NA, "", " n/a ", "NULL", "None", "<NA>"])
def test_absent_ids_remain_absent_until_encoding(marker):
    raw = {"Agent": marker, "Company": pd.NA, "ArrivalDateMonth": "January"}
    normalized = standardize(pd.DataFrame([raw]))
    assert normalized.loc[0, ["Agent", "Company"]].isna().all()
    legacy = prepare_inference_frame(raw, "classification")
    assert legacy[["HasAgent", "HasCompany"]].iloc[0].tolist() == [0, 0]
    assert pd.isna(prepare_frame(legacy, columns=tuple(legacy.columns))["Agent"].iat[0])


def test_legacy_saved_transformer_accepts_mask_and_preserves_absent_agent_level(tmp_path):
    X = pd.DataFrame({"Agent": [None, 9, 9, None]})
    y = [1, 0, 0, 1]
    pipe = Pipeline([
        ("prepare", FunctionTransformer(prepare_frame)),
        ("cols", ColumnTransformer([("cat", OneHotEncoder(), ["Agent"])])),
        ("clf", LogisticRegression()),
    ]).fit(X, y)
    assert pipe.named_steps["cols"].named_transformers_["cat"].categories_[0].tolist() == ["9", "None"]
    joblib.dump(pipe, tmp_path / "legacy_shape.joblib")
    predictions = predict_frame(X, "legacy_shape", artifact_dir=tmp_path)
    assert predictions.predicted_canceled.tolist() == y


def test_raw_classification_manifest_can_omit_adr_and_stay_columns(tmp_path, fake_h2):
    raw = fake_h2.iloc[:16].assign(Adults=1, LeadTime=np.arange(16))
    clean_inputs = raw.drop(columns=["ADR", "StaysInWeekendNights", "StaysInWeekNights"])
    path = _manifest(tmp_path, "classification", {"train": clean_inputs.iloc[:8],
                                                 "val": clean_inputs.iloc[8:]}, "raw")
    data = load_development(path, "classification")
    assert len(data.X) == len(clean_inputs)
    engineered = prepare_inference_frame(clean_inputs, "classification", version=CONFIRMATION_V1)
    pd.testing.assert_frame_equal(data.X, engineered)
    pd.testing.assert_frame_equal(engineered, confirmation_inputs(engineered, "classification"))


def test_regression_corrected_local_artifact_reloads_with_raw_parity(tmp_path, fake_h2):
    source = fake_h2.iloc[:32].assign(Adults=1, LeadTime=np.arange(32), ADR=100.,
                                     StaysInWeekNights=1)
    source = source.drop(columns="IsCanceled")
    path = _manifest(tmp_path, "regression", {"train": source.iloc[:16],
                                             "val": source.iloc[16:]}, "raw")
    output = tmp_path / "run"
    run_corrected(path, output, cv_folds=0)
    model = joblib.load(output / "linear_regression.joblib")
    raw = source.iloc[[0, 2, 5]]
    engineered = prepare_inference_frame(raw, "regression", version=CONFIRMATION_V1)
    pd.testing.assert_frame_equal(engineered, confirmation_inputs(engineered, "regression"))
    np.testing.assert_allclose(model.predict(engineered), [100., 100., 100.])


@pytest.mark.parametrize("identifier", ["bad", "9.2", 9.75, -2, "inf", "1_2", True])
@pytest.mark.parametrize("column", ["Agent", "Company"])
def test_bad_ids_have_field_errors(identifier, column):
    with pytest.raises(ValueError, match=column):
        prepare_inference_frame({column: identifier}, "classification")


def test_id_normalization_is_lossless_and_csv_refit_consistent(tmp_path):
    raw = pd.DataFrame({"Agent": [" 09.00 ", None, "9007199254740993"], "Company": [20.0, None, 21]})
    normalized = standardize(raw)
    assert normalized.Agent.dropna().tolist() == ["9", "9007199254740993"]
    assert normalized.Company.dropna().tolist() == ["20", "21"]
    pd.testing.assert_frame_equal(standardize(normalized), normalized)

    original = _fake_task_frame(n=30).drop(columns=["IsCanceled", "GroupId"])
    original["Agent"] = ["9", "14", "None"] * 10
    path = tmp_path / "train.csv"
    original.to_csv(path, index=False)
    original["Agent"] = ["9", "14", None] * 10
    reloaded = pd.read_csv(path).assign(Agent=[9.0, 14.0, np.nan] * 10)
    before = build_preprocessor("classification").fit(original)
    after = build_preprocessor("classification").fit(reloaded)
    np.testing.assert_array_equal(before.get_feature_names_out(), after.get_feature_names_out())
    np.testing.assert_allclose(before.transform(original), after.transform(reloaded), atol=1e-12)


def test_missing_optional_inputs_for_all_existing_families_and_trusted_reload(tmp_path, monkeypatch):
    features, y, _ = split_xy(_fake_task_frame(n=72))
    records = pd.DataFrame([{"LeadTime": 8}, {"Agent": "009.0"}, {"Company": 20},
                            {"Agent": 99999, "Meal": "unseen"}], index=[3, 3, 4, 8])
    engineered = prepare_inference_frame(records, "classification")
    assert engineered.HasAgent.tolist() == [0, 1, 0, 1]
    assert engineered.HasCompany.tolist() == [0, 0, 1, 0]
    assert list(engineered.columns) == feature_columns("classification")
    for name, estimator in get_baseline_models(jobs=1).items():
        pipe = build_pipeline(estimator).fit(features, y)
        joblib.dump(pipe, tmp_path / f"{name}.joblib")
    def forbidden_fit(*args, **kwargs):
        pytest.fail("Inference must use the fitted pipeline")
    monkeypatch.setattr(Pipeline, "fit", forbidden_fit)
    for name in get_baseline_models():
        batch = predict_frame(records, name, artifact_dir=tmp_path, raw=True)
        manual = predict_frame(engineered, name, artifact_dir=tmp_path)
        single = predict_frame(records.iloc[[0]], name, artifact_dir=tmp_path, raw=True)
        pd.testing.assert_frame_equal(batch, manual)
        np.testing.assert_allclose(single.cancel_probability, batch.cancel_probability.iloc[:1])
        assert batch.index.tolist() == [3, 3, 4, 8]
        assert batch.cancel_probability.between(0, 1).all()


def test_engineered_validation_rejects_missing_features_and_negative_counts():
    X = _fake_task_frame(n=20)
    pipe = build_pipeline(LogisticRegression()).fit(X, X.IsCanceled)
    with pytest.raises(ValueError, match="Meal"):
        pipe.predict(X.drop(columns="Meal"))
    with pytest.raises(ValueError, match="LeadTime must be nonnegative"):
        pipe.predict(X.assign(LeadTime=-1))


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_corrected_contract_ignores_targets_and_lifecycle_fields(task, fake_h2):
    forbidden = {"ADR", "IsCanceled", "ReservationStatus", "ReservationStatusDate", "DepositType",
                 "Country", "DaysInWaitingList", "AssignedRoomType", "BookingChanges",
                 "RequiredCarParkingSpaces", "TotalOfSpecialRequests", "HasCompany",
                 "PreviousCancellations", "PreviousBookingsNotCanceled", "GroupId", "StaysInWeekNights"}
    raw = fake_h2.iloc[:30]
    expected = ["ArrivalMonthSin", "ArrivalMonthCos", "LeadTime", "HasAgent", "Meal", "MarketSegment",
                "DistributionChannel", "ReservedRoomType", "Agent", "ArrivalDayOfWeek"]
    for c in forbidden:
        raw = raw.assign(**{c: "outcome sentinel"})
    actual = prepare_inference_frame(raw, task, version=CONFIRMATION_V1)
    assert list(actual.columns) == expected
    pd.testing.assert_frame_equal(
        actual, prepare_inference_frame(fake_h2.iloc[:30], task, version=CONFIRMATION_V1),
    )
    y = np.arange(len(actual)) % 2
    if task == "classification":
        fitted = build_pipeline(LogisticRegression(), version=CONFIRMATION_V1).fit(actual, y)
        assert set(fitted.named_steps["cols"].feature_names_in_) == set(expected)
    else:
        fitted = build_preprocessor(task, version=CONFIRMATION_V1).fit(actual.assign(ADR=y))
        assert not any("ADR" in name for name in fitted.get_feature_names_out())


def test_task_eligibility_depends_on_adr_only_for_regression(fake_h2):
    raw = fake_h2.iloc[:6].assign(ADR=[-1, 1001, np.nan, 1000, 0, 42],
                                  Adults=1, Children=0, Babies=0,
                                  StaysInWeekendNights=0, StaysInWeekNights=[1, 1, 1, 1, 1, 0])
    reg, _ = clean_training_data(raw, task="regression", regression_min_nights=1)
    assert reg.ADR.tolist() == [1000, 0]
    cls, _ = clean_training_data(raw, task="classification")
    cluster, _ = clean_training_data(raw, task="clustering")
    assert len(cls) == len(cluster) == 6
    assert cls.ADR.isna().sum() == 1
    assert cls.iloc[-1].StaysInWeekNights == 0


def test_source_schema_and_unknown_are_explicit(tmp_path, fake_h2):
    with pytest.raises(ValueError, match="Duplicate"):
        validate_schema(pd.concat([fake_h2, fake_h2[["ADR"]]], axis=1))
    with pytest.raises(ValueError, match="source order"):
        validate_schema(fake_h2[fake_h2.columns[::-1]])
    path = tmp_path / "alternate.csv"
    fake_h2.to_csv(path, index=False)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_raw(path)
    safe = load_raw(path, allow_alternate=True, columns=["LeadTime"])
    assert list(safe) == ["LeadTime"]
    with pytest.raises(ValueError, match="Invalid arrival date"):
        standardize(pd.DataFrame({"ArrivalDateYear": [2017], "ArrivalDateMonth": ["February"],
                                  "ArrivalDateDayOfMonth": [30]}))
    with pytest.raises(ValueError, match="Adults"):
        standardize(pd.DataFrame({"Adults": [0.5]}))
    with pytest.raises(ValueError, match="LeadTime"):
        standardize(fake_h2.assign(LeadTime=np.nan), require_booking_fields=True)
    raw = fake_h2.iloc[:2].assign(Adults=0, Babies=0, Children=[np.nan, 0],
                                  StaysInWeekNights=[np.nan, 0], StaysInWeekendNights=0)
    engineered = add_features(standardize(raw), preserve_unknown=True)
    np.testing.assert_array_equal(engineered.TotalGuests, [np.nan, 0])
    np.testing.assert_array_equal(engineered.HasKids, [np.nan, 0])
    np.testing.assert_array_equal(engineered.WeekendNightRatio, [np.nan, 0])


def test_grouped_development_protocol_keeps_identical_vectors_and_fits_inside_folds(tmp_path, fake_h2):
    task = "classification"
    raw = fake_h2.iloc[:40].copy()
    raw["LeadTime"] = np.arange(1, 41)
    X = prepare_inference_frame(raw, task, version=CONFIRMATION_V1)
    first = X.assign(IsCanceled=0, GroupId=np.arange(len(X)))
    second = X.assign(IsCanceled=1, GroupId=np.arange(len(X), 2 * len(X)))
    key = first.Agent.first_valid_index()
    second.loc[key, "Agent"] = first.loc[key, "Agent"] + ".0"
    path = _manifest(tmp_path, task, {"train": first, "val": second})
    data = load_development(path, task)
    a, b = data.split(task)
    for expected, observed in zip((a, b), data.split(task)):
        np.testing.assert_array_equal(expected, observed)
    assert len(set(data.groups)) == 40
    assert not set(data.groups[a]) & set(data.groups[b])
    np.testing.assert_array_equal(data.groups[:40], data.groups[40:])
    assert not set(data.X.iloc[a].astype(object).fillna("_").itertuples(index=False, name=None)) & set(
        data.X.iloc[b].astype(object).fillna("_").itertuples(index=False, name=None),
    )
    assert np.array_equal(data.groups, fingerprints(data.X.assign(ADR=0), task))
    export_development(path, task, tmp_path / "export", transformed=True)
    assert (tmp_path / "export" / "manifest.json").exists()
    assert not (tmp_path / "export" / "test.csv").exists()
    for train, held in grouped_folds(task, data.y[a], data.groups[a], folds=5):
        tr, va = a[train], a[held]
        assert set(data.groups[tr]).isdisjoint(data.groups[va])
        pipe = clone(build_pipeline(LogisticRegression(), version=CONFIRMATION_V1)).fit(data.X.iloc[tr], data.y[tr])
        fitted = pipe.named_steps["cols"].named_transformers_["skew"].named_steps["scale"]
        independently_log_mean = float(np.log1p(data.X.iloc[tr].LeadTime).mean())
        assert fitted.mean_[0] == pytest.approx(independently_log_mean)
    with pytest.raises(ValueError, match="Each class"):
        grouped_folds(task, np.zeros(40), np.arange(40), folds=5)


def test_holdout_is_rejected_before_either_csv_is_opened(tmp_path, monkeypatch):
    p = _manifest(tmp_path, "classification", {"train": pd.DataFrame({"X": [1]}),
                                              "val": pd.DataFrame({"X": [1]})})
    config = json.loads(p.read_text())
    config["files"]["val"]["path"] = "test.csv"
    p.write_text(json.dumps(config))
    def forbidden_read(*args):
        pytest.fail("A malformed manifest must fail before either CSV opens")
    monkeypatch.setattr(Path, "read_bytes", forbidden_read)
    with pytest.raises(ValueError, match="Holdout path"):
        read_manifest(p, "classification")
    with pytest.raises(ValueError, match="train and val"):
        load_split("test", tmp_path)
    with pytest.raises(ValueError, match="development"):
        split_summary(pd.DataFrame({"Split": ["test"]}))


def test_checked_manifest_rejects_updated_bytes(tmp_path):
    p = _manifest(tmp_path, "classification", {"train": pd.DataFrame({"X": [1]}),
                                              "val": pd.DataFrame({"X": [2]})})
    (tmp_path / "val.csv").write_text("X\n7\n", encoding="utf-8")
    with pytest.raises(ValueError, match="val development SHA-256 mismatch"):
        read_manifest(p, "classification")


def test_atomic_publish_keeps_prior_result_and_discards_failed_staging(tmp_path):
    destination = tmp_path / "run"
    with pytest.raises(RuntimeError), publish_run(destination) as stage:
        (stage / "partial.csv").touch()
        raise RuntimeError("simulated failure")
    assert not list(tmp_path.iterdir())
    with publish_run(destination) as stage:
        (stage / "complete").write_text("first run")
    with pytest.raises(FileExistsError), publish_run(destination):
        pytest.fail("Existing destination should be refused")
    assert (destination / "complete").read_text() == "first run"


def test_classification_metrics_use_label_lookup_inclusive_ties_and_ap():
    class ReverseClasses:
        classes_ = np.array([1, 0])
        def predict_proba(self, frame):
            return np.array([[.5, .5], [.2, .8]])
    np.testing.assert_array_equal(cancellation_decisions(positive_probability(ReverseClasses(), None)), [1, 0])
    p = [.1, .8, .6, .4, .9]
    metrics = compute_metrics([0, 1, 0, 1, 1], cancellation_decisions(p), p)
    assert metrics["accuracy"] == pytest.approx(.6)
    assert metrics["f1"] == pytest.approx(2 / 3)
    assert metrics["roc_auc"] == pytest.approx(5 / 6)
    assert metrics["average_precision"] == pytest.approx((1 + 1 + .75) / 3)
    assert tuple(metrics[k] for k in ("tn", "fp", "fn", "tp")) == (1, 1, 1, 2)
    assert compute_metrics([0, 0], [1, 0], [.8, .2])["roc_auc_unavailable_reason"] == "single_class"
    with pytest.raises(ValueError, match="exact binary"):
        split_xy(pd.DataFrame({"IsCanceled": [0., 1.5]}))


def test_regression_matrix_validation_metrics_and_isolated_export(tmp_path):
    train = pd.DataFrame({"x": [0, 1, 2, 3], "z": [3, 0, 0, 1], "ADR": [11, 4, 6, 11]})
    val = pd.DataFrame({"z": [1, 2], "ADR": [13, 18], "x": [4, 5]})
    np.testing.assert_allclose(fit_transformed(train, val), [13, 18], atol=1e-12)
    assert regression_metrics([1, 4, 7], [2, 2, 8]) == pytest.approx(
        {"mae": 4 / 3, "rmse": np.sqrt(2), "r2": 2 / 3},
    )
    for invalid, match in [(val.drop(columns="z"), "missing"), (val.assign(extra=1), "extra"),
                           (val.assign(ADR=np.inf), "finite"),
                           (pd.concat([val, val[["x"]]], axis=1), "unique")]:
        with pytest.raises(ValueError, match=match):
            fit_transformed(train, invalid)
    train.to_csv(tmp_path / "train.csv", index=False)
    val.to_csv(tmp_path / "val.csv", index=False)
    output = tmp_path / "new-run"
    run_transformed(tmp_path / "train.csv", tmp_path / "val.csv", output)
    assert set(p.name for p in output.iterdir()) == {"manifest.json", "validation_predictions.csv"}


def test_imports_do_not_read_csv_or_fit(monkeypatch, tmp_path):
    import importlib
    def forbidden(*args, **kwargs):
        pytest.fail("Import attempted data I/O or fit")
    from sklearn.linear_model import LinearRegression
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pd, "read_csv", forbidden)
    monkeypatch.setattr(LinearRegression, "fit", forbidden)
    for module in ("src.regression.regression_baseline", "src.classification.check_against_transformed"):
        importlib.reload(importlib.import_module(module))
    assert not list(tmp_path.iterdir())


def test_transform_diagnostic_aligns_columns_and_rejects_wrong_names(tmp_path):
    train, val = _fake_task_frame(n=40), _fake_task_frame(n=20, seed=3)
    manifest = _manifest(tmp_path, "classification", {"train": train, "val": val})
    x, y, _ = split_xy(train)
    pipe = build_pipeline("passthrough").fit(x, y)
    names = pipe.named_steps["cols"].get_feature_names_out()
    files = []
    for name, part in (("train", train), ("val", val)):
        reference = pd.DataFrame(pipe.transform(part), columns=names).assign(IsCanceled=part.IsCanceled)
        path = tmp_path / f"{name}_ref.csv"
        reference[reference.columns[::-1]].to_csv(path, index=False)
        files.append(path)
    compare_transforms(manifest, *files)
    validation = pd.read_csv(files[1]).rename(columns={names[0]: "different"})
    validation.to_csv(files[1], index=False)
    with pytest.raises(ValueError, match="named feature schema"):
        compare_transforms(manifest, *files)
