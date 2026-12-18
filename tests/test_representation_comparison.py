"""Exercise the feature representation comparisons on small grouped booking fixtures."""
import json
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import PredefinedSplit
from threadpoolctl import threadpool_limits

from src.classification import experiment as classification_experiment
from src.preprocessing.pipelines import prepare_inference_frame
from src.regression import experiment as regression_experiment
from src.dimensionality_reduction import models, comparison, report
from src.dimensionality_reduction.references import file_record


@pytest.fixture
def synthetic():
    group = np.repeat(np.arange(75), 2)
    rng = np.random.default_rng(42)
    lead = rng.integers(0, 100, size=75)[group]
    raw = pd.DataFrame({"LeadTime": lead, "ArrivalDateYear": 2017,
                        "ArrivalDateMonth": np.where(group % 2, "July", "January"),
                        "ArrivalDateDayOfMonth": group % 28 + 1, "Meal": np.where(group % 3, "BB", "HB"),
                        "MarketSegment": np.where(group % 4, "Direct", "Online TA"),
                        "DistributionChannel": np.where(group % 4, "Direct", "TA/TO"),
                        "ReservedRoomType": "A", "Agent": np.where(group % 3, 9, np.nan)})
    raw.loc[group >= 65, "Meal"] = "Outer validation only"
    raw.loc[(group < 65) & (group % 5 == 0), "Meal"] = "Fold one only"
    features = prepare_inference_frame(raw, "classification", version="confirmation-v1")
    target = {"regression": 60 + lead / 2 + rng.normal(0, 2, len(raw)),
              "classification": ((group % 2) | (lead > 75)).astype(int)}
    return {task: SimpleNamespace(data=SimpleNamespace(X=features, y=y, groups=group),
                                  train=np.flatnonzero(group < 65), validation=np.flatnonzero(group >= 65),
                                  cv=PredefinedSplit(group[group < 65] % 5))
            for task, y in target.items()}


def configurations(task):
    if task == "regression":
        return regression_experiment.pipeline(models.HGB, {"max_iter": 200, "learning_rate": 0.05})["model"].get_params()
    return classification_experiment.pipeline(models.LOGISTIC, {"C": 1.0})["clf"].get_params()


def test_pca_full_spectrum_cutoff_and_sparse_memory_bound(monkeypatch):
    rng = np.random.default_rng(18)
    X = rng.normal(size=(80, 4)) * [5, 2, 1, 0.5] + [18, 200, 10, 1]
    dense = models.DenseReductionInput().fit_transform(sparse.csr_matrix(X))
    np.testing.assert_array_equal(dense, X)
    projection = models.VariancePCA().fit(dense)
    eig = np.linalg.eigvalsh(np.cov(X, rowvar=False))[::-1]
    expected_ratios = eig / eig.sum()
    np.testing.assert_allclose(projection.pca_.explained_variance_ratio_, expected_ratios)
    expected_count = np.flatnonzero(np.cumsum(expected_ratios) >= 0.90)[0] + 1
    assert projection.n_components_ == expected_count
    expected = PCA(n_components=expected_count, svd_solver="full").fit(X).transform(X)
    np.testing.assert_allclose(projection.transform(X), expected, atol=1e-13)
    monkeypatch.setattr(models, "WORKSPACE_LIMIT", 1)
    with pytest.raises(MemoryError, match="Estimated"):
        models.DenseReductionInput().fit_transform(sparse.eye(10))
    with pytest.raises(ValueError, match="nonzero"):
        with np.errstate(invalid="ignore"):
            models.VariancePCA().fit(np.zeros((8, 2)))


def test_metrics_threshold_and_rmse():
    assert models.metrics("regression", [1, 2, 3], [2, 2, 2]) == pytest.approx(
        {"mae": 2 / 3, "mse": 2 / 3, "rmse": np.sqrt(2 / 3), "r2": 0})
    assert models.metrics("classification", [0, 1, 0, 1], [0.1, 0.5, 0.7, 0.8]) == pytest.approx(
        {"accuracy": .75, "precision": 2 / 3, "recall": 1, "f1": .8, "roc_auc": .75,
         "average_precision": 5 / 6, "tn": 1, "fp": 1, "fn": 0, "tp": 2})


def test_workflow_fold_local_fits_reload_figures_and_guard(tmp_path, monkeypatch, synthetic):
    run = tmp_path / "synthetic"
    run.mkdir()
    identity = {"versions": {"test": "synthetic"}}
    references = {}
    with threadpool_limits(limits=2):
        for task, frozen in synthetic.items():
            folds = []
            parameters = configurations(task)
            for fold, (fit, held) in enumerate(frozen.cv.split(), 1):
                _, _, stat = models.fit_partition(frozen, task, "original", parameters,
                                                 frozen.train[fit], frozen.train[held])
                folds.append(stat | {"fold": fold, "held_rows": len(held)})
            model, _, outer = models.fit_partition(frozen, task, "original", parameters,
                                                   frozen.train, frozen.validation)
            path = run / f"{task}.joblib"
            joblib.dump(model, path)
            references[task] = {"family": models.FAMILIES[task], "parameters": parameters,
                                "outer": outer, "pipeline": file_record(path), "folds": folds}
        references["classification_incumbent"] = references["classification"]

        # The only stand-in is historical provenance, because these are synthetic original fits.
        monkeypatch.setattr(comparison, "inspect_references", lambda frozen, score_development: references)
        comparison.references_stage(synthetic, run, identity)
        prep_fits, pca_fits, lda_fits = [], [], []
        original_prep = ColumnTransformer.fit_transform
        original_pca = PCA.fit
        original_lda = LinearDiscriminantAnalysis.fit

        def record_prep(self, X, y=None, **kwargs):
            prep_fits.append(X.index.to_numpy())
            return original_prep(self, X, y, **kwargs)

        def record_pca(self, X, y=None):
            assert y is None
            pca_fits.append(len(X))
            return original_pca(self, X, y)

        def record_lda(self, X, y):
            lda_fits.append(np.array(y))
            return original_lda(self, X, y)

        monkeypatch.setattr(ColumnTransformer, "fit_transform", record_prep)
        monkeypatch.setattr(PCA, "fit", record_pca)
        monkeypatch.setattr(LinearDiscriminantAnalysis, "fit", record_lda)
        comparison.compare_stage(synthetic, run, identity)
        expected_fits = []
        for task in ("regression", "classification", "classification"):
            frozen = synthetic[task]
            expected_fits.extend([frozen.train[fit] for fit, _ in frozen.cv.split()] + [frozen.train])
            for fit, held in frozen.cv.split():
                assert not set(frozen.data.groups[frozen.train[fit]]) & set(frozen.data.groups[frozen.train[held]])
            assert not set(frozen.data.groups[frozen.train]) & set(frozen.data.groups[frozen.validation])
        assert len(prep_fits) == 18
        for observed, expected in zip(prep_fits, expected_fits):
            np.testing.assert_array_equal(observed, expected)
        assert pca_fits == [len(rows) for rows in expected_fits[:12]]
        assert len(lda_fits) == 6
        for observed, expected in zip(lda_fits, expected_fits[12:]):
            np.testing.assert_array_equal(observed, synthetic["classification"].data.y[expected])

        report_folder = tmp_path / "report"
        comparison.verify_stage(synthetic, run, identity, report_folder)
        assert len(prep_fits) == 18
        verification = json.loads((report_folder / "verification.json").read_text())
        assert verification["status"] == "verified"
        assert len(verification["aggregate_sha256"]) == 14
        for name, digest in verification["aggregate_sha256"].items():
            assert file_record(report_folder / name)["sha256"] == digest
        for figure in report_folder.glob("*.png"):
            assert figure.read_bytes().startswith(b"\x89PNG")
        assert len(list(report_folder.glob("*.png"))) == 5
        dimensions = pd.read_csv(report_folder / "dimensions.csv")
        assert set(dimensions.loc[dimensions.representation.eq("lda"), "model_features"]) == {1}
        folds = pd.read_csv(report_folder / "fold-metrics.csv")
        assert len(folds) == 30
        predictions = run / "comparisons" / "classification" / "lda" / "validation-scores.npy"
        predictions.write_bytes(predictions.read_bytes() + b"bad")
        failed_report = tmp_path / "invalid"
        with pytest.raises(ValueError, match="integrity"):
            comparison.verify_stage(synthetic, run, identity, failed_report)
        assert not failed_report.exists()


def test_selection_compares_new_classifiers_with_existing_incumbent():
    def record(key, score):
        metric_names = models.METRICS["regression" if key == "rmse" else "classification"]
        return {"folds": [{"metrics": dict.fromkeys(metric_names, score)}] * 5}

    records = {"regression": {"original": record("rmse", 20), "pca": record("rmse", 20)},
               "classification": {"original": record("roc_auc", .80), "pca": record("roc_auc", .81),
                                  "lda": record("roc_auc", .79), "incumbent_original": record("roc_auc", .82)}}
    result = report.select_models(records)
    assert result["regression"]["recommended"] == "original"
    assert result["classification"]["recommended"] == "incumbent_original"
    records["classification"]["pca"] = record("roc_auc", .83)
    assert report.select_models(records)["classification"]["recommended"] == "pca"
