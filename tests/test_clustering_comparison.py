"""Clustering comparison protocol checks with synthetic booking records and local artifacts."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.metrics import davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits

from src.clustering import comparison
from src.clustering.evaluation import profile_cluster_labels
from src.clustering.experiment import load_h2_dataset
from src.clustering.features import CATEGORICAL_FEATURES, LEAKAGE_COLUMNS, MODEL_FEATURE_COLUMNS
from src.clustering.candidates import (
    CLUSTER_COUNTS,
    Candidate,
    bounded_dense,
    davies_bouldin,
    estimator,
    fit_candidate,
    matched_scores,
    same_partition,
    sample_distances,
    selection_key,
    ward_cuts,
    ward_linkage,
)
from src.clustering.comparison_report import verify_and_publish
from src.clustering.pipeline import build_clustering_pipeline
from tests.test_clustering_experiment import make_experiment_fixture


@pytest.fixture(autouse=True)
def limit_native_threads():
    with threadpool_limits(limits=2):
        yield


def booking_fixture(rows=240):
    return make_experiment_fixture(rows).reset_index(drop=True)


def test_public_sample_identity_and_approved_input_guard(monkeypatch, tmp_path):
    sample = comparison.sample_positions(79_330, 3_000)
    replica = np.sort(np.random.default_rng(42).choice(79_330, size=3_000, replace=False))
    np.testing.assert_array_equal(sample, replica)
    assert comparison.position_hash(sample) == comparison.SAMPLE_SHA256
    assert sample.shape == (3_000,) and np.all(np.diff(sample) > 0)

    source = tmp_path / "data" / "H2.csv"
    source.parent.mkdir()
    booking_fixture(12).to_csv(source, index=False)
    monkeypatch.setattr(comparison, "REPOSITORY_ROOT", tmp_path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        comparison.approved_input()


def test_dedicated_projection_and_scaling(tmp_path):
    source = booking_fixture(24)
    source.loc[0, ["Adults", "Children", "Babies", "StaysInWeekendNights", "StaysInWeekNights"]] = 0
    source.loc[1, ["Children", "ArrivalDateMonth", "LeadTime"]] = None
    changed = source.copy()
    changed["ADR"] = 999
    changed["IsCanceled"] = 1
    changed["ReservationStatus"] = "Canceled"
    changed["DepositType"] = "Non Refund"
    matrices = []
    for number, frame in enumerate((source, changed)):
        path = tmp_path / f"bookings{number}.csv"
        frame.to_csv(path, index=False)
        projected = load_h2_dataset(path, expected_rows=24)
        assert projected[list(LEAKAGE_COLUMNS - {"DepositType"})].isna().all().all()
        bundle = comparison.feature_bundle(projected)
        assert tuple(bundle.model_features.columns) == MODEL_FEATURE_COLUMNS
        assert bundle.edge_case_flags.iloc[0].all()
        prep = build_clustering_pipeline()
        encoded = prep.fit_transform(bundle.model_features)
        assert sparse.isspmatrix_csr(encoded)
        assert not any("DepositType" in name for name in prep.get_feature_names_out())
        dense = bounded_dense(encoded)
        np.testing.assert_allclose(dense[:, :6].mean(axis=0), 0, atol=1e-12)
        np.testing.assert_array_equal(dense[1, 6:9], [0, 0, 1])
        matrices.append(dense)
    np.testing.assert_array_equal(*matrices)


def test_scores_match_euclidean_metrics_and_reject_degenerate_inputs():
    sample = np.array([[0., 0.], [0., 1.], [1., 0.], [7., 8.], [8., 7.], [8., 8.]])
    partition = np.array([0, 0, 0, 1, 1, 1])
    distance_matrix = sample_distances(sample)
    scores = matched_scores(sample, distance_matrix, partition, 2)
    assert scores["silhouette"] == pytest.approx(silhouette_score(sample, partition))
    assert scores["davies_bouldin"] == pytest.approx(davies_bouldin_score(sample, partition))
    assert matched_scores(sample, distance_matrix, 1 - partition, 2) == pytest.approx(scores)
    with pytest.raises(ValueError, match="Occupied 2 of 3"):
        matched_scores(sample, distance_matrix, partition, 3)
    with pytest.raises(ValueError, match="coincident cluster centroids"):
        davies_bouldin(np.array([[-1.], [1.], [-2.], [2.]]), np.array([0, 0, 1, 1]))
    with pytest.raises(ValueError, match="at most 3,000"):
        sample_distances(np.empty((3001, 1)))
    with pytest.raises(ValueError, match="64 MiB budget"):
        bounded_dense(sparse.csr_matrix((100_000, 100)))


def test_ward_complete_hierarchy_cuts_match_native_partitions_with_ties():
    # A symmetric grid gives repeated Ward merge heights.
    sample = np.indices((3, 3)).reshape(2, -1).T.astype(float)
    model = estimator("agglomerative", 3).fit(sample)
    linkage = ward_linkage(model)
    np.testing.assert_array_equal(linkage[:, :2], model.children_)
    np.testing.assert_array_equal(linkage[:, 2], model.distances_)
    assert len(np.unique(linkage[:, 2])) < len(linkage)
    assert linkage[-1, 3] == len(sample)
    assert not hasattr(model, "predict")
    assert model.metric == "euclidean" and model.linkage == "ward"
    cuts = ward_cuts(model)
    for k, labels in cuts.items():
        native = estimator("agglomerative", k).fit_predict(sample)
        assert len(np.unique(labels)) == k
        assert same_partition(labels, native)


def test_candidate_rules_and_invalid_gmm_and_kmeans():
    assert CLUSTER_COUNTS == (3, 2, 4, 5)
    km = estimator("kmeans", 3)
    assert (km.init, km.n_init, km.max_iter, km.random_state) == ("k-means++", 10, 300, 42)
    gmm = estimator("gmm", 3)
    assert (gmm.covariance_type, gmm.init_params, gmm.n_init, gmm.reg_covar) == ("diag", "kmeans", 3, 1e-4)
    ranked = [
        {"silhouette": 0.20, "davies_bouldin": 0.5, "order": 3},
        {"silhouette": 0.21, "davies_bouldin": 1.9, "order": 2},
        {"silhouette": 0.21, "davies_bouldin": 1.8, "order": 1},
        {"silhouette": 0.21, "davies_bouldin": 1.8, "order": 4},
    ]
    assert min(ranked, key=selection_key) is ranked[2]
    sample = np.ones((8, 2))
    for group in ("matched-kmeans", "matched-gmm"):
        result = fit_candidate(group, 3, sample, np.arange(len(sample)), sample, sample_distances(sample))
        assert result.record["status"] == "rejected"
        assert result.record["reason"] == "Occupied 1 of 3 requested clusters."
        assert result.record["warnings"]
        assert result.labels is None


def test_seeded_flat_models_reproduce_assignments_and_scores():
    rng = np.random.default_rng(80)
    sample = np.concatenate([rng.normal(loc, 0.2, size=(20, 2)) for loc in (-3, 0, 3)])
    distances = sample_distances(sample)
    positions = np.arange(len(sample))
    for group in ("matched-kmeans", "matched-gmm"):
        first, second = [
            fit_candidate(group, 3, sample, positions, sample, distances) for _ in range(2)
        ]
        assert first.record["status"] == second.record["status"] == "valid"
        np.testing.assert_array_equal(first.labels, second.labels)
        assert first.record["silhouette"] == second.record["silhouette"]
        assert first.record["davies_bouldin"] == second.record["davies_bouldin"]


def test_profile_alignment_uses_original_values_and_positional_rows():
    source = booking_fixture(12).iloc[[9, 1, 10, 2, 11, 3]].reset_index(drop=True)
    bundle = comparison.feature_bundle(source)
    labels = np.array([0, 1, 0, 1, 1, 0])
    numeric, categorical = profile_cluster_labels(bundle, labels, category_columns=CATEGORICAL_FEATURES)
    for entry in numeric.itertuples():
        mask = labels == entry.cluster_id
        assert entry.count == mask.sum()
        assert entry.LeadTime_median == source.loc[mask, "LeadTime"].median()
    assert not any("DepositType" in column for column in numeric)
    assert "DepositType" not in set(categorical.feature)


def test_end_to_end_synthetic_matches_scores_and_publishes_aggregates(tmp_path, monkeypatch):
    source = booking_fixture()
    dataset = {"rows": len(source), "sha256": "synthetic"}
    run = tmp_path / "local-run"
    output = tmp_path / "aggregate-run"
    comparison.initialize(run, source, dataset, 100)
    comparison.run_baselines(run, dataset)
    assert comparison.run_optimization(run, dataset)
    optimized = comparison.read_json(run / "optimized" / "stage.json")

    def forbid_fit(*args, **kwargs):
        pytest.fail("Verification must only use fitted artifacts.")

    monkeypatch.setattr(type(estimator("kmeans", 3)), "fit", forbid_fit)
    monkeypatch.setattr(type(estimator("gmm", 3)), "fit", forbid_fit)
    monkeypatch.setattr(type(estimator("agglomerative", 3)), "fit", forbid_fit)
    verify_and_publish(run, output, source, dataset)
    verify_and_publish(run, output, source, dataset)
    manifest = comparison.read_json(output / "manifest.json")
    matched = pd.read_csv(output / "matched-algorithm-comparison.csv")
    full = pd.read_csv(output / "full-kmeans-comparison.csv")
    assert len(matched) == 6 and len(full) == 2
    assert set(matched.fit_rows) == set(matched.evaluation_rows) == {100}
    assert set(full.fit_rows) == set(full.full_h2_davies_bouldin_rows) == {240}
    assert set(full.evaluation_rows) == {100}
    assert "full_h2_davies_bouldin" not in matched
    candidates = pd.read_csv(output / "optimization-candidates.csv")
    assert len(candidates) == 16 and candidates.is_selected.sum() == 4
    assert manifest["aggregate_files"] == comparison.file_inventory(output, exclude="manifest.json")
    assert all(path.suffix in {".csv", ".json", ".png"} for path in output.rglob("*") if path.is_file())
    assert len(manifest["pca"]["explained_variance_ratio"]) == 2
    assert manifest["pca"]["used_for_fitting"] is False
    assert (output / "figures" / "ward-dendrogram.png").read_bytes().startswith(b"\x89PNG")
    assert (output / "figures" / "pca-selected.png").read_bytes().startswith(b"\x89PNG")

    _, _, matrix, positions, sample = comparison.read_prepared(run, dataset)
    for entry in pd.concat([matched, full]).itertuples():
        payload = manifest["artifacts"][entry.group][entry.role]
        labels = np.load(run / payload["local_label_file"], allow_pickle=False)
        model = joblib.load(run / payload["local_model_file"])
        full_scope = entry.group == "full-kmeans"
        assert len(labels) == entry.fit_rows
        evaluation_labels = labels[positions] if full_scope else labels
        assert entry.silhouette == pytest.approx(silhouette_score(sample, evaluation_labels))
        assert entry.davies_bouldin == pytest.approx(davies_bouldin_score(sample, evaluation_labels))
        if entry.family == "agglomerative":
            assert not payload["native_predict"] and not hasattr(model, "predict")
            assert payload["hierarchy_cut_k"] == entry.k
            assert Path(payload["local_model_file"]).parts[0] == "baseline"
        else:
            assert payload["native_predict"]
            np.testing.assert_array_equal(model.predict(matrix if full_scope else sample), labels)
        if full_scope:
            assert entry.full_h2_davies_bouldin == pytest.approx(davies_bouldin_score(matrix.toarray(), labels))
    assert all([row["k"] for row in result["candidates"]] == list(CLUSTER_COUNTS)
               for result in optimized["groups"].values())


def test_prepared_run_rejects_altered_membership_even_with_updated_file_hash(tmp_path):
    source = booking_fixture(24)
    dataset = {"rows": len(source)}
    run = tmp_path / "run"
    comparison.initialize(run, source, dataset, 12)
    with pytest.raises(FileExistsError):
        comparison.initialize(run, source, dataset, 12)
    folder = run / "prepared"
    manifest = comparison.read_json(folder / "stage.json")
    np.save(folder / "sample_positions.npy", np.arange(12, dtype="<i8"), allow_pickle=False)
    with pytest.raises(ValueError, match="checksum mismatch"):
        comparison.read_prepared(run, dataset)
    manifest["files"] = comparison.file_inventory(folder, exclude="stage.json")
    comparison.write_json(folder / "stage.json", manifest)
    with pytest.raises(ValueError, match="do not reproduce the frozen sample"):
        comparison.read_prepared(run, dataset)


def test_optimization_preserves_baseline_and_records_unsuccessful_search(tmp_path, monkeypatch):
    source = booking_fixture(72)
    dataset = {"rows": len(source)}
    run = tmp_path / "run"
    comparison.initialize(run, source, dataset, 48)
    original = comparison.fit_candidate

    def controlled_candidate(group, k, *args, **kwargs):
        fitted = original(group, k, *args, **kwargs)
        if group == "matched-gmm" or k != 3:
            fitted.record.update(status="rejected", reason="synthetic failure",
                                 silhouette=None, davies_bouldin=None)
            return Candidate(fitted.record)
        return fitted

    monkeypatch.setattr(comparison, "fit_candidate", controlled_candidate)
    comparison.run_baselines(run, dataset)
    assert not comparison.run_optimization(run, dataset)
    stage = comparison.read_json(run / "optimized" / "stage.json")
    groups = stage["groups"]
    assert groups["matched-gmm"]["selected_k"] is None
    assert all(row["reason"] == "synthetic failure" for row in groups["matched-gmm"]["candidates"])
    assert groups["matched-kmeans"]["selected_k"] == 3
    assert groups["matched-kmeans"]["selected_artifact_stage"] == "baseline"
    assert not list((run / "optimized").glob("*.joblib"))
    with pytest.raises(ValueError, match="no eligible candidate"):
        verify_and_publish(run, tmp_path / "output", source, dataset)
