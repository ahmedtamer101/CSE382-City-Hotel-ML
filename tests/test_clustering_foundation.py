"""Degenerate-label, visualization and reference isolation regressions."""
import json
from dataclasses import replace

import numpy as np
import pytest

from src.clustering.evaluation import main as evaluation
from src.clustering.experiment import KMeansBaselineConfig, load_h2_dataset, main as baseline_cli
from src.clustering.experiment import run_kmeans_baseline
from src.clustering.visualization import fit_pca_projection, main as visualization, prepare_plot_data, render_visualizations
from tests.test_clustering_experiment import make_experiment_fixture


def test_fewer_populated_clusters_fail_before_reporting():
    fixture = make_experiment_fixture().iloc[[0] * 10]
    with pytest.raises(ValueError, match="populated 1 of 3"):
        run_kmeans_baseline(fixture)


def test_constant_matrix_pca_is_rejected():
    baseline = run_kmeans_baseline(make_experiment_fixture())
    matrix = np.ones_like(baseline.transformed_matrix.toarray())
    with pytest.raises(ValueError, match="constant feature matrix"):
        fit_pca_projection(replace(baseline, transformed_matrix=matrix))


def test_missing_lead_four_clusters_and_independent_references(tmp_path):
    fixture = make_experiment_fixture()
    fixture["LeadTime"] = fixture["LeadTime"].astype(float)
    fixture.iloc[0, fixture.columns.get_loc("LeadTime")] = np.nan
    missing = run_kmeans_baseline(fixture, KMeansBaselineConfig(n_clusters=4))
    assert len(missing.cluster_sizes) == 4
    assert prepare_plot_data(missing).LeadTime.isna().sum() == 1
    metadata = render_visualizations(missing, tmp_path / "k4", sample_size=13)
    assert sum(metadata["missing_lead_time_by_cluster"].values()) == 1
    assert len(metadata["figures"]) == 6

    path = tmp_path / "fixture.csv"
    fixture.to_csv(path, index=False)
    projected = load_h2_dataset(path, expected_rows=None)
    assert projected[["IsCanceled", "ADR", "ReservationStatus", "ReservationStatusDate"]].isna().all().all()
    common = ["--dataset", str(path), "--allow-alternate-dataset"]
    reference = tmp_path / "baseline"
    evaluated = tmp_path / "evaluation"
    figures = tmp_path / "visualization"
    assert baseline_cli([*common, "--output-dir", str(reference)]) == 0
    assert evaluation([*common, "--output-dir", str(evaluated), "--baseline-reference-dir", str(reference),
                       "--sample-size", "11", "--seed", "7"]) == 0
    assert visualization([*common, "--output-dir", str(figures), "--baseline-reference-dir", str(reference),
                          "--evaluation-reference-dir", str(evaluated), "--sample-size", "12"]) == 0
    metadata = json.loads((figures / "visualization_metadata.json").read_text())
    assert metadata["evaluation_reference_sample"]["sample_seed"] == 7
    assert metadata["evaluation_reference_sample"]["sample_rows"] == 11
    assert metadata["scatter_sample"]["rows"] == 12
    assert baseline_cli([*common, "--output-dir", str(reference)]) == 2
