"""Fixed clustering candidate grid, hierarchy cuts, and matched internal scores."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.cluster.hierarchy import cut_tree
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import davies_bouldin_score, pairwise_distances, silhouette_score
from sklearn.mixture import GaussianMixture

from src.clustering.evaluation import (
    DEFAULT_DENSE_BUDGET_BYTES,
    DEFAULT_SAMPLE_SEED,
    DEFAULT_SAMPLE_SIZE,
    validate_labels,
)
from src.clustering.experiment import KMeansBaselineConfig, build_kmeans_baseline


CLUSTER_COUNTS = (3, 2, 4, 5)
GROUPS = {
    "matched-kmeans": ("kmeans", "matched_sample"),
    "matched-gmm": ("gmm", "matched_sample"),
    "matched-ward": ("agglomerative", "matched_sample"),
    "full-kmeans": ("kmeans", "full_h2"),
}
THREADS = 2
PAIRWISE_BUDGET_BYTES = 80 * 1024**2
SELECTION_RULE = "Highest Euclidean silhouette, lower sample Davies–Bouldin on exact ties, then candidate order."


@dataclass
class Candidate:
    record: dict
    labels: np.ndarray | None = None
    model: object | None = None


def estimator(family: str, k: int):
    if k not in CLUSTER_COUNTS:
        raise ValueError(f"Cluster count is outside the configured cluster-count grid: {k}.")
    if family == "kmeans":
        return build_kmeans_baseline(KMeansBaselineConfig(n_clusters=k))
    if family == "gmm":
        return GaussianMixture(
            n_components=k, covariance_type="diag", init_params="kmeans",
            n_init=3, max_iter=200, reg_covar=1e-4, random_state=DEFAULT_SAMPLE_SEED,
        )
    if family == "agglomerative":
        return AgglomerativeClustering(
            n_clusters=k, linkage="ward", metric="euclidean",
            compute_full_tree=True, compute_distances=True,
        )
    raise ValueError(f"Unknown clustering family: {family}.")


def bounded_dense(matrix) -> np.ndarray:
    estimated = matrix.shape[0] * matrix.shape[1] * np.dtype(matrix.dtype).itemsize
    if estimated > DEFAULT_DENSE_BUDGET_BYTES:
        raise ValueError(f"Dense feature matrix needs {estimated:,} bytes, above the 64 MiB budget.")
    dense = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    if not np.isfinite(dense).all():
        raise ValueError("Nonfinite clustering features.")
    return dense


def sample_distances(sample: np.ndarray) -> np.ndarray:
    rows = len(sample)
    if not 2 < rows <= DEFAULT_SAMPLE_SIZE or rows * rows * 8 > PAIRWISE_BUDGET_BYTES:
        raise ValueError("Pairwise distances require a bounded sample of at most 3,000 rows.")
    distances = pairwise_distances(sample, metric="euclidean", n_jobs=1)
    np.fill_diagonal(distances, 0.0)
    return distances


def occupied_labels(labels: np.ndarray, rows: int, expected: int) -> np.ndarray:
    occupied = len(np.unique(labels))
    if occupied != expected:
        raise ValueError(f"Occupied {occupied} of {expected} requested clusters.")
    return validate_labels(labels, rows)


def davies_bouldin(matrix: np.ndarray, labels: np.ndarray) -> float:
    centers = np.array([matrix[labels == i].mean(axis=0) for i in np.unique(labels)])
    if np.any(pdist(centers) <= 1e-12):
        raise ValueError("Davies–Bouldin is undefined for coincident cluster centroids.")
    score = float(davies_bouldin_score(matrix, labels))
    if not np.isfinite(score):
        raise ValueError("Davies–Bouldin is nonfinite.")
    return score


def matched_scores(sample: np.ndarray, distances: np.ndarray, labels: np.ndarray, k: int) -> dict:
    labels = occupied_labels(labels, len(sample), k)
    silhouette = float(silhouette_score(distances, labels, metric="precomputed"))
    if not np.isfinite(silhouette):
        raise ValueError("Silhouette is nonfinite.")
    return {
        "silhouette": silhouette,
        "davies_bouldin": davies_bouldin(sample, labels),
    }


def ward_linkage(model: AgglomerativeClustering) -> np.ndarray:
    """Export sklearn's merge order, Euclidean Ward heights, and leaf counts."""
    children = model.children_
    rows = model.n_leaves_
    if children.shape != (rows - 1, 2) or not np.isfinite(model.distances_).all():
        raise ValueError("The fitted Ward model must contain a complete finite hierarchy.")
    counts = np.ones(2 * rows - 1, dtype=int)
    for index, (left, right) in enumerate(children):
        counts[rows + index] = counts[left] + counts[right]
    return np.column_stack((children, model.distances_, counts[rows:])).astype(float)


def ward_cuts(model: AgglomerativeClustering) -> dict[int, np.ndarray]:
    linkage = ward_linkage(model)
    # Cut by merge order so ties in recorded distances cannot reorder the tree.
    linkage[:, 2] = np.arange(1, model.n_leaves_)
    cuts = cut_tree(linkage, n_clusters=list(CLUSTER_COUNTS))
    return dict(zip(CLUSTER_COUNTS, cuts.T.copy(), strict=True))


def same_partition(left: np.ndarray, right: np.ndarray) -> bool:
    _, left_codes = np.unique(left, return_inverse=True)
    _, right_codes = np.unique(right, return_inverse=True)
    pairs = np.unique(np.column_stack((left_codes, right_codes)), axis=0)
    return len(pairs) == len(np.unique(left_codes)) == len(np.unique(right_codes))


def fit_candidate(group: str, k: int, matrix, sample_positions: np.ndarray, sample: np.ndarray,
                  distances: np.ndarray, *, cuts: dict | None = None) -> Candidate:
    family, scope = GROUPS[group]
    requested = estimator(family, k)
    fitted = None
    fit_rows = matrix.shape[0]
    record = {
        "group": group, "family": family, "fit_population": scope,
        "fit_rows": fit_rows, "evaluation_population": "matched_sample",
        "evaluation_rows": len(sample), "k": k, "order": CLUSTER_COUNTS.index(k) + 1,
        "parameters": requested.get_params(deep=False),
        "status": "rejected", "reason": None, "warnings": [],
        "occupied_fit_clusters": None, "occupied_evaluation_clusters": None,
        "fit_seconds": 0.0, "score_seconds": 0.0,
        "silhouette": None, "davies_bouldin": None,
        "converged": None, "iterations": None, "inertia": None,
        "fit_action": "shared_ward_cut" if cuts is not None else "estimator_fit",
    }
    try:
        if cuts is not None:
            if k not in cuts:
                raise ValueError("The Ward baseline did not produce a reusable hierarchy.")
            labels = cuts[k]
        else:
            if family != "kmeans" and fit_rows > DEFAULT_SAMPLE_SIZE:
                raise ValueError("GMM and Ward fits require the bounded sample.")
            start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                try:
                    fitted = requested.fit(matrix)
                finally:
                    record["fit_seconds"] = time.perf_counter() - start
                    record["warnings"] = [str(item.message) for item in caught]
            if hasattr(fitted, "n_iter_"):
                record["iterations"] = int(fitted.n_iter_)
            if family == "gmm":
                record["converged"] = bool(fitted.converged_)
                labels = fitted.predict(matrix)
            else:
                labels = fitted.labels_
            if family == "kmeans":
                record["inertia"] = float(fitted.inertia_)
        evaluation_labels = labels[sample_positions] if scope == "full_h2" else labels
        record["occupied_fit_clusters"] = len(np.unique(labels))
        record["occupied_evaluation_clusters"] = len(np.unique(evaluation_labels))
        start = time.perf_counter()
        try:
            occupied_labels(labels, fit_rows, k)
            if record["converged"] is False:
                raise ValueError("Gaussian mixture reached its iteration limit without convergence.")
            record.update(matched_scores(sample, distances, evaluation_labels, k))
        finally:
            record["score_seconds"] = time.perf_counter() - start
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        record["reason"] = str(error)
        return Candidate(record, model=fitted if family == "agglomerative" else None)
    record["status"] = "valid"
    return Candidate(record, labels, fitted)


def selection_key(record: dict) -> tuple[float, float, int]:
    return -record["silhouette"], record["davies_bouldin"], record["order"]
