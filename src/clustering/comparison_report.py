"""Verify saved clustering fits and publish aggregate clustering evidence."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import dendrogram

from src.clustering.evaluation import profile_cluster_labels
from src.clustering.features import CATEGORICAL_FEATURES, ClusteringFeatureBundle
from src.clustering.comparison import (
    SCHEMA,
    feature_bundle,
    file_inventory,
    log,
    read_json,
    read_prepared,
    read_stage,
    write_json,
)
from src.clustering.candidates import (
    CLUSTER_COUNTS,
    GROUPS,
    bounded_dense,
    davies_bouldin,
    estimator,
    matched_scores,
    occupied_labels,
    same_partition,
    sample_distances,
    selection_key,
    ward_cuts,
    ward_linkage,
)
from src.clustering.visualization import (
    _cluster_color,
    _save_figure,
    plot_category_percentages,
    plot_lead_time,
    plot_total_nights,
)
import matplotlib.pyplot as plt
from src.preprocessing.io import publish_run


GROUP_TITLES = {
    "matched-kmeans": "K-Means · matched sample",
    "matched-gmm": "Gaussian mixture · matched sample",
    "matched-ward": "Ward agglomerative · matched sample",
    "full-kmeans": "K-Means · full H2 fit",
}
HISTORICAL_REFERENCE = {
    "run_id": "20261213-050457-80139cfa",
    "fit_rows": 79330, "k": 3, "iterations": 31,
    "cluster_sizes": [19651, 54289, 5390], "inertia": 575905.1184983638,
    "silhouette": 0.18497227765253998,
    "silhouette_population": "historical fitted-label stratified sample of 3,000 rows",
    "davies_bouldin": 2.0046722671496835, "davies_bouldin_population": "full H2",
    "pca_explained_variance_ratio_sum": 0.317193183963,
    "pca_fit_population": "full H2",
    "model_serialized": False,
}


def _checked_candidate_grid(group: str, result: dict, base: dict,
                            fit_rows: int, sample_rows: int) -> dict:
    family, scope = GROUPS[group]
    records = result["candidates"]
    if [row["k"] for row in records] != list(CLUSTER_COUNTS) or records[0] != base:
        raise ValueError(f"{group}: baseline reuse or candidate grid mismatch.")
    for order, row in enumerate(records, start=1):
        expected = (group, family, scope, fit_rows, "matched_sample", sample_rows, order,
                    estimator(family, row["k"]).get_params(deep=False))
        actual = tuple(row[key] for key in (
            "group", "family", "fit_population", "fit_rows", "evaluation_population",
            "evaluation_rows", "order", "parameters",
        ))
        if actual != expected:
            raise ValueError(f"{group}: declared candidate configuration or population mismatch.")
        if row["status"] == "valid":
            scores = [row["silhouette"], row["davies_bouldin"]]
            if (not np.isfinite(scores).all() or not -1 <= scores[0] <= 1 or scores[1] < 0
                    or row["occupied_fit_clusters"] != row["k"]
                    or row["occupied_evaluation_clusters"] != row["k"]
                    or (family == "gmm" and row["converged"] is not True)):
                raise ValueError(f"{group}: invalid candidate marked eligible.")
        elif row["status"] != "rejected" or not row["reason"]:
            raise ValueError(f"{group}: rejected candidate is missing a reason.")
    winner = min((row for row in records if row["status"] == "valid"), key=selection_key)
    stage = "baseline" if winner == base else "optimized"
    if (result["selected_k"], result["selected_artifact_stage"]) != (winner["k"], stage):
        raise ValueError(f"{group}: stored selection differs from the declared rule.")
    return winner


def _reload_partition(run: Path, group: str, stage: str, record: dict, fit_matrix,
                      positions: np.ndarray, sample: np.ndarray, distances: np.ndarray,
                      *, tree=None) -> tuple[np.ndarray, np.ndarray, dict]:
    family, scope = GROUPS[group]
    k = record["k"]
    label_file = Path(stage) / f"{group}-labels.npy"
    labels = np.load(run / label_file, allow_pickle=False)
    occupied_labels(labels, fit_matrix.shape[0], k)
    plotted_labels = labels[positions] if scope == "full_h2" else labels
    scores = matched_scores(sample, distances, plotted_labels, k)
    if any(not np.isclose(value, record[key], atol=1e-10, rtol=1e-10)
           for key, value in scores.items()):
        raise ValueError(f"{group}: reloaded assignments do not reproduce saved metrics.")

    model_stage = "baseline" if tree is not None else stage
    model_file = Path(model_stage) / f"{group}-model.joblib"
    model = tree if tree is not None else joblib.load(run / model_file)
    expected_k = CLUSTER_COUNTS[0] if tree is not None else k
    if model.get_params(deep=False) != estimator(family, expected_k).get_params(deep=False):
        raise ValueError(f"{group}: reloaded estimator settings do not match the manifest.")
    if tree is not None:
        cuts = ward_cuts(tree)
        if (hasattr(tree, "predict") or not same_partition(labels, cuts[k])
                or (stage == "baseline" and not np.array_equal(labels, tree.labels_))):
            raise ValueError(f"{group}: fitted-only hierarchy or partition mismatch.")
    else:
        if not np.array_equal(model.predict(fit_matrix), labels):
            raise ValueError(f"{group}: reloaded predictions differ from saved assignments.")
        if family == "gmm":
            probabilities = model.predict_proba(sample)
            if (not model.converged_ or not np.isfinite(probabilities).all()
                    or not np.allclose(probabilities.sum(axis=1), 1.0)
                    or not np.array_equal(probabilities.argmax(axis=1), plotted_labels)):
                raise ValueError("Gaussian mixture probabilities or hard assignments are invalid.")
        elif (not np.array_equal(model.labels_, labels)
              or not np.isclose(model.inertia_, record["inertia"], rtol=1e-10, atol=1e-10)):
            raise ValueError(f"{group}: reloaded K-Means labels or inertia mismatch.")
        if int(model.n_iter_) != record["iterations"]:
            raise ValueError(f"{group}: reloaded iteration count mismatch.")
    artifacts = {
        "local_label_file": label_file.as_posix(),
        "local_model_file": model_file.as_posix(),
        "label_alignment": "frozen sample positions" if scope == "matched_sample" else "H2 file order",
        "native_predict": tree is None,
        "hierarchy_cut_k": k if tree is not None else None,
    }
    return labels, plotted_labels, artifacts


def _subset_bundle(bundle: ClusteringFeatureBundle, positions: np.ndarray) -> ClusteringFeatureBundle:
    return ClusteringFeatureBundle(
        bundle.model_features.iloc[positions],
        bundle.source_data.iloc[positions],
        bundle.edge_case_flags.iloc[positions],
    )


def _write_table(directory: Path, name: str, records: list[dict]) -> None:
    pd.DataFrame(records).to_csv(directory / name, index=False)


def _tag_table(table: pd.DataFrame, row: dict) -> list[dict]:
    context = {key: row[key] for key in ("group", "role", "fit_population", "fit_rows", "k")}
    return [{**context, **entry} for entry in table.to_dict(orient="records")]


def _pca_figure(directory: Path, role: str, coordinates: np.ndarray, variance: list,
                plotted: dict) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True, layout="constrained")
    markers = ("o", "s", "^", "D", "X")
    for group, axis in zip(GROUPS, axes.flat, strict=True):
        axis.set_title(GROUP_TITLES[group])
        labels = plotted.get((group, role))
        if labels is None:
            axis.text(0.5, 0.5, "Configuration rejected", transform=axis.transAxes, ha="center")
            continue
        for cluster in np.unique(labels):
            mask = labels == cluster
            axis.scatter(*coordinates[mask].T, s=9, alpha=0.55, color=_cluster_color(cluster),
                         marker=markers[cluster], label=f"{cluster} ({mask.sum():,})", edgecolors="none")
        axis.legend(title="Cluster (shown rows)", markerscale=1.6, fontsize=8, loc="best")
        axis.grid(alpha=0.16)
    figure.suptitle(f"{role.capitalize()} clusters on the common PCA view")
    figure.supxlabel(f"PC1 ({variance[0]:.1%} of sample variance)")
    figure.supylabel(f"PC2 ({variance[1]:.1%} of sample variance)")
    _save_figure(figure, directory / f"pca-{role}.png")


def _size_figure(directory: Path, sizes: pd.DataFrame) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True, layout="constrained")
    for group, axis in zip(GROUPS, axes.flat, strict=True):
        for role, offset, color in (("baseline", -0.19, "#8397A8"), ("selected", 0.19, "#2364AA")):
            subset = sizes.loc[(sizes.group == group) & (sizes.role == role)]
            axis.bar(subset.cluster_id + offset, subset.percentage, width=0.36, color=color, label=role)
        axis.set(title=GROUP_TITLES[group], xticks=range(max(CLUSTER_COUNTS)), ylim=(0, 105))
        axis.legend()
        axis.grid(axis="y", alpha=0.16)
        axis.set_axisbelow(True)
    figure.supxlabel("Cluster ID within each fit")
    figure.supylabel("Share of fitting population (%)")
    _save_figure(figure, directory / "cluster-sizes.png")


def _plot_dendrogram(directory: Path, tree, selected_k: int) -> None:
    linkage = ward_linkage(tree)
    rows = tree.n_leaves_

    def leaf_count(node: int) -> str:
        return str(1 if node < rows else int(linkage[node - rows, 3]))

    figure, axis = plt.subplots(figsize=(12, 5.5), layout="constrained")
    dendrogram(linkage, truncate_mode="lastp", p=25, leaf_label_func=leaf_count,
               leaf_font_size=9, color_threshold=0, above_threshold_color="#2364AA", ax=axis)
    lower, upper = linkage[rows - selected_k - 1:rows - selected_k + 1, 2]
    if lower < upper:
        axis.axhline((lower + upper) / 2, color="#B35000", linestyle="--", linewidth=1.25)
    axis.set(title=f"Ward hierarchy on {rows:,} sample bookings · selected cut k={selected_k}",
             xlabel="Bookings per displayed branch (up to 25 branches)",
             ylabel="Ward merge distance")
    _save_figure(figure, directory / "ward-dendrogram.png")


def verify_and_publish(run: Path, output: Path, source: pd.DataFrame, dataset: dict,
                       *, approved: bool = False) -> None:
    log("Checking saved stages, sample alignment, model reloads and metrics...")
    prepared, prepared_hash, matrix, positions, sample = read_prepared(run, dataset, approved=approved)
    baseline, baseline_hash = read_stage(run / "baseline", "baseline", prepared_hash)
    optimized, optimized_hash = read_stage(run / "optimized", "optimized", baseline_hash)
    if optimized["all_groups_have_selection"] is not True:
        raise ValueError("A group has no eligible candidate. Review optimized/stage.json.")
    stage_hashes = {"prepared": prepared_hash, "baseline": baseline_hash, "optimized": optimized_hash}
    bundle = feature_bundle(source)
    sample_bundle = _subset_bundle(bundle, positions)
    prep = joblib.load(run / "prepared" / "preprocessor.joblib")
    mapped = prep.transform(bundle.model_features)
    if (list(prep.get_feature_names_out()) != prepared["representation"]["feature_names"]
            or not sparse.isspmatrix_csr(mapped) or mapped.shape != matrix.shape
            or (mapped != matrix).nnz):
        raise ValueError("Reloaded preprocessing does not reproduce the saved row-aligned representation.")
    pca = joblib.load(run / "prepared" / "pca.joblib")
    coordinates = pca.transform(sample)
    variance = prepared["pca"]["explained_variance_ratio"]
    if (coordinates.shape != (len(sample), 2) or not np.isfinite(coordinates).all()
            or not np.isfinite(variance).all() or not np.allclose(pca.explained_variance_ratio_, variance)
            or pca.n_samples_ != len(sample) or pca.n_features_in_ != sample.shape[1]):
        raise ValueError("Reloaded PCA does not reproduce the declared sample view.")

    distances = sample_distances(sample)
    full_dense = bounded_dense(matrix)
    tree = joblib.load(run / "baseline" / "matched-ward-model.joblib")
    if tree.n_leaves_ != len(sample) or not same_partition(tree.labels_, ward_cuts(tree)[3]):
        raise ValueError("Ward tree does not recover its baseline partition on the matched sample.")
    comparison, candidates, durations, all_profiles, all_categories, all_sizes = [], [], [], [], [], []
    plotted, profile_frames, artifacts = {}, {}, {}
    for group, (family, scope) in GROUPS.items():
        full = scope == "full_h2"
        fit_matrix = matrix if full else sample
        fit_bundle = bundle if full else sample_bundle
        base = baseline["groups"][group]["candidate"]
        result = optimized["groups"][group]
        winner = _checked_candidate_grid(group, result, base, fit_matrix.shape[0], len(sample))
        for candidate in result["candidates"]:
            candidates.append({
                **candidate, "is_baseline": candidate == base, "is_selected": candidate == winner,
            })
        durations.append({
            "group": group, "fit_rows": base["fit_rows"], "evaluation_rows": base["evaluation_rows"],
            "baseline_fit_seconds": base["fit_seconds"],
            "selected_fit_seconds": base["fit_seconds"] if family == "agglomerative" else winner["fit_seconds"],
            "selected_new_fit_seconds": 0.0 if base == winner else winner["fit_seconds"],
            "baseline_seconds": result["baseline_seconds"],
            "additional_search_seconds": result["additional_search_seconds"],
            "search_seconds_including_baseline": result["search_seconds_including_baseline"],
        })
        artifacts[group] = {}
        verified = {}
        for role, stage, record in (("baseline", "baseline", base),
                                    ("selected", result["selected_artifact_stage"], winner)):
            row = {**record, "role": role, "artifact_stage": stage,
                   "full_h2_davies_bouldin": None, "full_h2_davies_bouldin_rows": None}
            comparison.append(row)
            artifacts[group][role] = {"status": record["status"], "k": record["k"]}
            if record["status"] != "valid":
                continue
            if stage not in verified:
                labels, plot_labels, files = _reload_partition(
                    run, group, stage, record, fit_matrix, positions, sample, distances,
                    tree=tree if family == "agglomerative" else None,
                )
                profiles, categories = profile_cluster_labels(
                    fit_bundle, labels, category_columns=CATEGORICAL_FEATURES,
                )
                sizes = profiles[["cluster_id", "count", "percentage"]]
                if not np.array_equal(sizes["count"].to_numpy(), np.bincount(labels)):
                    raise ValueError(f"{group}: profile sizes are misaligned with saved labels.")
                frame = fit_bundle.model_features[["LeadTime", "TotalNights", "MarketSegment"]].copy()
                frame["cluster_id"] = labels
                dbi = davies_bouldin(full_dense, labels) if full else None
                verified[stage] = (plot_labels, files, profiles, categories, sizes, frame, dbi)
            plot_labels, files, profiles, categories, sizes, frame, dbi = verified[stage]
            if full:
                row.update(full_h2_davies_bouldin=dbi, full_h2_davies_bouldin_rows=len(source))
            artifacts[group][role].update(files)
            all_profiles.extend(_tag_table(profiles, row))
            all_categories.extend(_tag_table(categories, row))
            all_sizes.extend(_tag_table(sizes, row))
            plotted[group, role] = plot_labels
            profile_frames[group, stage] = frame
        log(f"Verified {group}: {fit_matrix.shape[0]:,} fitting rows, "
            f"{len(sample):,} evaluation rows, selected k={winner['k']}.")

    if output.exists():
        existing = read_json(output / "manifest.json")
        if (existing["schema"] != SCHEMA or existing["run_id"] != run.name
                or existing["stage_manifest_sha256"] != stage_hashes
                or existing["aggregate_files"] != file_inventory(output, exclude="manifest.json")):
            raise ValueError("Published aggregate evidence does not match the verified run.")
        log(f"Verified existing aggregates at {output}")
        return

    with publish_run(output) as staged:
        table = pd.DataFrame(comparison)
        for column in ("parameters", "warnings"):
            table[column] = table[column].map(json.dumps)
        table.to_csv(staged / "baseline-vs-selected.csv", index=False)
        table.loc[table.fit_population.eq("matched_sample")].drop(
            columns=["full_h2_davies_bouldin", "full_h2_davies_bouldin_rows"]
        ).to_csv(staged / "matched-algorithm-comparison.csv", index=False)
        table.loc[table.fit_population.eq("full_h2")].to_csv(staged / "full-kmeans-comparison.csv", index=False)
        _write_table(staged, "optimization-candidates.csv", [
            {**row, "parameters": json.dumps(row["parameters"]), "warnings": json.dumps(row["warnings"])}
            for row in candidates
        ])
        _write_table(staged, "durations.csv", durations)
        _write_table(staged, "cluster-sizes.csv", all_sizes)
        _write_table(staged, "cluster-profiles.csv", all_profiles)
        _write_table(staged, "cluster-category-profiles.csv", all_categories)
        if approved:
            write_json(staged / "historical-kmeans-reference.json", HISTORICAL_REFERENCE)
        figures = staged / "figures"
        figures.mkdir()
        for role in ("baseline", "selected"):
            _pca_figure(figures, role, coordinates, variance, plotted)
        _size_figure(figures, pd.DataFrame(all_sizes))
        _plot_dendrogram(figures, tree, optimized["groups"]["matched-ward"]["selected_k"])
        for (group, stage), frame in profile_frames.items():
            folder = figures / group / stage
            folder.mkdir(parents=True)
            plot_lead_time(frame, folder / "lead-time.png")
            plot_total_nights(frame, folder / "total-nights.png")
            plot_category_percentages(frame, "MarketSegment", folder / "market-segment.png")
        for group, roles in artifacts.items():
            for entry in roles.values():
                if entry["status"] == "valid":
                    entry["aggregate_profile_figures"] = (
                        f"figures/{group}/{Path(entry['local_label_file']).parts[0]}"
                    )
        write_json(staged / "manifest.json", {
            "schema": SCHEMA, "run_id": run.name, "verified": True,
            "dataset": dataset, "runtime": prepared["runtime"],
            "representation": prepared["representation"], "sample": prepared["sample"],
            "pca": {**prepared["pca"], "used_for_fitting": False, "plot_population": "matched_sample"},
            "protocol": prepared["protocol"], "stage_manifest_sha256": stage_hashes,
            "shared_pairwise_seconds": {
                "baseline": baseline["shared_pairwise_seconds"],
                "optimization": optimized["shared_pairwise_seconds"],
            },
            "artifacts": artifacts,
            "local_preprocessor_file": "prepared/preprocessor.joblib",
            "local_pca_file": "prepared/pca.joblib",
            "local_sample_positions_file": "prepared/sample_positions.npy",
            "aggregate_files": file_inventory(staged, exclude="manifest.json"),
        })
    log(f"Verified and published aggregate results to {output}")
