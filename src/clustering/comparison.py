"""User-run Milestone 2 clustering stages for the approved City Hotel input."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from src.clustering.evaluation import DEFAULT_SAMPLE_SEED, DEFAULT_SAMPLE_SIZE
from src.clustering.experiment import (
    DEFAULT_DATASET_PATH,
    EXPECTED_H2_ROWS,
    OFFICIAL_H2_SHA256,
    REPOSITORY_ROOT,
    _matrix_statistics,
    _package_versions,
    compute_sha256,
    load_h2_dataset,
)
from src.clustering.features import (
    CLUSTERING_INPUT_ALLOWLIST,
    EXPECTED_SOURCE_COLUMNS,
    MODEL_FEATURE_COLUMNS,
    build_booking_characteristics,
)
from src.clustering.candidates import (
    CLUSTER_COUNTS,
    GROUPS,
    PAIRWISE_BUDGET_BYTES,
    SELECTION_RULE,
    THREADS,
    Candidate,
    bounded_dense,
    fit_candidate,
    sample_distances,
    same_partition,
    selection_key,
    ward_cuts,
)
from src.clustering.pipeline import build_clustering_pipeline
from src.preprocessing.io import publish_run


SCHEMA = "cse382-phase4-clustering-v1"
RUN_ID = re.compile(r"phase4-clustering-\d{8}-\d{6}-[0-9a-f]{8}")
REPRESENTATION_SHA256 = "4cbb3c56654abb6afa1ae459de018405306c990e6b07988939c1f81d853f461d"
SAMPLE_SHA256 = "305dae519bb960aa700d9ff8328fc86f5d1e2b634c1abbd880e352d4f963f94f"
SOURCE_FILES = (
    "src/clustering/evaluation.py", "src/clustering/experiment.py", "src/clustering/features.py",
    "src/clustering/pipeline.py", "src/clustering/visualization.py", "src/clustering/candidates.py",
    "src/clustering/comparison_report.py", "src/clustering/comparison.py", "src/preprocessing/io.py",
)


def log(message: str) -> None:
    print(message, flush=True)


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def file_inventory(directory: Path, *, exclude: str) -> dict[str, str]:
    return {
        path.relative_to(directory).as_posix(): compute_sha256(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path != directory / exclude
    }


def write_stage(directory: Path, name: str, dependency: str | None, data: dict) -> None:
    write_json(directory / "stage.json", {
        "schema": SCHEMA, "stage": name, "dependency_sha256": dependency, **data,
        "files": file_inventory(directory, exclude="stage.json"),
    })


def read_stage(directory: Path, name: str, dependency: str | None) -> tuple[dict, str]:
    path = directory / "stage.json"
    manifest = read_json(path)
    if (manifest["schema"], manifest["stage"], manifest["dependency_sha256"]) != (
        SCHEMA, name, dependency
    ):
        raise ValueError(f"{name} stage provenance mismatch.")
    if manifest["files"] != file_inventory(directory, exclude=path.name):
        raise ValueError(f"{name} stage file inventory or checksum mismatch.")
    return manifest, compute_sha256(path)


def sample_positions(rows: int, count: int) -> np.ndarray:
    if not max(CLUSTER_COUNTS) < count <= min(rows, DEFAULT_SAMPLE_SIZE):
        raise ValueError("Sample size must exceed every candidate k and respect the 3,000-row cap.")
    rng = np.random.default_rng(DEFAULT_SAMPLE_SEED)
    return np.sort(rng.choice(rows, size=count, replace=False)).astype("<i8")


def position_hash(positions: np.ndarray) -> str:
    return hashlib.sha256(positions.astype("<i8", copy=False).tobytes()).hexdigest()


def feature_hash(names: list[str]) -> str:
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def runtime_metadata() -> dict:
    return {
        "package_versions": {
            **_package_versions(),
            **{name: version(name) for name in ("joblib", "matplotlib", "threadpoolctl")},
        },
        "source_sha256": {name: compute_sha256(REPOSITORY_ROOT / name) for name in SOURCE_FILES},
    }


def approved_input() -> tuple[Path, dict]:
    path = REPOSITORY_ROOT / DEFAULT_DATASET_PATH
    if path.resolve() != path or compute_sha256(path) != OFFICIAL_H2_SHA256:
        raise ValueError("Approved data/H2.csv path or SHA-256 mismatch.")
    return path, {
        "file": DEFAULT_DATASET_PATH.as_posix(), "sha256": OFFICIAL_H2_SHA256,
        "rows": EXPECTED_H2_ROWS, "columns": list(EXPECTED_SOURCE_COLUMNS),
    }


def feature_bundle(source: pd.DataFrame):
    if not source.index.equals(pd.RangeIndex(len(source))):
        raise ValueError("Source rows must be in public file order with zero-based positions.")
    return build_booking_characteristics(source)


def initialize(run: Path, source: pd.DataFrame, dataset: dict, count: int,
               *, expected_feature_sha256: str | None = None) -> None:
    positions = sample_positions(len(source), count)
    if expected_feature_sha256 is not None and position_hash(positions) != SAMPLE_SHA256:
        raise ValueError("The frozen positions differ from the approved H2 sample.")
    bundle = feature_bundle(source)
    preprocessor = build_clustering_pipeline()
    with publish_run(run) as staged:
        start = time.perf_counter()
        matrix = preprocessor.fit_transform(bundle.model_features)
        preprocessing_seconds = time.perf_counter() - start
        names = preprocessor.get_feature_names_out().tolist()
        feature_sha256 = feature_hash(names)
        if expected_feature_sha256 is not None and feature_sha256 != expected_feature_sha256:
            raise ValueError("Transformed column names or order differ from the verified representation.")
        if not sparse.isspmatrix_csr(matrix) or matrix.shape != (len(source), len(names)):
            raise ValueError("Expected a row-aligned CSR clustering representation.")
        statistics = _matrix_statistics(matrix)
        sample = bounded_dense(matrix[positions])
        if not np.any(sample != sample[0]):
            raise ValueError("The matched sample has no feature variation for PCA.")
        pca = PCA(n_components=2, svd_solver="full")
        pca.fit(sample)
        prepared = staged / "prepared"
        prepared.mkdir()
        joblib.dump(preprocessor, prepared / "preprocessor.joblib")
        joblib.dump(pca, prepared / "pca.joblib")
        sparse.save_npz(prepared / "transformed.npz", matrix)
        np.save(prepared / "sample_positions.npy", positions, allow_pickle=False)
        write_stage(prepared, "prepared", None, {
            "run_id": run.name, "dataset": dataset, "runtime": runtime_metadata(),
            "representation": {
                "raw_features": list(CLUSTERING_INPUT_ALLOWLIST),
                "engineered_features": list(MODEL_FEATURE_COLUMNS), "feature_names": names,
                "feature_names_sha256": feature_sha256, "preprocessing_fit_rows": len(source),
                "preprocessing_seconds": preprocessing_seconds, "matrix": statistics,
            },
            "sample": {
                "method": "sorted numpy default_rng.choice without replacement",
                "seed": DEFAULT_SAMPLE_SEED, "source_rows": len(source), "rows": count,
                "positions_sha256_le_int64": position_hash(positions),
            },
            "pca": {
                "solver": "full", "fit_rows": count, "input_features": len(names),
                "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            },
            "protocol": {
                "candidate_order": list(CLUSTER_COUNTS), "selection_rule": SELECTION_RULE,
                "native_thread_cap": THREADS, "pairwise_array_budget_bytes": PAIRWISE_BUDGET_BYTES,
                "geometry": "Euclidean scores in the dedicated transformed representation",
            },
        })
    log(f"Initialized {run.name}: {matrix.shape[0]:,} x {matrix.shape[1]} CSR features, "
        f"{count:,} frozen sample positions, shared sample PCA.")
    log(f"Sample SHA-256 (little-endian int64 positions): {position_hash(positions)}")


def read_prepared(run: Path, dataset: dict, *, approved: bool = False):
    folder = run / "prepared"
    manifest, digest = read_stage(folder, "prepared", None)
    if manifest["run_id"] != run.name or manifest["dataset"] != dataset:
        raise ValueError("Prepared run ID or input identity mismatch.")
    if manifest["runtime"] != runtime_metadata():
        raise ValueError("Source or package versions changed since initialization. Use a new run ID.")
    expected_rows = dataset["rows"]
    sample = manifest["sample"]
    positions = np.load(folder / "sample_positions.npy", allow_pickle=False)
    if (positions.dtype != np.dtype("<i8") or sample["seed"] != DEFAULT_SAMPLE_SEED
            or sample["source_rows"] != expected_rows
            or not np.array_equal(positions, sample_positions(expected_rows, sample["rows"]))
            or position_hash(positions) != sample["positions_sha256_le_int64"]):
        raise ValueError("Saved sample positions do not reproduce the frozen sample.")
    representation = manifest["representation"]
    names = representation["feature_names"]
    matrix = sparse.load_npz(folder / "transformed.npz")
    if (not sparse.isspmatrix_csr(matrix) or matrix.shape != (expected_rows, len(names))
            or _matrix_statistics(matrix) != representation["matrix"]
            or feature_hash(names) != representation["feature_names_sha256"]
            or representation["raw_features"] != list(CLUSTERING_INPUT_ALLOWLIST)
            or representation["engineered_features"] != list(MODEL_FEATURE_COLUMNS)
            or representation["preprocessing_fit_rows"] != expected_rows):
        raise ValueError("Saved clustering representation or row alignment mismatch.")
    if approved and (len(names) != 45 or feature_hash(names) != REPRESENTATION_SHA256
                     or position_hash(positions) != SAMPLE_SHA256):
        raise ValueError("Saved representation or sample differs from the approved H2 protocol.")
    sample_matrix = bounded_dense(matrix[positions])
    return manifest, digest, matrix, positions, sample_matrix


def save_partition(directory: Path, group: str, candidate: Candidate) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if candidate.labels is not None:
        np.save(directory / f"{group}-labels.npy", candidate.labels, allow_pickle=False)
    if candidate.model is not None:
        joblib.dump(candidate.model, directory / f"{group}-model.joblib")


def progress(record: dict) -> None:
    outcome = (
        f"silhouette={record['silhouette']:.6f}, DBI={record['davies_bouldin']:.6f}"
        if record["status"] == "valid" else f"rejected: {record['reason']}"
    )
    log(f"{record['group']} k={record['k']}: {outcome} "
        f"(fit {record['fit_seconds']:.2f}s, score {record['score_seconds']:.2f}s).")


def run_baselines(run: Path, dataset: dict, *, approved: bool = False) -> None:
    _, dependency, matrix, positions, sample = read_prepared(run, dataset, approved=approved)
    with publish_run(run / "baseline") as staged:
        start = time.perf_counter()
        distances = sample_distances(sample)
        pairwise_seconds = time.perf_counter() - start
        records = {}
        for group, (_, scope) in GROUPS.items():
            log(f"Fitting {group} baseline...")
            start = time.perf_counter()
            fitted = fit_candidate(group, CLUSTER_COUNTS[0],
                                   matrix if scope == "full_h2" else sample,
                                   positions, sample, distances)
            records[group] = {
                "candidate": fitted.record, "baseline_seconds": time.perf_counter() - start,
            }
            save_partition(staged, group, fitted)
            progress(fitted.record)
        write_stage(staged, "baseline", dependency, {
            "groups": records, "shared_pairwise_seconds": pairwise_seconds,
        })
    log("Baseline stage saved. Optimization will reuse its baseline fits and scores.")


def run_optimization(run: Path, dataset: dict, *, approved: bool = False) -> bool:
    _, prepared_hash, matrix, positions, sample = read_prepared(run, dataset, approved=approved)
    baseline, dependency = read_stage(run / "baseline", "baseline", prepared_hash)
    with publish_run(run / "optimized") as staged:
        start = time.perf_counter()
        distances = sample_distances(sample)
        pairwise_seconds = time.perf_counter() - start
        results = {}
        for group, (family, scope) in GROUPS.items():
            start = time.perf_counter()
            base_record = baseline["groups"][group]["candidate"]
            best_record = base_record if base_record["status"] == "valid" else None
            best_new = None
            records = [base_record]
            cuts = None
            log(f"Searching {group} with the saved baseline as candidate 1...")
            if family == "agglomerative":
                model_path = run / "baseline" / f"{group}-model.joblib"
                cuts = {}
                if model_path.is_file():
                    tree = joblib.load(model_path)
                    cuts = ward_cuts(tree)
                    if not same_partition(tree.labels_, cuts[CLUSTER_COUNTS[0]]):
                        raise ValueError("The Ward baseline cut does not reproduce the model partition.")
            for k in CLUSTER_COUNTS[1:]:
                fitted = fit_candidate(group, k, matrix if scope == "full_h2" else sample,
                                       positions, sample, distances, cuts=cuts)
                record = fitted.record
                progress(record)
                records.append(record)
                if record["status"] == "valid" and (
                    best_record is None or selection_key(record) < selection_key(best_record)
                ):
                    best_record, best_new = record, fitted
            extra_seconds = time.perf_counter() - start
            if best_new is not None:
                save_partition(staged, group, best_new)
            results[group] = {
                "candidates": records, "selected_k": None,
                "selected_artifact_stage": None,
                "baseline_seconds": baseline["groups"][group]["baseline_seconds"],
                "additional_search_seconds": extra_seconds,
                "search_seconds_including_baseline": baseline["groups"][group]["baseline_seconds"] + extra_seconds,
            }
            if best_record is None:
                log(f"No eligible candidate for {group}.")
            else:
                results[group].update(
                    selected_k=best_record["k"],
                    selected_artifact_stage="baseline" if best_new is None else "optimized",
                )
                log(f"Selected {group} k={best_record['k']}.")
        complete = all(result["selected_k"] is not None for result in results.values())
        write_stage(staged, "optimized", dependency, {
            "groups": results, "shared_pairwise_seconds": pairwise_seconds,
            "all_groups_have_selection": complete,
        })
    log("Optimization stage saved." if complete else "Optimization diagnostics saved in optimized/stage.json.")
    return complete


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "init", "baseline", "optimize", "verify"))
    parser.add_argument("--run-id", help="Isolated clustering comparison run ID.")
    args = parser.parse_args(argv)
    if args.stage != "preflight" and (args.run_id is None or not RUN_ID.fullmatch(args.run_id)):
        parser.error("Provide a clustering comparison run ID in the format recorded in the archived run guide.")
    try:
        path, dataset = approved_input()
        with threadpool_limits(limits=THREADS):
            if args.stage == "preflight":
                source = load_h2_dataset(path)
                features = feature_bundle(source).model_features
                positions = sample_positions(len(source), DEFAULT_SAMPLE_SIZE)
                if position_hash(positions) != SAMPLE_SHA256:
                    raise ValueError("The uniform sample differs from the verified seed-42 fingerprint.")
                log(f"Preflight passed: H2 SHA-256 {dataset['sha256']}, "
                    f"{len(features):,} rows and {len(features.columns)} engineered inputs.")
                log(f"Frozen {len(positions):,}-row sample SHA-256: {SAMPLE_SHA256}")
                return 0
            run = Path(os.environ["LOCALAPPDATA"]).resolve() / "CSE382-Phase4" / args.run_id
            report = REPOSITORY_ROOT.parent / "CSE382-Phase4-Clustering" / "runs" / args.run_id
            if run.resolve() != run or report.resolve() != report:
                raise ValueError("Clustering run and report directories must use their designated local paths.")
            if args.stage == "init":
                initialize(run, load_h2_dataset(path), dataset, DEFAULT_SAMPLE_SIZE,
                           expected_feature_sha256=REPRESENTATION_SHA256)
            elif args.stage == "baseline":
                run_baselines(run, dataset, approved=True)
            elif args.stage == "optimize":
                if not run_optimization(run, dataset, approved=True):
                    return 2
            else:
                from src.clustering.comparison_report import verify_and_publish

                verify_and_publish(run, report, load_h2_dataset(path), dataset, approved=True)
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as error:
        print(f"Clustering comparison {args.stage} failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
