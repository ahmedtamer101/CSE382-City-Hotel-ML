"""Run the approved feature representation comparisons in isolated, development-only stages."""
from __future__ import annotations

import argparse
import json
import platform
import re
from importlib.metadata import version
from pathlib import Path

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from src.classification.predict import cancellation_decisions
from src.preprocessing.io import file_sha256, publish_run
from src.regression.experiment import write_json

from .models import (METRICS, NATIVE_THREADS, REPRESENTATIONS, VARIANCE_TARGET, WORKSPACE_LIMIT,
                     check_pipeline, dense_workspace, dimensions, fit_variant, inference_contract,
                     metrics, raw_probe, score_values)
from .references import REPO, file_record, frozen_inputs, inspect_references, local_root, trusted_pipeline

SCHEMA = "cse382-phase5-v1"
RUN_ID = re.compile(r"phase5-dimensionality-reduction-\d{8}-\d{6}-[0-9a-f]{8}")
REPORT_ROOT = REPO.parent / "CSE382-Phase5-Dimensionality-Reduction"


def metadata(frozen):
    modules = sorted(Path(__file__).parent.glob("*.py"))
    modules.extend(REPO / name for name in ("src/regression/experiment.py", "src/regression/experiment_data.py",
                                           "src/regression/regression_baseline.py", "src/classification/experiment.py",
                                           "src/preprocessing/pipelines.py"))
    return {"schema": SCHEMA, "scope": "development-only", "inference": inference_contract(),
            "data": {task: data.metadata() for task, data in frozen.items()},
            "pca": {"solver": "full", "variance_target": VARIANCE_TARGET, "whiten": False},
            "lda": {"solver": "svd", "n_components": 1}, "native_threads": NATIVE_THREADS,
            "workspace_limit_bytes": WORKSPACE_LIMIT,
            "versions": {"python": platform.python_version(),
                         **{key: version(key) for key in
                            ("scikit-learn", "numpy", "scipy", "pandas", "joblib", "threadpoolctl", "matplotlib")}},
            "source_sha256": {path.relative_to(REPO).as_posix(): file_sha256(path) for path in modules}}


def read_stage(run, stage, identity):
    path = run / stage / "manifest.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["identity"] != identity or record["stage"] != stage or record["run_id"] != run.name:
        raise ValueError(f"{stage} metadata differs from this run's environment, inputs or source")
    return record, file_sha256(path)


def preflight(frozen):
    refs = inspect_references(frozen)
    for task, data in frozen.items():
        width = refs[task]["outer"]["original_features"]
        matrix_mib = len(data.train) * width * 8 / 1024**2
        workspace_mib = dense_workspace((len(data.train), width)) / 1024**2
        print(f"{task}: {len(data.train):,} train / {len(data.validation):,} development validation; "
              f"held folds {[len(held) for _, held in data.cv.split()]}; original width {width}; "
              f"outer training matrix ~{matrix_mib:.2f} MiB, reduction arrays ~{workspace_mib:.2f} MiB", flush=True)


def references_stage(frozen, run, identity):
    with publish_run(run / "references") as stage:
        print("Checking verified original pipelines and saved development scores", flush=True)
        records = inspect_references(frozen, score_development=True)
        write_json(stage / "manifest.json", {"stage": "references", "identity": identity,
                                             "run_id": run.name, "records": records})


def compare_stage(frozen, run, identity):
    refs, references_sha = read_stage(run, "references", identity)
    target = run / "comparisons"
    with publish_run(target) as stage:
        records = {}
        for task, dataset in frozen.items():
            reference = refs["records"][task]
            trusted_pipeline(reference["pipeline"])
            records[task] = {}
            for representation in REPRESENTATIONS[task][1:]:
                directory = stage / task / representation
                directory.mkdir(parents=True)
                parameters = reference["parameters"]
                fitted = fit_variant(dataset, task, representation, parameters, directory)
                records[task][representation] = fitted | {
                    "parameters": parameters, "family": reference["family"],
                    "pipeline": {"path": str(target / task / representation / "pipeline.joblib"),
                                 "sha256": file_sha256(directory / "pipeline.joblib")},
                    "scores_sha256": file_sha256(directory / "validation-scores.npy"),
                }
        write_json(stage / "manifest.json", {"stage": "comparisons", "identity": identity, "run_id": run.name,
                                             "references_sha256": references_sha, "records": records})


def verify_variant(dataset, task, representation, run, reference, record):
    folder = run / "comparisons" / task / representation
    if record["pipeline"]["path"] != str(folder / "pipeline.joblib") or record["parameters"] != reference["parameters"]:
        raise ValueError("Pipeline path or estimator settings differ from the fixed comparison")
    model = trusted_pipeline(record["pipeline"])
    check_pipeline(model, task, representation, reference["parameters"], dataset.data.X.columns.tolist())
    observed = dimensions(model, task, representation, len(dataset.train))
    if (any(record["outer"].get(key) != value for key, value in observed.items())
            or observed["original_features"] != reference["outer"]["original_features"]):
        raise ValueError("Outer fit dimensions differ from the saved model or original preprocessor")
    partitions = list(dataset.cv.split())
    if len(record["folds"]) != len(partitions):
        raise ValueError("Expected one result for each frozen fold")
    for fold, (row, (fit, held)) in enumerate(zip(record["folds"], partitions), 1):
        if ((row["fold"], row["fit_rows"], row["held_rows"]) != (fold, len(fit), len(held))
                or not 1 <= row["model_features"] <= row["original_features"]
                or set(row["metrics"]) != set(METRICS[task])
                or not np.isfinite(list(row["metrics"].values())).all()):
            raise ValueError("Invalid held-fold metrics or dimensions")
        if representation == "pca":
            count = row["model_features"]
            ratios = np.array(row["explained_variance_ratio"])
            cumulative = np.array(row["cumulative_variance"])
            np.testing.assert_allclose(cumulative, np.cumsum(ratios), atol=1e-15, rtol=1e-15)
            if (len(ratios) != min(len(fit), row["original_features"]) or np.any(ratios < 0)
                    or not np.isclose(cumulative[-1], 1.0)
                    or count != np.searchsorted(cumulative, VARIANCE_TARGET) + 1
                    or row["retained_variance"] != cumulative[count - 1]):
                raise ValueError("Held-fold PCA spectrum or cutoff differs")
        elif row["model_features"] != 1:
            raise ValueError("Held-fold binary LDA must have one component")
    scores_path = folder / "validation-scores.npy"
    if file_sha256(scores_path) != record["scores_sha256"]:
        raise ValueError("Saved development scores failed integrity verification")
    saved = np.load(scores_path, allow_pickle=False)
    recalculated = metrics(task, dataset.data.y[dataset.validation], saved)
    for key in METRICS[task]:
        np.testing.assert_allclose(recalculated[key], record["outer"]["metrics"][key], rtol=1e-12, atol=1e-12)
    reloaded = score_values(model, task, dataset.data.X.iloc[dataset.validation])
    np.testing.assert_allclose(reloaded, saved, rtol=1e-12, atol=1e-10)
    if task == "classification":
        np.testing.assert_array_equal(cancellation_decisions(reloaded), cancellation_decisions(saved))
    probe = raw_probe(model, task)
    for key, values in probe.items():
        np.testing.assert_allclose(values, record["raw_probe"][key], rtol=1e-12, atol=1e-10)


def verify_stage(frozen, run, identity, report):
    from .report import publish_evidence

    refs, references_sha = read_stage(run, "references", identity)
    compared, comparisons_sha = read_stage(run, "comparisons", identity)
    if compared["references_sha256"] != references_sha:
        raise ValueError("The comparisons were produced with a different references manifest")
    records = {}
    with publish_run(report) as stage:
        for task, dataset in frozen.items():
            reference = refs["records"][task]
            variants = compared["records"][task]
            if tuple(variants) != REPRESENTATIONS[task][1:]:
                raise ValueError("Comparison variants are missing or out of order")
            for name, record in variants.items():
                print(f"{task} {name}: verifying saved scores, transforms and raw inference", flush=True)
                verify_variant(dataset, task, name, run, reference, record)
            if task == "classification":
                for pca, lda in zip(variants["pca"]["folds"], variants["lda"]["folds"]):
                    if pca["original_features"] != lda["original_features"]:
                        raise ValueError("Fold-local classification preprocessors disagree on input width")
            records[task] = {"original": reference, **variants}
        records["classification"]["incumbent_original"] = refs["records"]["classification_incumbent"]
        choices, aggregates = publish_evidence(stage, frozen, records)
        applications = {task: {name: {"family": record["family"], "pipeline": record["pipeline"],
                                     "canonical_columns": dataset.data.X.columns.tolist(),
                                     "original_features": record["outer"]["original_features"],
                                     "model_features": record["outer"]["model_features"],
                                     "parameters": record["parameters"]}
                               for name, record in records[task].items()} for task, dataset in frozen.items()}
        write_json(stage / "application-manifest.json", {"schema": SCHEMA, "run_id": run.name,
                   "inference": inference_contract(), "versions": identity["versions"],
                   "pipelines": applications, "development_recommendations": choices})
        aggregates["application-manifest.json"] = file_sha256(stage / "application-manifest.json")
        write_json(stage / "verification.json", {"status": "verified", "run_id": run.name,
                   "identity": identity, "references_manifest": file_record(run / "references" / "manifest.json"),
                   "comparisons_manifest": {"path": str(run / "comparisons" / "manifest.json"),
                                            "sha256": comparisons_sha},
                   "selection": choices, "aggregate_sha256": aggregates})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "references", "compare", "verify"))
    parser.add_argument("--run-id", help="Feature representation comparison run ID")
    args = parser.parse_args(argv)
    if args.stage != "preflight" and (not args.run_id or not RUN_ID.fullmatch(args.run_id)):
        parser.error("Use --run-id from Block 1 for this stage")
    if platform.python_version() != "3.14.7" or sklearn.__version__ != "1.9.1":
        parser.error("Use the repository virtual environment with Python 3.14.7 and scikit-learn 1.9.1")
    frozen = frozen_inputs()
    identity = metadata(frozen)
    with threadpool_limits(limits=NATIVE_THREADS):
        if args.stage == "preflight":
            preflight(frozen)
        else:
            run = local_root() / "CSE382-Phase5" / "runs" / args.run_id
            report = REPORT_ROOT / "runs" / args.run_id
            if not run.is_dir():
                parser.error(f"Initialize the run directory with Block 1: {run}")
            if args.stage == "references":
                references_stage(frozen, run, identity)
            elif args.stage == "compare":
                compare_stage(frozen, run, identity)
            else:
                verify_stage(frozen, run, identity, report)
            print(f"Output folder: {report if args.stage == 'verify' else run}", flush=True)
    print(f"Representation comparison {args.stage} passed", flush=True)


if __name__ == "__main__":
    main()
