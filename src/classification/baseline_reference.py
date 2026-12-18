"""Reuse attested baseline reference fits with the same classification configuration."""
from __future__ import annotations

import json
from pathlib import Path
from shutil import copyfile

from src.preprocessing.io import read_development_csv

from .experiment_data import confirm_hash
from .predict import THRESHOLD

REFERENCE_ID = "20261213-151025-1486fd59"
REVIEW_SHA256 = "ec7844972bf0dcf120b8edeeef792784e9b2001d4a1c52a7150c910285acff22"
FILE_HASHES = {
    "manifest.json": "eb93f7cd8936d39894c4b441a45b838b3cf96845d4a4da213377cdfe86652005",
    "cv_metrics.csv": "7f0c6b577a26ac3bef02eef17f9f270d14b1bba0587dea20d62a3626084dedbd",
}
SCORE_HASHES = {
    "dummy_majority": "83b42657de85a09f8b65670f0ccf10b7482dc06dc12ee97889663bb571d23be6",
    "logistic_regression": "9e08ce616b661e68aaf0bcf0f482c97c90e77bcfe4b965ec76c5dd3dae1d4afc",
    "random_forest": "3d4db10d937371a90a031ee5e652e57c0ebc61db79960635c3a9165851a7fbe7",
}


def inspect_reference(root: Path, review: Path, frozen) -> dict:
    """Check the reviewed run and locally retained file hashes before reuse."""
    confirm_hash(review, REVIEW_SHA256)
    record = json.loads(review.read_text(encoding="utf-8-sig"))
    reference = record["tasks"]["classification"]
    expected = frozen.metadata()
    identity = ("development_manifest_sha256", "fixed_assignments_sha256", "outer_rows", "input_columns")
    if (record["run_id"] != REFERENCE_ID or record["verified_without_fitting"] is not True
            or any(reference[key] != expected[key] for key in identity)):
        raise ValueError("Baseline review does not match the approved classification development snapshot")
    confirm_hash(root / "assignments.csv", frozen.snapshot.assignments_sha256)
    for name, digest in FILE_HASHES.items():
        confirm_hash(root / name, digest)
    run = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))
    shared = ("features", "protocol", "seed", "source_manifest", "input_columns", "versions")
    if (any(run[key] != expected[key] for key in shared) or run["job_limit"] != 2
            or run["threshold"] != THRESHOLD or run["threshold_rule"] != "greater than or equal"
            or run["cv_folds"] != frozen.cv.get_n_splits()):
        raise ValueError("Reference preprocessing inputs, environment or evaluation metadata differ")
    for family, digest in SCORE_HASHES.items():
        confirm_hash(root / f"validation_predictions_{family}.csv", digest)
        confirm_hash(root / "artifacts" / f"{family}.joblib", reference["artifacts"][family]["sha256"])
    return reference


def copy_reference(root: Path, stage: Path, family: str, reference: dict) -> None:
    """Copy the fitted pipeline and original scores byte-for-byte into the local run."""
    artifact, scores = stage / f"{family}.joblib", stage / f"{family}-validation.csv"
    copyfile(root / "artifacts" / artifact.name, artifact)
    copyfile(root / f"validation_predictions_{family}.csv", scores)
    confirm_hash(artifact, reference["artifacts"][family]["sha256"])
    confirm_hash(scores, SCORE_HASHES[family])


def dummy_folds(root: Path, frozen, metric_names, count_names) -> list[dict]:
    cv = read_development_csv(root / "cv_metrics.csv")
    dummy = cv.loc[cv["model"].eq("dummy_majority")].sort_values("fold")
    if len(dummy) != frozen.cv.get_n_splits():
        raise ValueError("Reference dummy classifier CV has an unexpected number of folds")
    return [{"fold": int(row.fold), "held_rows": n, "fit_seconds": float(row.fit_seconds),
             "score_seconds": None, **{key: float(getattr(row, key)) for key in metric_names},
             **{key: int(getattr(row, key)) for key in count_names}}
            for row, (n, _) in zip(dummy.itertuples(index=False), frozen.snapshot.held_counts)]
