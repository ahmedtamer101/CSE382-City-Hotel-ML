"""Load the approved classification development snapshot and frozen fold assignments."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import PredefinedSplit

from src.features import feature_columns
from src.features.feature_sets import CONFIRMATION_V1
from src.preprocessing.development import CV_FOLDS, PROTOCOL, DevelopmentData, load_development
from src.preprocessing.io import development_path, file_sha256, read_development_csv

from .config import TARGET

ISOLATION_ID = "isolation-20261213-052542-eccf35e7"
COORDINATES = ["SourceSplit", "SourceRow"]
INPUT_COLUMNS = feature_columns("classification", CONFIRMATION_V1)


@dataclass(frozen=True)
class Snapshot:
    manifest_sha256: str
    assignments_sha256: str
    csv_sha256: tuple[str, str]
    # Each count pair is (all rows, positive rows).
    outer_counts: tuple[tuple[int, int], tuple[int, int]]
    held_counts: tuple[tuple[int, int], ...]


APPROVED = Snapshot(
    "8f99eae5715d2a31c534d5c6d11892c3c95832e583023c406b79e77117b4cc3c",
    "8fd5abd264b4328b6954d4ea21d7e3028a7bcab0f735d66c61c34500139d4b5c",
    ("5e08f3aca8b9aefbe9927d785518278ba0a0077dfafa932ee823e28fac11da15",
     "72755219b552da3a547961ced53a615576e3bd4a9d345172fc293e36da002624"),
    ((36258, 16926), (12087, 5642)),
    ((7250, 3384), (7253, 3386), (7250, 3384), (7251, 3385), (7254, 3387)),
)


@dataclass
class FrozenDevelopment:
    data: DevelopmentData
    train: np.ndarray
    validation: np.ndarray
    cv: PredefinedSplit
    snapshot: Snapshot

    def metadata(self) -> dict:
        return (self.data.metadata() | {
            "target": TARGET,
            "development_manifest_sha256": self.snapshot.manifest_sha256,
            "fixed_assignments_sha256": self.snapshot.assignments_sha256,
            "outer_rows": dict(zip(("train", "val"), (n for n, _ in self.snapshot.outer_counts))),
            "outer_positive_rows": dict(zip(("train", "val"), (p for _, p in self.snapshot.outer_counts))),
            "held_cv_rows": [n for n, _ in self.snapshot.held_counts],
            "held_cv_positive_rows": [p for _, p in self.snapshot.held_counts],
        })


def confirm_hash(path: Path, expected: str) -> None:
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Expected {expected}, found {actual}")


def class_counts(labels: np.ndarray) -> tuple[int, int]:
    rows, positive = len(labels), int(labels.sum())
    if not 0 < positive < rows:
        raise ValueError("Each development fitting and evaluation partition must contain both classes")
    return rows, positive


def load_frozen(manifest: Path, assignments: Path, snapshot: Snapshot = APPROVED) -> FrozenDevelopment:
    manifest, assignments = map(development_path, (manifest, assignments))
    confirm_hash(manifest, snapshot.manifest_sha256)
    confirm_hash(assignments, snapshot.assignments_sha256)
    # The shared loader checks the train and val file bytes against the attested manifest.
    data = load_development(manifest, "classification")
    expected = {"representation": "engineered", "contract": CONFIRMATION_V1,
                "protocol": PROTOCOL, "isolation_run_id": ISOLATION_ID}
    expected_files = {split: {"path": f"{split}.csv", "sha256": digest}
                      for split, digest in zip(("train", "val"), snapshot.csv_sha256)}
    if (any(data.declaration.get(key) != value for key, value in expected.items())
            or data.declaration["files"] != expected_files or data.X.columns.tolist() != INPUT_COLUMNS):
        raise ValueError("Expected the post-isolation confirmation-v1 classification data contract")

    stored = read_development_csv(assignments)
    if (set(stored) != {*COORDINATES, "GroupId", "Split", "CVFold"} or len(stored) != len(data.X)
            or stored.isna().any().any()
            or any(not pd.api.types.is_integer_dtype(stored[col]) for col in ("SourceRow", "CVFold"))):
        raise ValueError("Invalid frozen assignment schema, row count, coordinates or fold IDs")
    aligned = data.origin.merge(stored, on=COORDINATES, how="left", sort=False, validate="one_to_one")
    if aligned.isna().any().any() or not np.array_equal(aligned["GroupId"], data.groups):
        raise ValueError("Frozen assignments differ from development coordinates or predictor fingerprints")
    if not aligned["Split"].isin(["train", "val"]).all():
        raise ValueError("Invalid outer split in frozen assignments")
    train = np.flatnonzero(aligned["Split"].eq("train"))
    validation = np.flatnonzero(aligned["Split"].eq("val"))
    if (class_counts(data.y[train]), class_counts(data.y[validation])) != snapshot.outer_counts:
        raise ValueError("Frozen outer split sizes or class counts differ")

    fold_ids = aligned["CVFold"].to_numpy()
    if set(fold_ids[train]) != set(range(1, CV_FOLDS + 1)) or not np.all(fold_ids[validation] == -1):
        raise ValueError("Training rows need fold IDs 1 through 5 and validation rows need -1")
    if aligned.groupby("GroupId")["CVFold"].nunique().gt(1).any():
        raise ValueError("Predictor group crosses a frozen evaluation boundary")
    cv = PredefinedSplit(fold_ids[train] - 1)
    y_train = data.y[train]
    held_counts = []
    for fit, held in cv.split():
        class_counts(y_train[fit])
        held_counts.append(class_counts(y_train[held]))
    if tuple(held_counts) != snapshot.held_counts:
        raise ValueError("Frozen held fold sizes or class counts differ")
    return FrozenDevelopment(data, train, validation, cv, snapshot)
