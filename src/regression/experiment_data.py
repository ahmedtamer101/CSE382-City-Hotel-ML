"""Bind the regression experiment to the approved development files and frozen folds."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import PredefinedSplit

from src.features.feature_sets import CONFIRMATION_V1
from src.preprocessing.development import CV_FOLDS, PROTOCOL, DevelopmentData, load_development
from src.preprocessing.io import development_path, file_sha256, read_development_csv

ISOLATION_ID = "isolation-20261213-052542-eccf35e7"
REFERENCE_ID = "20261213-151025-1486fd59"
REFERENCE_SHA256 = "ec7844972bf0dcf120b8edeeef792784e9b2001d4a1c52a7150c910285acff22"
COORDINATES = ["SourceSplit", "SourceRow"]
INPUT_COLUMNS = [
    "ArrivalMonthSin", "ArrivalMonthCos", "LeadTime", "HasAgent", "Meal",
    "MarketSegment", "DistributionChannel", "ReservedRoomType", "Agent", "ArrivalDayOfWeek",
]


@dataclass(frozen=True)
class Snapshot:
    manifest_sha256: str
    assignments_sha256: str
    rows: tuple[int, int]
    held_rows: tuple[int, ...]


APPROVED = Snapshot(
    "4467fb5cda407be92d5926c620cbdf8f50b986cd795d3ecc5016d0da285edad2",
    "3fb2cdda021ed8f1603bf36ee288b0830b8dc6fe7679af504b72d41733d24d90",
    (36269, 11968),
    (7416, 7308, 7271, 7159, 7115),
)


@dataclass
class FrozenDevelopment:
    data: DevelopmentData
    train: np.ndarray
    validation: np.ndarray
    cv: PredefinedSplit
    snapshot: Snapshot

    def metadata(self):
        return self.data.metadata() | {
            "target": "ADR",
            "development_manifest_sha256": self.snapshot.manifest_sha256,
            "fixed_assignments_sha256": self.snapshot.assignments_sha256,
            "outer_rows": dict(zip(("train", "val"), self.snapshot.rows)),
            "held_cv_rows": list(self.snapshot.held_rows),
        }


def confirm_hash(path: Path, expected: str):
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, found {actual}")


def load_frozen(manifest: Path, assignments: Path, snapshot: Snapshot) -> FrozenDevelopment:
    manifest, assignments = map(development_path, (manifest, assignments))
    confirm_hash(manifest, snapshot.manifest_sha256)
    confirm_hash(assignments, snapshot.assignments_sha256)
    data = load_development(manifest, "regression")
    expected = {"representation": "engineered", "contract": CONFIRMATION_V1,
                "protocol": PROTOCOL, "isolation_run_id": ISOLATION_ID}
    if (any(data.declaration.get(key) != value for key, value in expected.items())
            or data.X.columns.tolist() != INPUT_COLUMNS):
        raise ValueError("Expected the post-isolation confirmation-v1 regression input contract")

    stored = read_development_csv(assignments)
    if set(stored) != {*COORDINATES, "GroupId", "Split", "CVFold"} or len(stored) != len(data.X):
        raise ValueError("Frozen assignment schema or row count differs")
    if (stored.isna().any().any() or not pd.api.types.is_integer_dtype(stored["SourceRow"])
            or not pd.api.types.is_integer_dtype(stored["CVFold"])):
        raise ValueError("Frozen assignments require nonmissing coordinates and integer row/fold IDs")

    aligned = data.origin.merge(stored, on=COORDINATES, how="left", sort=False, validate="one_to_one")
    if aligned.isna().any().any() or not np.array_equal(aligned["GroupId"], data.groups):
        raise ValueError("Frozen assignments differ from development coordinates or predictor groups")
    if not aligned["Split"].isin(["train", "val"]).all():
        raise ValueError("Frozen assignments contain an invalid outer split")
    train = np.flatnonzero(aligned["Split"].eq("train"))
    validation = np.flatnonzero(aligned["Split"].eq("val"))
    if (len(train), len(validation)) != snapshot.rows or min(snapshot.rows) < 2:
        raise ValueError("Frozen outer split sizes differ")

    cv_ids = aligned["CVFold"].to_numpy()
    held_ids = cv_ids[train]
    if set(held_ids) != set(range(1, CV_FOLDS + 1)) or not np.all(cv_ids[validation] == -1):
        raise ValueError("Only outer training rows may have a held fold from 1 through 5")
    cv = PredefinedSplit(held_ids - 1)
    held_rows = tuple(len(held) for _, held in cv.split())
    if held_rows != snapshot.held_rows or min(held_rows) < 2 or max(held_rows) > len(train) - 2:
        raise ValueError("Frozen held fold sizes differ")

    # Outer validation has the unique fold marker -1. Every exact predictor
    # group must share one marker across the outer split and all five folds.
    if aligned.groupby("GroupId")["CVFold"].nunique().gt(1).any():
        raise ValueError("Predictor group crosses a frozen evaluation boundary")
    return FrozenDevelopment(data, train, validation, cv, snapshot)


def load_reference(review: Path, snapshot: Snapshot) -> dict:
    """Read the previously verified aggregate Linear Regression evidence."""
    confirm_hash(review, REFERENCE_SHA256)
    record = json.loads(review.read_text(encoding="utf-8-sig"))
    reference = record["tasks"]["regression"]
    if (record["run_id"] != REFERENCE_ID or record["verified_without_fitting"] is not True
            or reference["development_manifest_sha256"] != snapshot.manifest_sha256
            or reference["fixed_assignments_sha256"] != snapshot.assignments_sha256
            or reference["outer_rows"] != dict(zip(("train", "val"), snapshot.rows))
            or reference["input_columns"] != INPUT_COLUMNS
            or [row["fold"] for row in reference["cv_folds"]] != list(range(1, CV_FOLDS + 1))):
        raise ValueError("Linear Regression reference does not match the frozen development run")
    return reference
