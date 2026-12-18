"""Provisional development-only splits on canonical confirmation-v1 inputs."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from src.features import get_feature_set
from src.features.feature_sets import CONFIRMATION_RAW, CONFIRMATION_V1
from .cleaning import DATE_COLUMNS, clean_training_data
from .io import read_manifest
from .pipelines import confirmation_inputs, prepare_inference_frame

PROTOCOL = "predictor-groups-v1"
SEED = 42
VALIDATION_FOLDS = 4
CV_FOLDS = 5


def binary_target(values) -> np.ndarray:
    target = pd.Series(values)
    if target.empty or not target.isin([0, 1]).all():
        raise ValueError("IsCanceled must contain only exact binary labels 0 and 1")
    return target.to_numpy(dtype=int)


def fingerprints(frame: pd.DataFrame, task: str) -> np.ndarray:
    normalized = confirmation_inputs(frame, task)
    values = normalized.astype(object).where(normalized.notna(), None)
    return np.array([
        hashlib.sha256(json.dumps(row, ensure_ascii=False, allow_nan=False,
                                  separators=(",", ":")).encode("utf-8")).hexdigest()
        for row in values.itertuples(index=False, name=None)
    ])


def grouped_folds(task: str, y, groups, *, folds: int, seed: int = SEED):
    """Return training/validation positions after checking every grouped fold."""
    y, groups = np.asarray(y), np.asarray(groups)
    if (len(y) != len(groups) or pd.isna(groups).any()
            or folds < 2 or pd.Series(groups).nunique() < folds):
        raise ValueError("Grouped validation requires aligned labels and enough nonmissing groups")
    if task == "classification":
        y = binary_target(y)
        if any(pd.Series(groups[y == label]).nunique() < folds for label in (0, 1)):
            raise ValueError("Each class must occur in at least as many groups as folds")
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    elif task == "regression":
        splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    else:
        raise ValueError(f"Unknown supervised task {task!r}")
    pairs = list(splitter.split(np.empty(len(y)), y, groups))
    for train, validation in pairs:
        if len(train) < 2 or len(validation) < 2 or set(groups[train]) & set(groups[validation]):
            raise ValueError("Invalid grouped fold size or group overlap")
        if task == "classification" and (len(np.unique(y[train])) != 2
                                          or len(np.unique(y[validation])) != 2):
            raise ValueError("A grouped fold lacks one of the two cancellation classes")
    return pairs


@dataclass
class DevelopmentData:
    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    origin: pd.DataFrame
    declaration: dict

    def split(self, task: str, *, seed: int = SEED):
        return grouped_folds(task, self.y, self.groups, folds=VALIDATION_FOLDS, seed=seed)[0]

    def assignments(self, train, validation, cv=()) -> pd.DataFrame:
        assignments = self.origin.assign(GroupId=self.groups, Split=pd.NA, CVFold=-1)
        assignments.loc[train, "Split"] = "train"
        assignments.loc[validation, "Split"] = "val"
        for fold, (_, held) in enumerate(cv, start=1):
            assignments.loc[train[held], "CVFold"] = fold
        return assignments

    def metadata(self) -> dict:
        return {"scope": "development-only", "features": CONFIRMATION_V1,
                "protocol": PROTOCOL, "seed": SEED, "provisional": True,
                "source_manifest": self.declaration, "input_columns": self.X.columns.tolist(),
                "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                             "scikit_learn": sklearn.__version__}}


def load_development(path: Path, task: str) -> DevelopmentData:
    parts, declaration = read_manifest(path, task)
    target = get_feature_set(task, CONFIRMATION_V1)["target"]
    xs, ys, origins = [], [], []
    for name, part in parts.items():
        part.index.name = "SourceRow"
        part = part.reset_index()
        if declaration["representation"] == "raw":
            required = ["LeadTime", *DATE_COLUMNS, "Adults", "Children", "Babies", target]
            if task == "regression":
                required += ["StaysInWeekendNights", "StaysInWeekNights"]
            missing = sorted(set(required) - set(part))
            if missing:
                raise ValueError(f"Missing raw {task} development columns: {missing}")
            columns = dict.fromkeys(["SourceRow", *required, *CONFIRMATION_RAW])
            part, _ = clean_training_data(part.reindex(columns=columns), task=task,
                                           regression_min_nights=1)
            if part[["LeadTime", *DATE_COLUMNS]].isna().any().any():
                raise ValueError("Raw development rows require lead time and a complete arrival date")
            X = prepare_inference_frame(part, task, version=CONFIRMATION_V1)
        else:
            X = confirmation_inputs(part, task)
        xs.append(X)
        y = part[target]
        if task == "classification":
            y = binary_target(y)
        else:
            y = pd.to_numeric(y, errors="raise").to_numpy(dtype=float)
            if not np.isfinite(y).all() or not np.all((0 <= y) & (y <= 1000)):
                raise ValueError("Development ADR must be finite and within the provisional [0, 1000] eligibility")
        ys.append(y)
        origins.append(part[["SourceRow"]].assign(SourceSplit=name))
    X = pd.concat(xs, ignore_index=True)
    return DevelopmentData(X, np.concatenate(ys), fingerprints(X, task),
                           pd.concat(origins, ignore_index=True), declaration)
