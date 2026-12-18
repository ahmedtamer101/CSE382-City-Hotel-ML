"""Fold-local encoding for ordered, engineered booking inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.classification.config import ALL_FEATURES, BIN_COLS, CAT_COLS, NUM_COLS, SKEW_COLS
from src.features.feature_sets import CONFIRMATION_V1, HISTORICAL
from src.preprocessing.cleaning import missing_marker, normalize_identifier
from src.preprocessing.pipelines import (build_preprocessor as build_shared_preprocessor,
                                         confirmation_inputs, log_counts)


def prepare_frame(df: pd.DataFrame, columns=None, version: str = HISTORICAL) -> pd.DataFrame:
    """Validate the selected engineered schema and normalize values without fitting."""
    if version == CONFIRMATION_V1:
        return confirmation_inputs(df, "classification")
    # Older fitted FunctionTransformers call this function with no keyword arguments.
    legacy_artifact = columns is None
    expected = [column for column in ALL_FEATURES if column in df] if legacy_artifact else list(columns)
    missing = sorted(set(expected) - set(df))
    if missing or not df.columns.is_unique:
        raise ValueError(f"Expected unique engineered classification columns; missing: {missing}. "
                         "Use the raw booking adapter for H2-style inputs.")
    out = df[expected].copy()
    for col in out:
        if col == "Agent":
            out[col] = normalize_identifier(out[col])
        elif col in CAT_COLS:
            out[col] = out[col].map(missing_marker)
        else:
            values = pd.to_numeric(out[col].map(missing_marker), errors="raise").astype(float)
            if np.isinf(values).any():
                raise ValueError(f"{col} must be finite or missing")
            if col in SKEW_COLS and (values.dropna() < 0).any():
                raise ValueError(f"{col} must be nonnegative")
            if col in BIN_COLS and not values.dropna().isin([0, 1]).all():
                raise ValueError(f"{col} must be binary or missing")
            out[col] = values
    return _encode_agent(out) if legacy_artifact and "Agent" in out else out


def _encode_agent(frame):
    out = frame.copy()
    out["Agent"] = out["Agent"].astype(object).fillna("None")
    return out


def build_preprocessor(drop_features=(), *, version=HISTORICAL) -> ColumnTransformer:
    """Create an unfitted encoder for the selected version and historical mask."""
    if version == CONFIRMATION_V1:
        if drop_features:
            raise ValueError("The confirmation-v1 allowlist is fixed")
        return build_shared_preprocessor("classification", version=version)
    if version != HISTORICAL:
        raise ValueError(f"Unknown classification contract {version!r}")
    groups = dict(numeric=NUM_COLS, skewed=SKEW_COLS, binary=BIN_COLS, categorical=CAT_COLS)
    drop = set(drop_features)
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler())])
    skew = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("log1p", FunctionTransformer(log_counts, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    binary = SimpleImputer(strategy="most_frequent", keep_empty_features=True)
    cat_columns = [c for c in groups["categorical"] if c not in drop]
    cat_steps = []
    if "Agent" in cat_columns:
        cat_steps.append(("agent_category", FunctionTransformer(_encode_agent, feature_names_out="one-to-one")))
    cat_steps.extend([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing", keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005,
                                 sparse_output=False)),
    ])
    transformers = [
        ("num", numeric, [c for c in groups["numeric"] if c not in drop]),
        ("skew", skew, [c for c in groups["skewed"] if c not in drop]),
        ("bin", binary, [c for c in groups["binary"] if c not in drop]),
        ("cat", Pipeline(cat_steps), cat_columns),
    ]
    return ColumnTransformer([item for item in transformers if item[2]],
                             remainder="drop", verbose_feature_names_out=True)


def build_pipeline(model, drop_features=(), *, version=HISTORICAL) -> Pipeline:
    """Build an engineered-input pipeline. Raw inputs use prepare_inference_frame."""
    cols = build_preprocessor(drop_features, version=version)
    expected = tuple(c for _, _, columns in cols.transformers for c in columns)
    if not expected:
        raise ValueError("A classifier needs at least one model input")
    return Pipeline([
        ("prepare", FunctionTransformer(prepare_frame, kw_args={"columns": expected, "version": version})),
        ("cols", cols),
        ("clf", model),
    ])
