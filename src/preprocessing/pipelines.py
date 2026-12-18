"""Reusable scikit-learn preprocessors — the main interface for Members 3, 4 and 5.

Usage (fit ONLY on training data, ideally inside a Pipeline so CV folds stay clean):

    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LinearRegression
    from src.preprocessing import build_preprocessor, load_task_split

    X_train, y_train = load_task_split("regression", "train")
    model = Pipeline([("prep", build_preprocessor("regression")),
                      ("model", LinearRegression())])
    model.fit(X_train, y_train)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from ..features import add_features, get_feature_set, feature_columns
from ..features.feature_sets import CONFIRMATION_RAW, CONFIRMATION_V1, HISTORICAL
from .cleaning import normalize_identifier, standardize


def confirmation_inputs(frame: pd.DataFrame, task: str) -> pd.DataFrame:
    """Normalize the ordered engineered predictors used for fitting and fingerprinting."""
    columns = feature_columns(task, CONFIRMATION_V1)
    missing = sorted(set(columns) - set(frame))
    if missing or not frame.columns.is_unique:
        raise ValueError(f"Expected unique engineered {CONFIRMATION_V1} fields; missing: {missing}")
    out = standardize(frame[columns])
    out["HasAgent"] = out.Agent.notna().astype(int)
    for column in get_feature_set(task, CONFIRMATION_V1)["categorical"]:
        out[column] = out[column].astype("string").astype(object)
    for column in ("ArrivalMonthSin", "ArrivalMonthCos"):
        values = pd.to_numeric(out[column], errors="raise")
        if (values.notna() & ~values.between(-1, 1)).any():
            raise ValueError(f"{column} must be within [-1, 1]")
        values = values.round(12).astype(float)
        out[column] = values.mask(values.eq(0), 0.0)
    out["LeadTime"] = out.LeadTime.astype(float).mask(out.LeadTime.eq(0), 0.0)
    return out


def _make_ohe(min_frequency):
    kwargs = dict(handle_unknown="infrequent_if_exist", min_frequency=min_frequency)
    try:
        return OneHotEncoder(sparse_output=False, **kwargs)
    except TypeError:  # scikit-learn < 1.2
        return OneHotEncoder(sparse=False, **kwargs)


def _to_text(X):
    """Make categorical inputs uniform text so OneHotEncoder never sees mixed types."""
    df = pd.DataFrame(X).astype("object")
    if "Agent" in df:
        df["Agent"] = normalize_identifier(df["Agent"]).astype(object).fillna("None")
    return df.where(df.notna(), "Unknown").astype(str)


def build_preprocessor(task: str, min_frequency: float = 0.005, scale: bool = True,
                       *, version: str = HISTORICAL) -> ColumnTransformer:
    """Unfitted ColumnTransformer for `task` ('regression' | 'classification' | 'clustering').

    scale=False keeps numeric values unscaled (only useful for tree models if you
    want readable thresholds; scaling never hurts trees, so the default is True).
    """
    fs = get_feature_set(task, version)
    scaler = [("scale", StandardScaler())] if scale else []

    numeric = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True))] + scaler)
    skewed = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                       ("log1p", FunctionTransformer(log_counts, feature_names_out="one-to-one"))]
                      + scaler)
    binary = Pipeline([("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True))])
    categorical = Pipeline([
        ("to_text", FunctionTransformer(_to_text, feature_names_out="one-to-one")),
        ("onehot", _make_ohe(min_frequency)),
    ])

    transformers = []
    for name, pipe in (("num", numeric), ("skew", skewed), ("bin", binary), ("cat", categorical)):
        cols = fs[{"num": "numeric", "skew": "skewed", "bin": "binary", "cat": "categorical"}[name]]
        if cols:
            transformers.append((name, pipe, list(cols)))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


def log_counts(values):
    if (np.asarray(values) < 0).any():
        raise ValueError("Log-transformed booking counts must be nonnegative")
    return np.log1p(values)


def prepare_inference_frame(records: pd.DataFrame | dict | list, task: str,
                            *, version: str = HISTORICAL) -> pd.DataFrame:
    """Turn raw booking input (same source labels as H2.csv) into the model input columns.

    Applies the same standardisation + feature engineering as training, but never
    drops rows. Missing optional fields are filled with NaN and imputed by the
    saved preprocessor. Used by the application for new-sample predictions.
    """
    if isinstance(records, dict):
        records = [records]
    df = pd.DataFrame(records).copy()
    needed_raw = ["ArrivalDateMonth", "ArrivalDateYear", "ArrivalDateDayOfMonth",
                  "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children",
                  "Babies", "Agent", "Company"]
    for col in needed_raw:
        if col not in df.columns:
            df[col] = np.nan
    if not df.columns.is_unique:
        raise ValueError("Duplicate booking column labels")
    if version == CONFIRMATION_V1:
        df = df.reindex(columns=CONFIRMATION_RAW)
        df = standardize(df)
        df = add_features(df.reindex(columns=df.columns.union(needed_raw, sort=False)),
                          preserve_unknown=True)
        return confirmation_inputs(df, task)
    df = add_features(standardize(df))
    cols = feature_columns(task, version)
    for col in cols:
        if col not in df.columns:
            df[col] = np.nan
    return df[cols]
