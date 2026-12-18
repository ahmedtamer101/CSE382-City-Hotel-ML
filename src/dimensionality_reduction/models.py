"""Fold-local PCA/LDA pipelines and their development evaluation."""
from __future__ import annotations

from time import perf_counter

import joblib
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.classification import experiment as classification_experiment
from src.classification.predict import cancellation_decisions
from src.features.feature_sets import CONFIRMATION_RAW, CONFIRMATION_V1
from src.preprocessing.pipelines import prepare_inference_frame
from src.regression import experiment as regression_experiment

VARIANCE_TARGET = 0.90
NATIVE_THREADS = 2
WORKSPACE_LIMIT = 512 * 1024**2
HGB = "hist_gradient_boosting"
LOGISTIC = "logistic_regression"
FAMILIES = {"regression": HGB, "classification": LOGISTIC}
REPRESENTATIONS = {"regression": ("original", "pca"),
                   "classification": ("original", "pca", "lda")}
METRICS = {"regression": tuple(regression_experiment.SCORERS),
           "classification": (*classification_experiment.METRICS, *classification_experiment.COUNTS)}
RAW_EXAMPLES = [
    {"LeadTime": 14, "ArrivalDateYear": 2017, "ArrivalDateMonth": "August",
     "ArrivalDateDayOfMonth": 1, "Meal": "BB", "MarketSegment": "Direct",
     "DistributionChannel": "Direct", "ReservedRoomType": "A", "Agent": None},
    {"LeadTime": 0, "ArrivalDateYear": 2017, "ArrivalDateMonth": "January",
     "ArrivalDateDayOfMonth": 2, "Meal": "SC", "MarketSegment": "Online TA",
     "DistributionChannel": "TA/TO", "ReservedRoomType": "D", "Agent": "9"},
]


def dense_workspace(shape):
    """Conservative working-array estimate, separate from process overhead."""
    rows, columns = shape
    rank_bound = min(rows, columns)
    return 8 * (8 * rows * columns + 4 * rank_bound**2)


class DenseReductionInput(TransformerMixin, BaseEstimator):
    """Bound the float64 working arrays before densifying a reduction input."""

    def fit(self, X, y=None):
        self.transform(X)
        return self

    def fit_transform(self, X, y=None):
        return self.transform(X)

    def transform(self, X):
        estimate = dense_workspace(X.shape)
        if estimate > WORKSPACE_LIMIT:
            raise MemoryError(f"Estimated reduction arrays need {estimate / 1024**2:.1f} MiB "
                              f"for shape {X.shape}; limit is {WORKSPACE_LIMIT / 1024**2:.0f} MiB")
        return X.astype(np.float64, copy=False).toarray() if sparse.issparse(X) else np.asarray(X, dtype=np.float64)


class VariancePCA(TransformerMixin, BaseEstimator):
    """Keep the full sklearn PCA spectrum and expose the selected leading scores."""

    def __init__(self, variance_target=VARIANCE_TARGET):
        self.variance_target = variance_target

    def fit(self, X, y=None):
        if not 0 < self.variance_target < 1:
            raise ValueError("PCA variance target must be between zero and one")
        self.pca_ = PCA(svd_solver="full", whiten=False).fit(X)
        self.cumulative_ = np.cumsum(self.pca_.explained_variance_ratio_)
        if not np.isfinite(self.cumulative_).all() or self.cumulative_[-1] < self.variance_target:
            raise ValueError("PCA requires a finite, nonzero training variance spectrum")
        self.n_components_ = int(np.searchsorted(self.cumulative_, self.variance_target)) + 1
        return self

    def transform(self, X):
        check_is_fitted(self, "n_components_")
        scores = self.pca_.transform(X)
        # Copy a truncated view so the estimator retains only the selected columns.
        return scores[:, :self.n_components_].copy() if self.n_components_ < scores.shape[1] else scores


def build_pipeline(task, representation, parameters, *, family=None):
    if representation not in REPRESENTATIONS[task]:
        raise ValueError(f"Unknown representation {representation!r} for {task}")
    family = family or FAMILIES[task]
    builder = regression_experiment.pipeline if task == "regression" else classification_experiment.pipeline
    base = builder(family, parameters)
    estimator = base.steps[-1][1]
    if estimator.get_params(deep=False) != parameters:
        raise ValueError(f"Resolved {family} parameters differ from the saved configuration")
    if family == HGB and estimator.early_stopping is not False:
        raise ValueError("HistGradientBoosting internal early stopping must be disabled")
    if representation == "original":
        return base
    reducer = (VariancePCA() if representation == "pca"
               else LinearDiscriminantAnalysis(n_components=1, solver="svd"))
    return Pipeline([*base.steps[:-1], ("dense", DenseReductionInput()), ("reduce", reducer), base.steps[-1]])


def preprocessed_width(model, task):
    name = "preprocess" if task == "regression" else "cols"
    return len(model[name].get_feature_names_out())


def dimensions(model, task, representation, fit_rows):
    width = preprocessed_width(model, task)
    result = {"original_features": width, "model_features": width, "fit_rows": fit_rows}
    if representation == "original":
        return result
    reducer = model["reduce"]
    result["estimated_fit_workspace_bytes"] = dense_workspace((fit_rows, width))
    if representation == "pca":
        ratios = reducer.pca_.explained_variance_ratio_
        cumulative = reducer.cumulative_
        count = reducer.n_components_
        if (len(ratios) != min(fit_rows, width) or np.any(ratios < 0)
                or not np.isclose(cumulative[-1], 1.0)
                or not 1 <= count <= width or cumulative[count - 1] < VARIANCE_TARGET
                or (count > 1 and cumulative[count - 2] >= VARIANCE_TARGET)
                or model.steps[-1][1].n_features_in_ != count):
            raise ValueError("Fitted PCA spectrum or retained dimension is invalid")
        result.update(model_features=count, retained_variance=float(cumulative[count - 1]),
                      explained_variance_ratio=ratios.tolist(), cumulative_variance=cumulative.tolist())
    else:
        if (list(reducer.classes_) != [0, 1] or reducer.scalings_.shape[1] != 1
                or model.steps[-1][1].n_features_in_ != 1):
            raise ValueError("Binary LDA must yield one usable discriminant component")
        result["model_features"] = 1
    return result


def score_values(model, task, engineered):
    scores = (regression_experiment.predict(model, engineered) if task == "regression"
              else classification_experiment.probabilities(model, engineered))
    if scores.shape != (len(engineered),) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per booking")
    return scores


def metrics(task, labels, scores):
    return (regression_experiment.metrics(labels, scores) if task == "regression"
            else classification_experiment.scored(labels, scores))


def predict_raw(model, task, bookings):
    """Score H2-style bookings with a fitted pipeline and the approved raw adapter."""
    inputs = prepare_inference_frame(bookings, task, version=CONFIRMATION_V1)
    values = score_values(model, task, inputs)
    if task == "regression":
        return {"predicted_adr": values}
    return {"cancel_probability": values, "predicted_canceled": cancellation_decisions(values)}


def check_pipeline(model, task, representation, parameters, columns, *, family=None):
    family = family or FAMILIES[task]
    expected = build_pipeline(task, representation, parameters, family=family)
    if (list(model.feature_names_in_) != columns
            or classification_experiment.parameter_signature(model) != classification_experiment.parameter_signature(expected)):
        raise ValueError("Fitted pipeline schema, preprocessing or estimator settings differ")
    estimator = model.steps[-1][1]
    if family == HGB:
        if estimator.do_early_stopping_ or estimator.n_iter_ != estimator.max_iter:
            raise ValueError("Saved HistGradientBoosting fit did not use its fixed iterations")
    if task == "classification" and list(model.classes_) != [0, 1]:
        raise ValueError("Saved classifier must use class order [0, 1]")


def raw_probe(model, task):
    """Capture synthetic transform and inference outputs for reload verification."""
    inputs = prepare_inference_frame(RAW_EXAMPLES, task, version=CONFIRMATION_V1)
    transformed = model[:-1].transform(inputs)
    if not np.isfinite(transformed).all() or transformed.shape[0] != len(RAW_EXAMPLES):
        raise ValueError("Raw booking projection failed")
    batch = predict_raw(model, task, RAW_EXAMPLES)
    single = predict_raw(model, task, RAW_EXAMPLES[0])
    for name, values in batch.items():
        np.testing.assert_allclose(single[name], values[:1], atol=1e-10, rtol=1e-12)
    return {"transformed": transformed.tolist(), **{name: values.tolist() for name, values in batch.items()}}


def fit_partition(frozen, task, representation, parameters, fit, held):
    data = frozen.data
    model = build_pipeline(task, representation, parameters)
    start = perf_counter()
    model.fit(data.X.iloc[fit], data.y[fit])
    seconds = perf_counter() - start
    scores = score_values(model, task, data.X.iloc[held])
    return model, scores, {"metrics": metrics(task, data.y[held], scores), "fit_seconds": seconds,
                           **dimensions(model, task, representation, len(fit))}


def fit_variant(frozen, task, representation, parameters, output):
    """Fit on each frozen training fold, then once on outer training."""
    folds = []
    start = perf_counter()
    for fold, (fit, held) in enumerate(frozen.cv.split(), 1):
        print(f"{task} {representation}: fitting fold {fold}/{frozen.cv.get_n_splits()}", flush=True)
        _, _, row = fit_partition(frozen, task, representation, parameters,
                                  frozen.train[fit], frozen.train[held])
        folds.append({"fold": fold, "held_rows": len(held), **row})
    print(f"{task} {representation}: fitting outer training", flush=True)
    model, scores, outer = fit_partition(frozen, task, representation, parameters, frozen.train, frozen.validation)
    fit_wall_seconds = perf_counter() - start
    joblib.dump(model, output / "pipeline.joblib", compress=3)
    np.save(output / "validation-scores.npy", scores, allow_pickle=False)
    return {"folds": folds, "outer": outer, "raw_probe": raw_probe(model, task),
            "fit_wall_seconds": fit_wall_seconds}


def inference_contract():
    return {"feature_contract": CONFIRMATION_V1, "raw_booking_fields": list(CONFIRMATION_RAW),
            "raw_adapter": "src.dimensionality_reduction.models.predict_raw",
            "canonical_adapter": "src.preprocessing.pipelines.prepare_inference_frame",
            "regression_output": "predicted_adr", "classification_outputs":
                ["cancel_probability", "predicted_canceled"],
            "positive_class": 1, "inclusive_probability_threshold": classification_experiment.THRESHOLD}
