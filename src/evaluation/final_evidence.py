"""Metric calculation and aggregate figures for the two final holdout tasks."""

import json

from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from src.classification.evaluate import plt
from src.classification.experiment import probabilities, scored
from src.classification.predict import cancellation_decisions
from src.preprocessing.development import binary_target
from src.regression.experiment import metrics, predict

from .final_protocol import require


def validate_actual(task, actual, rows):
    actual = np.asarray(actual)
    require(actual.shape == (rows,) and rows >= 2, "Target count or alignment differs from the frozen roster.")
    if task == "regression":
        actual = actual.astype(float)
        require(np.isfinite(actual).all() and ((actual >= 0) & (actual <= 1000)).all(),
                "The ADR archive contains an invalid target. Contact the custodian.")
        return actual
    actual = binary_target(actual)
    require(len(np.unique(actual)) == 2, "Both cancellation labels are needed for the frozen evaluation.")
    return actual


def validate_scores(task, scores, rows):
    require(scores.shape == (rows,) and np.isfinite(scores).all(),
            "The pipeline must produce one finite score per attested booking.")
    if task == "classification":
        require(((scores >= 0) & (scores <= 1)).all(), "Cancellation probabilities must be in [0, 1].")
    return scores


def score_pipeline(task, model, frame):
    require(frame.index.equals(pd.RangeIndex(len(frame))), "The ordered input positions changed.")
    scorer = predict if task == "regression" else probabilities
    return validate_scores(task, np.asarray(scorer(model, frame), dtype=float), len(frame))


def evaluate(task, actual, scores):
    actual = validate_actual(task, actual, len(actual))
    scores = validate_scores(task, scores, len(actual))
    if task == "regression":
        residuals = actual - scores
        return metrics(actual, scores) | {
            "mean_residual_actual_minus_predicted": float(residuals.mean()),
            "median_residual_actual_minus_predicted": float(np.median(residuals)),
            "residual_population_sd": float(residuals.std(ddof=0)),
        }
    values = scored(actual, scores)
    require(sum(values[k] for k in ("tn", "fp", "fn", "tp")) == len(actual),
            "Confusion counts differ from the frozen roster.")
    return values


def aggregate_rows(manifest, results):
    for row in manifest["reporting"]:
        name = row["artifact"]
        record = manifest["artifacts"][name]
        task = record["task"]
        yield {
            "task": task, "configuration": row["label"], "representation": row["representation"],
            "selected_for_application": row["selected_for_application"], "artifact": name,
            "pipeline_sha256": record["sha256"],
            "development_training_rows": manifest["tasks"][task]["training_rows"],
            "development_validation_rows": manifest["tasks"][task]["validation_rows"],
            "final_holdout_rows": manifest["tasks"][task]["rows"],
            "development_training_fit_seconds": row["fit_seconds"],
            **{f"development_grouped_cv_{key}": value for key, value in row["cv"].items()},
            **{f"development_validation_{key}": value for key, value in row["validation"].items()},
            **{f"final_holdout_{key}": value for key, value in results[name].items()},
        }


def aggregate_tables(manifest, results):
    rows = list(aggregate_rows(manifest, results))
    outputs = {}
    for task in manifest["tasks"]:
        task_rows = [row for row in rows if row["task"] == task]
        outputs[f"{task}-comparison.csv"] = pd.DataFrame(task_rows).to_csv(index=False, lineterminator="\n")
    outputs["metrics.json"] = json.dumps(
        {"run_id": manifest["schema"], "partition": "Final supervised holdout", "comparison": rows},
        indent=2, allow_nan=False,
    ) + "\n"
    return outputs


def classification_curves(actual, probability, thresholds):
    # Fixed score thresholds yield aggregate points without storing any observed score cutoffs.
    actual = np.asarray(actual, dtype=bool)
    tp = np.array([np.count_nonzero(actual & (probability >= t)) for t in thresholds])
    fp = np.array([np.count_nonzero(~actual & (probability >= t)) for t in thresholds])
    recall = np.r_[0, tp / actual.sum()]
    fpr = np.r_[0, fp / (~actual).sum()]
    precision = np.r_[1, np.divide(tp, tp + fp, out=np.ones(len(tp)), where=tp + fp > 0)]
    return fpr, recall, precision


def write_classification(path, label, actual, probability, values, chart_spec):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    try:
        matrix = [[values["tn"], values["fp"]], [values["fn"], values["tp"]]]
        ConfusionMatrixDisplay(np.array(matrix), display_labels=[0, 1]).plot(
            ax=axes[0], colorbar=False, values_format="d"
        )
        axes[0].set_title("Confusion matrix at 0.5")
        steps = chart_spec["curve_steps"]
        fpr, recall, precision = classification_curves(actual, probability, np.linspace(1, 0, steps + 1))
        axes[1].plot(fpr, recall)
        axes[1].plot([0, 1], [0, 1], linestyle=":", color="grey")
        axes[1].set(xlabel="False positive rate", ylabel="True positive rate",
                    title=f"ROC | AUC {values['roc_auc']:.3f}", xlim=(0, 1.02), ylim=(0, 1.02))
        axes[2].plot(recall, precision, drawstyle="steps-pre")
        axes[2].set(xlabel="Recall", ylabel="Precision",
                    title=f"Precision–recall | AP {values['average_precision']:.3f}",
                    xlim=(0, 1.02), ylim=(0, 1.02))
        fig.suptitle(f"{label} | Final supervised holdout (n={len(actual):,})")
        fig.savefig(path, dpi=135)
    finally:
        plt.close(fig)


def ranges(bounds):
    return [f"<{bounds[0]}", *[f"{lo}–<{hi}" for lo, hi in zip(bounds, bounds[1:])], f"≥{bounds[-1]}"]


def write_regression(path, label, actual, scores, chart_spec):
    bounds = chart_spec["adr_boundaries"]
    cuts = chart_spec["residual_boundaries"]
    minimum = chart_spec["minimum_display_cell"]
    actual_bins, predicted_bins = np.digitize(actual, bounds), np.digitize(scores, bounds)
    n = len(bounds) + 1
    counts = np.zeros((n, n), dtype=int)
    np.add.at(counts, (predicted_bins, actual_bins), 1)
    residuals = actual - scores
    hist = np.bincount(np.digitize(residuals, cuts), minlength=len(cuts) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    try:
        labels = ranges(bounds)
        shown = np.ma.masked_less(counts, minimum)
        graphic = axes[0].imshow(shown, origin="lower", cmap="Blues", interpolation="none")
        axes[0].plot(range(n), range(n), linestyle=":", color="#666666")
        axes[0].set(xticks=range(n), xticklabels=labels, yticks=range(n), yticklabels=labels,
                    xlabel="Actual ADR", ylabel="Predicted ADR", title="Actual versus predicted")
        axes[0].tick_params(axis="x", labelrotation=55)
        fig.colorbar(graphic, ax=axes[0], label="Bookings", ticks=MaxNLocator(integer=True))
        displayed = np.where(hist >= minimum, hist.astype(float), np.nan)
        axes[1].bar(range(len(hist)), displayed)
        axes[1].set(xticks=range(len(hist)), xticklabels=ranges(cuts), xlabel="Actual ADR minus predicted ADR",
                    ylabel="Bookings", title="Residual distribution")
        axes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
        axes[1].tick_params(axis="x", labelrotation=55)
        fig.suptitle(f"{label} | Final supervised holdout (n={len(actual):,}, bins below {minimum} hidden)")
        fig.savefig(path, dpi=135)
    finally:
        plt.close(fig)


def write_diagnostic(path, record, actual, scores, values, chart_spec):
    label = record["label"]
    if record["task"] == "regression":
        write_regression(path, label, actual, scores, chart_spec)
    else:
        write_classification(path, label, actual, scores, values, chart_spec)


def private_decisions(task, scores):
    return cancellation_decisions(scores) if task == "classification" else np.empty(0, dtype=int)
