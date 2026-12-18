"""Write aggregate comparisons from verified development metrics and saved scores."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

from .evaluate import plt  # Uses the repository's headless plotting backend.

LABELS = {"dummy_majority": "Dummy majority", "logistic_regression": "Logistic Regression",
          "random_forest": "Random Forest", "hist_gradient_boosting": "HistGradientBoosting"}
COLORS = {"dummy_majority": "#6b7280", "logistic_regression": "#1269a8",
          "random_forest": "#157059", "hist_gradient_boosting": "#a13e17"}


def flatten(summary):
    return {f"{metric}_{stat}": value for metric, stats in summary.items() for stat, value in stats.items()}


def figures(folder, actual, rows, scores):
    matrix, axes = plt.subplots(2, 4, figsize=(13, 6.8), layout="constrained")
    roc, roc_ax = plt.subplots(figsize=(7.5, 5.5), layout="constrained")
    pr, pr_ax = plt.subplots(figsize=(7.5, 5.5), layout="constrained")
    max_count = max(row["validation"][key] for row in rows for key in ("tn", "fp", "fn", "tp"))
    for row in rows:
        family, variant = row["family"], row["variant"]
        ax = axes[int(variant == "tuned"), list(LABELS).index(family)]
        probability = scores[family, variant]
        label = f"{LABELS[family]} ({variant})"
        metrics = row["validation"]
        confusion = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
        display = ConfusionMatrixDisplay(confusion, display_labels=["Not canceled", "Canceled"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d", im_kw={"vmin": 0, "vmax": max_count})
        for count, text in zip(confusion.flat, display.text_.flat):
            text.set_color("white" if count > 0.6 * max_count else "#0f172a")
        ax.set_title(f"{LABELS[family]}\n{variant.capitalize()}", fontsize=10)
        style = "--" if variant == "baseline" else "-"
        if row["fit_source"] == "matched_baseline":
            # Coincident comparisons share a single plotted line and legend entry.
            continue
        if variant == "baseline" and any(other["family"] == family and other["fit_source"] == "matched_baseline"
                                         for other in rows):
            label = f"{LABELS[family]} (baseline = tuned)"
        fpr, tpr, _ = roc_curve(actual, probability)
        precision, recall, _ = precision_recall_curve(actual, probability)
        roc_ax.plot(fpr, tpr, style, color=COLORS[family], label=f"{label}  {metrics['roc_auc']:.3f}")
        pr_ax.step(recall[::-1], precision[::-1], where="pre", linestyle=style, color=COLORS[family],
                   label=f"{label}  {metrics['average_precision']:.3f}")

    axes[1, 0].set_axis_off()
    matrix.suptitle("Development validation confusion matrices | cancellation threshold ≥ 0.5")
    roc_ax.plot([0, 1], [0, 1], linestyle=":", color="#9ca3af", linewidth=1)
    roc_ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Development validation ROC curves")
    pr_ax.set(xlabel="Recall", ylabel="Precision", title="Development validation precision-recall curves")
    roc_ax.legend(loc="lower right", fontsize=8, title="ROC-AUC")
    pr_ax.legend(loc="lower left", fontsize=8, title="Average precision")
    for figure, name in ((matrix, "confusion_matrices"), (roc, "roc_curves"), (pr, "precision_recall_curves")):
        figure.savefig(folder / f"{name}.png", dpi=160)
        plt.close(figure)


def comparison_markdown(rows, durations):
    columns = ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision")
    lines = ["# Verified classification development comparison", "",
             "The positive class is `IsCanceled=1`. A probability at or above 0.5 predicts cancellation.",
             "CV values come from the five frozen training folds and use the population standard deviation.",
             "Validation values describe 12,087 retained development bookings.", "",
             "| Family | Variant | Accuracy | Precision | Recall | F1 | ROC-AUC | AP | CV ROC-AUC mean ± SD | TN / FP / FN / TP |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        metrics, cv = row["validation"], row["cv"]["roc_auc"]
        values = " | ".join(f"{metrics[key]:.6f}" for key in columns)
        counts = " / ".join(str(metrics[key]) for key in ("tn", "fp", "fn", "tp"))
        lines.append(f"| {LABELS[row['family']]} | {row['variant']} | {values} | "
                     f"{cv['mean']:.6f} ± {cv['std']:.6f} | {counts} |")
    lines.extend(["", "## Interpretation", ""])
    tuned = {row["family"]: row for row in rows if row["variant"] == "tuned"}
    winner = max(tuned, key=lambda family: tuned[family]["cv"]["roc_auc"]["mean"])
    lines.append(f"The provisional lead by grouped CV ROC-AUC is **{LABELS[winner]}** "
                 f"({tuned[winner]['cv']['roc_auc']['mean']:.6f}).")
    lines.append("")
    for row in rows:
        if row["variant"] != "baseline":
            continue
        family = row["family"]
        selected = tuned[family]
        cv_delta = selected["cv"]["roc_auc"]["mean"] - row["cv"]["roc_auc"]["mean"]
        deltas = [f"{label} {selected['validation'][key] - row['validation'][key]:+.6f}"
                  for key, label in (("roc_auc", "ROC-AUC"), ("average_precision", "AP"),
                                     ("f1", "F1"), ("recall", "recall"))]
        reuse = " The search selected the baseline configuration." if selected["fit_reused"] else ""
        lines.append(f"- **{LABELS[family]}** had a grouped CV ROC-AUC change of {cv_delta:+.6f}. "
                     f"Development validation changes were {', '.join(deltas)}.{reuse}")
    dummy = rows[0]["validation"]
    lines.append(f"- **Dummy majority** had accuracy {dummy['accuracy']:.6f} and cancellation recall "
                 f"{dummy['recall']:.6f}. It provides a reference for the retained class balance.")
    lines.extend(["", "The matched HistGradientBoosting baseline and selected fit use `early_stopping=False`. "
                  "The earlier HistGradientBoosting reference used automatic internal early stopping.",
                  "", "## Durations in seconds", "",
                  "| Family | Baseline or reference fit | Fit source | Search wall time | Selected pipeline fit | New selected fit |",
                  "|---|---:|---|---:|---:|---:|"])
    for row in durations:
        times = [f"{row[key]:.3f}" if row[key] is not None else "n/a" for key in
                 ("baseline_fit_seconds", "search_seconds", "selected_pipeline_fit_seconds", "new_selected_fit_seconds")]
        lines.append(f"| {LABELS[row['family']]} | {times[0]} | {row['baseline_fit_source']} | {times[1]} | "
                     f"{times[2]} | {times[3]} |")
    lines.extend(["", "Reference fit times were measured during the earlier run. "
                  "Search time includes all five folds for each candidate, preprocessing and scoring. "
                  "A reused selected pipeline adds zero new fitting time.", ""])
    return "\n".join(lines)


def create_report(folder, actual, rows, scores, searches, dummy_folds):
    validation, cv_comparison = [], []
    for row in rows:
        shared = {key: row[key] for key in ("family", "variant", "candidate")}
        validation.append(shared | {key: row[key] for key in ("fit_source", "fit_reused", "fit_seconds")}
                          | row["validation"])
        cv_comparison.append(shared | flatten(row["cv"]))
    pd.DataFrame(validation).convert_dtypes().to_csv(folder / "validation_comparison.csv", index=False)
    pd.DataFrame(cv_comparison).convert_dtypes().to_csv(folder / "grouped_cv_comparison.csv", index=False)

    search_rows, fold_rows = [], []
    for family, search in searches.items():
        for candidate in search["candidates"]:
            identity = {"family": family, "candidate": candidate["candidate"], "is_baseline": candidate["is_baseline"],
                        "selected": candidate["candidate"] == search["selected_candidate"]}
            search_rows.append(identity | {"parameters": json.dumps(candidate["parameters"], sort_keys=True)}
                               | flatten(candidate["summary"]))
            fold_rows.extend(identity | fold for fold in candidate["folds"])
    fold_rows.extend({"family": "dummy_majority", "candidate": None, "is_baseline": False, "selected": False} | fold
                     for fold in dummy_folds)
    pd.DataFrame(search_rows).to_csv(folder / "search_candidates.csv", index=False)
    pd.DataFrame(fold_rows).convert_dtypes().to_csv(folder / "fold_metrics.csv", index=False)
    (folder / "search_results.json").write_text(json.dumps(searches, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    tuned = {row["family"]: row for row in rows if row["variant"] == "tuned"}
    durations = []
    for row in rows:
        family = row["family"]
        if row["variant"] == "tuned":
            continue
        selected = tuned.get(family)
        durations.append({"family": family, "baseline_fit_source": row["fit_source"],
                          "baseline_fit_seconds": row["fit_seconds"],
                          "search_seconds": searches[family]["seconds"] if selected else None,
                          "selected_pipeline_fit_seconds": selected["fit_seconds"] if selected else None,
                          "new_selected_fit_seconds": (0.0 if selected["fit_reused"] else selected["fit_seconds"])
                          if selected else None})
    pd.DataFrame(durations).to_csv(folder / "durations.csv", index=False)
    figures(folder, actual, rows, scores)
    (folder / "comparison.md").write_text(comparison_markdown(rows, durations), encoding="utf-8")
