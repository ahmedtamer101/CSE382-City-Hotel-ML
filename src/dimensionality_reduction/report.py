"""Aggregate development evidence, figures and grouped-CV model choices."""
from __future__ import annotations

from time import perf_counter

import matplotlib
import numpy as np
import pandas as pd

from .models import METRICS, VARIANCE_TARGET, score_values
from .references import file_record, trusted_pipeline

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator


def grouped_summary(record, task):
    return {f"{key}_{stat}": float(reduce([row["metrics"][key] for row in record["folds"]]))
            for key in METRICS[task] for stat, reduce in (("mean", np.mean), ("std", np.std))}


def select_models(records):
    choices = {}
    for task, metric, selector in (("regression", "rmse", min), ("classification", "roc_auc", max)):
        incumbent = "original" if task == "regression" else "incumbent_original"
        ordered = [incumbent, *(name for name in records[task] if name != incumbent)]
        scores = {name: grouped_summary(records[task][name], task)[f"{metric}_mean"] for name in ordered}
        selected = selector(scores, key=scores.get)
        choices[task] = {"criterion": metric, "direction": "minimize" if task == "regression" else "maximize",
                         "grouped_cv_means": scores, "incumbent": incumbent, "recommended": selected,
                         "changed": selected != incumbent, "delta_vs_incumbent": scores[selected] - scores[incumbent],
                         "tie_rule": "Keep the incumbent on exact ties, then use the listed variant order."}
    return choices


def prediction_benchmark(model, task, engineered):
    """Warm once and time three end-to-end score calls on the same ordered rows."""
    score_values(model, task, engineered)
    times = []
    for _ in range(3):
        start = perf_counter()
        score_values(model, task, engineered)
        times.append(perf_counter() - start)
    return float(np.median(times))


def write_tables(output, records, timings):
    folds, grouped, validation, deltas, widths, spectra, costs = [], [], [], [], [], [], []
    for task, variants in records.items():
        original = variants["original"]
        for name, record in variants.items():
            outer = record["outer"]
            ids = {"task": task, "family": record["family"], "representation": name}
            grouped.append(ids | grouped_summary(record, task))
            validation.append(ids | outer["metrics"])
            historical = record.get("historical_cv_timing")
            seconds = [row["fit_seconds"] for row in record["folds"]]
            costs.append(ids | {
                "fit_time_origin": record.get("source_run", "representation comparison"),
                "outer_fit_seconds": outer["fit_seconds"],
                "cv_fit_seconds_mean": historical["mean_fit_seconds"] if historical else np.mean(seconds),
                "cv_fit_seconds_std": historical["std_fit_seconds"] if historical else np.std(seconds),
                "historical_cv_scoring_seconds_mean": historical["mean_score_seconds"] if historical else None,
                "comparison_fit_and_evaluation_wall_seconds": record.get("fit_wall_seconds"),
                "validation_prediction_seconds_median": timings[task][name],
            })
            for fold, row in enumerate([*record["folds"], outer], 1):
                is_outer = row is outer
                scope = {"partition": "outer_train" if is_outer else "cv", "fold": None if is_outer else fold}
                width_row = row
                if not is_outer:
                    folds.append(ids | {"fold": fold, "held_rows": row["held_rows"],
                                        "fit_seconds": row["fit_seconds"]} | row["metrics"])
                if not is_outer and name in {"pca", "lda"}:
                    reference = original["folds"][fold - 1]
                elif is_outer and name in {"pca", "lda"}:
                    reference = original["outer"]
                else:
                    reference = None
                if reference is not None:
                    deltas.append(ids | scope | {key: row["metrics"][key] - reference["metrics"][key]
                                                 for key in METRICS[task]})
                if not is_outer and name == "original":
                    pca = variants["pca"]["folds"][fold - 1]
                    width_row = {"original_features": pca["original_features"],
                                 "model_features": pca["original_features"], "fit_rows": pca["fit_rows"]}
                if "original_features" in width_row:
                    before, after = width_row["original_features"], width_row["model_features"]
                    widths.append(ids | scope | {
                        "width_evidence": ("matched fold preprocessing" if name == "original" and not is_outer
                                           else "fitted pipeline"),
                        "fit_rows": width_row["fit_rows"], "original_features": before, "model_features": after,
                        "feature_reduction_fraction": 1 - after / before,
                        "retained_variance": width_row.get("retained_variance"),
                        "estimated_fit_workspace_bytes": width_row.get("estimated_fit_workspace_bytes"),
                    })
                if name == "pca":
                    for i, (ratio, cumulative) in enumerate(zip(row["explained_variance_ratio"],
                                                               row["cumulative_variance"]), 1):
                        spectra.append(ids | scope | {"component": i, "explained_variance_ratio": ratio,
                                                      "cumulative_explained_variance": cumulative,
                                                      "retained": i <= row["model_features"]})
    tables = {"fold-metrics": folds, "grouped-cv-comparison": grouped, "validation-comparison": validation,
              "paired-metric-deltas": deltas, "dimensions": widths, "pca-explained-variance": spectra,
              "computational-cost": costs}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)


def pca_figures(output, task, outer):
    count = outer["model_features"]
    index = np.arange(1, len(outer["explained_variance_ratio"]) + 1)
    for name, values, ylabel in (
        ("scree", outer["explained_variance_ratio"], "Explained variance (%)"),
        ("cumulative", outer["cumulative_variance"], "Cumulative explained variance (%)"),
    ):
        fig, ax = plt.subplots(figsize=(7.6, 4.4), layout="constrained")
        ax.plot(index, 100 * np.asarray(values), color="#126887", linewidth=2)
        ax.axvline(count, color="#ad521d", linestyle="--", label=f"{count} components retained")
        if name == "cumulative":
            ax.axhline(100 * VARIANCE_TARGET, color="#5b6274", linestyle=":", label="90% training variance")
        ax.set(title=f"{task.title()} PCA · outer training", xlabel="Principal component", ylabel=ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=0.22)
        ax.legend()
        fig.savefig(output / f"{task}-pca-{name}.png", dpi=150)
        plt.close(fig)


def lda_figure(output, lda_scores, labs):
    if lda_scores.shape != (len(labs), 1) or not np.isfinite(lda_scores).all() or set(labs) != {0, 1}:
        raise ValueError("LDA figure requires one finite component and both classes")
    values = lda_scores[:, 0]
    bins = np.histogram_bin_edges(values, bins=35)
    fig, ax = plt.subplots(figsize=(7.6, 4.4), layout="constrained")
    for label, color, text in ((0, "#126887", "IsCanceled=0"), (1, "#ad521d", "IsCanceled=1")):
        sample = values[labs == label]
        ax.hist(sample, bins=bins, density=True, histtype="step", linewidth=2, color=color,
                label=f"{text} (n={len(sample):,})")
    ax.set(title="LDA class distributions · development validation",
           xlabel="Discriminant component 1", ylabel="Within-class density")
    ax.grid(axis="y", alpha=0.22)
    ax.legend()
    fig.savefig(output / "classification-lda-distribution.png", dpi=150)
    plt.close(fig)


def comparison_markdown(records, choices):
    lines = ["# Development comparison of feature representations", "",
             "This report uses the five frozen grouped folds and the separate development validation partition.",
             "The original classifier in the representation comparison is Logistic Regression. "
             "The HistGradientBoosting incumbent is included for model selection.", ""]
    for task, metric, direction in (("regression", "rmse", -1), ("classification", "roc_auc", 1)):
        variants = records[task]
        lines += [f"## {task.title()}", "",
                  f"| Representation | Grouped CV {metric.upper()} mean ± SD | Development validation "
                  f"{metric.upper()} | Outer dimensions | Retained PCA variance |",
                  "|---|---:|---:|---:|---:|"]
        for name, record in variants.items():
            summary = grouped_summary(record, task)
            outer = record["outer"]
            variance = outer.get("retained_variance")
            variance_text = f"{variance:.2%}" if variance is not None else "—"
            lines.append(f"| {name.replace('_', ' ')} | {summary[f'{metric}_mean']:.6f} ± "
                         f"{summary[f'{metric}_std']:.6f} | {outer['metrics'][metric]:.6f} | "
                         f"{outer['original_features']} → {outer['model_features']} | {variance_text} |")
        lines.append("")
        original = records[task]["original"]
        for name, record in variants.items():
            if name not in {"pca", "lda"}:
                continue
            differences = [row["metrics"][metric] - base["metrics"][metric]
                           for row, base in zip(record["folds"], original["folds"])]
            delta = float(np.mean(differences))
            trend = "improved" if direction * delta > 0 else "worsened" if direction * delta < 0 else "matched"
            wins = sum(direction * value > 0 for value in differences)
            lines.append(f"- {name.upper()} {trend} mean held-fold {metric.upper()} by a signed difference "
                         f"of {delta:+.6f} versus the same original estimator. It scored better on "
                         f"{wins}/{len(differences)} folds.")
        choice = choices[task]
        selected = variants[choice["recommended"]]
        lines += [f"- The grouped CV rule recommends {selected['family'].replace('_', ' ')} "
                  f"with {choice['recommended'].replace('incumbent_', '')} features. "
                  f"Change from incumbent in {metric.upper()} is {choice['delta_vs_incumbent']:+.6f}.", ""]
    lines += ["Timing compares the full fitted prediction pipelines on the same validation rows, with a warmed "
              "median of three runs. Historical fit times provide context across sessions.",
              "PCA retains training predictor variance. LDA uses fitting labels to learn one axis. "
              "Neither quantity directly measures predictive accuracy. The LDA figure describes the "
              "validation projection using class labels for display.", "",
              "[Fold metrics](fold-metrics.csv) · [Paired differences](paired-metric-deltas.csv) · "
              "[Grouped summaries](grouped-cv-comparison.csv) · [Development validation](validation-comparison.csv) · "
              "[Dimensions](dimensions.csv) · [Explained variance](pca-explained-variance.csv) · "
              "[Computational cost](computational-cost.csv)", ""]
    return "\n".join(lines)


def publish_evidence(output, frozen, records):
    timings = {}
    for task, variants in records.items():
        data = frozen[task]
        engineered = data.data.X.iloc[data.validation]
        timings[task] = {}
        for name, record in variants.items():
            model = trusted_pipeline(record["pipeline"])
            timings[task][name] = prediction_benchmark(model, task, engineered)
            if name == "lda":
                lda_figure(output, model[:-1].transform(engineered), data.data.y[data.validation])
        pca_figures(output, task, variants["pca"]["outer"])
    write_tables(output, records, timings)
    choices = select_models(records)
    (output / "comparison.md").write_text(comparison_markdown(records, choices), encoding="utf-8")
    return choices, {path.name: file_record(path)["sha256"] for path in sorted(output.iterdir())}
