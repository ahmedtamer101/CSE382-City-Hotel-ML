"""Verify the trusted fitted models and publish development regression comparisons."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure
from sklearn.model_selection import ParameterGrid

from src.preprocessing.io import file_sha256, publish_run
from src.regression.experiment import FAMILIES, SCORERS, SELECTION, checked_run, verify_model, write_json
from src.regression.experiment_data import REFERENCE_ID, REFERENCE_SHA256, confirm_hash


def verify_search(family, search, held_rows):
    _, baseline, grid = FAMILIES[family]
    expected = [baseline | params for params in ParameterGrid(grid)]
    candidates = search["candidates"]
    if (search["search_space"] != grid or search["selection_criterion"] != SELECTION
            or [row["parameters"] for row in candidates] != expected
            or [row["id"] for row in candidates] != list(range(1, len(expected) + 1))):
        raise ValueError(f"Unexpected search configuration for {family}")
    for candidate in candidates:
        folds = candidate["folds"]
        if ([(row["fold"], row["held_rows"]) for row in folds] != list(enumerate(held_rows, start=1))
                or candidate["is_baseline"] != (candidate["parameters"] == baseline)):
            raise ValueError(f"Unexpected candidate or fold assignments for {family}")
        values = np.array([[row[metric] for metric in SCORERS] for row in folds])
        np.testing.assert_allclose([candidate["cv_mean"][key] for key in SCORERS], values.mean(axis=0),
                                   atol=1e-10, rtol=1e-12)
        np.testing.assert_allclose([candidate["cv_std"][key] for key in SCORERS], values.std(axis=0),
                                   atol=1e-10, rtol=1e-12)
        np.testing.assert_allclose(values[:, 2] ** 2, values[:, 1], atol=1e-10, rtol=1e-12)
        rank = 1 + sum(other["cv_mean"]["rmse"] < candidate["cv_mean"]["rmse"]
                       for other in candidates)
        if candidate["rank_rmse"] != rank:
            raise ValueError(f"Candidate RMSE rank for {family} is inconsistent with the fold scores")
    selected = min(candidates, key=lambda row: row["cv_mean"]["rmse"])
    if (selected["id"] != search["selected_id"] or selected["rank_rmse"] != 1
            or selected["parameters"] != search["selected_parameters"]):
        raise ValueError(f"Selected candidate for {family} is inconsistent with mean CV RMSE")
    return next(row for row in candidates if row["is_baseline"]), selected


def cv_columns(means, deviations):
    return {f"cv_{name}_{stat}": values[name] for name in SCORERS
            for stat, values in (("mean", means), ("std", deviations))}


def residual_summary(actual, prediction):
    residual = actual - prediction
    return {
        "mean_residual": float(np.mean(residual)),
        "median_residual": float(np.median(residual)),
        "std_residual": float(np.std(residual)),
        "p05_residual": float(np.quantile(residual, 0.05)),
        "p95_residual": float(np.quantile(residual, 0.95)),
        "negative_predictions": int(np.count_nonzero(prediction < 0)),
    }


def plot_comparison(stage, actual, predictions, *, residuals):
    figure = Figure(figsize=(10, 11), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(FAMILIES), 2, sharex=True, sharey=True)
    axis_values = list(predictions.values()) if residuals else [actual, *predictions.values()]
    low = min(np.min(values) for values in axis_values)
    high = max(np.max(values) for values in axis_values)
    padding = max((high - low) * 0.02, 1)
    limits = (low - padding, high + padding)
    residual_limit = max(1, *(np.max(np.abs(actual - values)) for values in predictions.values()))
    y_limits = (-residual_limit * 1.02, residual_limit * 1.02) if residuals else limits
    colors = LinearSegmentedColormap.from_list("density", ["#9ecae1", "#3182bd", "#08306b"])
    scale = LogNorm(vmin=1)
    densities = []
    for ax, ((family, variant), predicted) in zip(axes.flat, predictions.items()):
        x, y = (predicted, actual - predicted) if residuals else (actual, predicted)
        densities.append(ax.hexbin(x, y, gridsize=28, extent=(*limits, *y_limits),
                                   mincnt=1, norm=scale, cmap=colors))
        if residuals:
            ax.axhline(0, color="#a33d32", linestyle="--", linewidth=1)
        else:
            ax.plot(limits, limits, color="#a33d32", linestyle="--", linewidth=1)
        ax.set(xlim=limits, ylim=y_limits, title=f"{family.replace('_', ' ').title()} · {variant}")
    scale.vmax = max(2, *(collection.get_array().max() for collection in densities))
    figure.colorbar(densities[0], ax=axes, label="Bookings per bin", shrink=0.8)
    figure.suptitle("Residuals by predicted ADR" if residuals else "Actual versus predicted ADR")
    figure.supxlabel("Predicted ADR" if residuals else "Actual ADR")
    figure.supylabel("Actual − predicted ADR" if residuals else "Predicted ADR")
    figure.savefig(stage / ("residuals.png" if residuals else "actual-vs-predicted.png"), dpi=160)


def comparison_markdown(validation, grouped, durations):
    lines = [
        "# ADR regression development results", "",
        "All rows use the frozen confirmation-v1 development evaluation. Linear Regression is the "
        "verified corrected baseline reference. Final holdout scoring is outside this phase.", "",
        "## Development validation", "",
        "| Model | Configuration | MAE | MSE | RMSE | R² |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in validation:
        scores = " | ".join(f"{row[name]:.4f}" for name in SCORERS)
        lines.append(f"| {row['family']} | {row['variant']} | {scores} |")
    lines.extend([
        "", "## Five grouped training folds", "",
        "The table shows equally weighted fold means and population standard deviations.", "",
        "| Model | Configuration | MAE | MSE | RMSE | R² |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in grouped:
        scores = " | ".join(f"{row[f'cv_{name}_mean']:.4f} ± {row[f'cv_{name}_std']:.4f}"
                            for name in SCORERS)
        lines.append(f"| {row['family']} | {row['variant']} | {scores} |")
    lines.extend([
        "", "## Duration in seconds", "",
        "| Model | Baseline or reference fit | Grid search | Tuned fit |", "|---|---:|---:|---:|",
    ])
    for row in durations:
        times = " | ".join("—" if row.get(name) is None else f"{row[name]:.3f}"
                           for name in ("baseline_fit_seconds", "search_seconds", "tuned_fit_seconds"))
        lines.append(f"| {row['family']} | {times} |")
    lines.extend(["", "## Interpretation", ""])
    for i, family in enumerate(FAMILIES):
        va_base, va_tuned = validation[1 + 2 * i:3 + 2 * i]
        cv_base, cv_tuned = grouped[1 + 2 * i:3 + 2 * i]
        cv_change = cv_tuned["cv_rmse_mean"] - cv_base["cv_rmse_mean"]
        val_change = va_tuned["rmse"] - va_base["rmse"]
        if abs(val_change) <= 1e-10:
            outcome = "matched its baseline on development validation RMSE"
        elif val_change < 0:
            outcome = f"lowered development validation RMSE by {abs(val_change):.4f}"
        else:
            outcome = f"raised development validation RMSE by {val_change:.4f}"
        same_settings = (" The search selected the baseline settings."
                         if va_base["candidate_id"] == va_tuned["candidate_id"] else "")
        lines.append(f"- **{family}** {outcome}. Mean grouped CV RMSE change was "
                     f"{cv_change:+.4f}.{same_settings}")
    best = min(grouped, key=lambda row: row["cv_rmse_mean"])
    lines.append(f"- Lowest mean grouped CV RMSE was {best['cv_rmse_mean']:.4f} "
                 f"for {best['family']} ({best['variant']}).")
    lines.extend([
        "", "Residuals are actual ADR minus predicted ADR. Positive residuals indicate "
        "underprediction. See the residual table for signed bias, spread and the central 90% "
        "of errors. Compare the residual density across fitted rates for changes in spread or bias.",
        "", "The candidate and fold CSVs contain the complete search evidence. The plots show "
        "the six regression fits.", "",
    ])
    return "\n".join(lines)


def verify_and_report(frozen, reference, run_dir):
    baseline_path, tuned_path = run_dir / "baseline", run_dir / "tuned"
    baseline = checked_run(baseline_path, frozen, "baseline")
    tuned = checked_run(tuned_path, frozen, "tuned")
    confirm_hash(baseline_path / "manifest.json", tuned["baseline_manifest_sha256"])
    if set(tuned["searches"]) != set(FAMILIES):
        raise ValueError("Expected search results for every required model family")

    ref = {"family": "linear_regression", "variant": "reference"}
    validation = [ref | reference["validation"]]
    ref_cv = reference["cv_metrics"]
    grouped = [ref | cv_columns({k: ref_cv[k]["mean"] for k in SCORERS},
                                {k: ref_cv[k]["std_ddof_0"] for k in SCORERS})]
    durations = [{"family": ref["family"], "baseline_fit_seconds": reference["validation"]["fit_seconds"]}]
    folds = [ref | {"held_rows": held_rows} | row
             for held_rows, row in zip(frozen.snapshot.held_rows, reference["cv_folds"])]
    candidates, residuals = [], []
    predictions = {}
    actual = frozen.data.y[frozen.validation]
    with publish_run(run_dir / "aggregate") as stage:
        for family in FAMILIES:
            search = tuned["searches"][family]
            fixed, selected = verify_search(family, search, frozen.snapshot.held_rows)
            for variant, path, manifest, candidate in (
                ("baseline", baseline_path, baseline, fixed), ("tuned", tuned_path, tuned, selected),
            ):
                fitted = manifest["models"][family]
                expected = candidate["parameters"]
                predicted = verify_model(path, frozen, family, fitted, expected)
                predictions[family, variant] = predicted
                labels = {"family": family, "variant": variant, "candidate_id": candidate["id"]}
                validation.append(labels | {"fit_seconds": fitted["fit_seconds"]} | fitted["validation"])
                grouped.append(labels | cv_columns(candidate["cv_mean"], candidate["cv_std"]))
                folds.extend(labels | row for row in candidate["folds"])
                residuals.append(labels | residual_summary(actual, predicted))
                print(f"Verified {family} ({variant}) metrics, alignment and trusted reload", flush=True)
            durations.append({"family": family, "baseline_fit_seconds": baseline["models"][family]["fit_seconds"],
                              "search_seconds": search["search_seconds"],
                              "tuned_fit_seconds": tuned["models"][family]["fit_seconds"]})
            for item in search["candidates"]:
                labels = {"family": family, "candidate_id": item["id"]}
                candidates.append(labels | {
                    "is_baseline": item["is_baseline"], "is_selected": item["id"] == search["selected_id"],
                    "rank_rmse": item["rank_rmse"], "parameters": json.dumps(item["parameters"], sort_keys=True),
                    "mean_fit_seconds": item["mean_fit_seconds"], "std_fit_seconds": item["std_fit_seconds"],
                    "mean_score_seconds": item["mean_score_seconds"],
                } | cv_columns(item["cv_mean"], item["cv_std"]))
        search_folds = [
            {"family": family, "candidate_id": item["id"]} | row
            for family, search in tuned["searches"].items()
            for item in search["candidates"] for row in item["folds"]
        ]
        # Empty timing cells denote a search or fit that does not apply to the reference.
        for name, rows in {
            "validation-comparison": validation, "grouped-cv-comparison": grouped,
            "comparison-folds": folds, "search-candidates": candidates, "search-folds": search_folds,
            "durations": durations, "residual-summary": residuals,
        }.items():
            pd.DataFrame(rows).to_csv(stage / f"{name}.csv", index=False)
        plot_comparison(stage, actual, predictions, residuals=False)
        plot_comparison(stage, actual, predictions, residuals=True)
        (stage / "comparison.md").write_text(comparison_markdown(validation, grouped, durations),
                                             encoding="utf-8")
        write_json(stage / "verification.json", {
            "schema_version": tuned["schema_version"], "scope": tuned["scope"],
            "development_manifest_sha256": frozen.snapshot.manifest_sha256,
            "fixed_assignments_sha256": frozen.snapshot.assignments_sha256,
            "outer_rows": tuned["outer_rows"], "held_cv_rows": tuned["held_cv_rows"],
            "versions": tuned["versions"], "selection_criterion": SELECTION,
            "linear_reference_run": REFERENCE_ID, "linear_reference_review_sha256": REFERENCE_SHA256,
            "baseline_manifest_sha256": tuned["baseline_manifest_sha256"],
            "tuned_manifest_sha256": file_sha256(tuned_path / "manifest.json"),
            "verified_pipeline_count": len(predictions), "verified_candidate_count": len(candidates),
            "validation_alignment_metrics_and_trusted_reload": "passed",
        })
    print(f"Saved verified aggregate results to {run_dir / 'aggregate'}", flush=True)
