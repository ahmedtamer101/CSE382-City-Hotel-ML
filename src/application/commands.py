"""Application commands for the City Hotel ML project."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TASKS = (
    "regression",
    "classification",
    "clustering",
)

SUPERVISED_TASKS = (
    "regression",
    "classification",
)


def run_module(module: str, arguments: list[str]) -> int:
    """Execute an existing project module."""
    result = subprocess.run(
        [sys.executable, "-m", module, *arguments],
        cwd=PROJECT_ROOT,
        check=False,
    )
    return result.returncode


def prepare_command(args: argparse.Namespace) -> int:
    """Run the existing preprocessing workflow."""
    config = args.config.resolve()

    if not config.is_file():
        print(f"Configuration not found: {config}")
        return 1

    arguments = ["--config", str(config)]

    if args.raw is not None:
        arguments.extend(["--raw", str(args.raw.resolve())])

    return run_module(
        "src.preprocessing.run",
        arguments,
    )


def display_file(path: Path) -> bool:
    """Display a saved CSV or JSON result."""
    if not path.is_file():
        return False

    print(f"\n--- {path.name} ---")

    try:
        if path.suffix == ".csv":
            import pandas as pd

            table = pd.read_csv(path)
            print(table.to_string(index=False))

        elif path.suffix == ".json":
            with path.open(encoding="utf-8") as file:
                result = json.load(file)

            print(json.dumps(result, indent=2))

        else:
            return False

    except (OSError, ValueError) as exc:
        print(f"Unable to read {path}: {exc}")
        return False

    return True


def compare_command(args: argparse.Namespace) -> int:
    """Display saved model comparison tables."""
    selected_tasks = (
        TASKS if args.task == "all" else (args.task,)
    )

    available = False

    for task in selected_tasks:
        print(f"\n{'=' * 60}")
        print(f"{task.upper()} MODEL COMPARISON")
        print("=" * 60)

        directory = args.outputs / task

        if display_file(directory / "comparison.csv"):
            available = True
        else:
            print("Final comparison results not available yet.")

        if display_file(directory / "tuning_results.json"):
            available = True

        if display_file(directory / "threshold.json"):
            available = True

    if args.task == "all":
        pca_lda = args.outputs / "pca_lda"

        print("\n--- PCA / LDA Results ---")

        files = sorted(pca_lda.glob("*.csv"))

        if not files:
            print("PCA/LDA results not available yet.")

        for file in files:
            if display_file(file):
                available = True

    return 0 if available else 1


def evaluate_command(args: argparse.Namespace) -> int:
    """Display saved evaluation results without retraining."""
    directory = args.outputs / args.task

    print(f"\n{args.task.upper()} EVALUATION")

    if display_file(directory / "comparison.csv"):
        return 0

    if args.task == "clustering":
        found = False

        for filename in (
            "baseline_metrics.json",
            "evaluation_metrics.json",
            "cluster_profiles.csv",
            "baseline_cluster_sizes.csv",
        ):
            if display_file(directory / filename):
                found = True

        if found:
            return 0

    print("Evaluation results are not available yet.")
    return 1


def cluster_command(args: argparse.Namespace) -> int:
    """Run or inspect the clustering workflow."""

    if args.view:
        args.task = "clustering"
        return evaluate_command(args)

    if args.algorithm != "kmeans":
        print(
            f"The '{args.algorithm}' clustering workflow "
            "is awaiting final model integration."
        )
        return 2

    print("Running the existing Milestone 1 K-Means baseline.")

    arguments = [
        "--dataset", str(args.dataset.resolve()),
        "--output-dir", str(args.output_dir.resolve()),
    ]

    return run_module(
        "src.clustering.experiment",
        arguments,
    )


def pending_command(args: argparse.Namespace) -> int:
    """Report commands waiting for model-owner integration."""
    print(f"Command: {args.command}")
    print(f"Task: {args.task}")

    if hasattr(args, "model"):
        print(f"Model: {args.model}")

    if args.command == "predict":
        model_path = (
            PROJECT_ROOT
            / "artifacts"
            / args.task
            / "final_model.joblib"
        )

        print(f"Expected artifact: {model_path}")

    print("Final model integration is not available yet.")
    print("No training or prediction was performed.")

    return 2


def register_commands(subparsers) -> None:
    """Register application commands with the main CLI."""

    # Preprocessing
    prepare = subparsers.add_parser(
        "prepare",
        help="Run data preprocessing.",
    )
    prepare.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/preprocessing.yaml",
    )
    prepare.add_argument("--raw", type=Path)
    prepare.set_defaults(handler=prepare_command)

    # Model comparison
    compare = subparsers.add_parser(
        "compare",
        help="Display saved model comparison results.",
    )
    compare.add_argument(
        "--task",
        choices=(*TASKS, "all"),
        default="all",
    )
    compare.add_argument(
        "--outputs",
        type=Path,
        default=PROJECT_ROOT / "outputs",
    )
    compare.set_defaults(handler=compare_command)

    # Evaluation
    evaluate = subparsers.add_parser(
        "evaluate",
        help="Display saved evaluation results.",
    )
    evaluate.add_argument(
        "--task",
        choices=TASKS,
        required=True,
    )
    evaluate.add_argument(
        "--outputs",
        type=Path,
        default=PROJECT_ROOT / "outputs",
    )
    evaluate.set_defaults(handler=evaluate_command)

    # Clustering
    cluster = subparsers.add_parser(
        "cluster",
        help="Run or inspect clustering analysis.",
    )
    cluster.add_argument(
        "--algorithm",
        choices=("kmeans", "agglomerative", "dbscan", "gmm"),
        default="kmeans",
    )
    cluster.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "data/H2.csv",
    )
    cluster.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/clustering",
    )
    cluster.add_argument(
        "--outputs",
        type=Path,
        default=PROJECT_ROOT / "outputs",
    )
    cluster.add_argument(
        "--view",
        action="store_true",
        help="View existing results without training.",
    )
    cluster.set_defaults(handler=cluster_command)

    # Training and tuning interfaces
    for name in ("train", "tune"):
        parser = subparsers.add_parser(
            name,
            help=f"{name.capitalize()} machine-learning models.",
        )
        parser.add_argument(
            "--task",
            choices=SUPERVISED_TASKS,
            required=True,
        )
        parser.add_argument(
            "--model",
            default="all",
        )
        parser.set_defaults(handler=pending_command)

    # Prediction interface
    predict = subparsers.add_parser(
        "predict",
        help="Predict using a saved trained pipeline.",
    )
    predict.add_argument(
        "--task",
        choices=SUPERVISED_TASKS,
        required=True,
    )
    predict.set_defaults(handler=pending_command)
