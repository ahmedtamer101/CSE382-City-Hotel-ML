"""Automated tests for the City Hotel ML application CLI."""

from __future__ import annotations

import subprocess
import sys
import unittest
import tempfile
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = REPOSITORY_ROOT / "main.py"


def run_cli(*arguments: str):
    """Execute the CLI and capture its output."""
    return subprocess.run(
        [sys.executable, str(CLI_PATH), *arguments],
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={
            **__import__("os").environ,
            "PYTHONIOENCODING": "utf-8",
        },
    )


class CliTests(unittest.TestCase):

    def test_help_command(self):
        result = run_cli("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("usage:", result.stdout.lower())

        for command in (
            "analyze",
            "prepare",
            "compare",
            "evaluate",
            "cluster",
            "train",
            "tune",
            "predict",
        ):
            self.assertIn(command, result.stdout)

    def test_version_command(self):
        result = run_cli("--version")
        self.assertEqual(result.returncode, 0)

    def test_no_arguments(self):
        result = run_cli()
        self.assertEqual(result.returncode, 0)
        self.assertIn("usage:", result.stdout.lower())

    def test_analyze_help(self):
        result = run_cli("analyze", "--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("--data", result.stdout)
        self.assertIn("--out", result.stdout)

    def test_analyze_missing_dataset(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "missing.csv"
            result = run_cli("analyze", "--data", str(missing))

            self.assertEqual(result.returncode, 1)
            self.assertIn("Dataset not found", result.stdout)

    def test_prepare_help(self):
        result = run_cli("prepare", "--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("--config", result.stdout)

    def test_prepare_missing_config(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "missing.yaml"
            result = run_cli("prepare", "--config", str(missing))

            self.assertEqual(result.returncode, 1)
            self.assertIn(
                "Configuration not found",
                result.stdout,
            )

    def test_invalid_task(self):
        result = run_cli("predict", "--task", "invalid")
        self.assertEqual(result.returncode, 2)
        self.assertIn("invalid choice", result.stderr.lower())

    def test_training_requires_task(self):
        result = run_cli("train")
        self.assertEqual(result.returncode, 2)

    def test_pending_training(self):
        result = run_cli(
            "train",
            "--task",
            "regression",
            "--model",
            "random_forest",
        )

        self.assertEqual(result.returncode, 2)
        self.assertIn(
            "No training or prediction was performed",
            result.stdout,
        )

    def test_pending_prediction(self):
        result = run_cli(
            "predict",
            "--task",
            "classification",
        )

        self.assertEqual(result.returncode, 2)
        self.assertIn("final_model.joblib", result.stdout)
        self.assertIn(
            "No training or prediction was performed",
            result.stdout,
        )

    def test_comparison_missing_results(self):
        with tempfile.TemporaryDirectory() as folder:
            result = run_cli(
                "compare",
                "--task",
                "all",
                "--outputs",
                folder,
            )

            self.assertEqual(result.returncode, 1)
            self.assertIn(
                "not available yet",
                result.stdout,
            )

    def test_comparison_available_results(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / "regression"
            directory.mkdir()

            (directory / "comparison.csv").write_text(
                "model,mae\nexample_model,10.0\n",
                encoding="utf-8",
            )

            result = run_cli(
                "compare",
                "--task",
                "regression",
                "--outputs",
                folder,
            )

            self.assertEqual(result.returncode, 0)
            self.assertIn("example_model", result.stdout)

    def test_clustering_results_view(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / "clustering"
            directory.mkdir()

            (directory / "evaluation_metrics.json").write_text(
                '{"silhouette_score": 0.25}',
                encoding="utf-8",
            )

            result = run_cli(
                "cluster",
                "--view",
                "--outputs",
                folder,
            )

            self.assertEqual(result.returncode, 0)
            self.assertIn("silhouette_score", result.stdout)

    def test_pending_clustering_algorithm(self):
        result = run_cli("cluster", "--algorithm", "dbscan")
        self.assertEqual(result.returncode, 2)
        self.assertIn(
            "awaiting final model integration",
            result.stdout,
        )


if __name__ == "__main__":
    unittest.main()
