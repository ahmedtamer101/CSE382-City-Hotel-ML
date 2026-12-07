"""Load saved analysis and machine-learning results."""

from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
ARTIFACTS = ROOT / "artifacts"

TASKS = ("regression", "classification", "clustering")


def load_dataset():
    """Load the original City Hotel dataset."""
    path = DATA / "H2.csv"

    if not path.is_file():
        return None

    return pd.read_csv(
        path,
        keep_default_na=False,
        na_values=[""],
        low_memory=False,
    )


def load_csv(path):
    """Read an available CSV result."""
    path = Path(path)

    if not path.is_file():
        return None

    return pd.read_csv(path)


def load_json(path):
    """Read an available JSON result."""
    path = Path(path)

    if not path.is_file():
        return None

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def get_figures(directory):
    """Find saved analysis figures."""
    directory = Path(directory)

    if not directory.is_dir():
        return []

    return sorted(directory.rglob("*.png"))


def get_model_path(task):
    """Return the expected final model artifact path."""
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task}")

    return ARTIFACTS / task / "final_model.joblib"


def model_available(task):
    """Check whether a trained model exists."""
    return get_model_path(task).is_file()


def load_comparison(task):
    """Load a task's final comparison table."""
    return load_csv(
        OUTPUTS / task / "comparison.csv"
    )


def load_tuning(task):
    """Load saved hyperparameter tuning results."""
    return load_json(
        OUTPUTS / task / "tuning_results.json"
    )


def loader_available():
    """Check whether the inference module has arrived."""
    return (ROOT / "src/inference/loader.py").is_file()
