"""Load and score only the selected, verified booking-confirmation pipelines."""

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
from platform import python_version
import warnings

from sklearn.exceptions import InconsistentVersionWarning

from src.dimensionality_reduction.models import HGB, check_pipeline, inference_contract, predict_raw
from src.dimensionality_reduction.references import trusted_pipeline
from src.features.feature_sets import CONFIRMATION_RAW, CONFIRMATION_V1, feature_columns, get_feature_set
from src.preprocessing.cleaning import missing_marker
from src.preprocessing.io import development_path

from .results import ApplicationError, configured_path, representation_manifest


SELECTION = {"regression": "original", "classification": "incumbent_original"}
MODEL_NAMES = {"regression": "Tuned HistGradientBoosting Regressor",
               "classification": "Tuned HistGradientBoosting Classifier"}
CATEGORICAL_FIELDS = ("Meal", "MarketSegment", "DistributionChannel", "ReservedRoomType")
MAX_LEAD_TIME = 2**53 - 1  # Largest integer exactly representable by the browser number input.


def selected_entry(task, manifest):
    if task not in SELECTION:
        raise ApplicationError(f"Unsupported supervised task {task!r}.")
    if manifest["inference"] != inference_contract():
        raise ApplicationError("Unsupported booking schema. Use the verified confirmation-v1 manifest.")
    variant = SELECTION[task]
    entry = manifest["pipelines"][task][variant]
    if (manifest["development_recommendations"][task]["recommended"] != variant
            or entry["family"] != HGB
            or entry["canonical_columns"] != feature_columns(task, CONFIRMATION_V1)):
        raise ApplicationError(f"Invalid selected {task} model or feature schema in the verified application manifest.")
    return entry


def verify_environment(versions):
    for package in ("python", "scikit-learn", "numpy", "scipy", "pandas", "joblib"):
        try:
            installed = python_version() if package == "python" else version(package)
        except PackageNotFoundError:
            installed = "missing"
        if installed != versions[package]:
            raise ApplicationError(
                f"Verified artifacts require {package} {versions[package]}; found {installed}. "
                "Use the recorded project virtual environment and constraints."
            )


@lru_cache(maxsize=4)
def _load_pipeline(task, path, revision, digest, parameters):
    # File revision and attested digest are cache keys. A replacement triggers reload.
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        pipeline = trusted_pipeline({"path": str(path), "sha256": digest})
    check_pipeline(pipeline, task, "original", json.loads(parameters),
                   feature_columns(task, CONFIRMATION_V1), family=HGB)
    return pipeline


def load_selected(task):
    manifest = representation_manifest()
    entry = selected_entry(task, manifest)
    verify_environment(manifest["versions"])
    record = entry["pipeline"]
    setting = f"CSE382_{task.upper()}_ARTIFACT"
    path = configured_path(setting, record["path"])
    try:
        path = development_path(path)
        if path.suffix.lower() != ".joblib" or not path.is_file():
            raise ValueError("Expected a local .joblib file")
        info = path.stat()
        revision = info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino
        return _load_pipeline(task, path, revision, record["sha256"],
                              json.dumps(entry["parameters"], sort_keys=True))
    except Exception as exc:
        # Deserializers can raise different exceptions for environment and file failures.
        raise ApplicationError(
            f"Cannot load the verified {task} pipeline at {path}. "
            f"Check {setting} and use the original verified file and environment. {exc}"
        ) from exc


def clear_loaded_models():
    _load_pipeline.cache_clear()


def booking_categories(task, pipeline):
    preprocessor = pipeline["preprocess" if task == "regression" else "cols"]
    vocabulary = preprocessor.named_transformers_["cat"]["onehot"].categories_
    columns = get_feature_set(task, CONFIRMATION_V1)["categorical"]
    return {field: sorted(str(value) for value in vocabulary[columns.index(field)]
                          if str(value) != "Unknown")
            for field in CATEGORICAL_FIELDS}


def validate_booking(booking):
    if not isinstance(booking, dict):
        raise ApplicationError("Provide one booking as a JSON object.")
    unexpected = sorted(set(booking) - set(CONFIRMATION_RAW))
    if unexpected:
        raise ApplicationError(f"Unsupported booking fields: {', '.join(unexpected)}.")
    for field in ("LeadTime", "ArrivalDateYear", "ArrivalDateDayOfMonth"):
        value = booking.get(field)
        if type(value) is not int:
            raise ApplicationError(f"{field} is required and must be a whole number.")
    if not 0 <= booking["LeadTime"] <= MAX_LEAD_TIME:
        raise ApplicationError(f"LeadTime must be between 0 and {MAX_LEAD_TIME:,} days.")
    for field in ("ArrivalDateMonth", *CATEGORICAL_FIELDS):
        value = booking.get(field)
        if not isinstance(value, str) or not isinstance(missing_marker(value), str):
            raise ApplicationError(f"{field} is required.")
    agent = booking.get("Agent")
    if agent is not None and type(agent) not in (int, str):
        raise ApplicationError("Agent must be a nonnegative integer ID or blank.")


def score_booking(task, pipeline, booking):
    validate_booking(booking)
    try:
        result = predict_raw(pipeline, task, booking)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ApplicationError(f"Check your booking fields. {exc}") from exc
    return {name: values[0].item() for name, values in result.items()}
