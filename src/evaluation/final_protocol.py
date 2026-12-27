"""Frozen artifact and authorization checks for the Phase 7 final holdout."""

import hashlib
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
from platform import python_version
import subprocess
import warnings

import joblib
from sklearn.base import BaseEstimator
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.classification.predict import THRESHOLD
from src.features import feature_columns
from src.features.feature_sets import CONFIRMATION_V1
from src.preprocessing.io import file_sha256


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "configs" / "final-evaluation-v1.json"
REPORTS = ROOT.parent / "CSE382-Phase7-Final-Evaluation"
ISOLATION = "isolation-20261213-052542-eccf35e7"
RUN_ID = "phase7-final-holdout-v1"
TASKS = {"regression": "ADR", "classification": "IsCanceled"}
STATEMENT = (
    "I authorize the named operator and Windows account in the referenced Phase 7 scope to read "
    "ADR for the preserved 15,558-booking regression holdout and IsCanceled for the preserved "
    "15,629-booking classification holdout, and to score both ordered rosters once under the "
    "specified frozen protocol and artifact inventory, using positive class 1 and the inclusive "
    "0.5 threshold. Keep all targets, identifiers and per-row predictions in the restricted "
    "workspace. I authorize release of the specified aggregate tables, counts, metrics and "
    "figures only to the recipients and destination in that scope. A genuine execution failure "
    "may resume the same run with unchanged inputs, artifacts and protocol after Mohamed records "
    "the failure and authorizes recovery."
)
RECOVERY_STATEMENT = "I authorize deterministic recovery of this failed Phase 7 attempt under the unchanged approved scope."


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def require_hash(path, expected, label):
    if not path.is_file():
        raise ValueError(f"Missing {label}.")
    require(file_sha256(path) == expected, f"Checksum mismatch for {label}.")


def signature(value):
    """Represent the pipeline settings independently of the fitted state."""
    if isinstance(value, BaseEstimator):
        return {"class": f"{type(value).__module__}.{type(value).__qualname__}",
                "parameters": signature(value.get_params(deep=False))}
    if isinstance(value, (list, tuple)):
        return {"type": type(value).__name__, "items": [signature(item) for item in value]}
    if isinstance(value, dict):
        return {key: signature(item) for key, item in value.items()}
    if callable(value):
        return {"callable": f"{value.__module__}.{value.__qualname__}"}
    return {"type": type(value).__name__, "value": repr(value)}


def pipeline_identity(model):
    settings = json.dumps(signature(model), sort_keys=True, separators=(",", ":")).encode()
    transforms = json.dumps(signature(model.steps[:-1]), sort_keys=True, separators=(",", ":")).encode()
    prep = model.steps[0][1] if model.steps[0][0] == "preprocess" else model["cols"]
    return {
        "steps": [name for name, _ in model.steps],
        "pipeline_settings_sha256": digest(settings),
        "transform_settings_sha256": digest(transforms),
        "estimator_class": type(model.steps[-1][1]).__name__,
        "estimator_parameters": model.steps[-1][1].get_params(deep=False),
        "preprocessed_width": len(prep.get_feature_names_out()),
        "model_width": model.steps[-1][1].n_features_in_,
    }


def load_pipeline(local, record, columns):
    path = local / record["path"]
    require(path.resolve().is_relative_to(local.resolve()) and path.suffix == ".joblib",
            "Fitted artifact is outside the trusted local artifact workspace.")
    if not path.is_file():
        raise ValueError(f"Missing fitted artifact {record['id']}.")
    payload = path.read_bytes()
    require(digest(payload) == record["sha256"], f"Checksum mismatch for fitted artifact {record['id']}.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        model = joblib.load(io.BytesIO(payload))
    require(isinstance(model, Pipeline), "Expected a complete fitted pipeline.")
    check_is_fitted(model)
    require(list(model.feature_names_in_) == columns and pipeline_identity(model) == record["identity"],
            f"Fitted configuration, preprocessing or input schema mismatch for {record['id']}.")
    estimator = model.steps[-1][1]
    if record["task"] == "classification":
        require(list(model.classes_) == [0, 1], "Fitted classifier class order must be [0, 1].")
    if record["family"] == "hist_gradient_boosting":
        require(estimator.early_stopping is False and not estimator.do_early_stopping_
                and estimator.n_iter_ == estimator.max_iter, "Fitted boosting iteration policy differs.")
    return model


def git_value(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT, text=True).strip()


def load_protocol():
    payload = MANIFEST.read_bytes()
    manifest = json.loads(payload)
    require(manifest["schema"] == RUN_ID and manifest["contract"] == CONFIRMATION_V1
            and manifest["threshold"] == THRESHOLD == 0.5 and manifest["positive_class"] == 1,
            "Frozen scoring or classification contract differs.")
    require(git_value("branch", "--show-current") == manifest["git"]["branch"]
            and git_value("rev-parse", "HEAD") == manifest["git"]["head"], "Frozen Git branch or HEAD differs.")
    for name, expected in manifest["versions"].items():
        actual = python_version() if name == "python" else version(name)
        require(actual == expected, f"Expected {name} {expected}; found {actual}.")
    for name, expected in manifest["source_sha256"].items():
        require_hash(ROOT / name, expected, name)
    for task in TASKS:
        require(manifest["tasks"][task]["columns"] == feature_columns(task, CONFIRMATION_V1),
                f"Frozen input schema differs for {task}.")
    return manifest | {"manifest_sha256": digest(payload)}


def check_inventory(local, manifest):
    for name, record in manifest["artifacts"].items():
        require(name == record["id"], "Frozen fitted artifact identity differs.")
        load_pipeline(local, record, manifest["tasks"][record["task"]]["columns"])
    for name, checksum in manifest["evidence_sha256"].items():
        require_hash(ROOT.parent / name, checksum, Path(name).name)


def isolation_root(local):
    return local / "CSE382-Phase1D" / ISOLATION


def archive_stat(path, attestation):
    stat = path.stat()
    require((stat.st_size, stat.st_mtime_ns) == (attestation["holdout_size_bytes"], attestation["holdout_mtime_ns"]),
            "Preserved archive metadata mismatch. Contact the custodian.")


def archive_attestations(local, manifest, *, check_metadata=False):
    private = isolation_root(local)
    attestations = {}
    for task, target in TASKS.items():
        task_spec = manifest["tasks"][task]
        approval = private / f"{task}-approved-isolation.json"
        integrity = private / f"{task}-isolation" / "custodian-only-integrity.json"
        require_hash(approval, task_spec["prior_approval_sha256"], f"{task} isolation approval")
        require_hash(integrity, task_spec["prior_integrity_sha256"], f"{task} isolation integrity")
        a, i = read_json(approval), read_json(integrity)
        require(a["task"] == task and a["run_id"] == ISOLATION and a["holdout_rows"] == task_spec["rows"]
                and a["scope"] == "predictor-only-holdout-isolation" and a["contract"] == CONFIRMATION_V1
                and a["protocol"] == manifest["grouping"] and a["custodian"] == "Mohamed"
                and i["approval_sha256"] == task_spec["prior_approval_sha256"]
                and i["roster_sha256"] == a["holdout_roster_sha256"],
                f"Prior predictor-only attestation mismatch for {task}.")
        record = {key: a[key] for key in ("holdout_path", "holdout_size_bytes", "holdout_mtime_ns",
                                          "holdout_rows", "holdout_roster_sha256")}
        record.update(target=target, projection_sha256=i["ordered_holdout_projection_sha256"],
                      membership_attestation_ref=a["membership_attestation_ref"])
        path = Path(record["holdout_path"])
        require(path.is_absolute() and path.suffix.lower() == ".csv",
                "The attested holdout must be the preserved engineered CSV.")
        if check_metadata:
            archive_stat(path, record)
        attestations[task] = record
    require(len({Path(a["holdout_path"]).resolve() for a in attestations.values()}) == len(TASKS),
            "Each task must use its own preserved archive.")
    return attestations


def account():
    return subprocess.check_output(["whoami"], text=True).strip().casefold()


def scope_record(local, manifest, operator, recipients):
    require(all(isinstance(value, str) and value.strip() for value in (operator, recipients)),
            "The named operator and recipients are required.")
    return {
        "scope": RUN_ID, "manifest_sha256": manifest["manifest_sha256"],
        "operator_name": operator, "operator_account": account(), "custodian": "Mohamed",
        "archive_attestations": archive_attestations(local, manifest),
        "private_run": str((isolation_root(local) / RUN_ID / "run").resolve()),
        "release_destination": str((REPORTS / "aggregate-final-holdout").resolve()),
        "release_recipients": recipients,
        "release_scope": "verified aggregate comparison tables, metrics, counts and figures",
    }


def approved_scope(local, manifest, folder):
    path = folder / "authorization-scope.json"
    require(path.is_file(), "Missing restricted Phase 7 authorization scope.")
    payload = path.read_bytes()
    scope = json.loads(payload)
    require(isinstance(scope, dict), "Expected a restricted Phase 7 authorization scope object.")
    require(scope == scope_record(local, manifest, scope.get("operator_name"), scope.get("release_recipients")),
            "The reviewed scope, archive attestations, operator account or protocol changed.")
    scope_hash = digest(payload)
    entries = {}
    for role in ("user", "custodian"):
        record_path = folder / f"{role}-approval.json"
        require(record_path.is_file(), f"Missing written {role} approval.")
        payload = record_path.read_bytes()
        entry = json.loads(payload)
        required = ("approver", "written_record_ref")
        require(isinstance(entry, dict) and all(isinstance(entry.get(k), str) and entry[k].strip() for k in required)
                and entry.get("role") == role and entry.get("scope_sha256") == scope_hash
                and entry.get("statement") == STATEMENT
                and (role != "custodian" or entry["approver"] == "Mohamed"),
                f"Invalid written {role} approval for this frozen scope.")
        entries[role] = (entry, digest(payload))
    user, custodian = (entries[role][0] for role in ("user", "custodian"))
    require(user["approver"].strip().casefold() != custodian["approver"].casefold()
            and user["written_record_ref"].strip() != custodian["written_record_ref"].strip(),
            "Use two separate written approval records from the user and Mohamed.")
    return scope, {"scope_sha256": scope_hash,
                   **{f"{role}_approval_sha256": entry[1] for role, entry in entries.items()}}
