"""Custodian-only predictor overlap check. Requires separately granted authorization."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import feature_columns
from src.features.feature_sets import CONFIRMATION_V1
from src.preprocessing.development import PROTOCOL, fingerprints
from src.preprocessing.io import file_sha256, publish_run

MEMBERSHIP = "GroupId"
PROHIBITED = {"ADR", "IsCanceled", "ReservationStatus", "ReservationStatusDate"}


def check_approval(approval):
    if (approval.get("scope") != "predictor-only-holdout-isolation"
            or approval.get("contract") != CONFIRMATION_V1
            or approval.get("protocol") != PROTOCOL
            or approval.get("task") not in {"regression", "classification"}
            or not all(approval.get(key) for key in (
                "run_id", "user_authorization_ref", "custodian_authorization_ref",
                "membership_attestation_ref", "reviewed_code_ref",
            ))):
        raise ValueError("Separate user and custodian authorizations and a membership attestation are required.")


def project(path: Path, names: list[str]) -> pd.DataFrame:
    """Read the attested projection. The remaining columns stay outside the DataFrame."""
    if set(names) & PROHIBITED:
        raise ValueError("A target/outcome field was requested.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
        if len(header) != len(set(header)) or not set(names).issubset(header):
            raise ValueError("The attested data schema is incomplete or ambiguous.")
        stream.seek(0)
        return pd.read_csv(stream, usecols=names, dtype={"Agent": "string", MEMBERSHIP: "string"})


def sequence_digest(values) -> str:
    return hashlib.sha256(json.dumps(list(values), separators=(",", ":")).encode("utf-8")).hexdigest()


def overlap_mask(development, holdout) -> np.ndarray:
    """Mark every development row whose normalized vector occurs in the holdout."""
    return np.isin(development, np.unique(holdout))


def run(approval_path: Path, output: Path):
    approval = json.loads(approval_path.read_text(encoding="utf-8-sig"))
    check_approval(approval)
    task = approval["task"]
    names = [*feature_columns(task, CONFIRMATION_V1), MEMBERSHIP]
    dev = Path(approval["development_export"]).resolve(strict=True)
    source = Path(approval["holdout_path"]).resolve(strict=True)
    if source in {(dev / "train.csv").resolve(), (dev / "val.csv").resolve()}:
        raise ValueError("Development and holdout sources must be distinct.")
    for name in ("manifest.json", "assignments.csv"):
        if file_sha256(dev / name) != approval["development_evidence_sha256"][name]:
            raise ValueError("Development export provenance changed.")
    manifest = json.loads((dev / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("task") != task or manifest.get("features") != CONFIRMATION_V1
            or manifest.get("protocol") != PROTOCOL):
        raise ValueError("The development export uses a different approved contract.")
    assignments = pd.read_csv(dev / "assignments.csv",
                              usecols=["Split", "SourceRow", "SourceSplit", MEMBERSHIP],
                              dtype={MEMBERSHIP: "string"})
    if (set(assignments.Split) != {"train", "val"}
            or not assignments.SourceSplit.isin(["train", "val"]).all()
            or assignments.SourceRow.isna().any()
            or assignments.duplicated(["SourceSplit", "SourceRow"]).any()):
        raise ValueError("Invalid development membership map.")
    keys = []
    for split in ("train", "val"):
        frame = project(dev / f"{split}.csv", names)
        calculated = fingerprints(frame, task)
        mapped = assignments.loc[assignments.Split.eq(split), MEMBERSHIP].to_numpy()
        if not np.array_equal(calculated, mapped) or not np.array_equal(calculated, frame[MEMBERSHIP]):
            raise ValueError("The development export and membership map disagree.")
        keys.append(calculated)
    if not set(keys[0]).isdisjoint(keys[1]):
        raise ValueError("Development train/validation overlap requires correction first.")

    with publish_run(output) as stage:
        before = source.stat()
        if (before.st_size != approval["holdout_size_bytes"]
                or before.st_mtime_ns != approval["holdout_mtime_ns"]):
            raise ValueError("Holdout file metadata differ from the custodian's attestation.")
        try:
            held = project(source, names)
            if len(held) != approval["holdout_rows"] or held[MEMBERSHIP].isna().any():
                raise ValueError("Held-out membership failed validation.")
            roster_digest = sequence_digest(str(i) + ":" + g for i, g in enumerate(held[MEMBERSHIP]))
            if roster_digest != approval["holdout_roster_sha256"]:
                raise ValueError("Held-out roster does not match its attestation.")
            held_keys = fingerprints(held, task)
        except (ValueError, TypeError, pd.errors.ParserError):
            raise ValueError("Holdout projection or attestation validation failed.") from None
        after = source.stat()
        if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
            raise ValueError("Holdout source changed during the check.")

        dev_order = pd.concat([assignments.loc[assignments.Split.eq(split)] for split in ("train", "val")],
                              ignore_index=True)
        dev_keys = np.concatenate(keys)
        matching = overlap_mask(dev_keys, held_keys)
        excluded = dev_order.loc[matching, ["SourceSplit", "SourceRow"]]
        excluded.to_csv(stage / "custodian-only-development-quarantine.csv", index=False)
        counts = {
            "run_id": approval["run_id"], "task": task, "features": CONFIRMATION_V1, "protocol": PROTOCOL,
            "utc": datetime.now(timezone.utc).isoformat(),
            "development_rows": len(dev_keys), "holdout_rows": len(held_keys),
            "conflicting_development_groups": len(set(dev_keys[matching])),
            "development_rows_to_quarantine": int(matching.sum()),
            "disposition": "quarantine_required" if matching.any() else "no_matching_vectors",
        }
        (stage / "aggregate-summary.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
        restricted = {"approval_sha256": file_sha256(approval_path),
                      "script_sha256": file_sha256(Path(__file__)), "roster_sha256": roster_digest,
                      "ordered_holdout_projection_sha256": sequence_digest(held_keys),
                      "ordered_development_projection_sha256": sequence_digest(dev_keys),
                      "quarantine_sha256": file_sha256(stage / "custodian-only-development-quarantine.csv")}
        (stage / "custodian-only-integrity.json").write_text(json.dumps(restricted, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--restricted-output", type=Path, required=True)
    args = parser.parse_args()
    run(args.approval, args.restricted_output)
