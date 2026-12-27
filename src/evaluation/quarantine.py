"""Publish a corrected development manifest from a separately authorized custodian result."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.feature_sets import CONFIRMATION_V1
from src.preprocessing.development import CV_FOLDS, PROTOCOL, grouped_folds, load_development
from src.preprocessing.io import DEVELOPMENT_SCOPE, file_sha256, publish_run


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def grouped_assignments(data, task):
    """Check exact normalized vectors independently of the group digests."""
    train, validation = data.split(task)
    folds = grouped_folds(task, data.y[train], data.groups[train], folds=CV_FOLDS)
    vectors = list(data.X.astype(object).where(data.X.notna(), None).itertuples(index=False, name=None))
    boundaries = [(train, validation), *((train[a], train[b]) for a, b in folds)]
    for left, right in boundaries:
        if {vectors[i] for i in left} & {vectors[i] for i in right}:
            raise ValueError("Exact normalized predictors cross an evaluation boundary")
    assignment = data.assignments(train, validation, folds)
    held = np.concatenate([b for _, b in folds])
    np.testing.assert_array_equal(np.sort(held), np.arange(len(train)))
    return assignment


def publish(task, manifest, development_export, isolation, summary_sha256, output):
    summary_path = isolation / "aggregate-summary.json"
    restricted_path = isolation / "custodian-only-integrity.json"
    quarantine_path = isolation / "custodian-only-development-quarantine.csv"
    if file_sha256(summary_path) != summary_sha256.lower():
        raise ValueError("Custodian summary checksum mismatch")
    summary = read_json(summary_path)
    evidence = read_json(restricted_path)
    if (summary.get("task") != task or not summary.get("run_id")
            or summary.get("features") != CONFIRMATION_V1 or summary.get("protocol") != PROTOCOL
            or file_sha256(quarantine_path) != evidence["quarantine_sha256"]):
        raise ValueError("The isolation record does not match the specified task or policy")
    data = load_development(manifest, task)
    if read_json(development_export / "manifest.json")["source_manifest"] != data.declaration:
        raise ValueError("The proposed manifest differs from the attested export's source")
    original = grouped_assignments(data, task)
    on_disk = pd.read_csv(development_export / "assignments.csv", dtype={"GroupId": str})
    pd.testing.assert_frame_equal(on_disk, original, check_dtype=False)
    projection = original.sort_values("Split", kind="stable").GroupId.tolist()
    projection_digest = sha256(json.dumps(projection, separators=(",", ":")).encode()).hexdigest()
    if projection_digest != evidence["ordered_development_projection_sha256"]:
        raise ValueError("The current development predictor projection differs from the isolated one")
    coordinates = ["SourceSplit", "SourceRow"]
    removed = pd.read_csv(quarantine_path)
    if removed.columns.tolist() != coordinates or removed.duplicated().any():
        raise ValueError("Expected unique custodian development coordinates")
    position = pd.MultiIndex.from_frame(data.origin[coordinates])
    removed_positions = position.get_indexer(pd.MultiIndex.from_frame(removed))
    if (removed_positions < 0).any():
        raise ValueError("The quarantine includes unknown development coordinates")
    groups = set(data.groups[removed_positions])
    discard = np.isin(data.groups, sorted(groups))
    if (len(data.X) != summary["development_rows"]
            or len(groups) != summary["conflicting_development_groups"]
            or len(removed) != int(discard.sum()) or len(removed) != summary["development_rows_to_quarantine"]
            or summary["disposition"] != ("quarantine_required" if discard.any() else "no_matching_vectors")):
        raise ValueError("Quarantine must include every row in every conflicting development group")

    outcome = "ADR" if task == "regression" else "IsCanceled"
    with publish_run(output) as stage:
        files, lineage = {}, []
        for split in ("train", "val"):
            keep = np.flatnonzero(~discard & data.origin.SourceSplit.eq(split).to_numpy())
            if not len(keep):
                raise ValueError(f"Empty retained source partition {split}")
            path = stage / f"{split}.csv"
            data.X.iloc[keep].assign(**{outcome: data.y[keep]}).to_csv(path, index=False)
            files[split] = {"path": path.name, "sha256": file_sha256(path)}
            lineage.append(data.origin.iloc[keep].assign(ManifestRow=np.arange(len(keep)), ManifestSplit=split))
        declaration = {"scope": DEVELOPMENT_SCOPE, "task": task, "representation": "engineered",
                       "contract": CONFIRMATION_V1, "protocol": PROTOCOL,
                       "isolation_run_id": summary["run_id"], "isolation_summary_sha256": summary_sha256.lower(),
                       "original_development_manifest_sha256": file_sha256(manifest), "files": files}
        result = stage / "dev.json"
        result.write_text(json.dumps(declaration, indent=2), encoding="utf-8")
        retained = load_development(result, task)
        np.testing.assert_array_equal(retained.groups, data.groups[~discard])
        np.testing.assert_allclose(retained.y, data.y[~discard], atol=1e-12, rtol=0)
        assignments = grouped_assignments(retained, task)
        assignments.to_csv(stage / "assignments.csv", index=False)
        pd.concat(lineage).to_csv(stage / "source-lineage.csv", index=False)
        counts = {"task": task, "isolation_run_id": summary["run_id"],
                  "excluded_rows": int(discard.sum()), "excluded_groups": len(groups),
                  "retained_rows": len(retained.X), "outer_rows": assignments.Split.value_counts().to_dict(),
                  "held_cv_rows": assignments.loc[assignments.CVFold.gt(0)].CVFold.value_counts().to_dict(),
                  "exact_predictor_overlap": 0, "manifest_sha256": file_sha256(result),
                  "assignments_sha256": file_sha256(stage / "assignments.csv")}
        (stage / "verification.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("regression", "classification"))
    for item in ("manifest", "development-export", "isolation", "output"):
        parser.add_argument(f"--{item}", required=True, type=Path)
    parser.add_argument("--summary-sha256", required=True)
    publish(**vars(parser.parse_args()))
