"""Export provisional confirmation-v1 inputs from attested development data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import contract_as_dict, get_feature_set
from src.features.feature_sets import CONFIRMATION_V1
from .development import CV_FOLDS, grouped_folds, load_development
from .io import publish_run
from .pipelines import build_preprocessor


def export_development(manifest: Path, task: str, output: Path, *, transformed: bool = False):
    with publish_run(output) as stage:
        data = load_development(manifest, task)
        train, validation = data.split(task)
        cv = grouped_folds(task, data.y[train], data.groups[train], folds=CV_FOLDS)
        assignments = data.assignments(train, validation, cv)
        target = get_feature_set(task, CONFIRMATION_V1)["target"]
        metadata = data.metadata() | {"task": task, "contract": contract_as_dict(CONFIRMATION_V1)[task]}
        prep = None
        if transformed:
            prep = build_preprocessor(task, version=CONFIRMATION_V1).fit(data.X.iloc[train])
            metadata["transformed_columns"] = prep.get_feature_names_out().tolist()
            metadata["transformed_scope"] = "single train/validation fit; do not use for cross-validation"
        for name, indices in (("train", train), ("val", validation)):
            frame = data.X.iloc[indices].assign(**{target: data.y[indices]},
                                                 GroupId=data.groups[indices])
            frame.to_csv(stage / f"{name}.csv", index=False)
            if prep is not None:
                matrix = prep.transform(data.X.iloc[indices])
                if not np.isfinite(matrix).all():
                    raise ValueError(f"Nonfinite {name} matrix")
                pd.DataFrame(matrix, columns=metadata["transformed_columns"]).assign(
                    **{target: data.y[indices]},
                ).to_csv(stage / f"{name}_transformed.csv.gz", index=False)
        assignments.to_csv(stage / "assignments.csv", index=False)
        (stage / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["regression", "classification"], required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--export-transformed", action="store_true")
    args = parser.parse_args()
    export_development(args.manifest, args.task, args.output_dir,
                       transformed=args.export_transformed)


if __name__ == "__main__":
    main()
