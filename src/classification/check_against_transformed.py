"""Compare historical engineered development transforms with aligned references."""
import argparse
from pathlib import Path

import numpy as np

from src.classification.config import TARGET
from src.classification.data import split_xy
from src.classification.preprocessing import build_pipeline
from src.preprocessing.io import read_development_csv, read_manifest


def compare_transforms(manifest: Path, train_reference: Path, val_reference: Path,
                       *, atol: float = 1e-12):
    parts, declaration = read_manifest(manifest, "classification")
    if declaration["representation"] != "engineered":
        raise ValueError("Historical parity requires engineered development rows")
    train, y, _ = split_xy(parts["train"])
    pipeline = build_pipeline("passthrough").fit(train, y)
    names = pipeline.named_steps["cols"].get_feature_names_out().tolist()
    for split, reference in (("train", train_reference), ("val", val_reference)):
        X, y, _ = split_xy(parts[split])
        ref = read_development_csv(reference)
        if TARGET not in ref or not np.array_equal(ref.pop(TARGET), y):
            raise ValueError(f"{split}: reference target rows are misaligned")
        if len(ref) != len(X) or set(ref.columns) != set(names):
            raise ValueError(f"{split}: reference row count or named feature schema differs")
        actual = pipeline.transform(X)
        expected = ref[names].to_numpy(dtype=float)
        if not np.allclose(actual, expected, atol=atol, rtol=0):
            raise ValueError(f"{split}: preprocessing differs at absolute tolerance {atol:g}")
        print(f"{split}: {actual.shape}, max absolute difference {np.abs(actual - expected).max():.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("train_reference", type=Path)
    parser.add_argument("val_reference", type=Path)
    args = parser.parse_args()
    try:
        compare_transforms(args.manifest, args.train_reference, args.val_reference)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
