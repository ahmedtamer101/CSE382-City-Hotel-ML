"""Run inference with an explicitly trusted, locally generated classifier pipeline."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.classification.config import ARTIFACT_DIR
from src.features.feature_sets import HISTORICAL
from src.preprocessing.cleaning import ID_COLUMNS
from src.preprocessing.io import read_development_csv
from src.preprocessing.pipelines import prepare_inference_frame

THRESHOLD = 0.5


def load_model(name: str = "hist_gradient_boosting", *, artifact_dir: Path = ARTIFACT_DIR):
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Expected an artifact name without a directory")
    return joblib.load(artifact_dir / f"{name}.joblib")


def positive_probability(pipe, frame):
    classes = np.asarray(pipe.classes_)
    if classes.shape != (2,) or set(classes) != {0, 1}:
        raise ValueError("Expected one probability column for each class 0 and 1")
    return pipe.predict_proba(frame)[:, np.flatnonzero(classes == 1).item()]


def cancellation_decisions(probabilities):
    return (np.asarray(probabilities) >= THRESHOLD).astype(int)


def predict_frame(df: pd.DataFrame | dict | list, model_name: str = "hist_gradient_boosting",
                  *, artifact_dir: Path | None = None, raw: bool = False) -> pd.DataFrame:
    pipe = load_model(model_name) if artifact_dir is None else load_model(model_name, artifact_dir=artifact_dir)
    if raw:
        prepare = pipe.named_steps["prepare"]
        version = (prepare.kw_args or {}).get("version", HISTORICAL)
        df = prepare_inference_frame(df, "classification", version=version)
    elif not isinstance(df, pd.DataFrame):
        raise ValueError("Engineered inference requires a DataFrame. Set raw=True for raw booking records.")
    probability = positive_probability(pipe, df)
    return pd.DataFrame({"cancel_probability": probability,
                         "predicted_canceled": cancellation_decisions(probability)}, index=df.index)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--artifact-dir", type=Path, required=True, help="Directory containing trusted local artifacts")
    ap.add_argument("--model", default="hist_gradient_boosting")
    ap.add_argument("--raw", action="store_true", help="Input uses H2-style source fields")
    args = ap.parse_args()
    preds = predict_frame(read_development_csv(args.input, dtype=dict.fromkeys(ID_COLUMNS, "string")),
                          args.model, artifact_dir=args.artifact_dir, raw=args.raw)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            preds.to_csv(stream, index=False)
        print(f"wrote {len(preds)} predictions to {args.output}")
    else:
        print(preds.head(10).to_string())


if __name__ == "__main__":
    main()
