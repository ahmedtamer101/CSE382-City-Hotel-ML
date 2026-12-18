"""Replay the historical development-only single-feature and ablation diagnostics."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.classification.config import ALL_FEATURES, FEATURE_SETS, SEED
from src.classification.data import split_xy
from src.classification.evaluate import compute_metrics
from src.classification.predict import positive_probability, cancellation_decisions
from src.classification.preprocessing import build_pipeline
from src.preprocessing.io import publish_run, read_manifest


def run_audit(manifest, output_dir):
    with publish_run(output_dir) as stage:
        parts, declaration = read_manifest(manifest, "classification")
        if declaration["representation"] != "engineered":
            raise ValueError("The historical diagnostic requires engineered development features")
        X_tr, y_tr, _ = split_xy(parts["train"])
        X_va, y_va, _ = split_xy(parts["val"])

        rows = []
        for feature in ALL_FEATURES:
            drop = [name for name in ALL_FEATURES if name != feature]
            pipe = build_pipeline(HistGradientBoostingClassifier(max_iter=60, random_state=SEED), drop)
            pipe.fit(X_tr, y_tr)
            rows.append({"feature": feature, "val_roc_auc_alone":
                         roc_auc_score(y_va, positive_probability(pipe, X_va))})
        single = pd.DataFrame(rows).sort_values("val_roc_auc_alone", ascending=False)
        single.to_csv(stage / "leakage_single_feature_auc.csv", index=False)

        models = {
            "logistic_regression": lambda: LogisticRegression(max_iter=1000, random_state=SEED),
            "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(random_state=SEED),
        }
        result = []
        for feature_set, drop in FEATURE_SETS.items():
            for name, model in models.items():
                pipe = build_pipeline(model(), drop).fit(X_tr, y_tr)
                proba = positive_probability(pipe, X_va)
                result.append({"feature_set": feature_set, "dropped": ", ".join(drop) or "-",
                               "model": name, **compute_metrics(y_va, cancellation_decisions(proba), proba)})
        pd.DataFrame(result).to_csv(stage / "leakage_ablation_val.csv", index=False)
        (stage / "manifest.json").write_text(
            json.dumps({"scope": "historical-development", "seed": SEED, "source": declaration}, indent=2),
            encoding="utf-8",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run_audit(args.manifest, args.output_dir)


if __name__ == "__main__":
    main()
