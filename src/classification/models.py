"""Baseline (untuned) classifiers for Milestone 1. Tuned versions come in Milestone 2."""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.classification.config import SEED


def get_baseline_models(jobs: int = 2) -> dict:
    if jobs < 1:
        raise ValueError("Use a positive job limit")
    return {
        "dummy_majority": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=200, n_jobs=jobs, random_state=SEED),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=SEED),
    }
