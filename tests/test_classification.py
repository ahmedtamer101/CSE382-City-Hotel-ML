"""Classification package: pipeline fits on engineered task columns and never needs the test split."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.classification.config import ALL_FEATURES, FEATURE_SETS, GROUP_COL, TARGET
from src.classification.data import load_split, split_xy
from src.classification.preprocessing import build_pipeline
from src.features import feature_columns


def _fake_task_frame(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(size=n) for c in ALL_FEATURES})
    for c in ("IsRepeatedGuest", "HasKids", "HasAgent", "HasCompany"):
        df[c] = rng.integers(0, 2, n)
    for c in ("LeadTime", "DaysInWaitingList", "PreviousCancellations", "PreviousBookingsNotCanceled",
              "StaysInWeekendNights", "StaysInWeekNights", "TotalNights"):
        df[c] = rng.integers(0, 10, n)
    for c in ("Meal", "MarketSegment", "DistributionChannel", "ReservedRoomType", "DepositType",
              "CustomerType", "ArrivalDayOfWeek"):
        df[c] = rng.choice(["a", "b", "c"], n)
    df["Agent"] = rng.choice([9.0, 14.0, np.nan], n)
    df[TARGET] = rng.integers(0, 2, n)
    df[GROUP_COL] = np.arange(n)
    return df


def test_columns_match_preprocessing_contract():
    assert sorted(ALL_FEATURES) == sorted(feature_columns("classification"))


def test_split_xy_never_returns_target_or_group_as_feature():
    X, y, g = split_xy(_fake_task_frame())
    assert TARGET not in X.columns and GROUP_COL not in X.columns
    assert len(X) == len(y) == len(g)


@pytest.mark.parametrize("feature_set", list(FEATURE_SETS))
def test_pipeline_fits_and_predicts_probabilities(feature_set):
    X, y, _ = split_xy(_fake_task_frame())
    pipe = build_pipeline(LogisticRegression(max_iter=500), FEATURE_SETS[feature_set])
    pipe.fit(X, y)
    proba = pipe.predict_proba(X.assign(Agent=np.nan))[:, 1]  # unseen/missing agent at inference
    assert np.all((proba >= 0) & (proba <= 1))


def test_unknown_split_rejected():
    with pytest.raises(ValueError):
        load_split("holdout")
