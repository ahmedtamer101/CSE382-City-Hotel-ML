"""Run from the repository root using python -m pytest with this file's path."""
import numpy as np
import pytest
from src.features.feature_sets import CONFIRMATION_V1, feature_columns
from src.preprocessing.development import grouped_folds

@pytest.mark.parametrize("task", ["regression", "classification"])
def test_confirmation_contract(task):
    assert feature_columns(task, CONFIRMATION_V1) == [
        "ArrivalMonthSin", "ArrivalMonthCos", "LeadTime", "HasAgent", "Meal",
        "MarketSegment", "DistributionChannel", "ReservedRoomType", "Agent",
        "ArrivalDayOfWeek",
    ]

@pytest.mark.parametrize("task", ["regression", "classification"])
def test_group_isolation(task):
    groups = np.repeat(np.arange(40), 2)
    labels = np.tile([0, 1], 40)
    train, val = grouped_folds(task, labels, groups, folds=4)[0]
    assert set(groups[train]).isdisjoint(groups[val])
    for a, b in grouped_folds(task, labels[train], groups[train], folds=5):
        assert set(groups[train[a]]).isdisjoint(groups[train[b]])
