"""Automated smoke tests for the Streamlit dashboard."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "app.py"


PAGES = [
    ("Overview", "City Hotel Intelligence"),
    ("Dataset and EDA", "Dataset and Exploratory Analysis"),
    ("Preprocessing", "Preprocessing"),
    ("Regression", "ADR Regression"),
    ("Classification", "Cancellation Classification"),
    ("Clustering", "Customer Segmentation"),
    ("PCA and LDA", "PCA and LDA"),
    ("Model Comparison", "Model Comparison"),
]


@pytest.mark.parametrize("page, expected_title", PAGES)
def test_dashboard_page(page, expected_title):
    app = AppTest.from_file(
        str(APP_PATH),
        default_timeout=60,
    )

    app.run()

    assert not app.exception

    app.sidebar.radio[0].set_value(page).run()

    assert not app.exception

    titles = [title.value for title in app.title]

    assert expected_title in titles


def test_dashboard_navigation():
    app = AppTest.from_file(
        str(APP_PATH),
        default_timeout=60,
    ).run()

    assert not app.exception

    options = app.sidebar.radio[0].options

    assert len(options) == 8

    for page, _ in PAGES:
        assert page in options


def test_overview_dataset_metrics():
    if not (ROOT / "data" / "H2.csv").is_file():
        pytest.skip("Local H2 dataset is unavailable")

    app = AppTest.from_file(
        str(APP_PATH),
        default_timeout=60,
    ).run()

    assert not app.exception

    metrics = {
        metric.label: str(metric.value)
        for metric in app.metric
    }

    assert metrics["Bookings"] == "79,330"
    assert metrics["Variables"] == "31"
    assert "Average ADR" in metrics
    assert "Cancellation rate" in metrics
