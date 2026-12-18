"""Exercise the teammate navigation and integrated pages with Streamlit AppTest."""

import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline

from src.application import results
from src.application.inference import clear_loaded_models

streamlit_testing = pytest.importorskip("streamlit.testing.v1", reason="Streamlit is a user-installed dependency")


PAGES = {
    "Overview": ("City Hotel Intelligence", 0),
    "Dataset and EDA": ("Dataset and Exploratory Analysis", 6),
    "Preprocessing": ("Preprocessing", 0),
    "Regression": ("ADR Regression", 5),
    "Classification": ("Cancellation Classification", 4),
    "Clustering": ("Customer Segmentation", 7),
    "PCA and LDA": ("PCA and LDA", 5),
    "Model Comparison": ("Model Comparison", 11),
}


@pytest.fixture
def app(monkeypatch):
    for task, (env, relative, _, _) in results.PUBLICATIONS.items():
        if task == "final":
            continue
        if not results.configured_path(env, results.ROOT.parent / relative).exists():
            pytest.skip(f"Verified local publication is unavailable for {env}")

    def reject_fit(*args, **kwargs):
        pytest.fail("Dashboard startup, navigation or prediction called fit.")

    for estimator in (Pipeline, ColumnTransformer, HistGradientBoostingClassifier,
                      HistGradientBoostingRegressor):
        monkeypatch.setattr(estimator, "fit", reject_fit)
    monkeypatch.setattr(Pipeline, "fit_transform", reject_fit)
    monkeypatch.setattr(ColumnTransformer, "fit_transform", reject_fit)
    clear_loaded_models()
    scenario = streamlit_testing.AppTest.from_file(results.ROOT / "app.py", default_timeout=30).run()
    assert not scenario.exception
    return scenario


def open_page(app, page):
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception
    return app


def submit(app, label):
    button = next(button for button in app.button if button.label == label)
    button.click().run()
    assert not app.exception


def select_figure(app, key, filename, caption):
    app.selectbox(key=key).set_value(filename).run()
    assert not app.exception
    assert app.get("image")[0].proto.imgs[0].caption == caption


def test_all_eight_pages_and_evidence_render(app):
    assert app.sidebar.radio[0].options == list(PAGES)
    for page, (title, minimum_tables) in PAGES.items():
        open_page(app, page)
        assert title in [element.value for element in app.title]
        assert not app.warning
        assert len(app.dataframe) >= minimum_tables
    overview = open_page(app, "Overview")
    assert {metric.label: metric.value for metric in overview.metric} == {
        "Bookings": "79,330", "Source variables": "31"
    }
    assert len(overview.success) == 3


@pytest.mark.parametrize(("page", "button", "label", "value"), [
    ("Regression", "Predict ADR", "Predicted ADR", "106.27"),
    ("Classification", "Predict cancellation", "Estimated cancellation probability", "17.6997%"),
])
def test_verified_booking_form(app, page, button, label, value):
    open_page(app, page)
    submit(app, button)
    assert {metric.label: metric.value for metric in app.metric}[label] == value
    if page == "Classification":
        assert any("Predicted class 0" in item.value for item in app.markdown)
    app.number_input[0].set_value(180)
    next(field for field in app.selectbox if field.label == "Market segment").select("Groups")
    next(field for field in app.selectbox if field.label == "Distribution channel").select("TA/TO")
    app.text_input[1].set_value("9")
    submit(app, button)
    second_value = "117.28" if page == "Regression" else "96.1426%"
    assert {metric.label: metric.value for metric in app.metric}[label] == second_value
    if page == "Classification":
        assert any("Predicted class 1" in item.value for item in app.markdown)
    app.text_input[0].set_value("2017-02-30")
    submit(app, button)
    assert any("valid arrival date" in error.value for error in app.error)
    assert label not in [metric.label for metric in app.metric]
    app.text_input[0].set_value("2017-08-01")
    app.text_input[1].set_value("bad-agent")
    submit(app, button)
    assert any("nonnegative integer" in error.value for error in app.error)


@pytest.mark.parametrize(("unavailable", "missing_button", "available_page", "working_button"), [
    ("Regression", "Predict ADR", "Classification", "Predict cancellation"),
    ("Classification", "Predict cancellation", "Regression", "Predict ADR"),
])
def test_missing_artifact_keeps_comparison_visible(
    app, tmp_path, monkeypatch, unavailable, missing_button, available_page, working_button
):
    setting = f"CSE382_{unavailable.upper()}_ARTIFACT"
    monkeypatch.setenv(setting, str(tmp_path / "missing.joblib"))
    open_page(app, unavailable)
    assert any(setting in warning.value for warning in app.warning)
    assert all(button.label != missing_button for button in app.button)
    assert len(app.dataframe) >= 4
    open_page(app, available_page)
    assert any(button.label == working_button for button in app.button)


@pytest.mark.parametrize(("page", "metrics", "figures"), [
    ("Regression", {"Grouped CV RMSE": "21.880541", "Development validation RMSE": "22.329867",
                    "Development validation R²": "0.683848"},
     {"actual-vs-predicted.png": "Actual Vs Predicted", "residuals.png": "Residuals"}),
    ("Classification", {"Grouped CV ROC-AUC": "0.807995", "Development validation ROC-AUC": "0.817373",
                        "Development validation Accuracy": "0.737983"},
     {"confusion_matrices.png": "Confusion Matrices", "roc_curves.png": "ROC Curves",
      "precision_recall_curves.png": "Precision Recall Curves"}),
])
def test_supervised_metrics_optimization_and_diagnostics(app, page, metrics, figures):
    open_page(app, page)
    assert {metric.label: metric.value for metric in app.metric} == metrics
    status = results.HOLDOUT_STATUS if results.final_publication() else results.HOLDOUT_UNAVAILABLE
    assert status in [info.value for info in app.info]
    candidates = next(table.value for table in app.dataframe if "parameters" in table.value.columns)
    assert len(candidates) == 12 and candidates["family"].nunique() == 3
    app.selectbox(key=f"{page.lower()}_family").set_value("hist_gradient_boosting").run()
    assert not app.exception
    for name, label in figures.items():
        select_figure(app, f"{page.lower()}_figures", name, label)


def test_final_holdout_comparisons_and_figures_in_dashboard(app):
    evidence = results.final_publication()
    if evidence is None:
        pytest.skip("Verified final holdout aggregate publication is unavailable")
    for page, primary in (("Regression", "RMSE"), ("Classification", "ROC-AUC")):
        table = evidence.table(f"{page.lower()}-comparison.csv")
        metric = primary.lower().replace("-", "_")
        expected = table.loc[table["selected_for_application"], f"final_holdout_{metric}"].item()
        count = table["final_holdout_rows"].iloc[0]
        open_page(app, page)
        assert "Final holdout" in [tab.label for tab in app.tabs]
        summary = next(t.value for t in app.dataframe if f"Final holdout {primary}" in t.value)
        assert f"Development validation {primary}" in summary
        assert summary.loc[summary["Selected by grouped CV"], f"Final holdout {primary}"].item() == pytest.approx(expected)
        final = next(t.value for t in app.dataframe if "Bookings" in t.value)
        assert set(final["Bookings"]) == {count}
        chooser = app.selectbox(key=f"{page.lower()}_holdout_figures")
        filename = f"{page.lower()}-hist-gradient-boosting-tuned.png"
        chooser.set_value(filename).run()
        assert not app.exception and not app.warning
        assert any(f"{page} Hist Gradient Boosting Tuned" == element.proto.imgs[0].caption
                   for element in app.get("image"))
    open_page(app, "Model Comparison")
    columns = [set(t.value.columns) for t in app.dataframe]
    assert any("Final holdout RMSE" in fields for fields in columns)
    assert any("Final holdout ROC-AUC" in fields for fields in columns)


def test_clustering_profiles_and_pca_lda_figures(app):
    open_page(app, "Clustering")
    assert any("0.348541" in item.value and "Ward" in item.value for item in app.markdown)
    candidates = next(table.value for table in app.dataframe if "is_selected" in table.value.columns)
    assert len(candidates) == 16 and set(candidates["k"]) == {2, 3, 4, 5}
    full = next(table.value for table in app.dataframe if "full_h2_davies_bouldin" in table.value.columns)
    selected = full.loc[full["role"].eq("selected")].iloc[0]
    assert (selected["fit_rows"], selected["evaluation_rows"]) == (79330, 3000)
    assert selected["silhouette"] == pytest.approx(0.353628, abs=1e-6)
    assert selected["full_h2_davies_bouldin"] == pytest.approx(1.568950, abs=1e-6)
    app.selectbox[0].set_value("full-kmeans").run()
    assert not app.exception
    sizes = next(table.value for table in app.dataframe if list(table.value) == [
        "cluster_id", "count", "percentage"])
    assert sorted(sizes["count"]) == [5768, 73562]
    select_figure(app, "clustering_figures", "figures/ward-dendrogram.png", "Ward Dendrogram")
    select_figure(app, "clustering_figures", "figures/pca-selected.png", "PCA Selected")
    open_page(app, "PCA and LDA")
    assert set(app.dataframe[0].value["representation"]) == {"pca", "original"}
    task = next(radio for radio in app.radio if radio.label == "Task")
    task.set_value("classification").run()
    assert not app.exception
    assert set(app.dataframe[0].value["representation"]) == {"lda", "pca", "original", "incumbent_original"}
    figures = {
        "classification-lda-distribution.png": "Classification LDA Distribution",
        "classification-pca-cumulative.png": "Classification PCA Cumulative",
        "classification-pca-scree.png": "Classification PCA Scree",
        "regression-pca-cumulative.png": "Regression PCA Cumulative",
        "regression-pca-scree.png": "Regression PCA Scree",
    }
    for name, caption in figures.items():
        select_figure(app, "reduction_figures", name, caption)
