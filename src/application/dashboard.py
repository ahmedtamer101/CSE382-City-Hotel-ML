"""Streamlit dashboard for the City Hotel ML project."""

import streamlit as st

from src.application.results import (
    ROOT,
    OUTPUTS,
    TASKS,
    load_dataset,
    load_csv,
    load_json,
    get_figures,
    get_model_path,
    model_available,
    loader_available,
    load_comparison,
    load_tuning,
)


@st.cache_data(show_spinner=False)
def cached_dataset():
    return load_dataset()


def display_csv(path, title):
    st.subheader(title)

    try:
        data = load_csv(path)

        if data is None:
            st.info("Results are not available yet.")
            return

        st.dataframe(data, width="stretch")

    except (OSError, ValueError) as exc:
        st.error(str(exc))


def display_json(path, title):
    st.subheader(title)

    try:
        data = load_json(path)

        if data is None:
            st.info("Results are not available yet.")
            return

        st.json(data, expanded=False)

    except (OSError, ValueError) as exc:
        st.error(str(exc))


def display_figures(directory):
    figures = get_figures(directory)

    if not figures:
        st.info("No saved figures are available yet.")
        return

    for figure in figures:
        title = figure.stem.replace("_", " ").title()

        st.image(
            str(figure),
            caption=title,
            width="stretch",
        )


def overview_page():
    st.title("City Hotel Intelligence")
    st.caption("CSE382 | End-to-End Machine Learning Project")

    st.write(
        "Analyze hotel bookings, predict average daily rates, "
        "estimate cancellation risk and explore customer segments."
    )

    try:
        df = cached_dataset()
    except (OSError, ValueError) as exc:
        st.error(str(exc))
        df = None

    if df is not None:
        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Bookings", f"{len(df):,}")
        c2.metric("Variables", df.shape[1])
        c3.metric("Average ADR", f"{df['ADR'].mean():.2f}")
        c4.metric(
            "Cancellation rate",
            f"{df['IsCanceled'].mean() * 100:.1f}%",
        )
    else:
        st.warning("Dataset not found: data/H2.csv")

    st.divider()
    st.subheader("Machine Learning Tasks")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("### Regression")
        st.write("Predict the Average Daily Rate (ADR).")

        if model_available("regression"):
            st.success("Saved artifact found")
        else:
            st.warning("Final model pending")

    with c2:
        st.markdown("### Classification")
        st.write("Predict booking cancellation.")

        if model_available("classification"):
            st.success("Saved artifact found")
        else:
            st.warning("Final model pending")

    with c3:
        st.markdown("### Clustering")
        st.write("Discover natural booking segments.")

        if model_available("clustering"):
            st.success("Saved artifact found")
        else:
            st.warning("Final model pending")

    st.divider()
    st.subheader("System Readiness")

    if (OUTPUTS / "eda" / "column_profile.csv").is_file():
        st.success("Dataset analysis results available")
    else:
        st.warning("Dataset analysis results missing")

    if loader_available():
        st.success("Inference loader file available")
    else:
        st.warning("Inference loader pending")


def eda_page():
    st.title("Dataset and Exploratory Analysis")

    try:
        df = cached_dataset()
    except (OSError, ValueError) as exc:
        st.error(str(exc))
        return

    if df is None:
        st.error("Place H2.csv inside the data directory.")
        return

    c1, c2, c3 = st.columns(3)

    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Identical rows", f"{df.duplicated().sum():,}")

    preview, quality, stats, figures, cancellation = st.tabs([
        "Dataset preview",
        "Data quality",
        "Statistics",
        "Visualizations",
        "Cancellation analysis",
    ])

    with preview:
        rows = st.slider(
            "Number of rows",
            min_value=5,
            max_value=100,
            value=10,
        )

        st.dataframe(df.head(rows), width="stretch")

        display_csv(
            OUTPUTS / "eda/column_profile.csv",
            "Column profile",
        )

    with quality:
        display_csv(
            OUTPUTS / "eda/quality_checks.csv",
            "Quality checks",
        )

        display_csv(
            OUTPUTS / "eda/text_missing.csv",
            "Text-based missing values",
        )

        display_csv(
            OUTPUTS / "eda/iqr_screening.csv",
            "Outlier screening",
        )

    with stats:
        st.subheader("Numerical statistics")

        st.dataframe(
            df.describe().T,
            width="stretch",
        )

        display_csv(
            OUTPUTS / "eda/pearson_correlations.csv",
            "Pearson correlations",
        )

    with figures:
        display_figures(OUTPUTS / "eda")

    with cancellation:
        for feature in (
            "ArrivalDateMonth",
            "CustomerType",
            "DepositType",
            "MarketSegment",
        ):
            display_csv(
                OUTPUTS / "eda" / f"cancel_by_{feature}.csv",
                f"Cancellation by {feature}",
            )


def preprocessing_page():
    st.title("Preprocessing")

    st.write(
        "Inspect cleaning, feature engineering and "
        "data-splitting results generated by the preprocessing module."
    )

    directory = OUTPUTS / "preprocessing"

    for filename, title in (
        ("cleaning_log.csv", "Cleaning log"),
        ("split_summary.csv", "Dataset splits"),
        ("task_matrix_shapes.csv", "Feature matrix dimensions"),
        ("leakage_checks_train.csv", "Training leakage checks"),
    ):
        display_csv(directory / filename, title)

    display_json(
        directory / "feature_contract.json",
        "Feature contract",
    )

    st.subheader("Preprocessing command")
    st.code("python main.py prepare", language="bash")


def supervised_page(task):
    if task == "regression":
        st.title("ADR Regression")
        st.write("Predict the average daily rate of a booking.")
    else:
        st.title("Cancellation Classification")
        st.write("Predict whether a booking will be canceled.")

    prediction, comparison, tuning, figures = st.tabs([
        "Prediction",
        "Model comparison",
        "Hyperparameter tuning",
        "Visualizations",
    ])

    with prediction:
        st.subheader("Booking prediction")

        if not model_available(task):
            st.warning("The final trained model is not available yet.")
            st.code(str(get_model_path(task)))

        elif not loader_available():
            st.warning("The inference loader is not available yet.")

        else:
            st.info(
                "The required files were found. "
                "The prediction form still needs final integration."
            )

        st.caption(
            "Real predictions will be enabled after the final "
            "feature contract and inference interface are integrated."
        )

        st.button(
            "Predict ADR" if task == "regression"
            else "Predict cancellation",
            disabled=True,
            key=f"predict_{task}",
        )

    with comparison:
        display_csv(
            OUTPUTS / task / "comparison.csv",
            "Model comparison",
        )

    with tuning:
        display_json(
            OUTPUTS / task / "tuning_results.json",
            "Tuning results",
        )

        if task == "classification":
            display_json(
                OUTPUTS / task / "threshold.json",
                "Classification threshold",
            )

    with figures:
        display_figures(OUTPUTS / task)


def clustering_page():
    st.title("Customer Segmentation")

    directory = OUTPUTS / "clustering"

    comparison, metrics, profiles, figures = st.tabs([
        "Algorithm comparison",
        "Baseline metrics",
        "Cluster profiles",
        "Visualizations",
    ])

    with comparison:
        display_csv(
            directory / "comparison.csv",
            "Final algorithm comparison",
        )

    with metrics:
        evaluation = load_json(
            directory / "evaluation_metrics.json"
        )

        st.caption("Existing Milestone 1 evaluation results")

        if evaluation is not None:
            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Clusters",
                evaluation.get("cluster_count", "N/A"),
            )

            silhouette = evaluation.get("silhouette_score")
            davies = evaluation.get("davies_bouldin_index")

            c2.metric(
                "Silhouette",
                f"{silhouette:.3f}"
                if silhouette is not None else "N/A",
            )

            c3.metric(
                "Davies-Bouldin",
                f"{davies:.3f}"
                if davies is not None else "N/A",
            )

        display_json(
            directory / "baseline_metrics.json",
            "Baseline configuration",
        )

        display_json(
            directory / "evaluation_metrics.json",
            "Evaluation metrics",
        )

        sizes = load_csv(
            directory / "baseline_cluster_sizes.csv"
        )

        if sizes is not None:
            st.subheader("Baseline cluster distribution")

            st.bar_chart(
                sizes.set_index("cluster_id")["count"]
            )

    with profiles:
        display_csv(
            directory / "cluster_profiles.csv",
            "Cluster profiles",
        )

        display_csv(
            directory / "cluster_category_profiles.csv",
            "Categorical profiles",
        )

    with figures:
        display_figures(directory)


def dimensionality_page():
    st.title("PCA and LDA")

    st.write(
        "Inspect dimensionality reduction results and compare "
        "original, PCA and LDA feature representations."
    )

    directory = OUTPUTS / "pca_lda"

    tables = sorted(directory.glob("*.csv"))

    if not tables:
        st.info("PCA and LDA results are not available yet.")

    for path in tables:
        display_csv(
            path,
            path.stem.replace("_", " ").title(),
        )

    display_figures(directory)


def comparison_page():
    st.title("Model Comparison")

    st.write(
        "Compare baseline and optimized models using "
        "the results produced by each machine-learning module."
    )

    for task in TASKS:
        with st.expander(task.capitalize(), expanded=True):

            display_csv(
                OUTPUTS / task / "comparison.csv",
                "Comparison results",
            )

            display_json(
                OUTPUTS / task / "tuning_results.json",
                "Hyperparameter tuning",
            )

            if model_available(task):
                st.success("Saved model artifact found")
            else:
                st.info("Final model artifact pending")


def run_dashboard():
    st.sidebar.title("City Hotel ML")

    st.sidebar.caption(
        "CSE382 - Milestone 2"
    )

    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Dataset and EDA",
            "Preprocessing",
            "Regression",
            "Classification",
            "Clustering",
            "PCA and LDA",
            "Model Comparison",
        ],
    )

    st.sidebar.divider()

    if st.sidebar.button("Refresh results"):
        st.cache_data.clear()
        st.rerun()

    st.sidebar.caption("End-to-End ML Application")

    if page == "Overview":
        overview_page()
    elif page == "Dataset and EDA":
        eda_page()
    elif page == "Preprocessing":
        preprocessing_page()
    elif page == "Regression":
        supervised_page("regression")
    elif page == "Classification":
        supervised_page("classification")
    elif page == "Clustering":
        clustering_page()
    elif page == "PCA and LDA":
        dimensionality_page()
    elif page == "Model Comparison":
        comparison_page()
