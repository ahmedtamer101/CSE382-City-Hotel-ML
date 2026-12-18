"""Render the teammate dashboard's eight pages using the verified project runs."""

from datetime import date

import streamlit as st

from src.preprocessing.cleaning import MONTH_TO_NUM

from .inference import (CATEGORICAL_FIELDS, MAX_LEAD_TIME, MODEL_NAMES, booking_categories,
                        clear_loaded_models, load_selected, score_booking, selected_entry)
from .results import (HISTORICAL_EDA, HOLDOUT_STATUS, HOLDOUT_UNAVAILABLE, STRUCTURAL_FIGURES, STRUCTURAL_TABLES,
                      SUPERVISED_FILES, SUPERVISED_TASKS, ApplicationError, baseline_metrics,
                      corrected_baselines, final_comparison, final_publication, historical_eda, load_csv, representation_manifest,
                      publication, structural_read, supervised_search)


PAGES = ("Overview", "Dataset and EDA", "Preprocessing", "Regression", "Classification",
         "Clustering", "PCA and LDA", "Model Comparison")
GROUPS = {"matched-ward": "Matched Ward", "matched-kmeans": "Matched K-Means",
          "matched-gmm": "Matched Gaussian mixture", "full-kmeans": "Full-population K-Means"}
FIELD_LABELS = dict(zip(CATEGORICAL_FIELDS,
                       ("Meal package", "Market segment", "Distribution channel", "Reserved room type"),
                       strict=True))
MONTHS = {number: name for name, number in MONTH_TO_NUM.items()}


def available(reader, *args):
    try:
        return reader(*args)
    except ApplicationError as exc:
        st.warning(str(exc))
        return None


def display_table(title, reader, *args, columns=None):
    st.subheader(title)
    table = available(reader, *args)
    if table is not None:
        st.dataframe(table if columns is None else table[columns], hide_index=True, width="stretch")
    return table


def display_figures(names, reader, key):
    titles = {}
    for name in names:
        words = name.rsplit("/", 1)[-1].removesuffix(".png").replace("_", " ").replace("-", " ").split()
        titles[name] = " ".join(word.upper() if word in {"pca", "lda", "roc"} else word.capitalize()
                                for word in words)
    if not titles:
        st.warning("No published figures found in this section.")
        return
    figure = st.selectbox("Figure", names, format_func=titles.__getitem__, key=key)
    data = available(reader, figure)
    if data is not None:
        st.image(data, caption=titles[figure], width="stretch")


def show_holdout_status():
    evidence = available(final_publication)
    st.info(HOLDOUT_STATUS if evidence is not None else HOLDOUT_UNAVAILABLE)
    return evidence


def overview_page():
    st.title("City Hotel Intelligence")
    st.caption("CSE382 | End-to-End Machine Learning Project")
    st.write("Explore City Hotel bookings, estimate average daily rates and cancellation risk, "
             "and examine booking segments.")
    dataset_metrics()
    show_holdout_status()
    st.divider()
    st.subheader("Machine Learning Tasks")
    regression, classification, clustering = st.columns(3)
    for task, column in zip(SUPERVISED_TASKS, (regression, classification), strict=True):
        with column:
            st.markdown(f"### {task.capitalize()}")
            st.write(MODEL_NAMES[task])
            if available(load_selected, task) is not None:
                st.success("Verified fitted pipeline loaded")
    with clustering:
        st.markdown("### Clustering")
        st.write("Matched algorithm comparison and full-H2 K-Means segmentation.")
        evidence = available(publication, "clustering")
        if evidence and available(evidence.table, "cluster-sizes.csv") is not None:
            st.success("Verified clustering evidence loaded")


def dataset_metrics():
    st.caption("Published City Hotel dataset (H2), July 2015 to August 2017")
    bookings, variables = st.columns(2)
    bookings.metric("Bookings", "79,330")
    variables.metric("Source variables", "31")


def eda_page():
    st.title("Dataset and Exploratory Analysis")
    dataset_metrics()
    st.caption("Saved aggregate summaries from the City Hotel dataset.")
    schema, quality, stats, figures, cancellation = st.tabs(
        ["Dataset schema", "Data quality", "Statistics", "Visualizations", "Cancellation analysis"]
    )
    with schema:
        display_table(STRUCTURAL_TABLES["column_profile.csv"], structural_table, "column_profile.csv")
    with quality:
        for name in ("quality_checks.csv", "text_missing.csv"):
            display_table(STRUCTURAL_TABLES[name], structural_table, name)
        display_table("Historical full-H2 quality summary and duplicate counts",
                      historical_eda, "quality_checks.csv")
    with stats:
        for name in ("iqr_screening.csv", "pearson_correlations.csv"):
            display_table(STRUCTURAL_TABLES[name], structural_table, name)
    with figures:
        display_figures(STRUCTURAL_FIGURES, structural_read, "eda_figures")
    with cancellation:
        st.caption("Historical full-H2 retrospective aggregates. Cancellation rates are percentages "
                   "from the source data and describe past bookings.")
        feature = st.selectbox("Group by", HISTORICAL_EDA)
        display_table(f"Historical cancellation by {feature}", historical_eda, f"cancel_by_{feature}.csv")


def structural_table(name):
    return load_csv(structural_read(name))


def preprocessing_page():
    st.title("Preprocessing")
    st.write("Both supervised models estimate outcomes at booking confirmation. "
             "The raw arrival date supplies seasonal and weekday features. Missing agent IDs remain missing.")
    st.caption("confirmation-v1 · predictor-groups-v1 · five grouped training folds · seed 42")
    manifest = available(representation_manifest)
    if manifest:
        st.subheader("Ordered model inputs")
        st.code("\n".join(manifest["pipelines"]["regression"]["original"]["canonical_columns"]))
        with st.expander("Raw booking interface"):
            st.json(manifest["inference"], expanded=True)
    review = available(corrected_baselines)
    if review:
        st.subheader("Frozen development partitions")
        st.table([{"Task": task.capitalize(), "Training": ref["outer_rows"]["train"],
                   "Development validation": ref["outer_rows"]["val"]} for task, ref in review.items()])
    st.write("Saved preprocessing handles imputation, scaling and one-hot encoding. "
             "Exact predictor groups stayed together during development splitting and cross-validation.")
    show_holdout_status()


def selected_model(task, evidence):
    manifest = available(representation_manifest)
    if not manifest:
        return
    entry = available(selected_entry, task, manifest)
    if not entry:
        return
    st.subheader(MODEL_NAMES[task])
    selection = manifest["development_recommendations"][task]
    st.caption("Selected original preprocessed representation")
    criterion = "RMSE" if task == "regression" else "ROC-AUC"
    direction = "lowest" if selection["direction"] == "minimize" else "highest"
    st.write(f"Selection used the {direction} mean grouped CV {criterion}.")
    grouped = selection["grouped_cv_means"][selection["recommended"]]
    fields = (("rmse", "RMSE"), ("r2", "R²")) if task == "regression" else (
        ("roc_auc", "ROC-AUC"), ("accuracy", "Accuracy"))
    cv, primary, secondary = st.columns(3)
    cv.metric(f"Grouped CV {criterion}", f"{grouped:.6f}")
    if evidence:
        table = available(evidence.table, SUPERVISED_FILES[task]["validation"])
        if table is not None:
            row = table.loc[table["family"].eq(entry["family"]) & table["variant"].eq("tuned")].iloc[0]
            for column, (field, label) in zip((primary, secondary), fields, strict=True):
                column.metric(f"Development validation {label}", f"{row[field]:.6f}")
    with st.expander("Selected model parameters"):
        st.json(entry["parameters"], expanded=True)


def booking_form(task):
    pipeline = available(load_selected, task)
    if pipeline is None:
        return
    categories = booking_categories(task, pipeline)
    st.caption("Use the information available at confirmation. Results are model estimates. H2 covers "
               "2015–2017, so behavior on newer bookings or unfamiliar categories is unverified.")
    if task == "classification":
        st.write("Class 1 means canceled. An estimated cancellation probability of 50% or higher predicts class 1.")
    with st.form(f"booking_{task}"):
        first, second = st.columns(2)
        arrival = first.text_input("Arrival date (YYYY-MM-DD)", value="2017-08-01")
        lead = second.number_input("Lead time (days)", min_value=0, max_value=MAX_LEAD_TIME, value=14, step=1)
        defaults = ("BB", "Direct", "Direct", "A")
        booking = {}
        for field, default in zip(CATEGORICAL_FIELDS, defaults, strict=True):
            choices = categories[field]
            booking[field] = st.selectbox(FIELD_LABELS[field], choices,
                                          index=choices.index(default) if default in choices else None,
                                          accept_new_options=True)
        booking["Agent"] = st.text_input("Agent ID (optional)", help="Leave blank if there is no agent.")
        submitted = st.form_submit_button("Predict ADR" if task == "regression" else "Predict cancellation")
    if submitted:
        try:
            parsed = date.fromisoformat(arrival.strip())
            if parsed.isoformat() != arrival.strip():
                raise ValueError("Expected ISO date")
        except ValueError:
            st.error("Enter a valid arrival date in YYYY-MM-DD format.")
            return
        booking.update(LeadTime=lead, ArrivalDateYear=parsed.year, ArrivalDateMonth=MONTHS[parsed.month],
                       ArrivalDateDayOfMonth=parsed.day)
        try:
            prediction = score_booking(task, pipeline, booking)
        except ApplicationError as exc:
            st.error(str(exc))
            return
        if task == "regression":
            st.metric("Predicted ADR", f"{prediction['predicted_adr']:,.2f}")
        else:
            klass = prediction["predicted_canceled"]
            st.metric("Estimated cancellation probability", f"{prediction['cancel_probability']:.4%}")
            st.write(f"Predicted class {klass} · {'Canceled' if klass else 'Booking kept'}")


def supervised_comparison(task, evidence):
    files = SUPERVISED_FILES[task]
    display_table("Grouped cross-validation on development training", evidence.table, files["cv"])
    display_table("Development validation", evidence.table, files["validation"])


def holdout_comparison(task, evidence):
    comparison = available(final_comparison, task, evidence)
    if comparison is None:
        return
    partitions, holdout = comparison
    st.subheader("Final supervised holdout")
    st.caption(f"{holdout['Bookings'].iloc[0]:,} bookings in the preserved {task} roster.")
    if task == "classification":
        st.caption("Class 1 means cancellation. A probability of 0.5 or higher predicts class 1.")
    else:
        st.caption("Residuals are actual ADR minus predicted ADR.")
    st.dataframe(partitions, hide_index=True, width="stretch")
    st.dataframe(holdout, hide_index=True, width="stretch")


def tuning_summary(task, evidence):
    searches = available(supervised_search, task, evidence)
    if searches:
        family = st.selectbox("Model family", list(searches), key=f"{task}_family")
        st.json(searches[family], expanded=True)
    files = SUPERVISED_FILES[task]
    display_table("Search candidates", evidence.table, files["search"])
    display_table("Fit and search durations (seconds)", evidence.table, files["timing"])


def supervised_page(task):
    st.title("ADR Regression" if task == "regression" else "Cancellation Classification")
    final = show_holdout_status()
    evidence = available(publication, task)
    selected_model(task, evidence)
    labels = ["Prediction", "Model comparison", "Hyperparameter tuning", "Visualizations"]
    if final is not None:
        labels.append("Final holdout")
    prediction, comparison, tuning, figures, *holdout = st.tabs(labels)
    with prediction:
        booking_form(task)
    if evidence:
        with comparison:
            supervised_comparison(task, evidence)
        with tuning:
            tuning_summary(task, evidence)
        with figures:
            st.caption("Diagnostics from development validation")
            display_figures(SUPERVISED_FILES[task]["figures"], evidence.read, f"{task}_figures")
            if task == "regression":
                display_table("Residual summary", evidence.table, "residual-summary.csv")
    if final is not None:
        with holdout[0]:
            holdout_comparison(task, final)
            display_figures(final.figures(f"{task}-"), final.read, f"{task}_holdout_figures")


def clustering_comparison(evidence):
    cols = ["group", "role", "fit_rows", "evaluation_rows", "k", "silhouette", "davies_bouldin"]
    matched = display_table("Matched comparison · common 3,000-booking sample", evidence.table,
                            "matched-algorithm-comparison.csv", columns=cols)
    if matched is not None:
        chosen = matched.loc[matched["role"].eq("selected")].nlargest(1, "silhouette").iloc[0]
        st.write(f"{GROUPS[chosen['group']]} led on matched-sample silhouette at k={chosen['k']} "
                 f"with {chosen['silhouette']:.6f}. Ward supports fitted sample memberships only.")
    display_table("Full-population K-Means · 79,330 bookings", evidence.table, "full-kmeans-comparison.csv",
                  columns=[*cols, "full_h2_davies_bouldin", "full_h2_davies_bouldin_rows"])
    st.caption("Silhouette and the first Davies–Bouldin column use the matched sample. "
               "The full-H2 Davies–Bouldin column uses all bookings.")


def clustering_page():
    st.title("Customer Segmentation")
    st.write("Retrospective clustering groups H2 booking records by similarity. "
             "Both booking-confirmation prediction forms use their own supervised pipelines.")
    evidence = available(publication, "clustering")
    if not evidence:
        return
    width = evidence.metadata["representation"]["matrix"]["columns"]
    st.caption(f"Verified clustering representation · {width} encoded features. "
               "Full-H2 K-Means can assign new samples with its dedicated fitted preprocessing.")
    comparison, metrics, profiles, figures = st.tabs(
        ["Algorithm comparison", "Baseline metrics and optimization", "Cluster profiles", "Visualizations"]
    )
    with comparison:
        clustering_comparison(evidence)
    with metrics:
        st.caption("Selection maximized sample silhouette, with lower sample Davies–Bouldin "
                   "as the first tie-breaker. Higher silhouette and lower Davies–Bouldin indicate "
                   "better separation under this representation.")
        display_table("Optimization candidates and parameter settings", evidence.table, "optimization-candidates.csv")
        display_table("Fit and search durations (seconds)", evidence.table, "durations.csv")
        with st.expander("Historical Milestone 1 K-Means reference"):
            history = available(evidence.json, "historical-kmeans-reference.json")
            if history:
                st.json({key: value for key, value in history.items() if key != "figures"}, expanded=False)
    with profiles:
        group = st.selectbox("Partition", list(GROUPS), format_func=GROUPS.__getitem__)
        role = st.radio("Configuration", ["selected", "baseline"], horizontal=True)
        sizes = available(evidence.table, "cluster-sizes.csv")
        if sizes is not None:
            filtered = sizes.loc[sizes["group"].eq(group) & sizes["role"].eq(role)]
            st.subheader("Cluster sizes")
            st.bar_chart(filtered.assign(cluster=filtered["cluster_id"].map(lambda k: f"Cluster {k}")),
                         x="cluster", y="count", x_label="Cluster", y_label="Bookings")
            st.dataframe(filtered[["cluster_id", "count", "percentage"]], hide_index=True)
        table = available(evidence.table, "cluster-profiles.csv")
        if table is not None:
            st.subheader("Original-scale profiles")
            filtered = table.loc[table["group"].eq(group) & table["role"].eq(role)]
            profile_cols = ["cluster_id", "LeadTime_median", "TotalNights_median", "PartySize_median",
                            "MarketSegment_top1", "DistributionChannel_top1"]
            st.dataframe(filtered[profile_cols], hide_index=True, width="stretch")
            with st.expander("Full numeric and categorical profiles"):
                st.dataframe(filtered, hide_index=True, width="stretch")
                categories = available(evidence.table, "cluster-category-profiles.csv")
                if categories is not None:
                    st.dataframe(categories.loc[categories["group"].eq(group) & categories["role"].eq(role)],
                                 hide_index=True, width="stretch")
        if group == "full-kmeans" and role == "selected":
            st.write("The smaller segment tended to book further ahead and had a higher share of Groups bookings. "
                     "The larger segment tended to book closer to arrival, with Online TA its most common segment.")
        st.caption("Cluster IDs belong to the selected fit. Compare lead time in days, stay length in nights, "
                   "party size in guests, and the most common categories.")
    with figures:
        st.caption("The two PCA axes show a projection of the common sample. "
                   "The Ward dendrogram summarizes the fitted tree and its selected cut.")
        main_figures = ("figures/pca-selected.png", "figures/pca-baseline.png",
                        "figures/ward-dendrogram.png", "figures/cluster-sizes.png")
        display_figures(main_figures, evidence.read, "clustering_figures")


def dimensionality_page():
    st.title("PCA and LDA")
    st.write("Compare the original preprocessed features with PCA for both tasks, and with LDA for classification. "
             "The original tuned HistGradientBoosting pipelines remain selected by grouped CV.")
    evidence = available(publication, "reduction")
    if not evidence:
        return
    st.caption("PCA retained enough components to explain 90% of fitting-set variance. "
               "Binary LDA retained one discriminant axis. PCA worsened the selection metric on all "
               "five paired folds for each task. LDA approached original Logistic Regression.")
    performance, dimensions, figures = st.tabs(["Performance and cost", "Dimensions and variance", "Visualizations"])
    with performance:
        task = st.radio("Task", SUPERVISED_TASKS, horizontal=True, format_func=str.capitalize)
        for name, title in (("grouped-cv-comparison.csv", "Grouped cross-validation"),
                            ("validation-comparison.csv", "Development validation"),
                            ("computational-cost.csv", "Recorded durations (seconds)")):
            table = available(evidence.table, name)
            if table is not None:
                st.subheader(title)
                view = table.loc[table["task"].eq(task)].dropna(axis="columns", how="all")
                st.dataframe(view, hide_index=True, width="stretch")
    with dimensions:
        display_table("Original and reduced dimensions by fit partition", evidence.table, "dimensions.csv")
        display_table("PCA explained variance by component", evidence.table, "pca-explained-variance.csv")
    with figures:
        display_figures(evidence.figures(), evidence.read, "reduction_figures")


def comparison_page():
    st.title("Model Comparison")
    final = show_holdout_status()
    for task in SUPERVISED_TASKS:
        with st.expander(task.capitalize(), expanded=True):
            evidence = available(publication, task)
            selected_model(task, evidence)
            if evidence:
                supervised_comparison(task, evidence)
                tuning_summary(task, evidence)
            if final is not None:
                holdout_comparison(task, final)
    with st.expander("Clustering", expanded=True):
        evidence = available(publication, "clustering")
        if evidence:
            clustering_comparison(evidence)
    with st.expander("Corrected baseline reference"):
        st.caption("Development validation on the corrected cohort. The corrected reference boosting model used internal "
                   "early stopping. The matched regression and classification runs used fixed iterations.")
        display_table("Earlier supervised baselines", baseline_metrics)


def run_dashboard():
    st.sidebar.title("City Hotel ML")
    st.sidebar.caption("CSE382 - Milestone 2")
    page = st.sidebar.radio("Navigation", PAGES)
    st.sidebar.divider()
    if st.sidebar.button("Refresh results"):
        clear_loaded_models()
        st.rerun()
    if page in ("Regression", "Classification"):
        supervised_page(page.lower())
    else:
        routes = {"Overview": overview_page, "Dataset and EDA": eda_page,
                  "Preprocessing": preprocessing_page, "Clustering": clustering_page,
                  "PCA and LDA": dimensionality_page, "Model Comparison": comparison_page}
        routes[page]()
