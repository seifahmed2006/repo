from datetime import date

import joblib
import pandas as pd
import streamlit as st

from src.features.engineering import MONTHS, add_features
from src.utils import ROOT, load_config


@st.cache_resource
def load_models():
    artifacts = ROOT / "artifacts"
    return {
        task: joblib.load(artifacts / f"{task}_pipeline.joblib")
        for task in ("regression", "classification")
    }


def category_options(model):
    options = {}
    for _, transformer, columns in model.named_steps["prep"].transformers_:
        for step in getattr(transformer, "named_steps", {}).values():
            if hasattr(step, "categories_"):
                for column, values in zip(columns, step.categories_):
                    options[column] = sorted(map(str, values))
    return options


def show_table(title, relative_path):
    st.subheader(title)
    st.dataframe(pd.read_csv(ROOT / "outputs" / relative_path))


st.set_page_config(page_title="City Hotel Booking Demand", layout="wide")
st.title("City Hotel Booking Demand")

try:
    models = load_models()
except FileNotFoundError:
    st.error("Run `python -m src.inference.train_final` to create the fitted pipelines.")
    st.stop()

config = load_config()
categories = category_options(models["classification"])
predict_tab, analysis_tab, results_tab, cluster_tab = st.tabs(
    ["Predict a booking", "Dataset analysis", "Model results", "Booking groups"]
)

with predict_tab:
    with st.form("booking"):
        left, right = st.columns(2)
        with left:
            booked = st.date_input("Booking date", date(2017, 6, 1))
            arrival = st.date_input("Arrival date", date(2017, 7, 1))
            weekdays = st.number_input("Weekday nights", min_value=0, value=2)
            weekends = st.number_input("Weekend nights", min_value=0, value=1)
            adults = st.number_input("Adults", min_value=0, value=2)
            children = st.number_input("Children", min_value=0, value=0)
            babies = st.number_input("Babies", min_value=0, value=0)
        with right:
            repeat = st.checkbox("Repeat guest")
            company = st.checkbox("Company booking")
            previous_canceled = st.number_input(
                "Previous cancellations", min_value=0, value=0
            )
            previous_kept = st.number_input(
                "Previous bookings kept", min_value=0, value=0
            )
            category_values = {}
            categorical = config["tasks"]["classification"]["categorical"]
            for field in categorical:
                if field != "ArrivalDateMonth":
                    category_values[field] = st.selectbox(field, categories[field])

        submitted = st.form_submit_button("Predict booking")

    if submitted:
        if booked > arrival:
            st.error("Arrival date must be on or after the booking date.")
        elif adults + children + babies == 0 or weekdays + weekends == 0:
            st.error("Enter at least one guest and one night.")
        else:
            raw = pd.DataFrame([{
                **category_values,
                "LeadTime": (arrival - booked).days,
                "ArrivalDateYear": arrival.year,
                "ArrivalDateMonth": MONTHS[arrival.month - 1],
                "ArrivalDateWeekNumber": arrival.isocalendar().week,
                "ArrivalDateDayOfMonth": arrival.day,
                "StaysInWeekNights": weekdays,
                "StaysInWeekendNights": weekends,
                "Adults": adults,
                "Children": children,
                "Babies": babies,
                "IsRepeatedGuest": int(repeat),
                "PreviousCancellations": previous_canceled,
                "PreviousBookingsNotCanceled": previous_kept,
                "Company": 1 if company else None,
            }])
            prepared = add_features(raw, config)

            regression = models["regression"]
            classifier = models["classification"]
            X_rate = prepared[list(regression.feature_names_in_)]
            X_cancel = prepared[list(classifier.feature_names_in_)]
            adr = regression.predict(X_rate)[0]
            positive_index = list(classifier.classes_).index(1)
            probability = classifier.predict_proba(X_cancel)[0, positive_index]
            canceled = classifier.predict(X_cancel)[0] == 1

            a, b, c = st.columns(3)
            a.metric("Estimated daily rate", f"{adr:,.2f}")
            b.metric("Estimated cancellation probability", f"{probability:.1%}")
            c.metric("Predicted outcome", "Canceled" if canceled else "Kept")
            st.caption(f"Lead time used by the models: {(arrival - booked).days} days.")

with analysis_tab:
    st.image(str(ROOT / "outputs/eda/01_target_and_missing.png"))
    show_table("Dataset columns and missing values", "eda/schema_missing_cardinality.csv")

with results_tab:
    st.info("Selected models: Random Forest for ADR and cancellation, using original preprocessed features.")
    show_table("Dimensionality reduction summary", "dimensionality_summary.csv")
    for task, label in [("regression", "ADR"), ("classification", "Cancellation")]:
        show_table(f"{label} untuned comparison", f"{task}/untuned_comparison.csv")
        show_table(f"{label} tuning results", f"{task}/tuned_results.csv")
        show_table(f"{label} held-out test results", f"{task}/final_test_results.csv")
    show_table("ADR PCA comparison", "regression/pca_comparison.csv")
    show_table("Cancellation PCA and LDA comparison", "classification/pca_lda_comparison.csv")

with cluster_tab:
    st.info("Selected clustering algorithm: K-Means with 2 clusters.")
    show_table("Final clustering metrics", "clustering/milestone2_kmeans_metrics.csv")
    show_table("Clustering algorithm comparison", "clustering/milestone2_comparison.csv")
    show_table("K-Means booking group profiles", "clustering/milestone2_kmeans_profiles.csv")
    st.image(str(ROOT / "outputs/clustering/milestone2_kmeans_pca.png"))
    st.image(str(ROOT / "outputs/clustering/milestone2_ward_dendrogram.png"))
