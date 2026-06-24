"""
Stage 9d — A human-friendly web UI (Streamlit) for the predictors.

You enter RAW vehicle details in a form; the app computes the engineered
features (reusing features.add_features -> single source of truth), then asks
BOTH registered champion models:
  * engine_wear_predictor@champion     -> wear score (regression)
  * maintenance_due_predictor@champion -> service-needed verdict (classification)

Run:
    streamlit run src/app.py
Then open the URL it prints (default http://localhost:8501).
"""

import os
import sys
sys.path.insert(0, os.path.dirname(__file__))  # make config/features importable

import pandas as pd
import streamlit as st
import mlflow
import mlflow.sklearn

import config as C
from features import add_features

mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
FEATURE_COLS = C.NUMERIC_FEATURES + C.CATEGORICAL_FEATURES


@st.cache_resource  # load models ONCE, not on every interaction
def load_models():
    reg = mlflow.sklearn.load_model("models:/engine_wear_predictor@champion")
    clf = mlflow.sklearn.load_model("models:/maintenance_due_predictor@champion")
    return reg, clf


def main():
    st.set_page_config(page_title="Engine Wear & Maintenance", page_icon="🔧")
    st.title("🔧 Engine Wear & Maintenance Predictor")
    st.caption("Enter raw vehicle details — the app engineers features and "
               "queries the MLflow champion models.")

    reg_model, clf_model = load_models()

    # ---------- Input form (RAW values only) ----------
    with st.form("vehicle"):
        c1, c2 = st.columns(2)
        with c1:
            odometer_km = st.number_input("Odometer (km)", 0, 400000, 80000, step=1000)
            fuel_type = st.selectbox("Fuel type", ["Petrol", "Diesel", "CNG", "Electric"])
            maintenance_cycles = st.number_input("Maintenance cycles done", 0, 40, 6)
            vehicle_age_years = st.number_input("Vehicle age (years)", 0.0, 25.0, 5.0, step=0.5)
        with c2:
            engine_capacity_cc = st.selectbox("Engine capacity (cc)",
                                              [1000, 1200, 1500, 1800, 2000, 2500], index=2)
            driving_condition = st.selectbox("Driving condition", ["City", "Highway", "Mixed"])
            km_since_last_service = st.number_input("Km since last service", 0, 30000, 6000, step=500)
        submitted = st.form_submit_button("Predict")

    if not submitted:
        st.info("Fill in the details and click **Predict**.")
        return

    # ---------- Build a 1-row raw frame, then engineer features ----------
    raw = pd.DataFrame([{
        "odometer_km": odometer_km,
        "fuel_type": fuel_type,
        "maintenance_cycles": maintenance_cycles,
        "vehicle_age_years": vehicle_age_years,
        "engine_capacity_cc": engine_capacity_cc,
        "driving_condition": driving_condition,
        "km_since_last_service": km_since_last_service,
    }])
    eng = add_features(raw)          # adds km_per_year, services_per_10k_km, ...
    X = eng[FEATURE_COLS]            # exactly the columns the models expect

    # ---------- Predict ----------
    wear = float(reg_model.predict(X)[0])
    due = int(clf_model.predict(X)[0])
    proba = None
    if hasattr(clf_model, "predict_proba"):
        proba = float(clf_model.predict_proba(X)[0][1])

    # ---------- Display ----------
    st.subheader("Results")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Predicted engine wear", f"{wear:.1f} / 100")
        st.progress(min(max(wear / 100, 0.0), 1.0))
    with col2:
        if due == 1:
            st.error("🛠️ Maintenance DUE soon")
        else:
            st.success("✅ No maintenance needed yet")
        if proba is not None:
            st.metric("P(maintenance due)", f"{proba:.0%}")

    with st.expander("What the model received (engineered features)"):
        st.dataframe(X.T.rename(columns={X.index[0]: "value"}))


if __name__ == "__main__":
    main()
