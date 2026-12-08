"""A small interface for the insulin dose model.

Run it from the repo root:

    streamlit run gui/app.py

It loads models/best_model.joblib, the Pipeline saved by the comparison
notebook (imputer, scaler and the winning regressor in one object).
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
CANDIDATES = [HERE / "best_model.joblib", HERE.parent / "models" / "best_model.joblib"]

FEATURES = [
    "glucose", "glucose_prev", "glucose_prev_15min", "glucose_change",
    "Basal", "basal_known", "hour", "day_of_week", "CarbSize",
    "DeviceMode_0", "DeviceMode_Unknown", "DeviceMode_exercise", "DeviceMode_sleep",
]

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


@st.cache_resource
def load_model():
    for path in CANDIDATES:
        if path.exists():
            meta = {}
            meta_path = path.with_name("best_model.json")
            if meta_path.exists():
                meta = json.loads(meta_path.read_text())
            return joblib.load(path), meta
    return None, {}


st.set_page_config(page_title="Insulin dose estimate", layout="centered")
st.title("Insulin dose estimate")
st.caption("Course project. This is a regression model trained on 20 patients, not a medical tool.")

model, meta = load_model()
if model is None:
    st.error("models/best_model.joblib is missing. Run notebooks/comparison.ipynb first.")
    st.stop()

if meta.get("model"):
    st.write(f"Model in use: **{meta['model']}**")

left, right = st.columns(2)

with left:
    glucose = st.number_input("Glucose now (mg/dL)", min_value=40, max_value=500, value=140, step=1)
    glucose_prev = st.number_input("Previous glucose, 5 min ago (mg/dL)", min_value=40, max_value=500, value=145, step=1)
    glucose_prev_15min = st.number_input("Glucose 15 min ago (mg/dL)", min_value=40, max_value=500, value=150, step=1)
    carb = st.number_input("Carbs for this meal (g)", min_value=0, max_value=300, value=45, step=1)

with right:
    basal_known = st.checkbox("The pump reported a basal rate", value=True)
    basal = st.number_input("Basal rate (units/hour)", min_value=0.0, max_value=10.0,
                            value=0.8, step=0.05, disabled=not basal_known)
    hour = st.selectbox("Hour of the day", list(range(24)), index=12)
    day = st.selectbox("Day of the week", DAYS, index=0)
    mode = st.selectbox("Pump mode", ["none", "unknown", "exercise", "sleep"])

glucose_change = glucose - glucose_prev
st.write(f"Glucose change: **{glucose_change:+.1f} mg/dL** over the last 5 minutes")

row = {
    "glucose": glucose,
    "glucose_prev": glucose_prev,
    "glucose_prev_15min": glucose_prev_15min,
    "glucose_change": glucose_change,
    "Basal": basal if basal_known else np.nan,
    "basal_known": int(basal_known),
    "hour": hour,
    "day_of_week": DAYS.index(day),
    "CarbSize": carb,
    "DeviceMode_0": int(mode == "none"),
    "DeviceMode_Unknown": int(mode == "unknown"),
    "DeviceMode_exercise": int(mode == "exercise"),
    "DeviceMode_sleep": int(mode == "sleep"),
}

if st.button("Estimate the dose", type="primary"):
    X = pd.DataFrame([row])[FEATURES]
    dose = float(model.predict(X)[0])
    st.metric("Estimated dose", f"{dose:.1f} units")
    with st.expander("The values that went into the model"):
        st.dataframe(X.T.rename(columns={0: "value"}))

st.divider()
st.caption("The model was trained on 20 patients from the AZT1D dataset and tested on 5 it never saw. "
           "Do not use it to decide a real dose.")
