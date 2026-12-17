
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# --------------------------------------------------
# Page configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="⚙️",
    layout="centered"
)

# --------------------------------------------------
# Load trained model and scaler
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "Models" / "best_model.pkl"
SCALER_PATH = BASE_DIR / "Models" / "scaler.pkl"
PARAMS_PATH = BASE_DIR / "Models" / "best_model_parameters.json"

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    return model, scaler

model, scaler = load_artifacts()

import json

with open(PARAMS_PATH, "r") as file:
    model_info = json.load(file)

THRESHOLD = model_info["classification_threshold"]

# --------------------------------------------------
# Application title
# --------------------------------------------------
st.title("⚙️ Predictive Maintenance System")
st.subheader("Automobile Engine Condition Prediction")

st.write(
    "Enter the engine sensor readings to predict "
    "whether the engine is operating normally or is faulty."
)

st.info(
    "Prediction is based on an XGBoost model "
    "trained using historical engine sensor data."
)

# --------------------------------------------------
# Input fields
# --------------------------------------------------
st.header("Engine Sensor Readings")

col1, col2 = st.columns(2)

with col1:
    engine_rpm = st.number_input(
        "Engine rpm",
        min_value=0.0,
        value=1500.0,
        step=10.0
    )

    lub_oil_pressure = st.number_input(
        "Lub oil pressure",
        min_value=0.0,
        value=4.0,
        step=0.1
    )

    fuel_pressure = st.number_input(
        "Fuel pressure",
        min_value=0.0,
        value=6.0,
        step=0.1
    )

with col2:
    coolant_pressure = st.number_input(
        "Coolant pressure",
        min_value=0.0,
        value=2.0,
        step=0.1
    )

    lub_oil_temp = st.number_input(
        "Lub oil temp",
        min_value=0.0,
        value=80.0,
        step=0.1
    )

    coolant_temp = st.number_input(
        "Coolant temp",
        min_value=0.0,
        value=85.0,
        step=0.1
    )

# --------------------------------------------------
# Prediction
# --------------------------------------------------
if st.button("Predict Engine Condition", type="primary"):

    input_data = pd.DataFrame(
        [[
            engine_rpm,
            lub_oil_pressure,
            fuel_pressure,
            coolant_pressure,
            lub_oil_temp,
            coolant_temp
        ]],
        columns=[
            "Engine rpm",
            "Lub oil pressure",
            "Fuel pressure",
            "Coolant pressure",
            "lub oil temp",
            "Coolant temp"
        ]
    )

    st.subheader("Submitted Sensor Data")
    st.dataframe(input_data, use_container_width=True)

    # Apply the training scaler
    scaled_data = scaler.transform(input_data)

    # Calculate class-1 probability
    probabilities = model.predict_proba(scaled_data)[:, 1]

    # Apply selected threshold
    prediction = int(probabilities[0] >= THRESHOLD)

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Engine Condition: FAULTY")
    else:
        st.success("✅ Engine Condition: NORMAL")

    st.metric(
        "Fault Probability",
        f"{probabilities[0] * 100:.2f}%"
    )

    st.caption(
        f"Classification threshold: {THRESHOLD}"
    )

    st.caption(
        "Class 0 = Normal | Class 1 = Faulty"
    )
