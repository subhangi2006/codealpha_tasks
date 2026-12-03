"""Streamlit interface for the educational UCI Heart Disease classifier."""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
FEATURES_PATH = ROOT / "models" / "feature_names.json"
DEFAULTS_PATH = ROOT / "models" / "feature_defaults.json"

st.set_page_config(page_title="Heart Disease Risk Prediction", page_icon="❤️", layout="centered")
st.title("Heart Disease Prediction")
st.caption("Educational machine-learning demonstration using the UCI Heart Disease dataset.")
st.warning(
    "This tool is not a medical device and does not diagnose disease. Its output is an educational "
    "model estimate only. Do not use it to make healthcare decisions; consult a qualified professional."
)
if not MODEL_PATH.exists() or not FEATURES_PATH.exists() or not DEFAULTS_PATH.exists():
    st.info("The model has not been trained yet. From this project folder, run:")
    st.code("python train.py")
    st.stop()

model = joblib.load(MODEL_PATH)
features = json.loads(FEATURES_PATH.read_text())
defaults = json.loads(DEFAULTS_PATH.read_text())
st.subheader("Enter patient measurements")
st.write("Fields correspond to numeric features in the UCI dataset. Values are pre-filled with dataset medians.")
with st.form("patient_form"):
    values = {}
    cols = st.columns(2)
    for index, feature in enumerate(features):
        with cols[index % 2]:
            values[feature] = st.number_input(
                feature.replace("_", " ").title(),
                value=float(defaults.get(feature, 0)),
                format="%.2f",
                help="Numeric value using the UCI dataset's feature coding."
            )
    submitted = st.form_submit_button("Estimate model output", type="primary")

if submitted:
    sample = pd.DataFrame([[values[name] for name in features]], columns=features)
    prediction = int(model.predict(sample)[0])
    probability = float(model.predict_proba(sample)[0][1])
    st.subheader("Model result")
    st.metric("Estimated probability for the positive class", f"{probability:.1%}")
    if prediction == 1:
        st.error("The model classified this input as positive for the disease class.")
    else:
        st.success("The model classified this input as negative for the disease class.")
    st.caption("This is a statistical model output, not a diagnosis or an assessment of an individual's actual health.")
