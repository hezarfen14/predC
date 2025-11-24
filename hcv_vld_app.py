import streamlit as st
import pandas as pd
import joblib
import numpy as np

# =========================
#  Settings
# =========================

FEATURES = ["AGE", "ANTI_HCV", "ALT", "AST", "ALB"]

# 🔴 Put the threshold you selected from external validation (Recall ≥ 0.90)
BEST_THRESHOLD = 0.13   # Example -> replace with your own value if needed

@st.cache_resource
def load_model():
    model = joblib.load("xgb_hcv_best_tuned.pkl")
    return model

model = load_model()

# =========================
#  UI
# =========================

st.title("PredC: Prediction of Hepatitis C Viremia Classifier")

st.write("""
This tool uses age, anti-HCV result, ALT, AST, and albumin values to predict 
**HCV RNA positivity**.
The threshold selected during external validation (based on Recall ≥ 0.90) was 0.13.

- **Scores ≥ threshold = High risk → further evaluation / testing is recommended.**
- **Scores < threshold = Low risk → compatible with routine follow-up in clinical context.**

> ⚠️ This model is a **decision support tool only** and should **not** be used as the sole basis for clinical decisions.
""")

# User inputs
Age = st.number_input("Age (years)", min_value=0, max_value=120, value=40)

Anti_HCV = st.number_input ("ANTI_HCV (IU/mL)", min_value=0.0, max_value=200.0, value=30.0)
ALT = st.number_input("ALT (U/L)", min_value=0.0, max_value=2000.0, value=30.0)
AST = st.number_input("AST (U/L)", min_value=0.0, max_value=2000.0, value=25.0)
Albumin = st.number_input("Albumin (g/dL)", min_value=0.0, max_value=10.0, value=2.0)

if st.button("Calculate Risk"):
    # Convert input to DataFrame
    input_dict = {
        "AGE": [Age],
        "ANTI_HCV": [Anti_HCV],
        "ALT": [ALT],
        "AST": [AST],
        "ALB": [Albumin]
    }
    input_df = pd.DataFrame(input_dict, columns=FEATURES)

    # Predicted probability
    proba = model.predict_proba(input_df)[0, 1]
    risk_percent = proba * 100

    # Above / below threshold
    if proba >= BEST_THRESHOLD:
        st.error(
            f"⚠️ **HIGH RISK:** The model estimates the probability of HCV RNA positivity as "
            f"**{risk_percent:.1f}%**.\n\n"
            f"This value is above the predefined threshold (**{BEST_THRESHOLD:.2f}**). "
            f"Further evaluation and/or confirmatory testing should be considered."
        )
    else:
        st.success(
            f"✅ **LOW RISK:** The model estimates the probability of HCV RNA positivity as "
            f"**{risk_percent:.1f}%**.\n\n"
            f"This value is below the predefined threshold (**{BEST_THRESHOLD:.2f}**). "
            f"This is compatible with routine assessment and follow-up in the clinical context."
        )

    st.caption(
        "Note: This score provides supportive information only. It must be interpreted together with"
        "the patient's clinical status, laboratory findings, and imaging results.")
