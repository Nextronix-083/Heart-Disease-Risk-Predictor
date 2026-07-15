import os
import pickle
import numpy as np
import pandas as pd
import streamlit as str

# -------------------------------------------------------------
# 1. Page Configuration & Styling
# -------------------------------------------------------------
str.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="centered",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern UI styling
str.markdown(
    """
    <style>
    .main-title { font-size: 2.2rem; color: #E74C3C; font-weight: bold; text-align: center; margin-bottom: 20px; }
    .subtitle { font-size: 1.1rem; color: #555555; text-align: center; margin-bottom: 30px; }
    .prediction-card { padding: 20px; border-radius: 10px; background-color: #F8F9F9; box-shadow: 2px 2px 10px rgba(0,0,0,0.05); margin-top: 20px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------------------------------------------------
# 2. Helper Functions (Loading Model & Scaler)
# -------------------------------------------------------------
def load_assets():
    """Loads the trained machine learning model and scaler from the directory."""
    model_path = "heart_model.pkl"
    scaler_path = "scaler.pkl"

    # Strict check: If files physically aren't there, raise an exception immediately
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError("Artifact files are missing from the current workspace path.")

    with open(model_path, "rb") as model_file:
        loaded_model = pickle.load(model_file)
        
    with open(scaler_path, "rb") as scaler_file:
        loaded_scaler = pickle.load(scaler_file)

    return loaded_model, loaded_scaler

# -------------------------------------------------------------
# 3. Sidebar Inputs (Matching features: age, sex, cp, trestbps, chol, etc.)
# -------------------------------------------------------------
str.sidebar.header("📋 Patient Clinical Metrics")
str.sidebar.write("Adjust the inputs below to evaluate risk profile:")

age = str.sidebar.slider("Age (years)", min_value=1, max_value=120, value=50)
sex = str.sidebar.selectbox("Sex", options=[("Male", 1), ("Female", 0)], format_func=lambda x: x[0])[1]
cp = str.sidebar.selectbox(
    "Chest Pain Type (cp)",
    options=[
        ("Typical Angina", 0),
        ("Atypical Angina", 1),
        ("Non-anginal Pain", 2),
        ("Asymptomatic", 3),
    ],
    format_func=lambda x: x[0],
)[1]

trestbps = str.sidebar.slider("Resting Blood Pressure (mm Hg)", min_value=80, max_value=200, value=120)
chol = str.sidebar.slider("Serum Cholestoral (mg/dl)", min_value=100, max_value=600, value=200)
fbs = str.sidebar.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[("False", 0), ("True", 1)], format_func=lambda x: x[0])[1]

restecg = str.sidebar.selectbox(
    "Resting Electrocardiographic Results",
    options=[("Normal", 0), ("ST-T Wave Abnormality", 1), ("Left Ventricular Hypertrophy", 2)],
    format_func=lambda x: x[0],
)[1]

thalach = str.sidebar.slider("Maximum Heart Rate Achieved", min_value=60, max_value=220, value=150)
exang = str.sidebar.selectbox("Exercise Induced Angina", options=[("No", 0), ("Yes", 1)], format_func=lambda x: x[0])[1]
oldpeak = str.sidebar.slider("ST Depression Induced by Exercise", min_value=0.0, max_value=6.0, value=0.0, step=0.1)
slope = str.sidebar.selectbox("Slope of Peak Exercise ST Segment", options=[("Upsloping", 0), ("Flat", 1), ("Downsloping", 2)], format_func=lambda x: x[0])[1]
ca = str.sidebar.slider("Number of Major Vessels Colored by Flourosopy (0-4)", min_value=0, max_value=4, value=0)
thal = str.sidebar.selectbox(
    "Thalassemia (thal)",
    options=[("Normal", 1), ("Fixed Defect", 2), ("Reversable Defect", 3)],
    format_func=lambda x: x[0],
)[1]

# -------------------------------------------------------------
# 4. Main Interface
# -------------------------------------------------------------
str.markdown("<div class='main-title'>❤️ Heart Disease Health Analytics Application</div>", unsafe_allow_html=True)
str.markdown("<div class='subtitle'>A machine learning application powered by Random Forest Classification to predict cardiac risk factors.</div>", unsafe_allow_html=True)

# Application Information Card
str.info(
    "**Information:** Provide the patient clinical attributes inside the left side control panel. Click the **Analyze & Predict Risk** button below to generate a diagnosis status vector."
)

# Main prediction interface trigger button
if str.button("📊 Analyze & Predict Risk", type="primary"):
    try:
        # Load assets on click validation loop
        model, scaler = load_assets()
        
        # Build the exact feature structure map using a Dataframe to prevent feature name mismatch warnings
        feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
        input_data = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]], columns=feature_names)

        # Scale features using your pipeline parameters
        scaled_features = scaler.transform(input_data)

        # Execute classification matrix
        prediction = int(model.predict(scaled_features)[0])
        prediction_proba = model.predict_proba(scaled_features)[0]

        # Output UI Presentation Card
        str.markdown("<div class='prediction-card'>", unsafe_allow_html=True)
        str.subheader("🔍 Analysis Results")

        confidence = prediction_proba[prediction] * 100

        if prediction == 1:
            str.error(f"🚨 **High Risk Warning:** The model indicates a presence of heart disease metrics with **{confidence:.2f}%** confidence.")
        else:
            str.success(f"✅ **Low Risk Confirmed:** The metrics strongly skew toward normal parameters with **{confidence:.2f}%** confidence.")

        str.write("---")
        str.write("**Confidence Vector Distribution:**")
        str.write(f"- Probabilistic calculation of Normal (Class 0): `{prediction_proba[0]*100:.2f}%`")
        str.write(f"- Probabilistic calculation of Heart Disease (Class 1): `{prediction_proba[1]*100:.2f}%`")
        str.markdown("</div>", unsafe_allow_html=True)
        
    except FileNotFoundError:
        str.error("⚠️ **Artifact Error:** Could not find `heart_model.pkl` or `scaler.pkl`. Verify their placement in the main repository branch root directory.")
    except Exception as e:
        str.error(f"⚠️ **Runtime Uncaught Execution Error:** {str(e)}")