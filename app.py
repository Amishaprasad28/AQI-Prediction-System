
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="AQI Prediction System",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .stApp {
        background-color: #f4f8f6;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    .main-title {
        font-size: 2.5rem;
        font-weight: 750;
        color: #176b50;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        color: #52665e;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }

    div[data-testid="stForm"] {
        background-color: white;
        padding: 1.5rem;
        border: 1px solid #dce9e2;
        border-radius: 16px;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        padding: 1.25rem;
        border: 1px solid #dce9e2;
        border-radius: 14px;
    }

    div.stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        background-color: #176b50;
        color: white;
        border-radius: 10px;
        border: none;
        padding: 0.6rem 1rem;
        font-weight: 600;
    }

    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        background-color: #10543e;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# Load the saved model
MODEL_PATH = Path(__file__).parent / "aqi_rf_model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    saved_data = load_model()
    model = saved_data["model"]
    features = saved_data["features"]
except Exception as e:
    st.error(f"Could not load the saved model: {e}")
    st.stop()

# Website heading

st.markdown(
    '<div class="main-title">🌍 Air Quality Index Prediction</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">'
    'Machine Learning Based Air Quality Estimation'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "Enter pollutant readings and date information to estimate AQI. "
    "This model estimates AQI from the supplied inputs; it does not "
    "forecast future air quality."
)


st.info(
    "This model estimates AQI from the readings you provide. "
    "It does not forecast future air quality."
)

# Input form
with st.form("aqi_input_form"):
    st.subheader("Pollutant Readings")

    col1, col2 = st.columns(2)

    with col1:
        pm25 = st.number_input(
            "PM2.5 (µg/m³)", min_value=0.0, value=30.0
        )
        pm10 = st.number_input(
            "PM10 (µg/m³)", min_value=0.0, value=50.0
        )
        no2 = st.number_input(
            "NO₂ (µg/m³)", min_value=0.0, value=20.0
        )
        so2 = st.number_input(
            "SO₂ (µg/m³)", min_value=0.0, value=10.0
        )
        co = st.number_input(
            "CO", min_value=0.0, value=1.0
        )

    with col2:
        o3 = st.number_input(
            "O₃ (µg/m³)", min_value=0.0, value=30.0
        )

        year = st.number_input(
            "Year", min_value=2000, max_value=2100,
            value=2026, step=1
        )
        month = st.number_input(
            "Month", min_value=1, max_value=12,
            value=10, step=1
        )
        day = st.number_input(
            "Day", min_value=1, max_value=31,
            value=24, step=1
        )
        quarter = (int(month) - 1) // 3 + 1

    submitted = st.form_submit_button(
        "Predict AQI", type="primary", use_container_width=True
    )

# Make prediction
if submitted:
    input_values = {
        "PM2.5": pm25,
        "PM10": pm10,
        "NO2": no2,
        "SO2": so2,
        "CO": co,
        "O3": o3,
        "Year": int(year),
        "Month": int(month),
        "Day": int(day),
        "Quarter": quarter
    }

    missing_features = [
        feature for feature in features
        if feature not in input_values
    ]

    if missing_features:
        st.error(
            f"Website inputs are missing model features: "
            f"{missing_features}"
        )
    else:
        input_df = pd.DataFrame(
            [[input_values[f] for f in features]],
            columns=features
        )

        prediction = float(model.predict(input_df)[0])

        st.subheader("Prediction Result")
        st.metric("Predicted AQI", f"{prediction:.2f}")

        if prediction < 0:
            st.warning(
                "The model returned a negative AQI estimate. "
                "Check the input values and model performance."
            )
        elif prediction <= 50:
            st.success("Category: Good")
        elif prediction <= 100:
            st.success("Category: Satisfactory")
        elif prediction <= 200:
            st.info("Category: Moderately Polluted")
        elif prediction <= 300:
            st.warning("Category: Poor")
        elif prediction <= 400:
            st.warning("Category: Very Poor")
        elif prediction <= 500:
            st.error("Category: Severe")
        else:
            st.error("Predicted AQI exceeds 500. "
                     "This is outside the standard Indian AQI scale, "
                     "so a standard CPCB category cannot be assigned reliably.")

st.caption(
    "This is a model estimate, not an official monitoring-station measurement. "
    "AQI categories assume the Indian CPCB scale."
)
st.divider()
st.caption("Academic project — Machine Learning based AQI estimation")
