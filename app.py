import streamlit as st
import joblib
import pandas as pd

# Page Config
st.set_page_config(
    page_title="Poultry Farm Monitoring System",
    page_icon="🐔",
    layout="wide"
)

# Load Model
model = joblib.load("disease_model.pkl")

# Title
st.title("🐔 Poultry Farm Monitoring System")
st.markdown("### AI-Based Disease Risk Prediction Using Random Forest")

# Sidebar
st.sidebar.header("Enter Farm Parameters")

temp = st.sidebar.number_input(
    "Temperature (°C)",
    min_value=0.0,
    max_value=50.0,
    value=28.0
)

humidity = st.sidebar.number_input(
    "Humidity (%)",
    min_value=0.0,
    max_value=100.0,
    value=60.0
)

co2 = st.sidebar.number_input(
    "CO2 (ppm)",
    min_value=0.0,
    max_value=5000.0,
    value=500.0
)

ammonia = st.sidebar.number_input(
    "Ammonia (ppm)",
    min_value=0.0,
    max_value=100.0,
    value=10.0
)

light = st.sidebar.number_input(
    "Light Intensity (lux)",
    min_value=0.0,
    max_value=2000.0,
    value=300.0
)

vent = st.sidebar.number_input(
    "Ventilation Rate (%)",
    min_value=0.0,
    max_value=200.0,
    value=80.0
)

# Display Inputs
st.subheader("Current Farm Conditions")

data = pd.DataFrame({
    "Temperature (°C)": [temp],
    "Humidity (%)": [humidity],
    "CO2 (ppm)": [co2],
    "Ammonia (ppm)": [ammonia],
    "Light (lux)": [light],
    "Ventilation (%)": [vent]
})

st.dataframe(data)

# Predict Button
if st.button("Predict Disease Risk"):

    # ML Prediction
    model_input = [[
        temp,
        humidity,
        co2,
        ammonia,
        light,
        vent
    ]]

    ml_prediction = model.predict(model_input)[0]

    # Rule-Based Poultry Health Logic
    if (
        temp > 35 or
        humidity > 80 or
        co2 > 1500 or
        ammonia > 25 or
        vent < 40 or
        light < 200 or
        light > 500
    ):
        risk = "HIGH"

    elif (
        temp > 30 or
        humidity > 70 or
        co2 > 800 or
        ammonia > 15 or
        vent < 60
    ):
        risk = "MEDIUM"

    else:
        risk = "LOW"

    st.divider()

    st.subheader("Prediction Result")

    if risk == "LOW":
        st.success("🟢 LOW RISK")
        st.write("Farm conditions are healthy.")
        st.write("Birds are likely to remain productive and disease-free.")

    elif risk == "MEDIUM":
        st.warning("🟡 MEDIUM RISK")
        st.write("Some environmental parameters are outside the ideal range.")
        st.write("Monitor birds closely and improve farm conditions.")

    else:
        st.error("🔴 HIGH RISK")
        st.write("Dangerous environmental conditions detected.")
        st.write("Immediate action is recommended.")

    st.write("---")

    st.subheader("ML Model Prediction")
    st.info(f"Random Forest Prediction: {ml_prediction}")

    st.subheader("Recommended Healthy Ranges")

    healthy_df = pd.DataFrame({
        "Parameter": [
            "Temperature",
            "Humidity",
            "CO2",
            "Ammonia",
            "Light Intensity",
            "Ventilation"
        ],
        "Healthy Range": [
            "24°C - 30°C",
            "50% - 70%",
            "300 - 800 ppm",
            "0 - 15 ppm",
            "200 - 500 lux",
            "60% - 100%"
        ]
    })

    st.table(healthy_df)

st.sidebar.markdown("---")
st.sidebar.info("Developed using Python, Streamlit and Random Forest")