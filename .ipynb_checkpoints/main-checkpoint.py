import streamlit as st
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
st.set_page_config(
    page_title="AI Powered Poultry Farm Monitoring System",
    page_icon="🐔",
    layout="wide"
)
env_model = joblib.load("disease_model.pkl")
disease_model = joblib.load("disease_prediction_model.pkl")
st.sidebar.title("🐔 Poultry AI System")

page = st.sidebar.radio(
    "Navigation",
    [
        " Home",
        " Environmental Risk",
        " Disease Prediction",
        " Medicine Guide",
        " Vaccination Guide",
        " Prevention Guide",
        " Dashboard",
        " Model Comparison",
        " Feature Importance",
        " About Project"
    ]
)
if page==" Home":

    st.title(" AI Powered Poultry Farm Monitoring System")

    st.image(
        "https://images.unsplash.com/photo-1548550023-2bdb3c5beed7?w=1200"
    )

    st.markdown("## Problem Statement")

    st.write("""
Disease outbreaks and poor environmental conditions reduce poultry production.

This AI system helps farmers monitor environmental conditions,
predict disease risk and identify poultry diseases early.
""")

    st.markdown("## Objectives")

    st.write("""
✔ Environmental Monitoring

✔ Disease Prediction

✔ Vaccination Guide

✔ Medicine Recommendation

✔ Prevention Tips

✔ Dashboard

✔ Model Comparison
""")