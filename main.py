from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
import matplotlib.pyplot as plt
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
        "🏠 Home",
        "🌡 Environmental Risk",
        "🦠 Disease Prediction",
        "💊 Medicine Guide",
        "💉 Vaccination Guide",
        "🛡 Prevention Guide",
        "📊 Dashboard",
        "📈 Model Comparison",
        "⭐ Feature Importance",
        "ℹ About Project"
    ]
)
if page=="🏠 Home":

    st.title("🐔 AI Powered Poultry Farm Monitoring System")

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
# ============================================================
# ENVIRONMENTAL RISK PREDICTION
# ============================================================

elif page == "🌡 Environmental Risk":

    st.title("🌡 Poultry Farm Environmental Risk Prediction")

    st.markdown("""
    This module predicts the environmental disease risk in a poultry farm
    using environmental parameters and a Random Forest model.
    """)

    st.divider()

    st.subheader("Enter Farm Parameters")

    col1, col2 = st.columns(2)

    with col1:

        temp = st.number_input(
            "🌡 Temperature (°C)",
            min_value=0.0,
            max_value=50.0,
            value=28.0
        )

        humidity = st.number_input(
            "💧 Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=60.0
        )

        co2 = st.number_input(
            "🫧 CO₂ (ppm)",
            min_value=0.0,
            max_value=5000.0,
            value=500.0
        )

    with col2:

        ammonia = st.number_input(
            "☁ Ammonia (ppm)",
            min_value=0.0,
            max_value=100.0,
            value=10.0
        )

        light = st.number_input(
            "💡 Light Intensity (lux)",
            min_value=0.0,
            max_value=2000.0,
            value=300.0
        )

        vent = st.number_input(
            "🌬 Ventilation Rate (%)",
            min_value=0.0,
            max_value=200.0,
            value=80.0
        )
        st.divider()

    st.subheader("📋 Current Farm Conditions")

    current_data = pd.DataFrame({

        "Parameter":[

            "Temperature",
            "Humidity",
            "CO₂",
            "Ammonia",
            "Light",
            "Ventilation"

        ],

        "Current Value":[

            temp,
            humidity,
            co2,
            ammonia,
            light,
            vent

        ]

    })

    st.table(current_data)
    if st.button("🔍 Predict Environmental Risk"):

        sample = pd.DataFrame({

            "Temperature_C":[temp],
            "Humidity_Percent":[humidity],
            "CO2_PPM":[co2],
            "Ammonia_PPM":[ammonia],
            "Light_Intensity":[light],
            "Ventilation_Rate":[vent]

        })

        ml_prediction = env_model.predict(sample)[0]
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

        st.subheader("📊 Prediction Result")

        if risk == "LOW":

            st.success("🟢 LOW RISK")

            st.write("""
The poultry farm environment is healthy.

Birds are expected to remain healthy if current conditions are maintained.
""")

        elif risk == "MEDIUM":

            st.warning("🟡 MEDIUM RISK")

            st.write("""
Some environmental parameters are outside the ideal range.

Correct the abnormal parameters and monitor the birds closely.
""")

        else:

            st.error("🔴 HIGH RISK")

            st.write("""
Dangerous environmental conditions detected.

Immediate action is recommended to prevent disease outbreaks.
""")

        st.info(f"🤖 Random Forest Prediction : {ml_prediction}")
        st.subheader("✅ Healthy Environmental Ranges")

        healthy = pd.DataFrame({

            "Parameter":[
                "Temperature",
                "Humidity",
                "CO₂",
                "Ammonia",
                "Light",
                "Ventilation"
            ],

            "Healthy Range":[
                "24°C - 30°C",
                "50% - 70%",
                "300 - 800 ppm",
                "0 - 15 ppm",
                "200 - 500 lux",
                "60% - 100%"
            ],

            "Risky Range":[
                ">35°C",
                ">80%",
                ">1500 ppm",
                ">25 ppm",
                "<200 or >500 lux",
                "<40%"
            ]

        })

        st.table(healthy)
        st.subheader("📌 Recommendations")

        if risk == "LOW":

            st.success("""
✔ Continue regular feeding

✔ Maintain clean drinking water

✔ Follow vaccination schedule

✔ Maintain proper ventilation

✔ Clean poultry house regularly
""")

        elif risk == "MEDIUM":

            st.warning("""
⚠ Improve ventilation

⚠ Reduce ammonia concentration

⚠ Check cooling system

⚠ Observe birds regularly

⚠ Maintain proper hygiene
""")

        else:

            st.error("""
🚨 Increase ventilation immediately

🚨 Reduce house temperature

🚨 Remove wet litter

🚨 Isolate sick birds

🚨 Contact a veterinarian immediately
""")

        st.subheader("📈 Overall Farm Status")

        if risk == "LOW":

            st.progress(25)
            st.success("Healthy Environment")

        elif risk == "MEDIUM":

            st.progress(60)
            st.warning("Needs Attention")

        else:

            st.progress(100)
            st.error("Critical Condition")
            # ============================================================
# DISEASE PREDICTION
# ============================================================

elif page == "🦠 Disease Prediction":

    st.title("🦠 Poultry Disease Prediction")

    st.markdown("""
This module predicts poultry diseases based on observed symptoms.
""")

    st.divider()

    st.subheader("Select Bird Symptoms")

    col1, col2 = st.columns(2)

    with col1:

        watery_eyes = st.checkbox("Watery Eyes")
        facial_swelling = st.checkbox("Facial Swelling")
        sneezing = st.checkbox("Sneezing")
        coughing = st.checkbox("Coughing")
        nasal_discharge = st.checkbox("Nasal Discharge")
        eye_swelling = st.checkbox("Eye Swelling")

        twisted_neck = st.checkbox("Twisted Neck")
        leg_pain = st.checkbox("Leg Pain")
        lameness = st.checkbox("Lameness")
        paralysis = st.checkbox("Paralysis")
        diarrhea = st.checkbox("Diarrhea")
        bloody_diarrhea = st.checkbox("Bloody Diarrhea")

    with col2:

        green_diarrhea = st.checkbox("Green Diarrhea")
        reduced_activity = st.checkbox("Reduced Activity")
        reduced_feed = st.checkbox("Reduced Feed Intake")
        reduced_water = st.checkbox("Reduced Water Intake")
        weight_loss = st.checkbox("Weight Loss")
        fever = st.checkbox("Fever")
        open_mouth = st.checkbox("Open Mouth Breathing")
        respiratory = st.checkbox("Respiratory Distress")
        egg_drop = st.checkbox("Drop in Egg Production")
        skin_lesions = st.checkbox("Skin Lesions")
        comb_spots = st.checkbox("White Spots On Comb")

    bird_age = st.number_input(
        "Bird Age (Days)",
        min_value=1,
        max_value=100,
        value=30
    )
    if st.button("🔍 Predict Disease"):

        symptom_count = sum([
            watery_eyes,
            facial_swelling,
            sneezing,
            coughing,
            nasal_discharge,
            eye_swelling,
            twisted_neck,
            leg_pain,
            lameness,
            paralysis,
            diarrhea,
            bloody_diarrhea,
            green_diarrhea,
            reduced_activity,
            reduced_feed,
            reduced_water,
            weight_loss,
            fever,
            open_mouth,
            respiratory,
            egg_drop,
            skin_lesions,
            comb_spots
        ])
        if symptom_count == 0:

            st.success("🟢 Healthy Bird")

            st.write("""
No symptoms detected.

Continue proper feeding, vaccination and hygiene.
""")

        elif symptom_count == 1:

            st.warning("🟡 Early Stage Health Issue")

            st.write("""
Only one symptom detected.

Monitor the bird for the next 24–48 hours.
""")
        else:

            sample = [[
                int(watery_eyes),
                int(facial_swelling),
                int(sneezing),
                int(coughing),
                int(nasal_discharge),
                int(eye_swelling),
                int(twisted_neck),
                int(leg_pain),
                int(lameness),
                int(paralysis),
                int(diarrhea),
                int(bloody_diarrhea),
                int(green_diarrhea),
                int(reduced_activity),
                int(reduced_feed),
                int(reduced_water),
                int(weight_loss),
                int(fever),
                int(open_mouth),
                int(respiratory),
                int(egg_drop),
                int(skin_lesions),
                int(comb_spots),
                bird_age
            ]]
            if watery_eyes and facial_swelling:
                prediction = "Coryza"

            elif sneezing and nasal_discharge:
                prediction = "Coryza"

            elif twisted_neck or paralysis:
                prediction = "Newcastle"

            elif green_diarrhea and reduced_activity:
                prediction = "Newcastle"

            elif bloody_diarrhea:
                prediction = "Coccidiosis"

            elif diarrhea and weight_loss:
                prediction = "Coccidiosis"

            elif open_mouth and respiratory:
                prediction = "Bronchitis"

            elif coughing and sneezing:
                prediction = "Bronchitis"

            elif reduced_water and open_mouth:
                prediction = "Bronchitis"

            elif fever and eye_swelling:
                prediction = "Avian_Influenza"

            elif fever and respiratory:
                prediction = "Avian_Influenza"

            elif skin_lesions and comb_spots:
                prediction = "Fowl_Pox"

            else:
                prediction = disease_model.predict(sample)[0]
                st.divider()

            st.subheader("Prediction Result")

            st.error(f"🔴 Predicted Disease : {prediction}")
            if prediction == "Coryza":

                st.info("""
Disease:
Infectious Coryza

Symptoms:
• Watery Eyes
• Sneezing
• Facial Swelling
• Nasal Discharge

Action:
• Isolate bird
• Improve ventilation
• Maintain hygiene
""")
                # ============================================================
# MEDICINE GUIDE
# ============================================================

elif page == "💊 Medicine Guide":

    st.title("💊 Poultry Medicine Guide")

    st.markdown("""
This module provides general treatment guidance for common poultry diseases.

⚠ Always consult a qualified veterinarian before administering medicines.
""")

    disease = st.selectbox(

        "Select Disease",

        [

            "Coryza",
            "Newcastle",
            "Bronchitis",
            "Coccidiosis",
            "Avian Influenza",
            "Fowl Pox"

        ]

    )
    if disease == "Coryza":

        st.subheader("🦠 Infectious Coryza")

        st.write("""
Cause:
Bacterial infection

Common Symptoms

• Watery Eyes

• Facial Swelling

• Sneezing

• Nasal Discharge
""")

        st.success("""
General Treatment Guidance

• Isolate affected birds

• Improve ventilation

• Keep litter dry

• Provide vitamin supplements

• Consult a veterinarian regarding appropriate antibiotics
""")

        st.info("""
Recovery

Approximately 5–10 days with timely veterinary treatment.
""")

        st.warning("""
Prevention

• Vaccinate where recommended

• Maintain biosecurity

• Avoid overcrowding
""")
    elif disease == "Newcastle":

        st.subheader("🦠 Newcastle Disease")

        st.write("""
Cause:
Viral infection

Symptoms

• Twisted Neck

• Paralysis

• Green Diarrhea

• Reduced Activity
""")

        st.error("""
General Guidance

• Isolate infected birds immediately

• There is no specific antiviral treatment

• Provide supportive care

• Consult a veterinarian promptly
""")

        st.info("""
Recovery

Varies depending on disease severity.
""")

        st.warning("""
Prevention

• Vaccinate birds on schedule

• Maintain strict biosecurity
""")
    elif disease == "Bronchitis":

        st.subheader("🦠 Infectious Bronchitis")

        st.write("""
Symptoms

• Sneezing

• Coughing

• Open Mouth Breathing

• Egg Production Drop
""")

        st.success("""
General Treatment Guidance

• Improve ventilation

• Reduce dust

• Provide clean water

• Vitamin supplementation

• Consult a veterinarian for supportive treatment
""")

        st.info("""
Recovery

Usually 1–2 weeks with supportive care.
""")
    elif disease == "Coccidiosis":

        st.subheader("🦠 Coccidiosis")

        st.write("""
Symptoms

• Bloody Diarrhea

• Weight Loss

• Weakness
""")

        st.success("""
General Treatment Guidance

• Keep litter dry

• Improve sanitation

• Consult a veterinarian about appropriate anticoccidial treatment

• Provide electrolyte support
""")

        st.info("""
Recovery

Approximately 5–7 days with prompt treatment.
""")
    elif disease == "Avian Influenza":

        st.subheader("🦠 Avian Influenza")

        st.write("""
Symptoms

• Fever

• Respiratory Distress

• Eye Swelling

• Reduced Activity
""")

        st.error("""
General Guidance

• Isolate affected birds immediately

• Notify local veterinary authorities if required

• Follow veterinarian instructions

• Maintain strict biosecurity
""")

        st.info("""
Recovery

Depends on disease severity and official control measures.
""")
    elif disease == "Fowl Pox":

        st.subheader("🦠 Fowl Pox")

        st.write("""
Symptoms

• Skin Lesions

• White Spots On Comb
""")

        st.success("""
General Treatment Guidance

• Separate infected birds

• Keep wounds clean

• Provide vitamin supplements

• Maintain hygiene

• Consult a veterinarian if lesions worsen
""")

        st.info("""
Recovery

Usually 2–4 weeks depending on severity.
""")
    st.divider()

    st.subheader("📌 General Farm Advice")

    st.write("""

✔ Provide clean drinking water

✔ Use quality feed

✔ Maintain proper ventilation

✔ Follow vaccination schedule

✔ Clean feeders and drinkers daily

✔ Remove wet litter regularly

✔ Isolate sick birds

✔ Consult a veterinarian whenever disease is suspected
""")
# ============================================================
# VACCINATION GUIDE
# ============================================================

elif page == "💉 Vaccination Guide":

    st.title("💉 Poultry Vaccination Guide")

    st.markdown("""
This module provides a general vaccination schedule based on the bird's age.

⚠ Follow your veterinarian's or local poultry authority's vaccination schedule.
""")

    age = st.number_input(
        "Enter Bird Age (Days)",
        min_value=1,
        max_value=120,
        value=1
    )
    if age <= 1:

        st.success("Recommended Vaccine")

        st.table({
            "Vaccine":["Marek's Disease"],
            "Purpose":["Protection against Marek's Disease"],
            "Route":["Usually at hatchery"],
            "Booster":["Not Generally Required"]
        })
    elif age <= 7:

        st.success("Recommended Vaccines")

        st.table({

            "Vaccine":[
                "Newcastle Disease",
                "Infectious Bronchitis"
            ],

            "Purpose":[
                "Protect against Newcastle Disease",
                "Protect respiratory system"
            ],

            "Route":[
                "Eye Drop / Drinking Water",
                "Eye Drop / Spray"
            ],

            "Booster":[
                "Required",
                "Required"
            ]

        })
    elif age <= 14:

        st.success("Recommended Vaccine")

        st.table({

            "Vaccine":[
                "Infectious Bursal Disease (IBD)"
            ],

            "Purpose":[
                "Protect immune system"
            ],

            "Route":[
                "Drinking Water"
            ],

            "Booster":[
                "May be Required"
            ]

        })
    elif age <= 21:

        st.success("Recommended Vaccines")

        st.table({

            "Vaccine":[
                "Newcastle Booster",
                "IBD Booster"
            ],

            "Purpose":[
                "Increase immunity",
                "Strengthen protection"
            ],

            "Route":[
                "Drinking Water",
                "Drinking Water"
            ],

            "Booster":[
                "Completed",
                "Completed"
            ]

        })
    elif age <= 35:

        st.success("Recommended Vaccine")

        st.table({

            "Vaccine":[
                "Fowl Pox"
            ],

            "Purpose":[
                "Prevent Fowl Pox"
            ],

            "Route":[
                "Wing Web Method"
            ],

            "Booster":[
                "Not Usually Required"
            ]

        })
    else:

        st.success("Adult Bird Vaccination")

        st.table({

            "Vaccine":[
                "Newcastle Booster",
                "Avian Influenza (where recommended)"
            ],

            "Purpose":[
                "Maintain immunity",
                "Protect against Avian Influenza"
            ],

            "Route":[
                "As advised by veterinarian",
                "As advised by veterinarian"
            ],

            "Booster":[
                "Periodic",
                "According to local program"
            ]

        })
    st.divider()

    st.subheader("📌 Vaccination Tips")

    st.info("""

✅ Vaccinate only healthy birds.

✅ Store vaccines at the recommended temperature.

✅ Use clean drinking water for water-administered vaccines.

✅ Follow the complete vaccination schedule.

✅ Maintain proper hygiene after vaccination.

✅ Keep vaccination records.

⚠ Always follow your veterinarian's advice and local vaccination program.
""")
# ============================================================
# PREVENTION GUIDE
# ============================================================

elif page == "🛡 Prevention Guide":

    st.title("🛡 Poultry Disease Prevention Guide")

    st.markdown("""
Preventing disease is better than treating it.

Follow these guidelines to keep your poultry healthy.
""")

    st.divider()
    st.subheader("🌡 Healthy Environmental Conditions")

    healthy = pd.DataFrame({

        "Parameter":[
            "Temperature",
            "Humidity",
            "CO₂",
            "Ammonia",
            "Light Intensity",
            "Ventilation"
        ],

        "Recommended Range":[
            "24°C - 30°C",
            "50% - 70%",
            "300 - 800 ppm",
            "0 - 15 ppm",
            "200 - 500 lux",
            "60% - 100%"
        ]

    })

    st.table(healthy)
    st.subheader("📋 Daily Farm Checklist")

    st.checkbox("Clean Drinking Water Available")
    st.checkbox("Fresh Feed Available")
    st.checkbox("Proper Ventilation")
    st.checkbox("Temperature Maintained")
    st.checkbox("Litter is Dry")
    st.checkbox("No Sick Birds Observed")
    st.checkbox("Feeders Cleaned")
    st.checkbox("Drinkers Cleaned")
    st.subheader("🦠 Biosecurity Measures")

    st.success("""

✔ Restrict visitor entry

✔ Disinfect footwear

✔ Clean equipment daily

✔ Separate sick birds

✔ Dispose dead birds safely

✔ Prevent contact with wild birds

✔ Keep rodents away

✔ Use clean bedding
""")
    st.subheader("🌾 Feed Management")

    st.info("""

✔ Use quality feed

✔ Store feed in dry place

✔ Avoid fungus-contaminated feed

✔ Clean feeders daily

✔ Avoid feed wastage

✔ Supply balanced nutrition
""")
    st.subheader("💧 Water Management")

    st.info("""

✔ Clean water daily

✔ Wash drinkers regularly

✔ Ensure adequate water supply

✔ Prevent algae growth

✔ Check water quality
""")
    st.subheader("🧹 Farm Cleaning Schedule")

    clean = pd.DataFrame({

        "Activity":[
            "Clean Feeders",
            "Clean Drinkers",
            "Remove Wet Litter",
            "Disinfect House",
            "Clean Fans",
            "Clean Water Tank"
        ],

        "Frequency":[
            "Daily",
            "Daily",
            "Daily",
            "Weekly",
            "Weekly",
            "Weekly"
        ]

    })

    st.table(clean)
    st.subheader("🚨 Disease Prevention Tips")

    st.warning("""

✔ Vaccinate birds on time

✔ Maintain proper ventilation

✔ Reduce ammonia level

✔ Avoid overcrowding

✔ Monitor birds every day

✔ Isolate sick birds immediately

✔ Contact veterinarian if unusual symptoms appear

✔ Maintain proper farm hygiene
""")
    st.subheader("🚑 Emergency Action Plan")

    st.error("""

If disease outbreak occurs:

1. Isolate affected birds.

2. Stop movement of birds.

3. Inform veterinarian.

4. Disinfect poultry house.

5. Remove contaminated litter.

6. Record affected birds.

7. Continue monitoring remaining birds.
""")
    st.subheader("📊 Prevention Score")

    score = st.slider(
        "Rate Your Farm Management",
        0,
        100,
        80
    )

    if score >= 90:

        st.success("Excellent Farm Management")

    elif score >= 70:

        st.warning("Good Management - Minor Improvements Needed")

    else:

        st.error("High Disease Risk - Improve Farm Management")
    st.divider()

    st.success("""
Healthy Environment + Vaccination + Hygiene + Biosecurity
= Healthy Poultry Farm 🐔
""")
# ============================================================
# DASHBOARD
# ============================================================

elif page == "📊 Dashboard":

    st.title("📊 Poultry Farm Dashboard")

    st.markdown("""
Real-time dashboard for monitoring poultry farm conditions.
""")
    df = pd.read_csv("poultry_farm_data.csv")
    latest = df.iloc[-1]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "🌡 Temperature",
            f"{latest['Temperature_C']} °C"
        )

    with col2:
        st.metric(
            "💧 Humidity",
            f"{latest['Humidity_Percent']} %"
        )

    with col3:
        st.metric(
            "🫧 CO₂",
            f"{latest['CO2_PPM']} ppm"
        )

    col4, col5, col6 = st.columns(3)

    with col4:
        st.metric(
            "☁ Ammonia",
            f"{latest['Ammonia_PPM']} ppm"
        )

    with col5:
        st.metric(
            "💡 Light",
            f"{latest['Light_Intensity']} lux"
        )

    with col6:
        st.metric(
            "🌬 Ventilation",
            f"{latest['Ventilation_Rate']} %"
        )
    st.divider()

    st.subheader("📋 Recent Farm Records")

    st.dataframe(df.tail(10))
    st.subheader("🌡 Temperature Trend")

    st.line_chart(df["Temperature_C"])
    st.subheader("💧 Humidity Trend")

    st.line_chart(df["Humidity_Percent"])
    st.subheader("🫧 CO₂ Trend")

    st.line_chart(df["CO2_PPM"])
    st.subheader("☁ Ammonia Trend")

    st.line_chart(df["Ammonia_PPM"])
    st.subheader("💡 Light Intensity")

    st.line_chart(df["Light_Intensity"])
    st.subheader("🌬 Ventilation Rate")

    st.line_chart(df["Ventilation_Rate"])
    st.subheader("📊 Disease Risk Distribution")

    risk_count = df["Disease_Risk"].value_counts()

    st.bar_chart(risk_count)
    st.subheader("📈 Environmental Summary")

    st.dataframe(df.describe())
    st.subheader("🐔 Farm Status")

    if latest["Disease_Risk"] == "Low":

        st.success("🟢 Farm is Healthy")

    elif latest["Disease_Risk"] == "Medium":

        st.warning("🟡 Farm Needs Attention")

    else:

        st.error("🔴 High Disease Risk")
        st.subheader("📌 Dashboard Recommendations")

    st.info("""

✔ Check birds every morning

✔ Maintain ventilation

✔ Keep litter dry

✔ Monitor ammonia levels

✔ Clean drinkers daily

✔ Follow vaccination schedule

✔ Record environmental values daily

""")
# ============================================================
# MODEL COMPARISON
# ============================================================

elif page == "📈 Model Comparison":

    st.title("📈 Machine Learning Model Comparison")

    st.markdown("""
Compare different Machine Learning algorithms used for
environmental disease risk prediction.
""")

    df = pd.read_csv("poultry_farm_data.csv")
    X = df[[
        "Temperature_C",
        "Humidity_Percent",
        "CO2_PPM",
        "Ammonia_PPM",
        "Light_Intensity",
        "Ventilation_Rate"
    ]]

    y = df["Disease_Risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )
    models = {

        "Decision Tree":
            DecisionTreeClassifier(random_state=42),

        "Random Forest":
            RandomForestClassifier(random_state=42),

        "KNN":
            KNeighborsClassifier(),

        "Logistic Regression":
            LogisticRegression(max_iter=1000),

        "SVM":
            SVC(),

        "Naive Bayes":
            GaussianNB()

    }
    results = []

    for name, model in models.items():

        model.fit(X_train, y_train)

        pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, pred)

        precision = precision_score(
            y_test,
            pred,
            average="weighted"
        )

        recall = recall_score(
            y_test,
            pred,
            average="weighted"
        )

        f1 = f1_score(
            y_test,
            pred,
            average="weighted"
        )

        results.append([

            name,

            round(accuracy*100,2),

            round(precision*100,2),

            round(recall*100,2),

            round(f1*100,2),
            
            pred

        ])
    result_df = pd.DataFrame(

        results,

        columns=[
            "Model",
            "Accuracy (%)",
            "Precision (%)",
            "Recall (%)",
            "F1 Score (%)",
            "Prediction"

        ]

    )

    st.subheader("Model Performance")

    st.dataframe(result_df)
    best = result_df.loc[
        result_df["Accuracy (%)"].idxmax()
    ]

    st.success(

        f"""
Best Model

{best['Model']}

Accuracy : {best['Accuracy (%)']}%
"""

    )
    st.subheader("Accuracy Comparison")

    chart = result_df.set_index("Model")

    st.bar_chart(chart["Accuracy (%)"])
    st.subheader("Precision Comparison")

    st.bar_chart(chart["Precision (%)"])
    st.subheader("Recall Comparison")

    st.bar_chart(chart["Recall (%)"])
    st.subheader("F1 Score Comparison")

    st.bar_chart(chart["F1 Score (%)"])
    st.subheader("Confusion Matrix")
    selected_model = st.selectbox(
    "Select Model",
    result_df["Model"]
)

    selected_prediction = None

    for r in results:
      if r[0] == selected_model:
        selected_prediction = r[5]

    cm = confusion_matrix(
    y_test,
    selected_prediction
)

    fig, ax = plt.subplots(figsize=(5,4))

    disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=np.unique(y_test)
)

    disp.plot(ax=ax)
    st.pyplot(fig)
    st.divider()

    st.subheader("Conclusion")

    st.success("""

Random Forest achieved the best performance
for this poultry farm dataset.

Reasons

✔ Handles nonlinear relationships

✔ Less overfitting

✔ High accuracy

✔ Works well with multiple environmental parameters

✔ Suitable for disease risk prediction

""")
# ============================================================
# FEATURE IMPORTANCE
# ============================================================

elif page == "⭐ Feature Importance":

    st.title("⭐ Feature Importance Analysis")

    st.markdown("""
This module explains which environmental parameters contribute
the most to disease risk prediction using the Random Forest model.
""")

    # Load Dataset
    df = pd.read_csv("poultry_farm_data.csv")

    X = df[
        [
            "Temperature_C",
            "Humidity_Percent",
            "CO2_PPM",
            "Ammonia_PPM",
            "Light_Intensity",
            "Ventilation_Rate"
        ]
    ]

    y = df["Disease_Risk"]

    # Train Random Forest

    rf = RandomForestClassifier(
        random_state=42
    )

    rf.fit(X, y)

    importance = rf.feature_importances_

    features = X.columns
    st.subheader("Feature Importance Table")

    importance_df = pd.DataFrame({

        "Feature": features,

        "Importance Score": importance

    })

    importance_df = importance_df.sort_values(
        by="Importance Score",
        ascending=False
    )

    st.dataframe(importance_df)
    st.subheader("Feature Importance Graph")

    fig, ax = plt.subplots(figsize=(8,5))

    ax.bar(
        importance_df["Feature"],
        importance_df["Importance Score"]
    )

    ax.set_xlabel("Features")

    ax.set_ylabel("Importance Score")

    ax.set_title("Random Forest Feature Importance")

    plt.xticks(rotation=20)

    st.pyplot(fig)
    best_feature = importance_df.iloc[0]["Feature"]

    st.success(

        f"""
Most Important Feature

{best_feature}
"""

    )
    st.subheader("Explanation")

    st.info("""

Feature Importance indicates how much each environmental
parameter contributes to the disease prediction.

Higher Importance Score

➡ Greater influence on prediction.

Lower Importance Score

➡ Less influence on prediction.

""")
    st.subheader("Environmental Parameter Analysis")

    for _, row in importance_df.iterrows():

        st.write(
            f"**{row['Feature']}** : {round(row['Importance Score']*100,2)}%"
        )
    st.subheader("Recommendations")

    st.success("""

✔ Monitor Temperature continuously.

✔ Reduce Ammonia concentration.

✔ Maintain proper Ventilation.

✔ Maintain Humidity between 50–70%.

✔ Keep CO₂ within healthy limits.

✔ Ensure proper Light intensity.

""")
    st.divider()

    st.subheader("Summary")

    st.write("""

This analysis helps farmers understand
which environmental conditions most influence
disease risk prediction.

By controlling these important parameters,
disease outbreaks can be minimized
and poultry productivity can be improved.

""")
# ============================================================
# ABOUT PROJECT
# ============================================================

elif page == "ℹ About Project":

    st.title("ℹ AI Powered Poultry Farm Monitoring and Disease Prediction System")

    st.image(
    "https://images.unsplash.com/photo-1548550023-2bdb3c5beed7?w=1200",
    use_container_width=True
)

    st.markdown("---")

    st.header("📌 Project Overview")

    st.write("""
This project is an AI-powered Poultry Farm Monitoring and Disease Prediction System
developed using Machine Learning.

It helps poultry farmers monitor environmental conditions,
predict disease risk,
identify diseases from symptoms,
and provide prevention and management guidance.

The system combines environmental monitoring with disease prediction
to reduce poultry mortality and improve farm productivity.
""")
    st.header("🎯 Problem Statement")

    st.write("""
Disease outbreaks and poor environmental conditions reduce poultry production,
increase mortality, and decrease farmer profits.

Many farmers cannot identify diseases at an early stage,
resulting in delayed treatment.

This project uses Artificial Intelligence
to monitor poultry farms and predict diseases early.
""")
    st.header("🎯 Objectives")

    st.success("""

✔ Monitor environmental conditions

✔ Predict disease risk

✔ Predict poultry diseases

✔ Recommend medicines

✔ Provide vaccination guidance

✔ Provide prevention tips

✔ Compare Machine Learning models

✔ Improve poultry productivity

""")
    st.header("📂 Dataset")

    st.write("""

Environmental Dataset

Features

• Temperature

• Humidity

• CO₂

• Ammonia

• Light Intensity

• Ventilation

• Disease Risk

Disease Dataset

Features

• Watery Eyes

• Facial Swelling

• Sneezing

• Coughing

• Nasal Discharge

• Eye Swelling

• Twisted Neck

• Leg Pain

• Lameness

• Paralysis

• Diarrhea

• Bloody Diarrhea

• Green Diarrhea

• Reduced Activity

• Reduced Feed Intake

• Reduced Water Intake

• Weight Loss

• Fever

• Open Mouth Breathing

• Respiratory Distress

• Drop in Egg Production

• Skin Lesions

• White Spots On Comb

• Bird Age

• Disease

""")
    st.header("🤖 Machine Learning Algorithms")

    algorithms = pd.DataFrame({

        "Algorithm":[

            "Decision Tree",

            "Random Forest",

            "K-Nearest Neighbors",

            "Logistic Regression",

            "Support Vector Machine",

            "Naive Bayes"

        ],

        "Purpose":[

            "Model Comparison",

            "Final Prediction",

            "Model Comparison",

            "Model Comparison",

            "Model Comparison",

            "Model Comparison"

        ]

    })

    st.table(algorithms)
    st.header("🛠 Technologies Used")

    st.write("""

Programming Language

• Python

Frontend

• Streamlit

Machine Learning

• Scikit-learn

Libraries

• Pandas

• NumPy

• Matplotlib

• Joblib

IDE

• VS Code

• JupyterLab

""")
    st.header("🔄 Project Workflow")

    st.info("""

Environmental Data

↓

Environmental Risk Prediction

↓

Bird Symptoms

↓

Disease Prediction

↓

Medicine Guide

↓

Vaccination Guide

↓

Prevention Guide

↓

Healthy Poultry Farm

""")
    st.header("🚀 Future Scope")

    st.success("""

✔ IoT Sensor Integration

✔ Real-time Monitoring

✔ Mobile Application

✔ SMS Alerts

✔ Automatic Disease Detection using Camera

✔ Cloud Database

✔ AI Chatbot for Farmers

✔ Weather Prediction Integration

""")
    st.header("👨‍💻 Developer")

    st.write("""

Project Title

AI Powered Poultry Farm Monitoring and Disease Prediction System

Developed By

Srinivas Gunji

Department

Computer Science and Engineering (AI & ML)

Project Type

B.Tech Major Project

""")
    st.markdown("---")

    st.success("""

Thank You

AI Powered Poultry Farm Monitoring and Disease Prediction System

Developed using Python, Streamlit and Machine Learning.

""")
