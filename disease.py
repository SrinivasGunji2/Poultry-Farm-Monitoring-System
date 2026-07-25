import streamlit as st
import joblib

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Poultry Disease Prediction",
    page_icon="🐔",
    layout="wide"
)

# -----------------------------
# Load Model
# -----------------------------
disease_model = joblib.load(
    "disease_prediction_model.pkl"
)

# -----------------------------
# Title
# -----------------------------
st.title("🐔 Poultry Disease Prediction System")

st.markdown("""
Identify possible poultry diseases based on symptoms.
""")

# -----------------------------
# Symptoms
# -----------------------------
st.subheader("Select Observed Symptoms")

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

# -----------------------------
# Predict Button
# -----------------------------
if st.button("Predict Disease"):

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

    # -----------------------------
    # No Symptoms
    # -----------------------------
    if symptom_count == 0:

        st.success("🟢 Healthy Bird")

        st.write("""
No symptoms detected.

The bird appears healthy.
Continue proper feeding, vaccination and hygiene practices.
""")

    # -----------------------------
    # One Symptom
    # -----------------------------
    elif symptom_count == 1:

        st.warning("🟡 Early Stage Health Issue")

        st.write("""
Only one symptom is detected.

This may be the beginning stage of a disease or a temporary issue.

Monitor the bird closely for the next 24–48 hours.
""")

    # -----------------------------
    # Two or More Symptoms
    # -----------------------------
        # -----------------------------
    # Two or More Symptoms
    # -----------------------------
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

        # ----------------------------------
        # Expert Rules (Higher Priority)
        # ----------------------------------

        if watery_eyes and facial_swelling:
            prediction = "Coryza"

        elif nasal_discharge and sneezing:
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

        st.error(f"🔴 Predicted Disease: {prediction}")

        # ----------------------------------
        # Disease Details
        # ----------------------------------

        if prediction == "Coryza":

            st.warning("""
Disease: Infectious Coryza

Common Symptoms:
• Watery Eyes
• Facial Swelling
• Sneezing
• Nasal Discharge

Action:
• Isolate affected birds
• Improve ventilation
• Maintain cleanliness
• Consult a veterinarian
""")

        elif prediction == "Newcastle":

            st.error("""
Disease: Newcastle Disease

Common Symptoms:
• Twisted Neck
• Paralysis
• Green Diarrhea
• Reduced Activity

Action:
• Isolate affected birds immediately
• Consult a veterinarian urgently
• Check vaccination status
""")

        elif prediction == "Coccidiosis":

            st.warning("""
Disease: Coccidiosis

Common Symptoms:
• Bloody Diarrhea
• Weight Loss
• Weakness

Action:
• Keep litter dry
• Improve hygiene
• Consult a veterinarian
""")

        elif prediction == "Bronchitis":

            st.info("""
Disease: Infectious Bronchitis

Common Symptoms:
• Sneezing
• Coughing
• Open Mouth Breathing
• Respiratory Distress
• Egg Production Drop

Action:
• Improve ventilation
• Monitor respiratory symptoms
• Consult a veterinarian
""")

        elif prediction == "Avian_Influenza":

            st.error("""
Disease: Avian Influenza

Common Symptoms:
• Fever
• Eye Swelling
• Respiratory Distress
• Reduced Activity

Action:
• Isolate affected birds immediately
• Contact a veterinarian urgently
""")

        elif prediction == "Fowl_Pox":

            st.info("""
Disease: Fowl Pox

Common Symptoms:
• Skin Lesions
• White Spots On Comb

Action:
• Separate affected birds
• Maintain hygiene
• Consult a veterinarian
""")

        else:

            st.success("""
Bird appears healthy.

Continue good farm management practices.
""")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.info("🐔 Poultry Disease Prediction System | AI/ML Project")