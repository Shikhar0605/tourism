# Streamlit frontend for the Wellness Tourism Package purchase predictor
import os

import pandas as pd
import requests
import streamlit as st

# Inside the Docker network the backend is reached by its container name
BACKEND_URL = os.getenv("BACKEND_URL", "http://tourism-backend:7860").rstrip("/")

st.set_page_config(page_title="Wellness Tourism Package Predictor", page_icon="🧳", layout="centered")
st.title("🧳 Wellness Tourism Package Predictor")
st.caption("Visit with Us - predict whether a customer will purchase the Wellness Tourism Package.")

FEATURES = ["Age", "TypeofContact", "CityTier", "DurationOfPitch", "Occupation", "Gender",
            "NumberOfPersonVisiting", "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
            "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore", "OwnCar",
            "NumberOfChildrenVisiting", "MonthlyIncome"]

SAMPLE = pd.DataFrame([{
    "Age": 35, "TypeofContact": "Self Enquiry", "CityTier": 1, "DurationOfPitch": 14, "Occupation": "Salaried",
    "Gender": "Male", "NumberOfPersonVisiting": 3, "NumberOfFollowups": 4, "ProductPitched": "Basic",
    "PreferredPropertyStar": 3, "MaritalStatus": "Single", "NumberOfTrips": 3, "Passport": 1,
    "PitchSatisfactionScore": 3, "OwnCar": 1, "NumberOfChildrenVisiting": 1, "MonthlyIncome": 21000}])

tab_single, tab_batch = st.tabs(["Single customer", "Batch prediction (CSV)"])

# ----------------------------------------------------------------------------- single prediction
with tab_single:
    st.subheader("Customer details")
    c1, c2 = st.columns(2)
    age = c1.number_input("Age", 18, 80, 35)
    gender = c2.selectbox("Gender", ["Male", "Female"])
    marital = c1.selectbox("Marital status", ["Single", "Married", "Divorced", "Unmarried"])
    occupation = c2.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    income = c1.number_input("Monthly income", 1000, 150000, 21000, 500)
    city = c2.selectbox("City tier", [1, 2, 3], help="Tier 1 > Tier 2 > Tier 3 by development")
    passport = c1.selectbox("Valid passport?", ["Yes", "No"])
    car = c2.selectbox("Owns a car?", ["Yes", "No"])
    trips = c1.number_input("Trips per year", 1, 25, 3)
    persons = c2.number_input("Persons visiting", 1, 8, 3)
    children = c1.number_input("Children (<5) visiting", 0, 5, 1)
    star = c2.selectbox("Preferred property star", [3, 4, 5])

    st.subheader("Interaction details")
    d1, d2 = st.columns(2)
    contact = d1.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
    product = d2.selectbox("Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    duration = d1.number_input("Pitch duration (minutes)", 1, 130, 14)
    followups = d2.number_input("Number of follow-ups", 0, 10, 4)
    satisfaction = d1.slider("Pitch satisfaction score", 1, 5, 3)

    if st.button("Predict", type="primary"):
        payload = {"Age": age, "TypeofContact": contact, "CityTier": city, "DurationOfPitch": duration,
                   "Occupation": occupation, "Gender": gender, "NumberOfPersonVisiting": persons,
                   "NumberOfFollowups": followups, "ProductPitched": product, "PreferredPropertyStar": star,
                   "MaritalStatus": marital, "NumberOfTrips": trips, "Passport": int(passport == "Yes"),
                   "PitchSatisfactionScore": satisfaction, "OwnCar": int(car == "Yes"),
                   "NumberOfChildrenVisiting": children, "MonthlyIncome": income}
        try:
            r = requests.post(f"{BACKEND_URL}/v1/predict", json=payload, timeout=60)
            if r.ok:
                res = r.json()
                st.metric("Purchase probability", f"{res['purchase_probability']:.1%}")
                (st.success if res["prediction"] == 1 else st.warning)(f"**{res['label']}** the Wellness Tourism Package")
            else:
                st.error(f"API error: {r.text}")
        except requests.exceptions.RequestException as e:
            st.error(f"Could not reach the backend at {BACKEND_URL}: {e}")

# ----------------------------------------------------------------------------- batch prediction
with tab_batch:
    st.write("Upload a CSV with these columns: " + ", ".join(f"`{f}`" for f in FEATURES))
    st.download_button("Download a sample CSV", SAMPLE.to_csv(index=False), "sample_customers.csv", "text/csv")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        batch_df = pd.read_csv(up)
        st.dataframe(batch_df.head())
        if st.button("Predict for all customers"):
            try:
                r = requests.post(f"{BACKEND_URL}/v1/predictbatch",
                                  files={"file": batch_df.to_csv(index=False).encode("utf-8")}, timeout=120)
                if r.ok:
                    res = r.json()
                    out = batch_df.copy()
                    out["Predicted_Purchase"] = [res[str(i)]["prediction"] for i in range(len(out))]
                    out["Purchase_Probability"] = [res[str(i)]["purchase_probability"] for i in range(len(out))]
                    st.success(f"{int(out['Predicted_Purchase'].sum())} of {len(out)} customers are likely to purchase.")
                    st.dataframe(out)
                    st.download_button("Download predictions", out.to_csv(index=False), "tourism_predictions.csv", "text/csv")
                else:
                    st.error(f"API error: {r.text}")
            except requests.exceptions.RequestException as e:
                st.error(f"Could not reach the backend at {BACKEND_URL}: {e}")
