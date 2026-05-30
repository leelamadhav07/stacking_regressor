import streamlit as st
import pickle
import pandas as pd

with open("models/stacking_model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("House Price Prediction")

area = st.number_input("Area")
bedrooms = st.number_input("Bedrooms")
bathrooms = st.number_input("Bathrooms")
stories = st.number_input("Stories")
parking = st.number_input("Parking")

mainroad = st.selectbox("Main Road", ["yes","no"])
guestroom = st.selectbox("Guest Room", ["yes","no"])
basement = st.selectbox("Basement", ["yes","no"])
hotwater = st.selectbox("Hot Water Heating", ["yes","no"])
airconditioning = st.selectbox("Air Conditioning", ["yes","no"])
prefarea = st.selectbox("Preferred Area", ["yes","no"])

furnishing = st.selectbox(
    "Furnishing Status",
    ["furnished","semi-furnished","unfurnished"]
)

if st.button("Predict"):

    data = pd.DataFrame({
        'area':[area],
        'bedrooms':[bedrooms],
        'bathrooms':[bathrooms],
        'stories':[stories],
        'parking':[parking],
        'mainroad_yes':[1 if mainroad=="yes" else 0],
        'guestroom_yes':[1 if guestroom=="yes" else 0],
        'basement_yes':[1 if basement=="yes" else 0],
        'hotwaterheating_yes':[1 if hotwater=="yes" else 0],
        'airconditioning_yes':[1 if airconditioning=="yes" else 0],
        'prefarea_yes':[1 if prefarea=="yes" else 0],
        'furnishingstatus_semi-furnished':[1 if furnishing=="semi-furnished" else 0],
        'furnishingstatus_unfurnished':[1 if furnishing=="unfurnished" else 0]
    })

    prediction = model.predict(data)

    st.success(f"Predicted Price: ₹{prediction[0]:,.2f}")