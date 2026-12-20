import streamlit as st
import joblib
import pandas as pd
def load_model():
    model = joblib.load("project_model.pkl")
    scaler = joblib.load("project_scaler.pkl")
    encoder = joblib.load("project_enocoder.pkl")
    return model, scaler, encoder
model, scaler, encoder = load_model()
st.title("Product Success Prediction")
category = st.selectbox("Product category", ["Tunic", "Hoodie", "Sweatshirt", "Polo-Shirt", "T-Shirt", "Blouse"])
promotion = st.selectbox("Main promotion", ["Catalog", "Category_Highlight", "Display_Ad_Campaign", "Frontpage_Header"])
color = st.selectbox("Product colour", ["Green", "Red", "Blue", "Yellow", "Black", "White", "Multi-Color", "Brown", "Pink", "Orange"])
stars = st.slider("Star rating", 0.0, 5.0, 3.0, 0.1)
if st.button("Predict product"):
    input_data = pd.DataFrame(0.0, index=[0], columns=model.feature_names_in_)
    for feature in [f"category_{category}", f"main_promotion_{promotion}", f"color_{color}"]:
        if feature in input_data.columns:
            input_data.loc[0, feature] = 1
    input_data["stars"] = scaler.transform(pd.DataFrame({"stars": [stars]}))[0, 0]
    result = model.predict(input_data)[0]
    label = encoder.inverse_transform([int(result)])[0]
    if label == "top":
        st.success("Prediction: Success ")
    else:
        st.error("Prediction: Failure ")
