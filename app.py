# =====================================
# Phase 7: Streamlit Application
# =====================================

import streamlit as st
import pandas as pd
import joblib
from datetime import datetime
from math import radians, sin, cos, sqrt, atan2

# Load trained best model
model = joblib.load("best_delivery_model.pkl")

# Label encoders used during training
encoders = joblib.load("encoders.pkl") if "encoders.pkl" else {}

# Haversine distance function
def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in km
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    return R * c

# Streamlit UI
st.title("🚚 Amazon Delivery Time Prediction")
st.write("Enter order details below to get an estimated delivery time (in hours).")

# Inputs
agent_age = st.number_input("Agent Age", min_value=18, max_value=70, value=30)
agent_rating = st.number_input("Agent Rating", min_value=1.0, max_value=5.0, value=4.5, step=0.1)

store_lat = st.number_input("Store Latitude", value=28.7041)
store_lon = st.number_input("Store Longitude", value=77.1025)
drop_lat = st.number_input("Drop Latitude", value=28.5355)
drop_lon = st.number_input("Drop Longitude", value=77.3910)

order_time = st.time_input("Order Time", value=datetime.now().time())
order_date = st.date_input("Order Date", value=datetime.now().date())

weather = st.selectbox("Weather", encoders['Weather'].classes_ if 'Weather' in encoders else ["sunny","rainy","cloudy"])
traffic = st.selectbox("Traffic", encoders['Traffic'].classes_ if 'Traffic' in encoders else ["low","medium","high"])
vehicle = st.selectbox("Vehicle", encoders['Vehicle'].classes_ if 'Vehicle' in encoders else ["bike","car","scooter"])
area = st.selectbox("Area", encoders['Area'].classes_ if 'Area' in encoders else ["urban","metropolitan"])
category = st.selectbox("Category", encoders['Category'].classes_ if 'Category' in encoders else ["electronics","clothing","grocery"])

# Predict button
if st.button("Predict Delivery Time"):
    # Distance
    distance_km = haversine(store_lat, store_lon, drop_lat, drop_lon)

    # Time-based features
    order_hour = order_time.hour
    order_dayofweek = order_date.weekday()
    is_weekend = 1 if order_dayofweek >= 5 else 0

    # Encode categorical variables (using stored encoders if available)
    def encode_value(col, val):
        if col in encoders:
            return encoders[col].transform([val])[0]
        return val  # fallback
    
    weather_enc = encode_value("Weather", weather)
    traffic_enc = encode_value("Traffic", traffic)
    vehicle_enc = encode_value("Vehicle", vehicle)
    area_enc = encode_value("Area", area)
    category_enc = encode_value("Category", category)

    # Create feature row
    features = pd.DataFrame([[
        agent_age, agent_rating, distance_km,
        order_hour, order_dayofweek, is_weekend,
        weather_enc, traffic_enc, vehicle_enc, area_enc, category_enc
    ]], columns=[
        'Agent_Age', 'Agent_Rating', 'distance_km',
        'Order_Hour', 'Order_DayOfWeek', 'Is_Weekend',
        'Weather', 'Traffic', 'Vehicle', 'Area', 'Category'
    ])

    # Prediction
    prediction = model.predict(features)[0]
    st.success(f"Estimated Delivery Time: {prediction:.2f} hours")
