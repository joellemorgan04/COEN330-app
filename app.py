import streamlit as st
from geopy.distance import geodesic
import pandas as pd
import pickle
from sklearn.neighbors import KNeighborsRegressor
import math

df = pd.read_csv("./models/stations_list.csv")
stations_list = sorted(df["StationName"].dropna().unique().tolist())

def predict_ride(startStation, endStation):
    if not startStation or not endStation:
        return "Please select the start and end stations."

    start_station = df[df['StationName']==startStation]
    end_station = df[df['StationName']==endStation]

    start_longitude = start_station['StationLongitude'].iloc[0]
    start_latitude = start_station['StationLatitude'].iloc[0]
    end_longitude = end_station['StationLongitude'].iloc[0]
    end_latitude = end_station['StationLatitude'].iloc[0]
    distance = geodesic((start_latitude, start_longitude), (end_latitude, end_longitude)).m

    with open("./models/knn_5features_filtered.pickle", "rb") as file:
        knn_model = pickle.load(file)

    with open("./models/knn_robustscaler.pickle", "rb") as file:
        scaler = pickle.load(file)

    sample = pd.DataFrame({'DistanceBetweenStations':[distance],'STARTSTATIONLATITUDE':[start_latitude],
                              'STARTSTATIONLONGITUDE':[start_longitude],'ENDSTATIONLATITUDE':[end_latitude],
                               'ENDSTATIONLONGITUDE':[end_longitude]})
    sample_scaled = scaler.transform(sample)
    prediction = knn_model.predict(sample_scaled)[0]

    minutes = prediction/60
    seconds = (minutes - math.floor(minutes))*60
    hours = minutes/60
    minutes = (hours - math.floor(hours))*60
    hours = math.floor(hours)
    minutes = math.floor(minutes)
    seconds = math.floor(seconds)

    str_hours = str(hours) + "h"
    str_minutes = f"{minutes:{0}>2}min"
    str_seconds = f"{seconds:{0}>2}s"

    if not hours>0:
        str_hours = ""
        str_minutes = str(minutes) + "min"
        if not minutes>0:
            str_minutes = ""

    display_text = f"This BIXI ride should take approximately {str_hours}{str_minutes}{str_seconds}"

    return display_text

st.title("BIXI Ride Time Predictor")
st.write("Select or type to search for a start and end BIXI station in Montreal to estimate the trip duration.")

startStation = st.selectbox("Start station:", stations_list, index=None, placeholder="Choose a start station...")
endStation = st.selectbox("End station:", stations_list, index=None, placeholder="Choose an end station...")

if st.button("Predict ride time"):
    result = predict_ride(startStation, endStation)
    st.success(result)
