"""Streamlit application for the saved hourly bike rental regression pipeline."""
from datetime import date
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import streamlit as st
from bike_features import RAW_FEATURES  # Needed when unpickling the custom transformers.

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="Bike Rental Demand", page_icon="🚲", layout="wide")

@st.cache_resource
def load_artifacts():
    # Load only the trusted model bundled with this project.
    with (BASE / "bike_rental_model.pkl").open("rb") as f:
        model = pickle.load(f)
    meta = json.loads((BASE / "model_metadata.json").read_text())
    return model, meta

def make_input(rental_date, hour, season, holiday, weather, temp, atemp, hum, wind):
    return pd.DataFrame([{
        "dteday": rental_date.strftime("%d-%m-%Y"), "hr": int(hour),
        "season": season.lower(), "holiday": "Yes" if holiday else "No",
        "workingday": "Working Day" if rental_date.weekday() < 5 and not holiday else "No work",
        "weathersit": weather, "temp": float(temp), "atemp": float(atemp),
        "hum": float(hum), "windspeed": float(wind)
    }], columns=RAW_FEATURES)

def predict(model, frame):
    return np.maximum(model.predict(frame), 0)

try:
    model, meta = load_artifacts()
except (FileNotFoundError, ModuleNotFoundError, ImportError, pickle.UnpicklingError, ValueError) as e:
    st.error(f"Could not load the trained model: {e}. Keep all project files together and install requirements.txt.")
    st.stop()

st.title("🚲 Bike rental demand predictor")
st.caption("Hourly demand estimation using calendar and weather conditions")
with st.sidebar:
    st.header("Model information")
    st.write(meta["model_name"])
    st.metric("Holdout RMSE", f'{meta["metrics"]["RMSE"]:.1f} rentals')
    st.metric("Holdout R²", f'{meta["metrics"]["R2"]:.3f}')
    st.caption(f'Trained through {meta["train_end"]}. Evaluated {meta["test_start"]} to {meta["date_max"]}.')
    st.info("This is a historical 2011–2012 demonstration. Validate on recent data before making live fleet decisions.")
predict_tab, evaluation_tab = st.tabs(["Demand forecast", "Model evaluation"])
with predict_tab:
    st.subheader("Rental scenario")
    with st.form("rental_input_form"):
        left, right = st.columns(2)
        with left:
            rental_date = st.date_input("Rental date", value=date(2012, 10, 15),
                                        min_value=date(2011,1,1), max_value=date(2012,12,31))
            hour = st.slider("Hour of day (24-hour clock)", 0, 23, 17)
            season = st.selectbox("Season", ["Spring", "Summer", "Fall", "Winter"], index=2)
            holiday = st.checkbox("Public holiday")
            weather = st.selectbox("Weather condition", ["Clear", "Mist", "Light Snow", "Heavy Rain"])
        with right:
            st.caption("Weather inputs use the dataset's normalized 0–1 units.")
            temp = st.slider("Temperature (normalized)",0.0,1.0,.50,.01)
            atemp = st.slider("Feels-like temperature (normalized)",0.0,1.0,.48,.01)
            hum = st.slider("Humidity (normalized)",0.0,1.0,.60,.01)
            wind = st.slider("Windspeed (normalized)",0.0,1.0,.19,.01)
        submitted = st.form_submit_button("Predict demand", type="primary", width="stretch")
    if submitted:
        row = make_input(rental_date,hour,season,holiday,weather,temp,atemp,hum,wind)
        estimate = float(predict(model,row)[0])
        day = pd.concat([row.assign(hr=h) for h in range(24)],ignore_index=True)
        day["Predicted rentals"] = predict(model,day)
        peak = day.loc[day["Predicted rentals"].idxmax()]
        st.session_state["prediction"] = (estimate, day[["hr","Predicted rentals"]], int(peak.hr),
                                      rental_date.isoformat(), hour, weather, bool(holiday))
    if "prediction" in st.session_state:
        estimate, profile, peak_hr, chosen_date, chosen_hr, chosen_weather, is_holiday = st.session_state["prediction"]
        st.divider()
        st.subheader("Estimated demand")
        m1,m2,m3=st.columns(3)
        m1.metric("Predicted rentals", f"{round(estimate):,}")
        m2.metric("Selected hour",f"{chosen_hr:02d}:00")
        m3.metric("Peak predicted hour",f"{peak_hr:02d}:00")
        st.caption(f"{chosen_date} | {chosen_weather} | {'Holiday' if is_holiday else 'Non-holiday'}")
        st.line_chart(profile.set_index("hr"), x_label="Hour", y_label="Predicted rentals per hour", color="#0D9488")
        st.caption("The day profile assumes the selected weather conditions remain constant across all 24 hours.")
        if chosen_weather == "Heavy Rain":
            st.warning("Heavy Rain is rare in the training data; this estimate is especially uncertain.")
    else:
        st.info("Set the scenario and press Predict demand to generate an hourly estimate and a full-day profile.")
with evaluation_tab:
    st.subheader("Chronological holdout results")
    a,b,c,d = st.columns(4)
    a.metric("MAE",f'{meta["metrics"]["MAE"]:.2f}')
    b.metric("RMSE",f'{meta["metrics"]["RMSE"]:.2f}')
    c.metric("MSE",f'{meta["metrics"]["MSE"]:,.1f}')
    d.metric("R²",f'{meta["metrics"]["R2"]:.3f}')
    comparison = pd.DataFrame(meta["comparison"])
    st.dataframe(comparison[["Model","CV RMSE","MAE","MSE","RMSE","R2","Selected"]].round(3),
                 hide_index=True,width="stretch")
    st.bar_chart(comparison.set_index("Model")[["RMSE"]], color="#0D9488")
    st.caption("The winning model was chosen using training-period cross-validation, not the final holdout. RMSE and MAE are in rentals/hour; MSE is in squared rentals/hour.")
    st.write(f"Training: {meta['training_rows']:,} hours. Holdout: {meta['test_rows']:,} hours.")
    st.subheader("Most influential raw inputs")
    imp=pd.DataFrame(meta["top_features"]).set_index("Feature")
    st.bar_chart(imp[["RMSE increase"]],color="#0D9488")
    st.caption("Permutation importance reflects predictive association, not a causal effect.")
