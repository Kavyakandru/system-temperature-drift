import streamlit as st
import time
import numpy as np
import psutil
import pandas as pd
import pickle
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="🔥 Smart Temperature Monitor",
    page_icon="🌡️",
    layout="centered"
)

# ------------------ CUSTOM STYLE ------------------
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #1f1c2c, #928DAB);
}
.card {
    background: rgba(255,255,255,0.15);
    padding: 20px;
    border-radius: 20px;
    text-align: center;
    box-shadow: 0px 0px 20px rgba(255, 87, 51, 0.6);
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0% {transform: scale(1);}
    50% {transform: scale(1.05);}
    100% {transform: scale(1);}
}
</style>
""", unsafe_allow_html=True)

# ------------------ LOAD MODEL & SCALER ------------------
Ridge_model = pickle.load(open("Ridge_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# ------------------ HEADER ------------------
st.markdown("""
<h1 style='text-align:center; color:#ff6f61;'>🌡️ Real-Time Temperature Drift Prediction</h1>
<p style='text-align:center; color:#ddd;'>AI-based Continuous Monitoring Dashboard</p>
""", unsafe_allow_html=True)

st.divider()

# ------------------ INPUT SECTION ------------------
col1, col2 = st.columns(2)

with col1:
    current_temp = st.slider("🌡️ Current Temperature (°C)", 20.0, 100.0, 32.0)

with col2:
    humidity = st.slider("💧 Humidity (%)", 0.0, 100.0, 55.0)

mode = st.radio("⚙️ Mode", ["Real-Time Mode", "Simulation Mode"], horizontal=True)

if mode == "Real-Time Mode":
    hour = datetime.now().hour
    device_heat = psutil.cpu_percent()
    st.info(f"🕒 Live Hour: {hour} | 🔥 Device Heat: {device_heat}%")
else:
    hour = st.slider("🕒 Select Hour", 0, 23, 12)
    device_heat = st.slider("🔥 Simulated Device Heat (%)", 0.0, 100.0, 40.0)

st.divider()
# ------------------ SESSION STATE INIT ------------------
if "start_time" not in st.session_state:
    st.session_state.start_time = 0

if "running" not in st.session_state:
    st.session_state.running = False

# ------------------ MONITORING CONTROLS ------------------
col_btn1, col_btn2 = st.columns(2)

with col_btn1:
    if st.button("▶ Start Monitoring (1 Minute)", use_container_width=True):
        st.session_state.start_time = time.time()
        st.session_state.running = True
        st.rerun()

with col_btn2:
    if st.session_state.running:
        if st.button("⏹ Stop Monitoring", use_container_width=True):
            st.session_state.running = False
            st.rerun()

placeholder = st.empty()

# ------------------ CONTINUOUS MONITORING ------------------
if st.session_state.running:

    elapsed_time = time.time() - st.session_state.start_time

    if elapsed_time <= 60:

        if mode == "Real-Time Mode":
            device_heat = psutil.cpu_percent()

        live_data = pd.DataFrame([{
            'current_temp': current_temp,
            'humidity': humidity,
            'hour': hour,
            'device_heat': device_heat
        }])

        # Ensure correct column order
        live_data = live_data[['current_temp', 'humidity', 'hour', 'device_heat']]

        # Scale + Predict (preserving feature names)
        live_scaled = pd.DataFrame(scaler.transform(live_data), columns=live_data.columns)
        future_temp = Ridge_model.predict(live_scaled)[0]

        with placeholder.container():
            st.markdown(f"""
            <div class="card">
                <h2>🔮 Predicted Temperature</h2>
                <h1>{future_temp:.2f} °C</h1>
            </div>
            """, unsafe_allow_html=True)

            if future_temp > 45:
                st.error("🚨 CRITICAL OVERHEAT ALERT")
            elif future_temp > 38:
                st.warning("⚠️ Temperature Increasing")
            else:
                st.success("✅ Temperature Stable")

            st.caption(f"⏱ Elapsed Time: {int(elapsed_time)} sec / 60 sec")

        # auto refresh every 5 sec (SAFE)
        time.sleep(5)
        st.rerun()

    else:
        st.session_state.running = False
        st.success("✅ Monitoring stopped after 1 minute")


# ------------------ FOOTER ------------------
st.divider()
st.markdown(
    "<p style='text-align:center;color:#ccc;'>💡 ML Model: Ridge Regression | ⏱ Update Interval: 5s</p>",
    unsafe_allow_html=True
)

