import streamlit as st
import requests
import os

API_BASE = os.getenv(
    "API_BASE",
    "https://sentiment-deployment-capstone.onrender.com"
)
API_URL = f"{API_BASE}/predict"
HEALTH_URL = f"{API_BASE}/health"

st.set_page_config(page_title="Twitter Sentiment Analyzer", page_icon="💬")

st.title("Twitter Sentiment Analyzer")

# Backend status
try:
    r = requests.get(HEALTH_URL, timeout=3)
    if r.status_code == 200:
        st.success("Backend Connected")
    else:
        st.error("Backend Error")
except:
    st.error("Backend Not Running")

# Input
text = st.text_area("Enter Text")

if st.button("Predict Sentiment"):
    if text.strip() == "":
        st.warning("Enter text")
    else:
        try:
            res = requests.post(API_URL, json={"text": text}, timeout=5)

            if res.status_code == 200:
                result = res.json()
                st.subheader("Prediction")
                st.write(result["prediction"])
                st.caption("Source: " + result.get("source", "unknown"))
            else:
                st.error(res.text)

        except Exception as e:
            st.error(str(e))