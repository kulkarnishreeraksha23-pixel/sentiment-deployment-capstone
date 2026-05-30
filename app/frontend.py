import streamlit as st
import requests

API_URL = "https://sentiment-deployment-capstone.onrender.com/predict"
HEALTH_URL = "https://sentiment-deployment-capstone.onrender.com/health"

st.set_page_config(
    page_title="Twitter Sentiment Analyzer",
    page_icon="💬",
    layout="centered"
)

st.title("Twitter Sentiment Analyzer")

# ============================================================
# BACKEND STATUS
# ============================================================

try:
    health_response = requests.get(HEALTH_URL, timeout=3)

    if health_response.status_code == 200:
        st.success("Backend Connected")

    else:
        st.error("Backend Error")

except Exception:
    st.error("Backend Not Running")
    st.code("python app/main.py")

# ============================================================
# INPUT
# ============================================================

user_text = st.text_area(
    "Enter Text",
    placeholder="Type something..."
)

# ============================================================
# PREDICT
# ============================================================

if st.button("Predict Sentiment"):

    if user_text.strip() == "":
        st.warning("Please enter text")

    else:

        try:

            response = requests.post(
                API_URL,
                json={"text": user_text},
                timeout=5
            )

            if response.status_code == 200:

                result = response.json()

                prediction = result["prediction"]

                source = result.get("source", "unknown")

                st.subheader("Prediction")

                if prediction == "positive":
                    st.success(f"Positive")

                elif prediction == "negative":
                    st.error(f"Negative")

                else:
                    st.info(f"Neutral")

                st.write("Prediction Source:", source)

            else:
                st.error("API Error")
                st.write(response.text)

        except Exception as e:

            st.error("Connection Failed")
            st.write(e)