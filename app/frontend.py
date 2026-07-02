import streamlit as st
import requests
import os
import pandas as pd

API_BASE = os.getenv("API_BASE", "http://backend:5000")

API_URL = f"{API_BASE}/predict"
BATCH_API_URL = f"{API_BASE}/predict-batch"
HEALTH_URL = f"{API_BASE}/health"
TEXT_COLUMN_ALIASES = ("text", "tweet", "tweet_text", "full_text", "content", "message")


def find_text_column(df):
    columns_by_alias = {column.strip().lower(): column for column in df.columns}

    for alias in TEXT_COLUMN_ALIASES:
        column = columns_by_alias.get(alias)
        if column is not None:
            return column

    return None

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

st.subheader("Batch CSV Prediction")
st.caption("Upload up to 100 rows with a text, tweet, tweet_text, full_text, content, or message column.")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        text_column = find_text_column(df)

        if text_column is None:
            st.error("CSV must contain a supported text column")
        else:
            texts = df[text_column].dropna().astype(str).str.strip()
            texts = [text for text in texts if text]
            st.write(f"Loaded {len(texts)} rows from {text_column}")

            if len(texts) > 100:
                st.warning("Only the first 100 rows will be analyzed")
                texts = texts[:100]

            if st.button("Predict CSV"):
                res = requests.post(BATCH_API_URL, json={"texts": texts}, timeout=30)

                if res.status_code == 200:
                    result = res.json()
                    predictions = pd.DataFrame(result["predictions"])
                    st.dataframe(predictions, use_container_width=True)
                    st.download_button(
                        "Download Predictions",
                        predictions.to_csv(index=False).encode("utf-8"),
                        "sentiment_predictions.csv",
                        "text/csv"
                    )
                else:
                    st.error(res.text)

    except Exception as e:
        st.error(str(e))
