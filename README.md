# Twitter Sentiment Analyzer Deployment

This is an end-to-end machine learning deployment project.  
The application predicts whether a tweet or short sentence is **positive, negative, or neutral**.

---

## Features

- Positive, Negative, and Neutral sentiment classification
- Handles normal English sentences
- Handles Twitter/X-style short text
- Handles emojis and Gen Z slang
- Handles negation phrases such as "not good", "not bad", and "not that good"
- Flask backend API
- Streamlit frontend interface
- Batch CSV prediction with common tweet text column names
- Model serialization using Joblib
- Docker-ready project structure

---

## Technologies Used

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Flask
- Streamlit
- Joblib
- Docker

---

## Project Structure

```text
sentiment-deployment-capstone/
│
├── app/
│   ├── main.py              # Flask API backend
│   └── frontend.py          # Streamlit UI
│
├── model/
│   ├── sentiment_model.pkl  # Trained ML model
│   └── vectorizer.pkl       # TF-IDF vectorizer
│
├── train_model.py          # Model training script
├── requirements.txt        # Dependencies
├── Dockerfile              # Container setup
└── README.md               # Project documentation
```

## Batch CSV Prediction

The Streamlit app can analyze up to 100 rows from a CSV file. Supported text
columns are `text`, `tweet`, `tweet_text`, `full_text`, `content`, and
`message`, matching common Twitter/X export formats.

The Flask API also exposes `POST /predict-batch`:

```json
{
  "texts": ["Great launch", "This update is confusing"]
}
```
