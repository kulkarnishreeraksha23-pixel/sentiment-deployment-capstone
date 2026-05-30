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