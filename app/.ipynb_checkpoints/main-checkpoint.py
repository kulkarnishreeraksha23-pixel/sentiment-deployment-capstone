from flask import Flask, request, jsonify
import joblib
import os
import re
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "..", "model", "sentiment_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "..", "model", "vectorizer.pkl")

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

@app.route("/")
def home():
    return jsonify({"message": "Twitter Sentiment Analyzer API Running", "status": "success"})

@app.route("/health")
def health():
    return jsonify({"status": "ok"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)

        if not data or "text" not in data:
            return jsonify({"error": "Invalid input"}), 400

        text = data["text"]

        clean_text = normalize_text(text)
        vector = vectorizer.transform([clean_text])
        prediction = model.predict(vector)[0]

        return jsonify({
            "input_text": text,
            "prediction": prediction,
            "source": "ml_model"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)