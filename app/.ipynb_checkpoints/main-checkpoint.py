from flask import Flask, request, jsonify
import joblib
import os
import re

app = Flask(__name__)

# ============================================================
# LOAD MODEL + VECTORIZER
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "..", "model", "sentiment_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "..", "model", "vectorizer.pkl")

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):
    text = str(text).lower()

    replacements = {
        "don't": "do not",
        "dont": "do not",
        "doesn't": "does not",
        "doesnt": "does not",
        "can't": "can not",
        "cant": "can not",
        "won't": "will not",
        "wont": "will not",
        "isn't": "is not",
        "isnt": "is not",
        "aren't": "are not",
        "arent": "are not",
        "u": "you",
        "ur": "your",
        "ngl": "not gonna lie",
        "fr": "for real",

        # emojis
        "🔥": " fire ",
        "❤️": " love ",
        "😍": " amazing ",
        "😊": " happy ",
        "👏": " great ",
        "😡": " angry ",
        "😭": " sad ",
        "😤": " angry ",
        "😒": " annoyed ",
        "💀": " bad ",
        "😐": " neutral "
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text

# ============================================================
# RULE BASED SENTIMENT
# ============================================================

def rule_based_sentiment(text):

    text_lower = str(text).lower().strip()

    # ---------- NEUTRAL ----------
    neutral_rules = [
        "not that good",
        "not that great",
        "mid",
        "average",
        "okay",
        "fine",
        "nothing special",
        "it is what it is",
        "released today",
        "available",
        "downloaded",
        "opened the app",
        "version",
        "launched",
        "meeting starts",
        "match begins",
        "event is scheduled",
        "posted an update",
        "official updates",
        "announcements",
        "uploaded today",
        "starts at",
        "scheduled for"
    ]

    # ---------- NEGATIVE ----------
    negative_rules = [
        "do not love",
        "dont love",
        "don't love",
        "not love",

        "do not like",
        "dont like",
        "don't like",

        "not good",
        "not useful",
        "not happy",
        "not that happy",
        "not very happy",
        "not really happy",
        "not satisfied",
        "not working",
        "does not work",
        "not worth",

        "expected better",

        "common l",
        "big l",

        "trash",
        "terrible",
        "worst",
        "broken",
        "useless",
        "ruined",
        "hate",
        "cringe",
        "annoying",
        "flop"
    ]

    # ---------- POSITIVE ----------
    positive_rules = [
        "not bad",
        "not terrible",
        "not disappointed",
        "not the worst",

        "better than expected",
        "actually good",

        "fire",
        "lit",
        "dope",
        "slaps",
        "good",
        "happy",
        "love",

        "big w",
        "w update",
        "this is a w",

        "goated",
        "peak",
        "good vibes"
    ]

    # ORDER MATTERS

    # Neutral first
    for phrase in neutral_rules:
        if phrase in text_lower:
            return "neutral"

    # Negative second
    for phrase in negative_rules:
        if phrase in text_lower:
            return "negative"

    # Positive third
    for phrase in positive_rules:
        if phrase in text_lower:
            return "positive"

    return None

# ============================================================
# ROUTES
# ============================================================

@app.route("/")
def home():
    return jsonify({
        "message": "Twitter Sentiment Analyzer API Running",
        "status": "success"
    })

@app.route("/health")
def health():
    return jsonify({
        "status": "ok"
    })

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        if data is None:
            return jsonify({"error": "Invalid JSON"}), 400

        if "text" not in data:
            return jsonify({"error": "Missing text field"}), 400

        text = data["text"]

        if not isinstance(text, str):
            return jsonify({"error": "Text must be string"}), 400

        if text.strip() == "":
            return jsonify({"error": "Empty text"}), 400

        # RULE BASED
        rule_prediction = rule_based_sentiment(text)

        if rule_prediction is not None:
            return jsonify({
                "input_text": text,
                "prediction": rule_prediction,
                "source": "rule_based"
            })

        # ML MODEL
        clean_text = normalize_text(text)

        vector = vectorizer.transform([clean_text])

        prediction = model.predict(vector)[0]

        return jsonify({
            "input_text": text,
            "clean_text": clean_text,
            "prediction": prediction,
            "source": "ml_model"
        })

    except Exception as e:

        return jsonify({
            "error": "Prediction failed",
            "details": str(e)
        }), 500

# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    app.run(
        debug=True,
        host="0.0.0.0",
        port=5000
    )