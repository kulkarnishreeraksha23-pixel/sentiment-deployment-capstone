import pandas as pd
import re
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# ============================================================
# DATASET
# ============================================================

data = [

    # POSITIVE
    ("I love this app", "positive"),
    ("This app is amazing", "positive"),
    ("This app is excellent", "positive"),
    ("This app is very good", "positive"),
    ("This app is useful", "positive"),
    ("Great app", "positive"),
    ("Nice application", "positive"),
    ("Amazing experience", "positive"),
    ("I am happy with this app", "positive"),
    ("This update is awesome", "positive"),
    ("This app is fire", "positive"),
    ("This app is lit", "positive"),
    ("This app is dope", "positive"),
    ("This app slaps", "positive"),
    ("Big W update", "positive"),
    ("This feature is fantastic", "positive"),
    ("I enjoyed using this app", "positive"),
    ("The service was quick", "positive"),
    ("The food was delicious", "positive"),
    ("I feel great today", "positive"),
    ("Not bad at all", "positive"),
    ("This is better than expected", "positive"),

    # NEGATIVE
    ("I hate this app", "negative"),
    ("This app is terrible", "negative"),
    ("Worst app ever", "negative"),
    ("This app is trash", "negative"),
    ("This app is broken", "negative"),
    ("This app is bad", "negative"),
    ("Very poor application", "negative"),
    ("The service was slow", "negative"),
    ("I am disappointed", "negative"),
    ("This update ruined everything", "negative"),
    ("This feature is useless", "negative"),
    ("This app is annoying", "negative"),
    ("This movie is boring", "negative"),
    ("This experience was awful", "negative"),
    ("I regret using this app", "negative"),
    ("Big L update", "negative"),
    ("Common L update", "negative"),
    ("This app fell off", "negative"),
    ("This is cringe", "negative"),
    ("I am sad today", "negative"),
    ("Not worth it", "negative"),
    ("This app is not good", "negative"),

    # NEUTRAL
    ("The app was launched today", "neutral"),
    ("I opened the application", "neutral"),
    ("The update was released today", "neutral"),
    ("This app is average", "neutral"),
    ("This is okay", "neutral"),
    ("The app version is 2.0", "neutral"),
    ("The meeting starts at 5 PM", "neutral"),
    ("The event is scheduled for Monday", "neutral"),
    ("The service is available now", "neutral"),
    ("I downloaded the app", "neutral"),
    ("The app has a login page", "neutral"),
    ("This is an application", "neutral"),
    ("The company posted an update", "neutral"),
    ("The feature is available", "neutral"),
    ("This app is mid", "neutral"),
    ("It is fine", "neutral"),
    ("Nothing special", "neutral"),
    ("The system shows a message", "neutral"),
    ("Trying this app now", "neutral"),
    ("Just checking the app", "neutral")

]

df = pd.DataFrame(data, columns=["text", "sentiment"])

# ============================================================
# CLEANING
# ============================================================

def normalize_text(text):

    text = str(text).lower()

    replacements = {
        "🔥": " fire ",
        "❤️": " love ",
        "😍": " amazing ",
        "😊": " happy ",
        "😭": " sad ",
        "😡": " angry ",
        "💀": " bad "
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    text = re.sub(r"http\\S+|www\\S+", " ", text)
    text = re.sub(r"@\\w+", " ", text)
    text = re.sub(r"#", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\\s]", " ", text)
    text = re.sub(r"\\s+", " ", text).strip()

    return text

df["clean_text"] = df["text"].apply(normalize_text)

# ============================================================
# SPLIT
# ============================================================

X = df["clean_text"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ============================================================
# VECTORIZER
# ============================================================

vectorizer = FeatureUnion([
    (
        "word_features",
        TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 3),
            lowercase=True
        )
    ),
    (
        "char_features",
        TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            lowercase=True
        )
    )
])

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ============================================================
# MODEL
# ============================================================

model = LogisticRegression(
    max_iter=5000,
    class_weight="balanced"
)

model.fit(X_train_vec, y_train)

# ============================================================
# EVALUATION
# ============================================================

y_pred = model.predict(X_test_vec)

print("Accuracy:", accuracy_score(y_test, y_pred))
print()
print(classification_report(y_test, y_pred))

# ============================================================
# TEST PREDICTIONS
# ============================================================

tests = [
    "This app is amazing",
    "I love this app",
    "Great app",
    "This app is terrible",
    "Worst app ever",
    "This app is average",
    "The app was launched today"
]

print("\nSample Predictions:\n")

for text in tests:

    clean = normalize_text(text)

    vec = vectorizer.transform([clean])

    pred = model.predict(vec)[0]

    print(f"{text}  ==>  {pred}")

# ============================================================
# SAVE MODEL
# ============================================================

os.makedirs("model", exist_ok=True)

joblib.dump(
    model,
    "model/sentiment_model.pkl"
)

joblib.dump(
    vectorizer,
    "model/vectorizer.pkl"
)

print("\nModel Saved Successfully")
print("Vectorizer Saved Successfully")