"""
predict.py
----------
Loads the trained model + vectorizer and predicts whether a piece of
news text is Fake or Real.

Usage:
    python src/predict.py "Some news article text here..."
"""

import argparse
import os
import sys

import joblib

from utils import preprocess_text

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
MODELS_DIR = os.path.join(BASE_DIR, "models")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "vectorizer.pkl")
MODEL_PATH = os.path.join(MODELS_DIR, "fake_news_model.pkl")

_vectorizer = None
_model = None


def load_artifacts():
    """Load the vectorizer and model from disk (cached after first call)."""
    global _vectorizer, _model
    if _vectorizer is None or _model is None:
        if not os.path.exists(VECTORIZER_PATH) or not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "Model artifacts not found. Run `python src/train.py` first "
                "to train and save the model."
            )
        _vectorizer = joblib.load(VECTORIZER_PATH)
        _model = joblib.load(MODEL_PATH)
    return _vectorizer, _model


def predict_news(text: str) -> dict:
    """
    Predict whether a news article is Fake or Real.

    Returns a dict: {"label": "Fake"/"Real", "confidence": float or None}
    """
    vectorizer, model = load_artifacts()

    cleaned = preprocess_text(text)
    vec = vectorizer.transform([cleaned])

    pred = model.predict(vec)[0]
    label = "Real" if pred == 1 else "Fake"

    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vec)[0]
        confidence = float(max(proba))
    elif hasattr(model, "decision_function"):
        # Passive Aggressive: convert decision score to a pseudo-confidence
        score = model.decision_function(vec)[0]
        confidence = float(1 / (1 + pow(2.71828, -abs(score))))

    return {"label": label, "confidence": confidence}


def main():
    parser = argparse.ArgumentParser(description="Predict if news text is Fake or Real.")
    parser.add_argument("text", nargs="?", help="News text to classify.")
    args = parser.parse_args()

    text = args.text
    if not text:
        print("Enter the news article text (press Enter when done):")
        text = sys.stdin.readline().strip()

    if not text:
        print("No text provided.")
        sys.exit(1)

    result = predict_news(text)
    conf_str = f" (confidence: {result['confidence']:.2%})" if result["confidence"] else ""
    print(f"\nPrediction: {result['label']}{conf_str}")


if __name__ == "__main__":
    main()
