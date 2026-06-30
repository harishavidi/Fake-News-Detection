"""
train.py
--------
Trains and evaluates multiple models on the processed dataset, then saves
the best-performing model and the TF-IDF vectorizer to disk.

Usage:
    python src/train.py
    python src/train.py --model random_forest
    python src/train.py --compare        # train & compare all models
"""

import argparse
import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split

from model import get_default_model_name, get_models

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "processed.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "vectorizer.pkl")
MODEL_PATH = os.path.join(MODELS_DIR, "fake_news_model.pkl")


def load_processed_data() -> pd.DataFrame:
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"{DATASET_PATH} not found. Run `python src/preprocess.py` first."
        )
    return pd.read_csv(DATASET_PATH)


def vectorize(X_train, X_test, max_features=5000):
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    return vectorizer, X_train_vec, X_test_vec


def evaluate(model, X_test_vec, y_test, name="model"):
    preds = model.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    print(f"\n--- {name} ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, preds))
    print("Classification report:")
    print(classification_report(y_test, preds, target_names=["Fake", "Real"]))
    return acc, f1


def main():
    parser = argparse.ArgumentParser(description="Train fake news detection model.")
    parser.add_argument(
        "--model",
        default=get_default_model_name(),
        choices=list(get_models().keys()),
        help="Which model to train and save (ignored if --compare is set).",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Train all models, compare them, and save the best one.",
    )
    parser.add_argument("--max-features", type=int, default=5000)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)

    df = load_processed_data()
    X = df["clean_text"].astype(str)
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )

    print("Vectorizing text with TF-IDF...")
    vectorizer, X_train_vec, X_test_vec = vectorize(
        X_train, X_test, max_features=args.max_features
    )

    models = get_models()

    if args.compare:
        results = {}
        trained_models = {}
        for name, model in models.items():
            print(f"\nTraining {name}...")
            model.fit(X_train_vec, y_train)
            acc, f1 = evaluate(model, X_test_vec, y_test, name=name)
            results[name] = f1
            trained_models[name] = model

        best_name = max(results, key=results.get)
        best_model = trained_models[best_name]
        print(f"\nBest model: {best_name} (F1 = {results[best_name]:.4f})")
    else:
        best_name = args.model
        best_model = models[best_name]
        print(f"\nTraining {best_name}...")
        best_model.fit(X_train_vec, y_train)
        evaluate(best_model, X_test_vec, y_test, name=best_name)

    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(best_model, MODEL_PATH)
    print(f"\nSaved vectorizer to {VECTORIZER_PATH}")
    print(f"Saved model ({best_name}) to {MODEL_PATH}")


if __name__ == "__main__":
    main()
