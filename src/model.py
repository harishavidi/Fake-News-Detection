"""
model.py
--------
Defines the candidate machine learning models for fake news classification.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB


def get_models() -> dict:
    """Return a dictionary of model name -> unfitted estimator instance."""
    return {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "naive_bayes": MultinomialNB(),
        "passive_aggressive": PassiveAggressiveClassifier(max_iter=1000, random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=None, n_jobs=-1, random_state=42
        ),
    }


def get_default_model_name() -> str:
    """The recommended default model (best balance of speed + accuracy)."""
    return "logistic_regression"
