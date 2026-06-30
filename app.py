"""
app.py
------
Flask web application for the Fake News Detection project.
Provides a simple UI (text box + predict button) and a JSON API endpoint.

Usage:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import os
import sys

from flask import Flask, jsonify, render_template, request

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from predict import predict_news  # noqa: E402

app = Flask(__name__)


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", result=None, news_text="")


@app.route("/predict", methods=["POST"])
def predict():
    news_text = request.form.get("news_text", "").strip()

    if not news_text:
        return render_template(
            "index.html",
            result=None,
            error="Please enter some news text to analyze.",
            news_text=news_text,
        )

    try:
        result = predict_news(news_text)
    except FileNotFoundError as e:
        return render_template(
            "index.html", result=None, error=str(e), news_text=news_text
        )

    return render_template("index.html", result=result, news_text=news_text)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API endpoint: POST {"text": "..."} -> {"label": ..., "confidence": ...}"""
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "Field 'text' is required."}), 400

    try:
        result = predict_news(text)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True)
