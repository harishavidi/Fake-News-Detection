# 📰 Fake News Detection

An end-to-end Machine Learning project that classifies news articles as **Fake** or **Real** using Natural Language Processing (NLP) and a Flask web application for real-time predictions.

## 🔍 Project Overview

This project builds a complete pipeline — from raw text data to a deployed web app — that detects fake news articles. It uses classic NLP preprocessing (cleaning, tokenization, stopword removal, lemmatization), TF-IDF vectorization, and a suite of machine learning classifiers, with Logistic Regression as the default production model.

## 📊 Dataset

This project uses the **ISOT Fake and Real News Dataset**:

- `Fake.csv` — ~23,502 fake news articles
- `True.csv` — ~21,417 real news articles

Columns: `title`, `text`, `subject`, `date`

Download from Kaggle and place both files in the `dataset/` folder:
- [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
- [Alternative dataset](https://www.kaggle.com/datasets/bhavikjikadara/fake-news-detection)

## ✨ Features

- Full text preprocessing pipeline (cleaning, tokenization, stopword removal, lemmatization/stemming)
- TF-IDF vectorization with unigrams + bigrams
- Multiple ML models: Logistic Regression, Naive Bayes, Passive Aggressive Classifier, Random Forest
- Model comparison and evaluation (accuracy, F1-score, confusion matrix, classification report)
- Saved model artifacts (`.pkl`) for fast inference
- Flask web app with a clean UI for real-time predictions
- JSON API endpoint for programmatic predictions

## 🛠️ Technologies Used

- **Python 3**
- **scikit-learn** — ML models, TF-IDF, evaluation
- **NLTK** — text preprocessing
- **pandas / numpy** — data handling
- **Flask** — web application
- **joblib** — model serialization

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Fake-News-Detection.git
cd Fake-News-Detection

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the dataset and place Fake.csv & True.csv in dataset/

# 5. Preprocess the data
python src/preprocess.py

# 6. Train the model
python src/train.py
# or compare all models and auto-select the best one:
python src/train.py --compare

# 7. Run the web app
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

### Command-line prediction

```bash
python src/predict.py "Breaking: Scientists discover a new planet in our solar system."
```

### API usage

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "Some news article text here..."}'
```

## 📁 Project Structure

```
Fake-News-Detection/
│
├── dataset/
│   ├── Fake.csv
│   └── True.csv
│
├── notebooks/
│   └── Fake_News_Analysis.ipynb
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── predict.py
│   ├── model.py
│   └── utils.py
│
├── models/
│   ├── vectorizer.pkl
│   └── fake_news_model.pkl
│
├── templates/
│   └── index.html
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 📈 Results

| Model                       | Accuracy | F1-score |
|------------------------------|---------|----------|
| Logistic Regression ⭐       | ~0.98   | ~0.98    |
| Naive Bayes                  | ~0.94   | ~0.94    |
| Passive Aggressive Classifier| ~0.99   | ~0.99    |
| Random Forest                | ~0.97   | ~0.97    |

*Run `python src/train.py --compare` to reproduce these results on your machine — exact numbers depend on the dataset split and preprocessing settings.*

## 🖼️ Screenshots

_Add screenshots of the running Flask app here after deployment, e.g. `screenshots/home.png` and `screenshots/result.png`._

## 🚀 Future Improvements

- Add deep learning models (LSTM, BERT) for improved accuracy
- Deploy to Render / Heroku / Railway for public access
- Add source credibility / metadata-based features
- Build a browser extension for in-page fact-checking
- Add explainability (e.g. SHAP/LIME) to show which words drove a prediction

## 📄 License

This project is licensed under the MIT License — feel free to use and modify it.
