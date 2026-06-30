"""
utils.py
--------
Helper functions for text cleaning, tokenization, and stopword removal.
"""

import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize


def download_nltk_resources():
    """Download required NLTK resources if not already present."""
    resources = [
        "punkt",
        "punkt_tab",
        "stopwords",
        "wordnet",
        "omw-1.4",
    ]
    for resource in resources:
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(resource, quiet=True)


download_nltk_resources()

STOPWORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()
LEMMATIZER = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """
    Lowercase, remove URLs, HTML tags, punctuation, digits, and
    extra whitespace from a piece of text.
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)        # URLs
    text = re.sub(r"<.*?>", " ", text)                         # HTML tags
    text = re.sub(r"\d+", " ", text)                           # digits
    text = text.translate(str.maketrans("", "", string.punctuation))  # punctuation
    text = re.sub(r"\s+", " ", text).strip()                   # extra whitespace
    return text


def remove_stopwords(tokens: list) -> list:
    """Remove English stopwords from a list of tokens."""
    return [t for t in tokens if t not in STOPWORDS and len(t) > 2]


def tokenize(text: str) -> list:
    """Tokenize text into words."""
    return word_tokenize(text)


def stem_tokens(tokens: list) -> list:
    """Apply Porter stemming to a list of tokens."""
    return [STEMMER.stem(t) for t in tokens]


def lemmatize_tokens(tokens: list) -> list:
    """Apply WordNet lemmatization to a list of tokens."""
    return [LEMMATIZER.lemmatize(t) for t in tokens]


def preprocess_text(text: str, use_lemmatization: bool = True) -> str:
    """
    Full preprocessing pipeline applied to a single string:
    clean -> tokenize -> remove stopwords -> stem/lemmatize -> rejoin.
    """
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    tokens = remove_stopwords(tokens)

    if use_lemmatization:
        tokens = lemmatize_tokens(tokens)
    else:
        tokens = stem_tokens(tokens)

    return " ".join(tokens)
