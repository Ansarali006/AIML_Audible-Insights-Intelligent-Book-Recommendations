"""
NLP utilities: TF-IDF vectorisation, text feature extraction.
"""

import re
import numpy as np
import pandas as pd
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

# Download required NLTK assets on first use (safe to call repeatedly)
def _ensure_nltk():
    for resource in ["stopwords", "punkt", "wordnet"]:
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


# ─────────────────────────────────────────────
# Text preprocessing
# ─────────────────────────────────────────────

def preprocess_text(text: str) -> str:
    """Lowercase, remove punctuation, strip stopwords, apply simple stemming."""
    _ensure_nltk()
    from nltk.corpus import stopwords

    stop_words = set(stopwords.words("english"))
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    return " ".join(tokens)


# ─────────────────────────────────────────────
# Build model_text column
# ─────────────────────────────────────────────

def build_model_text(df: pd.DataFrame) -> pd.Series:
    """
    Combine title, author, genre, and description into one rich text field.
    Weights: genre > description > title > author (by repetition).
    """
    def _combine(row):
        genre = str(row.get("primary_genre", "")) * 3   # amplify genre signal
        desc  = str(row.get("description_clean", ""))
        title = str(row.get("book_name_clean", ""))
        author = str(row.get("author_clean", ""))
        return f"{genre} {genre} {desc} {title} {author}"

    return df.apply(_combine, axis=1).apply(preprocess_text)


# ─────────────────────────────────────────────
# TF-IDF matrix
# ─────────────────────────────────────────────

def build_tfidf_matrix(
    texts: pd.Series,
    max_features: int = 5000,
    ngram_range: tuple = (1, 2),
):
    """
    Fit a TF-IDF vectoriser and return (matrix, vectoriser).
    Matrix is L2-normalised row-wise for cosine similarity.
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=2,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(texts)
    matrix = normalize(matrix, norm="l2")
    return matrix, vectorizer


# ─────────────────────────────────────────────
# Keyword extraction
# ─────────────────────────────────────────────

def extract_top_keywords(text: str, vectorizer: TfidfVectorizer, top_n: int = 10):
    """Return the top-N TF-IDF keywords for a single text string."""
    processed = preprocess_text(text)
    vec = vectorizer.transform([processed])
    feature_names = np.array(vectorizer.get_feature_names_out())
    scores = vec.toarray().flatten()
    top_idx = scores.argsort()[::-1][:top_n]
    return [(feature_names[i], round(float(scores[i]), 4)) for i in top_idx if scores[i] > 0]
