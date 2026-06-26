"""
Data loading, cleaning, and preprocessing utilities.
"""

import pandas as pd
import numpy as np
import re
import logging

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────

def load_data(path: str = "data/cleaned_audible_books.csv") -> pd.DataFrame:
    """Load the Audible dataset from CSV."""
    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df):,} rows × {len(df.columns)} columns")
    return df


# ─────────────────────────────────────────────
# Cleaning helpers
# ─────────────────────────────────────────────

_JUNK_DESCRIPTIONS = {
    "no description available",
    "oops! it's rush hour and traffic is piling up on that page.",
}


def _is_junk_description(text: str) -> bool:
    if not isinstance(text, str):
        return True
    lower = text.lower().strip()
    return any(lower.startswith(junk) for junk in _JUNK_DESCRIPTIONS)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pipeline:
      1. Drop full duplicates
      2. Normalise column types
      3. Replace sentinel values with NaN
      4. Fill / impute missing values
      5. Clean text fields
      6. Engineer extra columns
    """
    df = df.copy()

    # ── 1. Drop exact duplicates ────────────────────────────────────────────
    before = len(df)
    df.drop_duplicates(subset=["book_name", "author"], inplace=True)
    logger.info(f"Dropped {before - len(df)} duplicate rows")

    # ── 2. Normalise types ──────────────────────────────────────────────────
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["number_of_reviews"] = pd.to_numeric(df["number_of_reviews"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["listening_minutes"] = pd.to_numeric(df["listening_minutes"], errors="coerce")

    # ── 3. Replace sentinel –1 with NaN ────────────────────────────────────
    for col in ["listening_time", "ranks_and_genre", "listening_minutes"]:
        if col in df.columns:
            df[col] = df[col].replace({-1: np.nan, "-1": np.nan})

    # ── 4. Fill / impute ────────────────────────────────────────────────────
    df["rating"].fillna(df["rating"].median(), inplace=True)
    df["number_of_reviews"].fillna(0, inplace=True)
    df["price"].fillna(df["price"].median(), inplace=True)
    df["primary_genre"].fillna("Unknown", inplace=True)
    df["author"].fillna("Unknown Author", inplace=True)

    # Replace junk descriptions
    df["description"] = df["description"].apply(
        lambda x: np.nan if _is_junk_description(x) else x
    )
    df["description"].fillna("No description available", inplace=True)

    # ── 5. Clean text ───────────────────────────────────────────────────────
    df["book_name_clean"] = df["book_name"].apply(_clean_title)
    df["author_clean"] = df["author"].apply(_clean_author)
    df["description_clean"] = df["description"].apply(_clean_description)

    # ── 6. Feature engineering ──────────────────────────────────────────────
    df["listening_hours"] = (
        df.get("listening_minutes", pd.Series(dtype=float)) / 60
    ).round(2)

    df["popularity_score"] = (
        df["rating"] * np.log1p(df["number_of_reviews"])
    ).round(4)

    df["price_category"] = pd.cut(
        df["price"],
        bins=[0, 200, 500, 1000, np.inf],
        labels=["Budget", "Mid-range", "Premium", "Luxury"],
        right=False,
    )

    logger.info(f"Cleaned dataset: {len(df):,} rows")
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
# Text cleaners
# ─────────────────────────────────────────────

def _clean_title(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"[\"']", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _clean_author(text: str) -> str:
    if not isinstance(text, str):
        return "Unknown"
    text = re.sub(r"\bPhD\b|\bDr\.\b|\bMD\b", "", text, flags=re.IGNORECASE)
    return text.strip()


def _clean_description(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)          # strip HTML
    text = re.sub(r"[^a-zA-Z0-9\s.,!?'-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ─────────────────────────────────────────────
# Convenience loader (cached by Streamlit)
# ─────────────────────────────────────────────

def get_clean_dataframe(path: str = "data/cleaned_audible_books.csv") -> pd.DataFrame:
    """One-stop shop: load + clean."""
    return clean_data(load_data(path))
