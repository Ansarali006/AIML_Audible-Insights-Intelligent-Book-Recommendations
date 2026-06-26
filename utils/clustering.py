"""
Clustering models: KMeans and DBSCAN.
Assigns each book to a cluster and exposes helpers for cluster inspection.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
import joblib
import os
import logging

logger = logging.getLogger(__name__)

MODELS_DIR = "models"


# ─────────────────────────────────────────────
# Dimensionality reduction (for DBSCAN / plotting)
# ─────────────────────────────────────────────

def reduce_dimensions(tfidf_matrix, n_components: int = 100):
    """Reduce TF-IDF matrix to dense lower-dimensional space via SVD."""
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    reduced = svd.fit_transform(tfidf_matrix)
    return normalize(reduced, norm="l2"), svd


# ─────────────────────────────────────────────
# KMeans
# ─────────────────────────────────────────────

def train_kmeans(
    matrix,
    n_clusters: int = 20,
    random_state: int = 42,
) -> KMeans:
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    km.fit(matrix)
    logger.info(f"KMeans trained with {n_clusters} clusters.")
    return km


def get_cluster_labels_kmeans(km: KMeans, matrix) -> np.ndarray:
    return km.predict(matrix)


# ─────────────────────────────────────────────
# DBSCAN
# ─────────────────────────────────────────────

def train_dbscan(
    reduced_matrix,
    eps: float = 0.5,
    min_samples: int = 5,
) -> DBSCAN:
    db = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine", n_jobs=-1)
    db.fit(reduced_matrix)
    n_clusters = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
    n_noise = list(db.labels_).count(-1)
    logger.info(f"DBSCAN: {n_clusters} clusters, {n_noise} noise points.")
    return db


# ─────────────────────────────────────────────
# Persist / load
# ─────────────────────────────────────────────

def save_model(model, filename: str):
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, filename)
    joblib.dump(model, path)
    logger.info(f"Saved model → {path}")


def load_model(filename: str):
    path = os.path.join(MODELS_DIR, filename)
    return joblib.load(path)


# ─────────────────────────────────────────────
# Cluster summary helpers
# ─────────────────────────────────────────────

def cluster_summary(df: pd.DataFrame, cluster_col: str = "kmeans_cluster") -> pd.DataFrame:
    """Return a per-cluster summary: size, mean rating, top genre."""
    summary = (
        df.groupby(cluster_col)
        .agg(
            size=(cluster_col, "count"),
            avg_rating=("rating", "mean"),
            avg_reviews=("number_of_reviews", "mean"),
        )
        .round(2)
        .reset_index()
        .rename(columns={cluster_col: "cluster"})
        .sort_values("size", ascending=False)
    )
    # Top genre per cluster
    top_genre = (
        df.groupby(cluster_col)["primary_genre"]
        .agg(lambda x: x.value_counts().index[0] if len(x) > 0 else "Unknown")
        .reset_index()
        .rename(columns={cluster_col: "cluster", "primary_genre": "top_genre"})
    )
    return summary.merge(top_genre, on="cluster")


def books_in_cluster(df: pd.DataFrame, cluster_id: int, cluster_col: str = "kmeans_cluster") -> pd.DataFrame:
    """Return all books belonging to a given cluster."""
    return df[df[cluster_col] == cluster_id].sort_values("popularity_score", ascending=False)
