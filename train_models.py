"""
train_models.py
───────────────
One-shot script that:
  1. Loads & cleans the dataset
  2. Builds NLP features (TF-IDF)
  3. Trains KMeans + DBSCAN clustering
  4. Evaluates all three recommenders
  5. Persists artefacts to ./models/

Run:  python train_models.py
"""

import os
import logging
import joblib
import numpy as np

from utils.data_processor import get_clean_dataframe
from utils.nlp_utils import build_model_text, build_tfidf_matrix
from utils.clustering import (
    reduce_dimensions,
    train_kmeans,
    train_dbscan,
    cluster_summary,
    save_model,
)
from utils.recommender import (
    ContentBasedRecommender,
    ClusterBasedRecommender,
    HybridRecommender,
    evaluate_recommender,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = "models"
N_CLUSTERS  = 20


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    # ── 1. Load & clean ────────────────────────────────────────────────────
    logger.info("Loading and cleaning dataset …")
    df = get_clean_dataframe("data/cleaned_audible_books.csv")
    logger.info(f"  {len(df):,} books ready for modelling")

    # ── 2. NLP features ────────────────────────────────────────────────────
    logger.info("Building TF-IDF matrix …")
    df["model_text_processed"] = build_model_text(df)
    tfidf_matrix, vectorizer = build_tfidf_matrix(df["model_text_processed"])

    # ── 3. KMeans ──────────────────────────────────────────────────────────
    logger.info(f"Training KMeans (k={N_CLUSTERS}) …")
    km_model = train_kmeans(tfidf_matrix, n_clusters=N_CLUSTERS)
    df["kmeans_cluster"] = km_model.labels_

    # ── 4. DBSCAN (on SVD-reduced dense matrix) ────────────────────────────
    logger.info("Training DBSCAN …")
    reduced, svd_model = reduce_dimensions(tfidf_matrix, n_components=50)
    db_model = train_dbscan(reduced, eps=0.45, min_samples=5)
    df["dbscan_cluster"] = db_model.labels_

    # ── 5. Persist artefacts ───────────────────────────────────────────────
    logger.info("Saving artefacts …")
    save_model(km_model,   "kmeans_model.pkl")
    save_model(db_model,   "dbscan_model.pkl")
    save_model(svd_model,  "svd_model.pkl")
    save_model(vectorizer, "tfidf_vectorizer.pkl")
    save_model(tfidf_matrix, "tfidf_matrix.pkl")
    save_model(df,         "processed_df.pkl")

    # ── 6. Evaluation ──────────────────────────────────────────────────────
    logger.info("Evaluating recommenders …")

    cb  = ContentBasedRecommender(tfidf_matrix, df)
    clb = ClusterBasedRecommender(df)
    hyb = HybridRecommender(tfidf_matrix, df)

    for name, rec in [("Content-Based", cb), ("Cluster-Based", clb), ("Hybrid", hyb)]:
        metrics = evaluate_recommender(rec, df, sample_size=100, k=10)
        logger.info(f"  {name:20s}  {metrics}")

    # ── 7. Cluster summary ─────────────────────────────────────────────────
    summary = cluster_summary(df)
    logger.info(f"\nCluster summary (top 5):\n{summary.head()}\n")

    logger.info("✅  Training complete!  All models saved to ./models/")


if __name__ == "__main__":
    main()
