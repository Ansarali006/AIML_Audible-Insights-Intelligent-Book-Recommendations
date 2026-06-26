"""
Recommendation models:
  1. Content-Based Filtering  – cosine similarity on TF-IDF
  2. Cluster-Based            – books from the same KMeans cluster
  3. Hybrid                   – weighted blend of both
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import issparse
import logging

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _book_index(df: pd.DataFrame, book_name: str) -> int | None:
    """Return integer index of a book by name (case-insensitive partial match)."""
    mask = df["book_name"].str.lower().str.contains(book_name.lower(), na=False)
    hits = df[mask]
    if hits.empty:
        return None
    return hits.index[0]


def _format_results(df: pd.DataFrame, indices: list[int], scores: list[float]) -> pd.DataFrame:
    result = df.loc[indices, ["book_name", "author", "primary_genre", "rating",
                               "number_of_reviews", "price", "description"]].copy()
    result["score"] = np.round(scores, 4)
    return result.reset_index(drop=True)


# ─────────────────────────────────────────────
# 1. Content-Based Filtering
# ─────────────────────────────────────────────

class ContentBasedRecommender:
    """
    Recommends books similar to a query book using cosine similarity
    on the TF-IDF feature matrix.
    """

    def __init__(self, tfidf_matrix, df: pd.DataFrame):
        self.matrix = tfidf_matrix
        self.df = df.reset_index(drop=True)

    def recommend(
        self,
        book_name: str,
        top_n: int = 10,
        genre_filter: str | None = None,
    ) -> pd.DataFrame:
        idx = _book_index(self.df, book_name)
        if idx is None:
            logger.warning(f"Book '{book_name}' not found.")
            return pd.DataFrame()

        book_vec = self.matrix[idx]
        if issparse(book_vec):
            book_vec = book_vec.toarray()

        sims = cosine_similarity(book_vec, self.matrix).flatten()
        sims[idx] = -1  # exclude query book

        candidate_df = self.df.copy()
        if genre_filter and genre_filter != "All":
            genre_mask = candidate_df["primary_genre"].str.lower() == genre_filter.lower()
            sims[~genre_mask.values] = -1

        top_idx = sims.argsort()[::-1][:top_n]
        top_scores = sims[top_idx]
        return _format_results(self.df, list(top_idx), list(top_scores))

    def recommend_by_genre(self, genre: str, top_n: int = 10) -> pd.DataFrame:
        """Return top-rated books in a genre (no reference book needed)."""
        mask = self.df["primary_genre"].str.lower() == genre.lower()
        subset = self.df[mask].sort_values("popularity_score", ascending=False).head(top_n)
        return subset[["book_name", "author", "primary_genre", "rating",
                        "number_of_reviews", "price", "description"]].reset_index(drop=True)



# ─────────────────────────────────────────────
# 2. Cluster-Based Recommender
# ─────────────────────────────────────────────

class ClusterBasedRecommender:
    """
    Recommends books from the same KMeans cluster as a query book,
    sorted by popularity score.
    """

    def __init__(self, df: pd.DataFrame, cluster_col: str = "kmeans_cluster"):
        self.df = df.reset_index(drop=True)
        self.cluster_col = cluster_col

    def recommend(self, book_name: str, top_n: int = 10) -> pd.DataFrame:
        idx = _book_index(self.df, book_name)
        if idx is None:
            logger.warning(f"Book '{book_name}' not found.")
            return pd.DataFrame()

        cluster_id = self.df.loc[idx, self.cluster_col]
        mask = (self.df[self.cluster_col] == cluster_id) & (self.df.index != idx)
        result = (
            self.df[mask]
            .sort_values("popularity_score", ascending=False)
            .head(top_n)
        )
        scores = result["popularity_score"].tolist()
        return _format_results(self.df, list(result.index), scores)

    def recommend_by_genre(self, genre: str, top_n: int = 10) -> pd.DataFrame:
        mask = self.df["primary_genre"].str.lower() == genre.lower()
        return (
            self.df[mask]
            .sort_values("popularity_score", ascending=False)
            .head(top_n)[["book_name", "author", "primary_genre", "rating",
                           "number_of_reviews", "price", "description"]]
            .reset_index(drop=True)
        )


# ─────────────────────────────────────────────
# 3. Hybrid Recommender
# ─────────────────────────────────────────────

class HybridRecommender:
    """
    Blends content-based cosine scores with cluster membership bonus
    and a popularity signal.

    final_score = α * cosine_sim + β * cluster_bonus + γ * norm_popularity
    """

    def __init__(
        self,
        tfidf_matrix,
        df: pd.DataFrame,
        cluster_col: str = "kmeans_cluster",
        alpha: float = 0.6,
        beta: float = 0.3,
        gamma: float = 0.1,
    ):
        self.matrix = tfidf_matrix
        self.df = df.reset_index(drop=True)
        self.cluster_col = cluster_col
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        # Normalise popularity score to [0, 1]
        pop = self.df["popularity_score"].values.astype(float)
        pop_range = pop.max() - pop.min()
        self.norm_pop = (pop - pop.min()) / (pop_range if pop_range > 0 else 1)

    def recommend(self, book_name: str, top_n: int = 10) -> pd.DataFrame:
        idx = _book_index(self.df, book_name)
        if idx is None:
            logger.warning(f"Book '{book_name}' not found.")
            return pd.DataFrame()

        # Content similarity
        book_vec = self.matrix[idx]
        if issparse(book_vec):
            book_vec = book_vec.toarray()
        cosine_sims = cosine_similarity(book_vec, self.matrix).flatten()
        cosine_sims[idx] = -1

        # Cluster bonus
        cluster_id = self.df.loc[idx, self.cluster_col]
        cluster_bonus = (self.df[self.cluster_col] == cluster_id).astype(float).values

        # Combined score
        combined = (
            self.alpha * cosine_sims
            + self.beta * cluster_bonus
            + self.gamma * self.norm_pop
        )
        combined[idx] = -1

        top_idx = combined.argsort()[::-1][:top_n]
        top_scores = combined[top_idx]
        return _format_results(self.df, list(top_idx), list(top_scores))


# ─────────────────────────────────────────────
# Evaluation helpers
# ─────────────────────────────────────────────

def precision_at_k(recommended: list, relevant: list, k: int = 10) -> float:
    """Precision@K: fraction of top-K recommendations that are relevant."""
    top_k = recommended[:k]
    hits = len(set(top_k) & set(relevant))
    return hits / k if k > 0 else 0.0


def recall_at_k(recommended: list, relevant: list, k: int = 10) -> float:
    """Recall@K: fraction of relevant items found in top-K."""
    top_k = recommended[:k]
    hits = len(set(top_k) & set(relevant))
    return hits / len(relevant) if relevant else 0.0


def evaluate_recommender(recommender, df: pd.DataFrame, sample_size: int = 50, k: int = 10):
    """
    Lightweight offline evaluation.
    Uses same-genre books as proxy for 'relevant' items.
    """
    sample = df.dropna(subset=["primary_genre"]).sample(
        min(sample_size, len(df)), random_state=42
    )
    precisions, recalls = [], []

    for _, row in sample.iterrows():
        book = row["book_name"]
        genre = row["primary_genre"]

        # Ground truth: books in same genre (excluding the query book)
        relevant_books = df[
            (df["primary_genre"] == genre) & (df["book_name"] != book)
        ]["book_name"].tolist()

        if not relevant_books:
            continue

        recs = recommender.recommend(book, top_n=k)
        if recs.empty:
            continue

        rec_titles = recs["book_name"].tolist()
        precisions.append(precision_at_k(rec_titles, relevant_books, k))
        recalls.append(recall_at_k(rec_titles, relevant_books, k))

    return {
        f"precision@{k}": round(np.mean(precisions), 4) if precisions else 0,
        f"recall@{k}": round(np.mean(recalls), 4) if recalls else 0,
        "samples_evaluated": len(precisions),
    }
