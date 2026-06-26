"""
app.py  –  Audible Insights: Intelligent Book Recommendations
Main entry point for the Streamlit multi-page application.
"""

import streamlit as st

st.set_page_config(
    page_title="Audible Insights",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── shared cached resources ──────────────────────────────────────────────────
import joblib
import os
from utils.data_processor import get_clean_dataframe
from utils.nlp_utils import build_model_text, build_tfidf_matrix
from utils.clustering import train_kmeans, reduce_dimensions, train_dbscan
from utils.recommender import ContentBasedRecommender, ClusterBasedRecommender, HybridRecommender

MODELS_DIR = "models"
DATA_PATH  = "data/cleaned_audible_books.csv"


@st.cache_resource(show_spinner="Loading & training models (first run only)…")
def load_all():
    """
    Load or train all models.  Cached for the lifetime of the Streamlit
    server process – subsequent page visits are instantaneous.
    """
    # ── try to load pre-trained artefacts ───────────────────────────────────
    required = [
        "kmeans_model.pkl", "tfidf_vectorizer.pkl",
        "tfidf_matrix.pkl", "processed_df.pkl",
    ]
    if all(os.path.exists(os.path.join(MODELS_DIR, f)) for f in required):
        df         = joblib.load(os.path.join(MODELS_DIR, "processed_df.pkl"))
        tfidf_mat  = joblib.load(os.path.join(MODELS_DIR, "tfidf_matrix.pkl"))
        km         = joblib.load(os.path.join(MODELS_DIR, "kmeans_model.pkl"))
        vectorizer = joblib.load(os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"))
    else:
        # ── train on the fly ─────────────────────────────────────────────
        df = get_clean_dataframe(DATA_PATH)
        df["model_text_processed"] = build_model_text(df)
        tfidf_mat, vectorizer = build_tfidf_matrix(df["model_text_processed"])
        km = train_kmeans(tfidf_mat, n_clusters=20)
        df["kmeans_cluster"] = km.labels_

        # DBSCAN (lightweight – fast enough to do on-the-fly)
        reduced, _ = reduce_dimensions(tfidf_mat, n_components=50)
        db = train_dbscan(reduced, eps=0.45, min_samples=5)
        df["dbscan_cluster"] = db.labels_

        os.makedirs(MODELS_DIR, exist_ok=True)
        joblib.dump(df,         os.path.join(MODELS_DIR, "processed_df.pkl"))
        joblib.dump(tfidf_mat,  os.path.join(MODELS_DIR, "tfidf_matrix.pkl"))
        joblib.dump(km,         os.path.join(MODELS_DIR, "kmeans_model.pkl"))
        joblib.dump(vectorizer, os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"))

    if "kmeans_cluster" not in df.columns:
        df["kmeans_cluster"] = km.predict(tfidf_mat)

    cb  = ContentBasedRecommender(tfidf_mat, df)
    clb = ClusterBasedRecommender(df)
    hyb = HybridRecommender(tfidf_mat, df)

    return df, tfidf_mat, vectorizer, km, cb, clb, hyb


# ── sidebar navigation ───────────────────────────────────────────────────────
st.sidebar.title("🎧 Audible Insights")
st.sidebar.caption("Intelligent Book Recommendations")

page = st.sidebar.radio(
    "Navigate",
    [
        "🏠 Home",
        "📊 EDA & Insights",
        "🔍 Recommend a Book"
    ],
)

# ── load resources once ──────────────────────────────────────────────────────
resources = load_all()
df, tfidf_mat, vectorizer, km, cb, clb, hyb = resources

# ── route pages ─────────────────────────────────────────────────────────────
if page == "🏠 Home":
    from page import home
    home.render(df)

elif page == "📊 EDA & Insights":
    from page import eda
    eda.render(df)

elif page == "🔍 Recommend a Book":
    from page import recommendations
    recommendations.render(df, cb, clb, hyb)
