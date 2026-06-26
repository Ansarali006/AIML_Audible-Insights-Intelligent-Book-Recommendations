"""
pages/recommendations.py  –  Interactive recommendation interface
"""

import streamlit as st
import pandas as pd
from utils.recommender import (
    ContentBasedRecommender,
    ClusterBasedRecommender,
    HybridRecommender,
)


def _show_results(recs: pd.DataFrame):
    if recs.empty:
        st.warning("No recommendations found. Try a different book or genre.")
        return

    for _, row in recs.iterrows():
        with st.container(border=True):
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"**{row['book_name']}**")
                st.caption(f"✍️ {row['author']}  |  🏷️ {row['primary_genre']}")
                desc = str(row.get("description", ""))
                if desc and desc != "No description available":
                    st.write(desc[:280] + ("…" if len(desc) > 280 else ""))
            with col2:
                st.metric("Rating", f"⭐ {row['rating']:.1f}")
                st.caption(f"💬 {int(row['number_of_reviews'])} reviews")
                if pd.notna(row.get("price")) and row["price"] > 0:
                    st.caption(f"💰 ₹{row['price']:.0f}")
                if "score" in row:
                    st.caption(f"🎯 Score: {row['score']:.4f}")


def render(
    df: pd.DataFrame,
    cb: ContentBasedRecommender,
    clb: ClusterBasedRecommender,
    hyb: HybridRecommender,
):
    st.title("🔍 Book Recommendations")

    mode = st.radio(
        "Recommendation mode",
        ["By Book Title", "By Genre"],
        horizontal=True,
    )

    model_choice = st.selectbox(
        "Model",
        ["Hybrid (recommended)", "Content-Based", "Cluster-Based"],
    )

    top_n = st.slider("Number of recommendations", 1, 5, 2)

    st.divider()

    # ── By book title ────────────────────────────────────────────────────────
    if mode == "By Book Title":
        book_titles = sorted(df["book_name"].dropna().unique().tolist())
        selected_book = st.selectbox(
            "Search for a book",
            options=book_titles,
            index=0,
        )

        genre_filter = None
        if model_choice == "Content-Based":
            genres = ["All"] + sorted(df["primary_genre"].dropna().unique().tolist())
            genre_filter = st.selectbox("Filter results by genre (optional)", genres)
            if genre_filter == "All":
                genre_filter = None

        if st.button("🚀 Get Recommendations", type="primary"):
            with st.spinner("Finding similar books…"):
                if model_choice == "Content-Based":
                    recs = cb.recommend(selected_book, top_n=top_n, genre_filter=genre_filter)
                elif model_choice == "Cluster-Based":
                    recs = clb.recommend(selected_book, top_n=top_n)
                else:
                    recs = hyb.recommend(selected_book, top_n=top_n)

            st.subheader(f"Books similar to: *{selected_book}*")
            _show_results(recs)

    # ── By genre ─────────────────────────────────────────────────────────────
    else:
        genres = sorted(df["primary_genre"].dropna().unique().tolist())
        selected_genre = st.selectbox("Choose a genre", options=genres)

        if st.button("🚀 Get Recommendations", type="primary"):
            with st.spinner("Fetching top books in this genre…"):
                if model_choice == "Cluster-Based":
                    recs = clb.recommend_by_genre(selected_genre, top_n=top_n)
                else:
                    recs = cb.recommend_by_genre(selected_genre, top_n=top_n)

            st.subheader(f"Top {top_n} books in *{selected_genre}*")
            _show_results(recs)