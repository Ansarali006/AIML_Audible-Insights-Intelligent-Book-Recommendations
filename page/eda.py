"""
pages/eda.py – Exploratory Data Analysis & Insights
"""

import streamlit as st
import pandas as pd
from utils.visualizations import (
    plot_rating_distribution,
    plot_rating_vs_reviews,
)


def render(df: pd.DataFrame):
    st.title("📊 EDA & Insights")

    # ── Ratings ──────────────────────────────────────────────────────────────
    st.subheader("Rating Distribution")
    st.plotly_chart(plot_rating_distribution(df), use_container_width=True)

    st.subheader("Rating vs. Number of Reviews")
    st.plotly_chart(plot_rating_vs_reviews(df), use_container_width=True)

    st.subheader("Top-Rated Books (Minimum 50 Reviews)")
    top_rated = (
        df[df["number_of_reviews"] >= 50]
        .sort_values("rating", ascending=False)
        [["book_name", "author", "primary_genre", "rating", "number_of_reviews"]]
        .head(20)
    )

    st.dataframe(
        top_rated,
        use_container_width=True,
        hide_index=True,
    )