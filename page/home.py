"""
pages/home.py  –  Landing / summary page
"""

import streamlit as st
import pandas as pd
from utils.visualizations import compute_kpis


def render(df: pd.DataFrame):
    st.title("🎧 Audible Insights")
    st.markdown(
        """
        Welcome to **Audible Insights** – an intelligent book recommendation system
        built on a cleaned Audible dataset.  Use the sidebar to explore EDA, get
        personalised recommendations, inspect clusters, or evaluate models.
        """
    )

    st.divider()

    # ── KPI row ──────────────────────────────────────────────────────────────
    kpis = compute_kpis(df)
    cols = st.columns(len(kpis))
    for col, (label, value) in zip(cols, kpis.items()):
        col.metric(label, value)

    st.divider()

    # ── Quick-look table ─────────────────────────────────────────────────────
    st.subheader("📚 Dataset Preview")
    display_cols = ["book_name", "author", "primary_genre", "rating",
                    "number_of_reviews", "price"]
    st.dataframe(
        df[display_cols].head(20),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(f"Showing 20 of {len(df):,} books.")
