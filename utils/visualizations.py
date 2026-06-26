"""
EDA visualisation helpers – all return Plotly figures so they
render natively in Streamlit via st.plotly_chart().
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Colour palette ──────────────────────────────────────────────────────────
PALETTE = px.colors.qualitative.Bold




# ─────────────────────────────────────────────
# Rating distribution
# ─────────────────────────────────────────────

def plot_rating_distribution(df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        df,
        x="rating",
        nbins=30,
        color_discrete_sequence=["#4C72B0"],
        title="Distribution of Book Ratings",
        labels={"rating": "Rating", "count": "Number of Books"},
    )
    fig.update_traces(marker_line_width=0.5, marker_line_color="white")
    fig.add_vline(
        x=df["rating"].mean(),
        line_dash="dash",
        line_color="red",
        annotation_text=f"Mean: {df['rating'].mean():.2f}",
    )
    return fig


# ─────────────────────────────────────────────
# Reviews vs Ratings scatter
# ─────────────────────────────────────────────

def plot_rating_vs_reviews(df: pd.DataFrame, sample_n: int = 2000) -> go.Figure:
    sample = df[df["number_of_reviews"] > 0].sample(min(sample_n, len(df)), random_state=42)
    fig = px.scatter(
        sample,
        x="number_of_reviews",
        y="rating",
        color="primary_genre",
        hover_name="book_name",
        hover_data={"author": True, "price": True},
        log_x=True,
        title="Rating vs. Number of Reviews",
        labels={"number_of_reviews": "Reviews (log scale)", "rating": "Rating"},
        opacity=0.7,
        color_discrete_sequence=PALETTE,
    )
    return fig

def compute_kpis(df: pd.DataFrame) -> dict:
    return {
        "Total Books": f"{len(df):,}",
        "Unique Authors": f"{df['author_clean'].nunique():,}",
        "Unique Genres": f"{df['primary_genre'].nunique()}",
        "Avg Rating": f"{df['rating'].mean():.2f}",
        "Avg Reviews": f"{df['number_of_reviews'].mean():,.0f}",
        "Avg Price (₹)": f"{df['price'].mean():.0f}",
    }
