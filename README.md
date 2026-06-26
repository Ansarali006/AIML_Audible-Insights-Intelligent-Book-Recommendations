# 🎧 Audible Insights — Intelligent Book Recommendation System

A full-stack NLP + ML recommendation system built on the cleaned Audible dataset,
with an interactive Streamlit dashboard.

---

## Project Structure

```
audible_insights/
│
├── data/
│   └── cleaned_audible_books.csv       # Source dataset
│
├── models/                             # Auto-created on first run
│   ├── processed_df.pkl
│   ├── tfidf_matrix.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── kmeans_model.pkl
│   ├── dbscan_model.pkl
│   └── svd_model.pkl
│
├── notebooks/
│   └── eda_and_modelling.ipynb         # Full EDA + model walkthrough
│
├── pages/                              # Streamlit multi-page app
│   ├── home.py
│   ├── eda.py
│   ├── recommendations.py
│   ├── clusters.py
│   ├── evaluation.py
│   └── qa.py
│
├── utils/                              # Core Python modules
│   ├── data_processor.py               # Loading, cleaning, feature engineering
│   ├── nlp_utils.py                    # TF-IDF, text preprocessing
│   ├── clustering.py                   # KMeans, DBSCAN
│   ├── recommender.py                  # Content-based, Cluster-based, Hybrid
│   └── visualizations.py              # Plotly chart helpers
│
├── app.py                              # Streamlit entry point
├── train_models.py                     # Offline training script
├── requirements.txt
└── .streamlit/config.toml
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Pre-train models for faster app startup
```bash
python train_models.py
```

### 3. Launch the Streamlit app
```bash
streamlit run app.py
```

The app will open at **http://localhost:8501**.  
On first launch it trains the models automatically (~1 minute).

---

## Features

| Page | Description |
|------|-------------|
| 🏠 Home | Dataset KPIs and preview |
| 📊 EDA & Insights | Genre charts, rating distribution, correlation heatmap |
| 🔍 Recommend a Book | Search by title or genre; choose Content-based, Cluster-based, or Hybrid model |
| 🗂️ Explore Clusters | Browse KMeans clusters and their genre composition |
| 📈 Model Evaluation | Precision@K / Recall@K comparison across all three models |
| ❓ Ask a Question | Scenario-based analytical questions answered with live data |

---

## Recommendation Models

### 1. Content-Based Filtering
Computes **cosine similarity** between TF-IDF vectors of book metadata (title + author + genre + description).

### 2. Cluster-Based Recommendations
Returns the highest-popularity books from the **same KMeans cluster** as the query book.

### 3. Hybrid Model
Blends all signals with configurable weights:

```
score = 0.6 × cosine_similarity  +  0.3 × cluster_bonus  +  0.1 × popularity
```

---

## Evaluation Metrics

- **Precision@K**: fraction of top-K recommendations sharing the query book's genre  
- **Recall@K**: fraction of all same-genre books that appear in the top-K

---

## Dataset Columns Used

| Column | Description |
|--------|-------------|
| `book_name` | Title of the audiobook |
| `author` | Author name |
| `rating` | Average listener rating (1–5) |
| `number_of_reviews` | Total reviews |
| `price` | Price in ₹ |
| `description` | Book synopsis |
| `primary_genre` | Main genre label |
| `listening_minutes` | Audiobook length |

---

## AWS Deployment (Optional)

1. Build a Docker image:
   ```bash
   docker build -t audible-insights .
   docker run -p 8501:8501 audible-insights
   ```
2. Push to ECR and deploy via ECS / App Runner, or use Elastic Beanstalk.
3. Store model artefacts in S3 and load them at startup instead of local disk.
