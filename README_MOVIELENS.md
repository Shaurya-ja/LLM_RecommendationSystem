# MovieLens-100K: LM-Based Recommender Pipeline

This subdirectory contains **two parallel pipelines** for the MovieLens-100K dataset:

1. **Benchmark Pipeline** — compares Implicit ALS, Neural CF (NCF), and Surprise SVD.
2. **Clustering & Embedding Pipeline** — applies the same SentenceBERT-based clustering and
   fine-tuning approach from the [Playlist recommender paper](README.md) to the MovieLens-100K
   dataset, using **user genre-taste profiles** instead of playlist titles and tracks.

---

## Analogy: Playlist Pipeline → MovieLens Pipeline

| Playlist Concept       | MovieLens Equivalent                               |
|------------------------|-----------------------------------------------------|
| Playlist               | User                                               |
| Playlist title         | User's dominant-genre string (e.g. "Drama Action") |
| Track                  | Movie (title + genres text description)            |
| Track embedding        | Movie text embedding (title + genres)              |
| Playlist embedding     | User profile embedding (mean of movie embeddings)  |
| Cluster (of playlists) | Cluster (of users with similar genre taste)        |
| Exact Match %          | Dominant Genre % (most common genre in cluster)    |

---

## 🚀 Pipeline A — Recommender Benchmark

Run the self-contained benchmark (downloads data automatically):

```bash
python3 movielens_benchmark.py
```

This trains and evaluates Implicit ALS, Neural CF, and Surprise SVD,
reporting Precision@10, Recall@10, NDCG@10, and MAP@10.

---

## 🧠 Pipeline B — Clustering & Embedding (LM-Based)

All scripts live inside `movielens-clustering/`. Run them **from the project root**.

### Step 1 — Generate User Profile Embeddings

Embeds each user's movie-watching history using a pre-trained SentenceBERT model.
Each movie is represented as `"Title (year) | Genre1, Genre2, ..."`.
Per-user embeddings are the mean of all their rated movies' embeddings.

```bash
python3 movielens-clustering/embeddings/movie_embeddings_movielens.py
```

Output: `data/movielens/embeddings/user_embeddings.pkl`

---

### Step 2 — K-Means Clustering

Applies K-Means (k=50 by default) to the user profile embedding matrix.
Writes a CSV with columns: `Cluster ID | User ID | Movie Texts`.

```bash
python3 movielens-clustering/clusters/clustering_movielens.py
```

Output: `data/movielens/clustering/clusters/50/clusters.csv`

---

### Step 3 — Annotate Clusters with Dominant Genre Percentage

For each cluster, computes the percentage of the most frequently
occurring genre across all users in that cluster.
This is the MovieLens analogue of the "Exact Match Percentage" in the
playlist pipeline.

```bash
python3 movielens-clustering/clusters/percent_movielens.py
```

Output: `data/movielens/clustering/analysis/50/clusters_with_genre_pct.csv`

---

### Step 4 — Remove Miscellaneous Clusters

Filters out clusters whose dominant-genre percentage is at or below 2 %
(i.e., genre-incoherent catch-all clusters).

```bash
python3 movielens-clustering/clean/clean_clusters_movielens.py
```

Output: `data/movielens/clustering/clean/50/clean_clusters.csv`

---

### Step 5 — Train / Val / Test Split

Randomly splits each cluster 80 / 10 / 10, guaranteeing every cluster
is represented in all three partitions.

```bash
python3 movielens-clustering/split/split_movielens.py
```

Outputs in `data/movielens/clustering/split/represented/`:
- `clusters_train.csv`
- `clusters_val.csv`
- `clusters_test.csv`

---

### Step 6 — Fine-Tune SentenceBERT

Fine-tune with **cross-entropy (Softmax) loss**:

```bash
python3 movielens-clustering/finetuning/cross_entropy_finetuning_movielens.py
```

Fine-tune with **triplet loss** (BatchAllTripletLoss):

```bash
python3 movielens-clustering/finetuning/triplet_loss_finetuning_movielens.py
```

> Models are saved to `movielens_cross_entropy_model/` and `movielens_triplet_model/` respectively.

---

### Step 7 — Generate Final User Embeddings

Encode each user's genre-profile string using the fine-tuned model.

```bash
python3 movielens-clustering/embeddings/user_embeddings_final_movielens.py
```

> Adjust the `finetuned_model_dir` variable inside the script to switch between the
> cross-entropy model, the triplet model, or the pretrained base model.

Output: `data/movielens/embeddings/final_embeddings/user_embeddings_finetuned.pkl`

---

## 🛠️ Benchmark Implementation Details

### Step 1: Downloading and Extracting Dataset
The pipeline fetches `ml-100k.zip` programmatically using Python's `urllib.request` and
extracts it using `zipfile`. Data files are stored under `data/ml-100k/`.

### Step 2: Ingesting Data and Encoding IDs
Rating interactions are read into a `pandas.DataFrame`. Raw identifiers are mapped to
zero-indexed contiguous integers:
```python
user_encoder = LabelEncoder()
item_encoder = LabelEncoder()
df['user_idx'] = user_encoder.fit_transform(df['userId'])
df['item_idx'] = item_encoder.fit_transform(df['movieId'])
```

### Step 3: Temporal 80/20 Train-Test Split
Interactions are sorted chronologically per user. The first 80 % are placed in the
training partition; the remaining 20 % are held out for evaluation:
```python
for _, grp in df.sort_values(['user_idx', 'timestamp']).groupby('user_idx'):
    cut = max(1, int(len(grp) * 0.8))
    train_rows.append(grp.iloc[:cut])
    test_rows.append(grp.iloc[cut:])
```

### Step 4: Model Architectures
* **Implicit ALS**: Sparse User-Item CSR matrix fitted with `implicit.als.AlternatingLeastSquares`.
* **Neural CF**: PyTorch network with user/item embeddings + MLP. Negative-sampled training.
* **Surprise SVD**: Explicit rating matrix factorisation via `surprise.SVD`.

### Step 5: Ranking Evaluation Engine
For each test user, recommendations are ranked and the top K=10 are selected.
Metrics computed:
* **Precision@10**: Hits / 10
* **Recall@10**: Hits / |ground truth|
* **NDCG@10**: Normalised Discounted Cumulative Gain
* **MAP@10**: Mean Average Precision

---

## Directory Structure

```
movielens-clustering/
├── embeddings/
│   ├── movie_embeddings_movielens.py        # Step 1: pre-trained embeddings
│   └── user_embeddings_final_movielens.py   # Step 7: fine-tuned embeddings
├── clusters/
│   ├── clustering_movielens.py              # Step 2: K-Means clustering
│   └── percent_movielens.py                 # Step 3: dominant genre %
├── clean/
│   └── clean_clusters_movielens.py          # Step 4: remove noisy clusters
├── split/
│   └── split_movielens.py                   # Step 5: train/val/test split
└── finetuning/
    ├── cross_entropy_finetuning_movielens.py # Step 6a: Softmax loss
    └── triplet_loss_finetuning_movielens.py  # Step 6b: Triplet loss

data/movielens/
├── embeddings/
│   ├── user_embeddings.pkl                  # Pre-trained user profiles
│   └── final_embeddings/
│       └── user_embeddings_finetuned.pkl    # Fine-tuned user profiles
└── clustering/
    ├── clusters/50/clusters.csv
    ├── analysis/50/clusters_with_genre_pct.csv
    ├── clean/50/clean_clusters.csv
    └── split/represented/
        ├── clusters_train.csv
        ├── clusters_val.csv
        └── clusters_test.csv
```
Evaluation Metrics for movie lens :
<img width="523" height="86" alt="image" src="https://github.com/user-attachments/assets/cd1d6b4d-499d-48b3-8e0d-6973bdad26d7" />
