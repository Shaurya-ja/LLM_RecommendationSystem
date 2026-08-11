# Amazon Beauty: LM-Based Recommender Pipeline

This subdirectory contains **two parallel pipelines** for the **Amazon Beauty 5-core** dataset:

1. **Benchmark Pipeline** — compares Implicit ALS, Neural CF (NCF), and Surprise SVD (`amazon_beauty_benchmark.py`).
2. **Clustering & Embedding Pipeline** — applies the same SentenceBERT-based clustering and fine-tuning approach from the [Playlist recommender paper](README.md) to the Amazon Beauty dataset, using **user product-taste profiles** instead of playlist titles and tracks.

---

## Analogy: Playlist Pipeline → Amazon Beauty Pipeline

| Playlist Concept       | Amazon Beauty Equivalent                           |
|------------------------|----------------------------------------------------|
| Playlist               | User                                               |
| Playlist title         | User's product profile string / top item IDs       |
| Track                  | Beauty Product (ASIN / item ID)                    |
| Track embedding        | Product text embedding (item ID + review summary)  |
| Playlist embedding     | User profile embedding (mean of item embeddings)   |
| Cluster (of playlists) | Cluster (of users with similar beauty preferences) |
| Exact Match %          | Dominant Product/Profile % in cluster              |

---

## 🚀 Pipeline A — Recommender Benchmark

Run the self-contained benchmark (downloads and parses `All_Beauty_5.json.gz` automatically):

```bash
python3 amazon_beauty_benchmark.py
```

This trains and evaluates Implicit ALS, Neural CF, and Surprise SVD, reporting Precision@10, Recall@10, NDCG@10, and MAP@10.

---

## 🧠 Pipeline B — Clustering & Embedding (LM-Based)

All scripts live inside `amazon-beauty-clustering/`. Run them **from the project root**.

### Step 1 — Generate User Profile Embeddings

Embeds each user's reviewed beauty products using a pre-trained SentenceBERT model.
Each product is represented as `"Product ASIN | Summary"`.
Per-user embeddings are computed as the mean of their reviewed products' embeddings.

```bash
python3 amazon-beauty-clustering/embeddings/product_embeddings_amazon.py
```

Output: `data/amazon_beauty/embeddings/user_embeddings.pkl`

---

### Step 2 — K-Means Clustering

Applies K-Means (k=50 by default) to the user profile embedding matrix.
Writes a CSV with columns: `Cluster ID | User ID | User Product Profile | Item Texts`.

```bash
python3 amazon-beauty-clustering/clusters/clustering_amazon.py
```

Output: `data/amazon_beauty/clustering/clusters/50/clusters.csv`

---

### Step 3 — Annotate Clusters with Exact Match Percentage

For each cluster, computes the exact-match percentage based on the most common User Product Profile string across users in that cluster.

```bash
python3 amazon-beauty-clustering/clusters/percent_amazon.py
```

Output: `data/amazon_beauty/clustering/analysis/50/clusters_with_exact_matches.csv`

---

### Step 4 — Remove Miscellaneous Clusters

Filters out clusters whose exact-match percentage is at or below 2 % (i.e., catch-all noisy clusters).

```bash
python3 amazon-beauty-clustering/clean/clean_clusters_amazon.py
```

Output: `data/amazon_beauty/clustering/clean/50/clean_clusters.csv`

---

### Step 5 — Train / Val / Test Split

Randomly splits each cluster 80 / 10 / 10, guaranteeing every cluster is represented in all three partitions.

```bash
python3 amazon-beauty-clustering/split/split_amazon.py
```

Outputs in `data/amazon_beauty/clustering/split/represented/`:
- `clusters_train.csv`
- `clusters_val.csv`
- `clusters_test.csv`

---

### Step 6 — Fine-Tune SentenceBERT

Fine-tune with **cross-entropy (Softmax) loss**:

```bash
python3 amazon-beauty-clustering/finetuning/cross_entropy_finetuning_amazon.py
```

Fine-tune with **triplet loss** (BatchAllTripletLoss):

```bash
python3 amazon-beauty-clustering/finetuning/triplet_loss_finetuning_amazon.py
```

> Models are saved to `amazon_beauty_cross_entropy_model/` and `amazon_beauty_triplet_model/` respectively.

---

### Step 7 — Generate Final User Embeddings

Encode each user's product-profile string using the fine-tuned model.

```bash
python3 amazon-beauty-clustering/embeddings/user_embeddings_final_amazon.py
```

> Adjust `finetuned_model_dir` inside the script to switch between cross-entropy, triplet loss, or pre-trained base models.

Output: `data/amazon_beauty/embeddings/final_embeddings/user_embeddings_finetuned.pkl`

---

## 🛠️ Benchmark Implementation Details

### Step 1: Downloading and Extracting Dataset
The pipeline fetches `All_Beauty_5.json.gz` using `urllib.request` (with fallback URLs to UCSD servers) and parses gzipped JSON records containing `reviewerID`, `asin`, `overall` (rating), and `unixReviewTime`.

### Step 2: Ingesting Data and Encoding IDs
Interactions are read into a `pandas.DataFrame`. Identifiers are mapped to zero-indexed contiguous integers for PyTorch and matrix operations:
```python
user_encoder = LabelEncoder()
item_encoder = LabelEncoder()
df['user_idx'] = user_encoder.fit_transform(df['userId'])
df['item_idx'] = item_encoder.fit_transform(df['itemId'])
```

### Step 3: Temporal 80/20 Train-Test Split
Interactions per user are chronologically ordered by timestamp. The first 80% are placed in the training partition, while the remaining 20% are held out for ranking evaluation:
```python
for _, grp in df.sort_values(['user_idx', 'timestamp']).groupby('user_idx'):
    cut = max(1, int(len(grp) * 0.8))
    train_rows.append(grp.iloc[:cut])
    test_rows.append(grp.iloc[cut:])
```

### Step 4: Model Architectures
* **Implicit ALS**: Sparse User-Item CSR matrix fitted with `implicit.als.AlternatingLeastSquares`.
* **Neural CF**: PyTorch user/item embedding layers paired with MLP layers, trained with BCEWithLogitsLoss and negative sampling ($N=4$).
* **Surprise SVD**: Explicit rating matrix factorisation via `surprise.SVD`.

### Step 5: Ranking Evaluation Engine
For each user in the test partition, candidate items are ranked and top $K=10$ recommendations are evaluated against ground truth:
* **Precision@10**: Hits / 10
* **Recall@10**: Hits / |ground truth|
* **NDCG@10**: Normalised Discounted Cumulative Gain
* **MAP@10**: Mean Average Precision

---

## 📁 Directory Structure

```
amazon-beauty-clustering/
├── embeddings/
│   ├── product_embeddings_amazon.py          # Step 1: pre-trained embeddings
│   └── user_embeddings_final_amazon.py     # Step 7: fine-tuned embeddings
├── clusters/
│   ├── clustering_amazon.py                # Step 2: K-Means clustering
│   └── percent_amazon.py                   # Step 3: exact match %
├── clean/
│   └── clean_clusters_amazon.py            # Step 4: remove noisy clusters
├── split/
│   └── split_amazon.py                     # Step 5: train/val/test split
└── finetuning/
    ├── cross_entropy_finetuning_amazon.py  # Step 6a: Softmax loss
    └── triplet_loss_finetuning_amazon.py   # Step 6b: Triplet loss

data/amazon_beauty/
├── embeddings/
│   ├── user_embeddings.pkl                 # Pre-trained user profiles
│   └── final_embeddings/
│       └── user_embeddings_finetuned.pkl   # Fine-tuned user profiles
└── clustering/
    ├── clusters/50/clusters.csv
    ├── analysis/50/clusters_with_exact_matches.csv
    ├── clean/50/clean_clusters.csv
    └── split/represented/
        ├── clusters_train.csv
        ├── clusters_val.csv
        └── clusters_test.csv
```
This is the output of Evaluations measures that we ran for this:
Final Pipeline Evaluation Synthesis Summary (Amazon Beauty):
                         Precision@10 Recall@10    NDCG@10      MAP@10      
Implicit ALS             0.0037       0.0288       0.0178       0.0141      
Neural CF (PyTorch)      0.0454       0.3996       0.1811       0.1071      
Surprise SVD             0.0061       0.0515       0.0243       0.0153 
