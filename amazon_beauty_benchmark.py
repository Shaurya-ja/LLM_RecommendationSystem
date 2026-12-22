import os
import gzip
import html
import json
import re
import urllib.request
import math
import random
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import LabelEncoder

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset as TorchDataset, DataLoader

import implicit
import surprise

# Seed initialization
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def _clean_text(text):
    """Unescapes HTML entities and strips HTML tags/extra whitespace."""
    if not text:
        return ""
    cleaned = html.unescape(str(text))
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned

def download_and_parse_amazon_category(category="All_Beauty", dest_dir="data", include_review_text=False):
    """
    Downloads and parses a UCSD Amazon v2 5-core review dataset (e.g., All_Beauty,
    Luxury_Beauty, Industrial_and_Scientific, Musical_Instruments).
    """
    os.makedirs(dest_dir, exist_ok=True)
    filename = f"{category}_5.json.gz"
    gz_path = os.path.join(dest_dir, filename)
    
    urls = [
        f"https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFilesSmall/{filename}",
        f"https://jmcauley.ucsd.edu/data/amazon_v2/categoryFilesSmall/{filename}",
        f"http://deepyeti.ucsd.edu/jianmo/amazon/categoryFilesSmall/{filename}",
    ]
    
    if not os.path.exists(gz_path):
        download_success = False
        for url in urls:
            try:
                print(f"📥 Downloading Amazon {category} 5-core dataset from {url}...")
                req = urllib.request.Request(
                    url,
                    headers={'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'}
                )
                with urllib.request.urlopen(req, timeout=120) as response, open(gz_path, 'wb') as out_file:
                    out_file.write(response.read())
                print("✅ Download complete.")
                download_success = True
                break
            except Exception as e:
                print(f"⚠️ Failed to download from {url}: {e}")
        
        if not download_success:
            raise RuntimeError(f"❌ CRITICAL ERROR: Could not download the Amazon {category} dataset from any source.")
            
    print(f"📦 Parsing gzipped JSON records for {category}...")
    records = []
    with gzip.open(gz_path, 'rt', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                rec = {
                    'userId': item['reviewerID'],
                    'itemId': item['asin'],
                    'rating': float(item['overall']),
                    'timestamp': int(item['unixReviewTime']),
                }
                if include_review_text:
                    rec['summary'] = _clean_text(item.get('summary', ''))
                    style = item.get('style', {})
                    if isinstance(style, dict) and style:
                        rec['style'] = ", ".join(f"{k} {v}".strip() for k, v in style.items())
                    else:
                        rec['style'] = ""
                records.append(rec)
                
    df = pd.DataFrame(records)
    print(f"✅ Parsed {len(df):,} records ({df['userId'].nunique():,} users, {df['itemId'].nunique():,} items).")
    return df

def download_amazon_product_metadata(category="All_Beauty", dest_dir="data", needed_asins=None):
    """
    Downloads and parses official UCSD Amazon v2 product catalog metadata
    (meta_<category>.json.gz), extracting product titles, brands, categories,
    features, and descriptions with ZERO review leakage.
    """
    os.makedirs(dest_dir, exist_ok=True)
    filename = f"meta_{category}.json.gz"
    gz_path = os.path.join(dest_dir, filename)
    
    urls = [
        f"https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/{filename}",
        f"https://jmcauley.ucsd.edu/data/amazon_v2/metaFiles2/{filename}",
        f"http://deepyeti.ucsd.edu/jianmo/amazon/metaFiles2/{filename}",
    ]
    
    if not os.path.exists(gz_path):
        download_success = False
        for url in urls:
            try:
                print(f"📥 Downloading official catalog metadata ({filename}) from {url}...")
                req = urllib.request.Request(
                    url,
                    headers={'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'}
                )
                with urllib.request.urlopen(req, timeout=180) as response, open(gz_path, 'wb') as out_file:
                    out_file.write(response.read())
                print("✅ Metadata download complete.")
                download_success = True
                break
            except Exception as e:
                print(f"⚠️ Failed to download metadata from {url}: {e}")
        if not download_success:
            print(f"⚠️ Could not download catalog metadata for {category}; will rely on training-only fallback.")
            return {}

    needed_set = set(needed_asins) if needed_asins is not None else None
    product_metadata = {}
    with gzip.open(gz_path, 'rt', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            asin = item.get('asin')
            if not asin:
                continue
            if needed_set is not None and asin not in needed_set:
                continue

            title = _clean_text(item.get('title', ''))
            brand = _clean_text(item.get('brand', ''))
            cats = item.get('category', [])
            cat_str = " > ".join(_clean_text(c) for c in cats[:4] if _clean_text(c)) if isinstance(cats, list) else ""

            desc_raw = item.get('description', [])
            if isinstance(desc_raw, list):
                desc = " ".join(_clean_text(d) for d in desc_raw if _clean_text(d))
            else:
                desc = _clean_text(desc_raw)

            feat_raw = item.get('feature', [])
            if isinstance(feat_raw, list):
                feat = "; ".join(_clean_text(ft) for ft in feat_raw[:3] if _clean_text(ft))
            else:
                feat = _clean_text(feat_raw)

            parts = []
            if title:
                parts.append(f"Title: {title}")
            if brand:
                parts.append(f"Brand: {brand}")
            if cat_str:
                parts.append(f"Category: {cat_str}")
            details = desc or feat
            if details:
                parts.append(f"Description: {details[:240]}")

            if parts:
                product_metadata[asin] = {
                    "asin": asin,
                    "title": title or f"Product {asin}",
                    "brand": brand,
                    "text": " | ".join(parts),
                }

    return product_metadata

def download_and_parse_amazon_beauty(dest_dir="data"):
    """Backwards-compatible wrapper for Amazon All_Beauty 5-core dataset."""
    return download_and_parse_amazon_category(category="All_Beauty", dest_dir=dest_dir)

# ──────────────────────────────────────────────────────────────────────
# 1. EVALUATION METRICS ENGINE
# ──────────────────────────────────────────────────────────────────────
def evaluate_ranking(recommendations, ground_truth, known_items, k=10):
    p_scores, r_scores, ndcg_scores, map_scores = [], [], [], []
    
    for uid, actual in ground_truth.items():
        if uid not in recommendations:
            continue
        predicted = recommendations[uid][:k]
        actual_set = set(actual)
        if not actual_set:
            continue
            
        hits = [1 if item in actual_set else 0 for item in predicted]
        num_hits = sum(hits)
        
        p_scores.append(num_hits / k)
        r_scores.append(num_hits / len(actual_set))
        
        dcg = sum([hit / math.log2(idx + 2) for idx, hit in enumerate(hits)])
        idcg = sum([1 / math.log2(idx + 2) for idx in range(min(k, len(actual_set)))])
        ndcg_scores.append(dcg / idcg if idcg > 0 else 0.0)
        
        ap = 0.0
        running_hits = 0
        for idx, hit in enumerate(hits):
            if hit:
                running_hits += 1
                ap += running_hits / (idx + 1)
        map_scores.append(ap / min(k, len(actual_set)))
        
    return {
        "Precision@10": np.mean(p_scores) if p_scores else 0.0,
        "Recall@10": np.mean(r_scores) if r_scores else 0.0,
        "NDCG@10": np.mean(ndcg_scores) if ndcg_scores else 0.0,
        "MAP@10": np.mean(map_scores) if map_scores else 0.0
    }

# ──────────────────────────────────────────────────────────────────────
# 2. PYTORCH NEURAL COLLABORATIVE FILTERING (NCF)
# ──────────────────────────────────────────────────────────────────────
class NCFDataset(TorchDataset):
    def __init__(self, df, num_items, num_negatives=4):
        self.users = df['user_idx'].values
        self.items = df['item_idx'].values
        self.num_items = num_items
        self.num_negatives = num_negatives
        
        # User-item lookup for negative sampling
        self.user_pos_items = df.groupby('user_idx')['item_idx'].apply(set).to_dict()
        
        self.users_list, self.items_list, self.labels_list = [], [], []
        for u, i in zip(self.users, self.items):
            self.users_list.append(u)
            self.items_list.append(i)
            self.labels_list.append(1.0)
            
            # Sample negative items
            for _ in range(self.num_negatives):
                neg_item = random.randint(0, self.num_items - 1)
                while neg_item in self.user_pos_items[u]:
                    neg_item = random.randint(0, self.num_items - 1)
                self.users_list.append(u)
                self.items_list.append(neg_item)
                self.labels_list.append(0.0)

    def __len__(self):
        return len(self.users_list)
        
    def __getitem__(self, idx):
        return (torch.tensor(self.users_list[idx], dtype=torch.long),
                torch.tensor(self.items_list[idx], dtype=torch.long),
                torch.tensor(self.labels_list[idx], dtype=torch.float))

class NeuralCF(nn.Module):
    def __init__(self, num_users, num_items, latent_dim=32):
        super(NeuralCF, self).__init__()
        self.user_embed = nn.Embedding(num_users, latent_dim)
        self.item_embed = nn.Embedding(num_items, latent_dim)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
    def forward(self, user_indices, item_indices):
        u_emb = self.user_embed(user_indices)
        i_emb = self.item_embed(item_indices)
        x = torch.cat([u_emb, i_emb], dim=-1)
        return self.mlp(x).squeeze(-1)

def main():
    print("💄 Starting Amazon Beauty Recommender Benchmark Pipeline...")
    
    # Download and parse dataset
    df = download_and_parse_amazon_beauty()
    
    print(f"📊 Dataset statistics: {len(df):,} ratings from {df['userId'].nunique()} users and {df['itemId'].nunique()} items.")
    
    # Encode user/item IDs
    user_encoder = LabelEncoder()
    item_encoder = LabelEncoder()
    df['user_idx'] = user_encoder.fit_transform(df['userId'])
    df['item_idx'] = item_encoder.fit_transform(df['itemId'])
    
    N_USERS = len(user_encoder.classes_)
    N_ITEMS = len(item_encoder.classes_)
    
    # Temporal 80/20 train/test split per user
    df_sorted = df.sort_values(['user_idx', 'timestamp'])
    train_rows, test_rows = [], []
    for _, grp in df_sorted.groupby('user_idx'):
        n = len(grp)
        cut = max(1, int(n * 0.8))
        train_rows.append(grp.iloc[:cut])
        test_rows.append(grp.iloc[cut:])
        
    df_train = pd.concat(train_rows).reset_index(drop=True)
    df_test = pd.concat(test_rows).reset_index(drop=True)
    
    print(f"📈 Split Boundaries Configuration:")
    print(f"   ↳ Training set size: {len(df_train):,} interactions ({len(df_train)/len(df)*100:.1f}%)")
    print(f"   ↳ Testing set size:  {len(df_test):,} interactions ({len(df_test)/len(df)*100:.1f}%)")
    
    # Known training items per user and ground truth test items per user
    train_known_items = df_train.groupby('user_idx')['item_idx'].apply(set).to_dict()
    test_ground_truth = df_test.groupby('user_idx')['item_idx'].apply(list).to_dict()
    test_users = list(test_ground_truth.keys())
    
    # ──────────────────────────────────────────────────────────────────────
    # MODEL 1: IMPLICIT ALTERNATING LEAST SQUARES (ALS)
    # ──────────────────────────────────────────────────────────────────────
    print("\n⏳ Building Sparse Matrix & Fitting Implicit ALS Model...")
    
    sparse_train_matrix = csr_matrix(
        (np.ones(len(df_train)), (df_train['user_idx'], df_train['item_idx'])),
        shape=(N_USERS, N_ITEMS)
    )
    
    als_model = implicit.als.AlternatingLeastSquares(factors=64, regularization=0.05, iterations=15, random_state=42)
    als_model.fit(sparse_train_matrix, show_progress=False)
    
    print("⏳ Computing ALS recommendations...")
    als_recs = {}
    for uid in test_users:
        user_items = list(train_known_items.get(uid, set()))
        user_data = np.ones(len(user_items))
        user_rows = np.zeros(len(user_items))
        
        user_profile = csr_matrix((user_data, (user_rows, user_items)), shape=(1, N_ITEMS))
        ids, _ = als_model.recommend(0, user_profile, N=10, filter_already_liked_items=True)
        als_recs[uid] = list(ids)
        
    als_metrics = evaluate_ranking(als_recs, test_ground_truth, train_known_items)
    
    # ──────────────────────────────────────────────────────────────────────
    # MODEL 2: PYTORCH NEURAL COLLABORATIVE FILTERING (NCF)
    # ──────────────────────────────────────────────────────────────────────
    print("\n⏳ Preparing PyTorch NCF Dataset...")
    ncf_dataset = NCFDataset(df_train, N_ITEMS, num_negatives=4)
    train_loader = DataLoader(ncf_dataset, batch_size=256, shuffle=True)
    
    ncf_model = NeuralCF(N_USERS, N_ITEMS).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(ncf_model.parameters(), lr=0.003)
    
    print(f"⏳ Training NCF Model on {DEVICE}...")
    ncf_model.train()
    for epoch in range(5):
        total_loss = 0.0
        for u, i, label in train_loader:
            u, i, label = u.to(DEVICE), i.to(DEVICE), label.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(ncf_model(u, i), label)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"   ↳ Epoch {epoch+1}/5 Complete | Mean Batch Loss: {total_loss/len(train_loader):.4f}")
        
    print("⏳ Computing NCF recommendations...")
    ncf_model.eval()
    ncf_recs = {}
    all_item_indices = torch.arange(N_ITEMS).to(DEVICE)
    
    with torch.no_grad():
        for uid in test_users:
            user_idx_tensor = torch.full((N_ITEMS,), uid, dtype=torch.long).to(DEVICE)
            scores = torch.sigmoid(ncf_model(user_idx_tensor, all_item_indices)).cpu().numpy()
            
            # Filter already liked items from training
            for item in train_known_items.get(uid, set()):
                scores[item] = -1.0
                
            top_k_indices = np.argsort(scores)[::-1][:10]
            ncf_recs[uid] = list(top_k_indices)
            
    ncf_metrics = evaluate_ranking(ncf_recs, test_ground_truth, train_known_items)
    
    # ──────────────────────────────────────────────────────────────────────
    # MODEL 3: SURPRISE SVD MATRIX FACTORIZATION
    # ──────────────────────────────────────────────────────────────────────
    print("\n⏳ Training Surprise SVD Model...")
    reader = surprise.Reader(rating_scale=(1, 5))
    surprise_train_data = surprise.Dataset.load_from_df(df_train[['userId', 'itemId', 'rating']], reader)
    surprise_trainset = surprise_train_data.build_full_trainset()
    
    svd_model = surprise.SVD(random_state=42)
    svd_model.fit(surprise_trainset)
    
    print("⏳ Computing Surprise SVD recommendations...")
    svd_recs = {}
    for uid in test_users:
        raw_uid = user_encoder.inverse_transform([uid])[0]
        known_raw_iids = df_train[df_train['userId'] == raw_uid]['itemId'].unique()
        known_raw_iids_set = set(known_raw_iids)
        
        predictions = []
        for raw_iid in item_encoder.classes_:
            if raw_iid not in known_raw_iids_set:
                pred = svd_model.predict(raw_uid, raw_iid)
                predictions.append((raw_iid, pred.est))
                
        predictions.sort(key=lambda x: x[1], reverse=True)
        top_raw_iids = [x[0] for x in predictions[:10]]
        svd_recs[uid] = list(item_encoder.transform(top_raw_iids))
        
    svd_metrics = evaluate_ranking(svd_recs, test_ground_truth, train_known_items)
    
    # ──────────────────────────────────────────────────────────────────────
    # FINAL METRICS SYNTHESIS DISPLAY
    # ──────────────────────────────────────────────────────────────────────
    print("\n🏁 Final Pipeline Evaluation Synthesis Summary (Amazon Beauty):")
    print(f"{'':<24} {'Precision@10':<12} {'Recall@10':<12} {'NDCG@10':<12} {'MAP@10':<12}")
    for name, metrics in [("Implicit ALS", als_metrics), 
                          ("Neural CF (PyTorch)", ncf_metrics), 
                          ("Surprise SVD", svd_metrics)]:
        print(f"{name:<24} {metrics['Precision@10']:<12.4f} {metrics['Recall@10']:<12.4f} {metrics['NDCG@10']:<12.4f} {metrics['MAP@10']:<12.4f}")
    print()

if __name__ == "__main__":
    main()
