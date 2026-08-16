import os
import zipfile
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

from recommenders import UserBasedCF, MatrixFactorizationSVD, ImplicitALSRecommender
from movielens_benchmark import download_and_extract_movielens, evaluate_ranking, NCFDataset, NeuralCF

# Seed initialization
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def main():
    print("🎬 MovieLens-100K Baseline Recommender Models (BEFORE LLM Re-Ranking)...")
    extract_path = download_and_extract_movielens()
    
    # Load dataset
    cols = ['userId', 'movieId', 'rating', 'timestamp']
    data_file = os.path.join(extract_path, "u.data")
    df = pd.read_csv(data_file, sep='\t', names=cols)
    
    # Encode user/item IDs
    user_encoder = LabelEncoder()
    item_encoder = LabelEncoder()
    df['user_idx'] = user_encoder.fit_transform(df['userId'])
    df['item_idx'] = item_encoder.fit_transform(df['movieId'])
    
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
    
    train_known_items = df_train.groupby('user_idx')['item_idx'].apply(set).to_dict()
    test_ground_truth = df_test.groupby('user_idx')['item_idx'].apply(list).to_dict()
    test_users = list(test_ground_truth.keys())
    
    print(f"📊 Training interactions: {len(df_train):,} | Test interactions: {len(df_test):,}")

    # ──────────────────────────────────────────────────────────────────────
    # 1. USER-BASED COLLABORATIVE FILTERING (UBCF)
    # ──────────────────────────────────────────────────────────────────────
    print("\n⏳ Fitting UBCF Model...")
    ubcf = UserBasedCF(k_neighbors=30)
    ubcf.fit(df_train, N_USERS, N_ITEMS)
    ubcf_recs = {}
    for uid in test_users:
        ubcf_recs[uid] = ubcf.recommend(uid, top_n=10)
    ubcf_metrics = evaluate_ranking(ubcf_recs, test_ground_truth, train_known_items, k=10)

    # ──────────────────────────────────────────────────────────────────────
    # 2. IMPLICIT ALTERNATING LEAST SQUARES (ALS)
    # ──────────────────────────────────────────────────────────────────────
    print("\n⏳ Fitting Implicit ALS Model...")
    als = ImplicitALSRecommender(factors=64, regularization=0.05, iterations=15)
    als.fit(df_train, N_USERS, N_ITEMS)
    als_recs = {}
    for uid in test_users:
        als_recs[uid] = als.recommend(uid, top_n=10)
    als_metrics = evaluate_ranking(als_recs, test_ground_truth, train_known_items, k=10)

    # ──────────────────────────────────────────────────────────────────────
    # 3. SURPRISE SVD MATRIX FACTORIZATION
    # ──────────────────────────────────────────────────────────────────────
    print("\n⏳ Fitting Surprise SVD Model...")
    svd = MatrixFactorizationSVD(n_factors=50, random_state=42)
    svd.fit(df_train, user_encoder, item_encoder)
    svd_recs = {}
    for uid in test_users:
        svd_recs[uid] = svd.recommend(uid, top_n=10)
    svd_metrics = evaluate_ranking(svd_recs, test_ground_truth, train_known_items, k=10)

    # ──────────────────────────────────────────────────────────────────────
    # FINAL BASELINE SYNTHESIS DISPLAY
    # ──────────────────────────────────────────────────────────────────────
    print("\n" + "="*80)
    print("📊 MOVIELENS-100K BASELINE RESULTS (BEFORE LLM RE-RANKING)")
    print("="*80)
    print(f"{'Baseline Model':<28} {'Precision@10':<12} {'Recall@10':<12} {'NDCG@10':<12} {'MAP@10':<12}")
    print("-" * 80)
    
    for name, metrics in [("UBCF (User-Based CF)", ubcf_metrics),
                          ("Implicit ALS", als_metrics),
                          ("Surprise SVD (MF)", svd_metrics)]:
        print(f"{name:<28} {metrics['Precision@10']:<12.4f} {metrics['Recall@10']:<12.4f} {metrics['NDCG@10']:<12.4f} {metrics['MAP@10']:<12.4f}")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
