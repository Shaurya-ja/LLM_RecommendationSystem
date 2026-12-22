import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
import implicit
import surprise

class UserBasedCF:
    """User-Based Collaborative Filtering (UBCF) Recommender using sparse cosine similarity."""
    def __init__(self, k_neighbors=30):
        self.k_neighbors = k_neighbors
        self.norm_matrix = None
        self.train_matrix = None
        self.n_users = 0
        self.n_items = 0
        self.user_seen_items = {}

    def fit(self, df_train, n_users, n_items):
        self.n_users = n_users
        self.n_items = n_items
        
        # Build sparse user-item rating matrix
        ratings = df_train['rating'].values if 'rating' in df_train.columns else np.ones(len(df_train))
        self.train_matrix = csr_matrix(
            (ratings.astype(np.float32), (df_train['user_idx'], df_train['item_idx'])),
            shape=(n_users, n_items)
        )
        
        # User-seen items lookup
        self.user_seen_items = df_train.groupby('user_idx')['item_idx'].apply(set).to_dict()
        
        # Row-wise L2 normalization for on-demand sparse cosine similarity (scales to large catalogs)
        self.norm_matrix = normalize(self.train_matrix, norm='l2', axis=1)

    def recommend(self, user_idx, top_n=50):
        if user_idx >= self.n_users:
            return []
            
        sim_scores = self.norm_matrix.dot(self.norm_matrix[user_idx].T).toarray().ravel()
        sim_scores[user_idx] = 0.0
        
        k = min(self.k_neighbors, max(1, self.n_users - 1))
        top_neighbors = np.argsort(sim_scores)[::-1][:k]
        
        seen = self.user_seen_items.get(user_idx, set())
        
        # Compute predicted item scores from top neighbors
        neighbor_sims = sim_scores[top_neighbors]
        sim_sum = float(np.sum(np.abs(neighbor_sims)))
        if sim_sum == 0.0:
            sim_sum = 1.0
            
        item_scores = np.asarray(neighbor_sims @ self.train_matrix[top_neighbors]).ravel() / sim_sum
        
        # Mask out seen items
        for item_idx in seen:
            item_scores[item_idx] = -np.inf
            
        # Top-N candidates
        candidate_indices = np.argsort(item_scores)[::-1][:top_n]
        return [int(idx) for idx in candidate_indices if item_scores[idx] > -np.inf]

class MatrixFactorizationSVD:
    """Matrix Factorization using Surprise SVD."""
    def __init__(self, n_factors=50, random_state=42):
        self.n_factors = n_factors
        self.random_state = random_state
        self.model = None
        self.df_train = None
        self.user_seen_items = {}
        self.all_items = []

    def fit(self, df_train, user_encoder, item_encoder):
        self.df_train = df_train
        self.user_encoder = user_encoder
        self.item_encoder = item_encoder
        self.user_seen_items = df_train.groupby('user_idx')['item_idx'].apply(set).to_dict()
        self.all_items = list(range(len(item_encoder.classes_)))
        
        # Prepare Surprise dataset format
        min_rating = df_train['rating'].min() if 'rating' in df_train.columns else 1.0
        max_rating = df_train['rating'].max() if 'rating' in df_train.columns else 5.0
        reader = surprise.Reader(rating_scale=(min_rating, max_rating))
        
        # Map user_idx and item_idx to strings for Surprise compatibility
        train_df_surprise = df_train[['user_idx', 'item_idx', 'rating']].copy() if 'rating' in df_train.columns else df_train[['user_idx', 'item_idx']].assign(rating=1.0)
        surprise_data = surprise.Dataset.load_from_df(train_df_surprise[['user_idx', 'item_idx', 'rating']], reader)
        trainset = surprise_data.build_full_trainset()
        
        self.model = surprise.SVD(n_factors=self.n_factors, random_state=self.random_state)
        self.model.fit(trainset)

    def recommend(self, user_idx, top_n=50):
        seen = self.user_seen_items.get(user_idx, set())
        predictions = []
        
        for item_idx in self.all_items:
            if item_idx not in seen:
                pred = self.model.predict(user_idx, item_idx)
                predictions.append((item_idx, pred.est))
                
        predictions.sort(key=lambda x: x[1], reverse=True)
        return [x[0] for x in predictions[:top_n]]

class ImplicitALSRecommender:
    """Matrix Factorization using Implicit ALS."""
    def __init__(self, factors=64, iterations=15, regularization=0.05, random_state=42):
        self.factors = factors
        self.iterations = iterations
        self.regularization = regularization
        self.random_state = random_state
        self.model = None
        self.train_matrix = None

    def fit(self, df_train, n_users, n_items):
        self.train_matrix = csr_matrix(
            (np.ones(len(df_train)), (df_train['user_idx'], df_train['item_idx'])),
            shape=(n_users, n_items)
        )
        self.model = implicit.als.AlternatingLeastSquares(
            factors=self.factors,
            regularization=self.regularization,
            iterations=self.iterations,
            random_state=self.random_state
        )
        self.model.fit(self.train_matrix, show_progress=False)

    def recommend(self, user_idx, top_n=50):
        user_items = self.train_matrix[user_idx]
        ids, _ = self.model.recommend(
            user_idx,
            user_items,
            N=top_n,
            filter_already_liked_items=True
        )
        return list(ids)
