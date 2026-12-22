import os
import argparse
import random
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from movielens_benchmark import download_and_extract_movielens, evaluate_ranking
from recommenders import UserBasedCF, MatrixFactorizationSVD, ImplicitALSRecommender
from llm_reranker import LLMReranker

random.seed(42)
np.random.seed(42)

GENRE_NAMES = [
    'unknown', 'Action', 'Adventure', 'Animation', "Children's", 'Comedy',
    'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror',
    'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'
]

def load_movielens_metadata(extract_path):
    """Loads movie titles and genres mapping from u.item."""
    item_file = os.path.join(extract_path, "u.item")
    cols = ['movieId', 'title', 'release_date', 'video_release_date', 'IMDb_URL'] + GENRE_NAMES
    df_items = pd.read_csv(item_file, sep='|', names=cols, encoding='latin-1')
    
    movie_metadata = {}
    for _, row in df_items.iterrows():
        mid = row['movieId']
        title = row['title']
        genres = [g for g in GENRE_NAMES if row[g] == 1]
        genre_str = ", ".join(genres) if genres else "Unknown"
        movie_metadata[mid] = {
            "title": title,
            "genres": genre_str,
            "text": f"{title} | Genres: {genre_str}"
        }
    return movie_metadata

def build_user_profiles(df_train, movie_metadata, raw_item_encoder):
    """
    Builds textual user profile strings based on historical watched movies and preferences.
    """
    user_profiles = {}
    
    for uid, grp in df_train.groupby('user_idx'):
        # Filter highly rated movies (rating >= 3.0 or top interactions)
        top_grp = grp[grp['rating'] >= 3.0] if 'rating' in grp.columns else grp
        if len(top_grp) == 0:
            top_grp = grp
            
        recent_items = top_grp.tail(10)
        
        watched_texts = []
        genre_counts = {}
        
        for _, row in recent_items.iterrows():
            item_idx = row['item_idx']
            raw_mid = raw_item_encoder.inverse_transform([item_idx])[0]
            meta = movie_metadata.get(raw_mid, {"title": f"Movie #{raw_mid}", "genres": "Unknown"})
            watched_texts.append(f"{meta['title']} ({meta['genres']})")
            
            for g in meta['genres'].split(", "):
                if g != "Unknown":
                    genre_counts[g] = genre_counts.get(g, 0) + 1
                    
        sorted_genres = sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)
        top_genres_str = ", ".join([f"{g}" for g, _ in sorted_genres[:4]]) if sorted_genres else "General Cinema"
        watched_str = "; ".join(watched_texts[:5])
        
        profile_str = (
            f"User preferred genres: [{top_genres_str}]. "
            f"Recently watched and liked movies: [{watched_str}]."
        )
        user_profiles[uid] = profile_str
        
    return user_profiles

def _fmt_delta(base_val, new_val):
    if base_val == 0:
        return "n/a"
    pct = ((new_val - base_val) / base_val) * 100.0
    return f"{pct:+.1f}%"

def main():
    parser = argparse.ArgumentParser(description="Semantic / LLM Re-ranking Benchmark for MovieLens-100K")
    parser.add_argument("--llm-mode", type=str, default="semantic_zero_shot", choices=["semantic_zero_shot", "openai", "gemini", "huggingface"], help="Re-ranking backend: 'semantic_zero_shot' (Sentence-BERT embeddings) or generative LLM ('openai', 'gemini', 'huggingface')")
    parser.add_argument("--llm-model", type=str, default="all-MiniLM-L6-v2", help="Embedding model (for semantic_zero_shot) or generative LLM name")
    parser.add_argument("--top-n", type=int, default=50, help="Candidate pool size N for re-ranking")
    parser.add_argument("--eval-users", type=int, default=200, help="Number of test users to evaluate for fast benchmarking")
    args = parser.parse_args()

    reranker = LLMReranker(mode=args.llm_mode, model_name=args.llm_model)
    mode_heading = "LLM Re-Ranking" if reranker.is_generative_llm else "Semantic Embedding Re-Ranking"

    print(f"🎬 MovieLens-100K {mode_heading} Pipeline (UBCF / MF -> {reranker.strategy_label})")
    extract_path = download_and_extract_movielens()
    
    # Load ratings
    cols = ['userId', 'movieId', 'rating', 'timestamp']
    data_file = os.path.join(extract_path, "u.data")
    df = pd.read_csv(data_file, sep='\t', names=cols)
    
    # Load movie metadata (titles + genres)
    movie_metadata = load_movielens_metadata(extract_path)
    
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
    
    # Select test users for evaluation
    eval_test_users = [u for u in test_ground_truth.keys() if len(test_ground_truth[u]) > 0][:args.eval_users]
    
    print(f"📊 Training set: {len(df_train):,} interactions | Test set: {len(df_test):,} interactions.")
    print(f"👥 Evaluating on {len(eval_test_users)} test users with Candidate Top-N = {args.top_n}.")

    # Build User Profiles
    print("\n📝 Building User Profile strings (watched movies + genres)...")
    user_profiles = build_user_profiles(df_train, movie_metadata, item_encoder)

    # Map item_idx to metadata text (Title + Genres)
    item_idx_to_meta = {}
    for idx, raw_mid in enumerate(item_encoder.classes_):
        meta = movie_metadata.get(raw_mid, {"title": f"Movie #{raw_mid}", "genres": "Unknown"})
        item_idx_to_meta[idx] = f"{meta['title']} | Genres: {meta['genres']}"

    # Pre-encode item metadata if using dense semantic re-ranking
    item_emb_cache = None
    if args.llm_mode == "semantic_zero_shot":
        print("⚡ Pre-encoding movie metadata for fast semantic re-ranking...")
        all_item_ids = list(item_idx_to_meta.keys())
        all_item_texts = [item_idx_to_meta[idx] for idx in all_item_ids]
        encoded_embs = reranker.embedder.encode(all_item_texts, convert_to_tensor=True, show_progress_bar=False)
        item_emb_cache = {idx: emb for idx, emb in zip(all_item_ids, encoded_embs)}

    # ──────────────────────────────────────────────────────────────────────
    # 1. CANDIDATE GENERATOR: UBCF
    # ──────────────────────────────────────────────────────────────────────
    print("\n⏳ Fitting UBCF Recommender...")
    ubcf = UserBasedCF(k_neighbors=30)
    ubcf.fit(df_train, N_USERS, N_ITEMS)
    
    print(f"⏳ Generating UBCF candidates & performing {reranker.strategy_label}...")
    ubcf_base_recs = {}
    ubcf_llm_recs = {}
    
    for uid in eval_test_users:
        candidates = ubcf.recommend(uid, top_n=args.top_n)
        if not candidates:
            continue
        ubcf_base_recs[uid] = candidates[:10] # Top 10 before LLM re-ranking
        
        # Prepare candidate objects with titles + genres metadata
        candidate_objs = [{'id': cid, 'text': item_idx_to_meta[cid]} for cid in candidates]
        u_profile = user_profiles.get(uid, "User likes diverse cinema.")
        
        # LLM Re-ranking (Top-50 -> Re-ordered list)
        reordered = reranker.rerank(u_profile, candidate_objs, top_k=10, item_emb_cache=item_emb_cache)
        ubcf_llm_recs[uid] = reordered[:10]

    ubcf_base_metrics = evaluate_ranking(ubcf_base_recs, test_ground_truth, train_known_items, k=10)
    ubcf_llm_metrics = evaluate_ranking(ubcf_llm_recs, test_ground_truth, train_known_items, k=10)

    # ──────────────────────────────────────────────────────────────────────
    # 2. CANDIDATE GENERATOR: MATRIX FACTORIZATION (SVD)
    # ──────────────────────────────────────────────────────────────────────
    print("\n⏳ Fitting Matrix Factorization (Surprise SVD)...")
    mf = MatrixFactorizationSVD(n_factors=50, random_state=42)
    mf.fit(df_train, user_encoder, item_encoder)
    
    print(f"⏳ Generating MF candidates & performing {reranker.strategy_label}...")
    mf_base_recs = {}
    mf_llm_recs = {}
    
    for uid in eval_test_users:
        candidates = mf.recommend(uid, top_n=args.top_n)
        if not candidates:
            continue
        mf_base_recs[uid] = candidates[:10]
        
        candidate_objs = [{'id': cid, 'text': item_idx_to_meta[cid]} for cid in candidates]
        u_profile = user_profiles.get(uid, "User likes diverse cinema.")
        
        reordered = reranker.rerank(u_profile, candidate_objs, top_k=10, item_emb_cache=item_emb_cache)
        mf_llm_recs[uid] = reordered[:10]

    mf_base_metrics = evaluate_ranking(mf_base_recs, test_ground_truth, train_known_items, k=10)
    mf_llm_metrics = evaluate_ranking(mf_llm_recs, test_ground_truth, train_known_items, k=10)

    # ──────────────────────────────────────────────────────────────────────
    # FINAL METRICS EVALUATION SYNTHESIS
    # ──────────────────────────────────────────────────────────────────────
    print("\n" + "="*92)
    print(f"🏆 MOVIELENS-100K — {reranker.strategy_label.upper()} EVALUATION SYNTHESIS RESULTS")
    print("="*92)
    print(f"{'Pipeline / Strategy':<44} {'Precision@10':<12} {'Recall@10':<12} {'NDCG@10':<12} {'MAP@10':<12}")
    print("-" * 92)
    
    models = [
        ("UBCF (Base Top-10)", ubcf_base_metrics),
        (f"UBCF + {reranker.strategy_label}", ubcf_llm_metrics),
        ("MF SVD (Base Top-10)", mf_base_metrics),
        (f"MF SVD + {reranker.strategy_label}", mf_llm_metrics)
    ]
    
    for name, metrics in models:
        print(f"{name:<44} {metrics['Precision@10']:<12.4f} {metrics['Recall@10']:<12.4f} {metrics['NDCG@10']:<12.4f} {metrics['MAP@10']:<12.4f}")
    print("-" * 92)
    print(
        f"Δ UBCF   : NDCG@10 {_fmt_delta(ubcf_base_metrics['NDCG@10'], ubcf_llm_metrics['NDCG@10'])} | "
        f"MAP@10 {_fmt_delta(ubcf_base_metrics['MAP@10'], ubcf_llm_metrics['MAP@10'])}"
    )
    print(
        f"Δ MF SVD : NDCG@10 {_fmt_delta(mf_base_metrics['NDCG@10'], mf_llm_metrics['NDCG@10'])} | "
        f"MAP@10 {_fmt_delta(mf_base_metrics['MAP@10'], mf_llm_metrics['MAP@10'])}"
    )
    print("="*92 + "\n")

if __name__ == "__main__":
    main()
