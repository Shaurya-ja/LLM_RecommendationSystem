import os
import gzip
import json
import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from amazon_beauty_benchmark import download_and_parse_amazon_beauty, evaluate_ranking
from recommenders import UserBasedCF, MatrixFactorizationSVD
from llm_reranker import LLMReranker

def load_amazon_beauty_metadata(gz_path="data/All_Beauty_5.json.gz"):
    """
    Parses Amazon Beauty 5-core JSON records and extracts metadata per ASIN (product item).
    """
    asin_summaries = {}
    asin_styles = {}
    
    with gzip.open(gz_path, 'rt', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            asin = item.get('asin')
            summary = item.get('summary', '').strip()
            style = item.get('style', {})
            
            if asin:
                if asin not in asin_summaries:
                    asin_summaries[asin] = []
                if summary and summary not in asin_summaries[asin] and len(asin_summaries[asin]) < 5:
                    asin_summaries[asin].append(summary)
                    
                if asin not in asin_styles and style and isinstance(style, dict):
                    style_str = ", ".join([f"{k} {v}".strip() for k, v in style.items()])
                    if style_str:
                        asin_styles[asin] = style_str

    product_metadata = {}
    for asin, summaries in asin_summaries.items():
        sum_str = "; ".join(summaries[:3]) if summaries else "Beauty & Personal Care Product"
        style_str = asin_styles.get(asin, "")
        meta_desc = f"ASIN: {asin}"
        if style_str:
            meta_desc += f" ({style_str})"
        meta_desc += f" | Features/Reviews: {sum_str}"
        
        product_metadata[asin] = {
            "asin": asin,
            "text": meta_desc
        }
    return product_metadata

def build_user_profiles_amazon(df_train, product_metadata, raw_item_encoder):
    """
    Builds textual user profile strings based on historical reviewed products.
    """
    user_profiles = {}
    
    for uid, grp in df_train.groupby('user_idx'):
        recent_items = grp.tail(8)
        
        reviewed_texts = []
        for _, row in recent_items.iterrows():
            item_idx = row['item_idx']
            raw_asin = raw_item_encoder.inverse_transform([item_idx])[0]
            meta = product_metadata.get(raw_asin, {"text": f"Beauty Product {raw_asin}"})
            reviewed_texts.append(meta['text'])
            
        reviewed_str = " | ".join(reviewed_texts[:4])
        profile_str = (
            f"User Beauty Purchase & Review Profile:\n"
            f"User previously reviewed and used products: [{reviewed_str}]."
        )
        user_profiles[uid] = profile_str
        
    return user_profiles

def main():
    parser = argparse.ArgumentParser(description="LLM Re-ranking Benchmark for Amazon Beauty")
    parser.add_argument("--llm-mode", type=str, default="semantic_zero_shot", choices=["semantic_zero_shot", "openai", "gemini", "huggingface"], help="LLM backend mode")
    parser.add_argument("--llm-model", type=str, default="all-MiniLM-L6-v2", help="Model name or HF model string")
    parser.add_argument("--top-n", type=int, default=50, help="Candidate pool size N for re-ranking")
    parser.add_argument("--eval-users", type=int, default=200, help="Number of test users to evaluate for fast benchmarking")
    args = parser.parse_args()

    print("💄 Amazon Beauty LLM Re-Ranking Pipeline (UBCF / MF -> LLM -> Re-ranked List)")
    df = download_and_parse_amazon_beauty()
    
    gz_path = os.path.join("data", "All_Beauty_5.json.gz")
    print("📝 Extracting product metadata (ASINs, summaries, product specs)...")
    product_metadata = load_amazon_beauty_metadata(gz_path)
    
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
    
    train_known_items = df_train.groupby('user_idx')['item_idx'].apply(set).to_dict()
    test_ground_truth = df_test.groupby('user_idx')['item_idx'].apply(list).to_dict()
    
    # Select test users for evaluation
    eval_test_users = [u for u in test_ground_truth.keys() if len(test_ground_truth[u]) > 0][:args.eval_users]
    
    print(f"📊 Dataset stats: {N_USERS} users, {N_ITEMS} items.")
    print(f"📊 Training set: {len(df_train):,} interactions | Test set: {len(df_test):,} interactions.")
    print(f"👥 Evaluating on {len(eval_test_users)} test users with Candidate Top-N = {args.top_n}.")

    # Build User Profiles
    print("\n📝 Building User Profile strings (past reviewed products)...")
    user_profiles = build_user_profiles_amazon(df_train, product_metadata, item_encoder)

    # Map item_idx to metadata text
    item_idx_to_meta = {}
    for idx, raw_asin in enumerate(item_encoder.classes_):
        meta = product_metadata.get(raw_asin, {"text": f"ASIN: {raw_asin}"})
        item_idx_to_meta[idx] = meta['text']

    # Initialize LLM Re-ranker
    reranker = LLMReranker(mode=args.llm_mode, model_name=args.llm_model)

    # Pre-encode item metadata if using semantic zero-shot
    item_emb_cache = None
    if args.llm_mode == "semantic_zero_shot":
        print("⚡ Pre-encoding product metadata for fast re-ranking...")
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
    
    print("⏳ Generating UBCF candidates & performing LLM re-ranking...")
    ubcf_base_recs = {}
    ubcf_llm_recs = {}
    
    for uid in eval_test_users:
        candidates = ubcf.recommend(uid, top_n=args.top_n)
        if not candidates:
            continue
        ubcf_base_recs[uid] = candidates[:10]
        
        candidate_objs = [{'id': cid, 'text': item_idx_to_meta[cid]} for cid in candidates]
        u_profile = user_profiles.get(uid, "User interested in personal care and beauty.")
        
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
    
    print("⏳ Generating MF candidates & performing LLM re-ranking...")
    mf_base_recs = {}
    mf_llm_recs = {}
    
    for uid in eval_test_users:
        candidates = mf.recommend(uid, top_n=args.top_n)
        if not candidates:
            continue
        mf_base_recs[uid] = candidates[:10]
        
        candidate_objs = [{'id': cid, 'text': item_idx_to_meta[cid]} for cid in candidates]
        u_profile = user_profiles.get(uid, "User interested in personal care and beauty.")
        
        reordered = reranker.rerank(u_profile, candidate_objs, top_k=10, item_emb_cache=item_emb_cache)
        mf_llm_recs[uid] = reordered[:10]

    mf_base_metrics = evaluate_ranking(mf_base_recs, test_ground_truth, train_known_items, k=10)
    mf_llm_metrics = evaluate_ranking(mf_llm_recs, test_ground_truth, train_known_items, k=10)

    # ──────────────────────────────────────────────────────────────────────
    # FINAL METRICS EVALUATION SYNTHESIS
    # ──────────────────────────────────────────────────────────────────────
    print("\n" + "="*80)
    print("🏆 AMAZON BEAUTY LLM RE-RANKING EVALUATION SYNTHESIS RESULTS")
    print("="*80)
    print(f"{'Pipeline / Strategy':<32} {'Precision@10':<12} {'Recall@10':<12} {'NDCG@10':<12} {'MAP@10':<12}")
    print("-" * 80)
    
    models = [
        ("UBCF (Base Top-10)", ubcf_base_metrics),
        ("UBCF + LLM Re-rank (Top-10)", ubcf_llm_metrics),
        ("MF SVD (Base Top-10)", mf_base_metrics),
        ("MF SVD + LLM Re-rank (Top-10)", mf_llm_metrics)
    ]
    
    for name, metrics in models:
        print(f"{name:<32} {metrics['Precision@10']:<12.4f} {metrics['Recall@10']:<12.4f} {metrics['NDCG@10']:<12.4f} {metrics['MAP@10']:<12.4f}")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
