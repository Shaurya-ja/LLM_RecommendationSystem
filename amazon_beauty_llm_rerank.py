import argparse
import random
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from amazon_beauty_benchmark import (
    download_and_parse_amazon_category,
    download_amazon_product_metadata,
    evaluate_ranking,
)
from recommenders import UserBasedCF, MatrixFactorizationSVD
from llm_reranker import LLMReranker

random.seed(42)
np.random.seed(42)


def build_train_review_metadata(df_train):
    """
    Builds product metadata STRICTLY from training-set reviews only (no test leakage).
    """
    product_metadata = {}
    for asin, grp in df_train.groupby('itemId'):
        summaries = []
        style_str = ""
        for _, row in grp.iterrows():
            s = str(row.get('summary', '')).strip()
            if s and s not in summaries and len(summaries) < 3:
                summaries.append(s)
            if not style_str:
                st = str(row.get('style', '')).strip()
                if st:
                    style_str = st

        sum_str = "; ".join(summaries) if summaries else "Product"
        meta_desc = f"ASIN: {asin}"
        if style_str:
            meta_desc += f" ({style_str})"
        meta_desc += f" | Train Review Summaries: {sum_str}"

        product_metadata[asin] = {
            "asin": asin,
            "text": meta_desc,
        }
    return product_metadata


def load_leak_free_product_metadata(category, df_train, all_asins, metadata_source="product_catalog"):
    """
    Loads leak-free item text metadata for Amazon products:
    - `product_catalog`: uses official Amazon product titles, brands, categories, and
      descriptions from `meta_<category>.json.gz` (zero review text). Falls back to
      training-only review summaries only for ASINs missing from the catalog file.
    - `train_reviews`: builds summaries strictly from `df_train` (never reads test reviews).
    """
    train_meta = build_train_review_metadata(df_train)

    if metadata_source == "train_reviews":
        print(f"📝 Built leak-free metadata from training reviews only ({len(train_meta):,} items).")
        return train_meta

    catalog_meta = download_amazon_product_metadata(
        category=category,
        dest_dir="data",
        needed_asins=all_asins,
    )
    merged = {}
    catalog_hits = 0
    for asin in all_asins:
        if asin in catalog_meta:
            merged[asin] = catalog_meta[asin]
            catalog_hits += 1
        elif asin in train_meta:
            merged[asin] = train_meta[asin]
        else:
            merged[asin] = {"asin": asin, "text": f"Amazon {category} Product (ASIN: {asin})"}

    print(
        f"📝 Loaded leak-free catalog metadata for {catalog_hits:,}/{len(all_asins):,} items "
        f"(fallback to train-only summaries for remaining {len(all_asins) - catalog_hits:,} items)."
    )
    return merged


def build_user_profiles_amazon(df_train, product_metadata, raw_item_encoder, category="All_Beauty"):
    """
    Builds textual user profile strings strictly from training-set purchase history
    and leak-free product metadata.
    """
    user_profiles = {}
    for uid, grp in df_train.groupby('user_idx'):
        recent_items = grp.tail(8)
        reviewed_texts = []
        for _, row in recent_items.iterrows():
            item_idx = row['item_idx']
            raw_asin = raw_item_encoder.inverse_transform([item_idx])[0]
            meta = product_metadata.get(raw_asin, {"text": f"Amazon {category} Product {raw_asin}"})
            reviewed_texts.append(meta['text'])

        reviewed_str = " | ".join(reviewed_texts[:4])
        profile_str = (
            f"User {category} Purchase Profile:\n"
            f"Previously purchased/reviewed products: [{reviewed_str}]."
        )
        user_profiles[uid] = profile_str

    return user_profiles


def _fmt_delta(base_val, new_val):
    if base_val == 0:
        return "n/a"
    pct = ((new_val - base_val) / base_val) * 100.0
    return f"{pct:+.1f}%"


def main():
    parser = argparse.ArgumentParser(
        description="Leak-Free Semantic / LLM Re-ranking Benchmark for Amazon v2 5-Core Categories"
    )
    parser.add_argument(
        "--category",
        type=str,
        default="Luxury_Beauty",
        help="Amazon v2 5-core category (e.g., Luxury_Beauty, Industrial_and_Scientific, All_Beauty, Musical_Instruments)",
    )
    parser.add_argument(
        "--metadata-source",
        type=str,
        default="product_catalog",
        choices=["product_catalog", "train_reviews"],
        help="Leak-free metadata source: official catalog titles/descriptions or training-only reviews",
    )
    parser.add_argument(
        "--llm-mode",
        type=str,
        default="semantic_zero_shot",
        choices=["semantic_zero_shot", "openai", "gemini", "huggingface"],
        help="Re-ranking backend: 'semantic_zero_shot' (Sentence-BERT embeddings) or generative LLM ('openai', 'gemini', 'huggingface')",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default="all-MiniLM-L6-v2",
        help="Embedding model (for semantic_zero_shot) or generative LLM name",
    )
    parser.add_argument("--top-n", type=int, default=50, help="Candidate pool size N for re-ranking")
    parser.add_argument("--eval-users", type=int, default=200, help="Number of test users to evaluate")
    args = parser.parse_args()

    reranker = LLMReranker(mode=args.llm_mode, model_name=args.llm_model)
    mode_heading = "LLM Re-Ranking" if reranker.is_generative_llm else "Semantic Embedding Re-Ranking"

    print(f"🛍️  Amazon {args.category} {mode_heading} Pipeline (UBCF / MF -> {reranker.strategy_label})")
    df = download_and_parse_amazon_category(
        category=args.category,
        dest_dir="data",
        include_review_text=True,
    )

    # Encode user/item IDs
    user_encoder = LabelEncoder()
    item_encoder = LabelEncoder()
    df['user_idx'] = user_encoder.fit_transform(df['userId'])
    df['item_idx'] = item_encoder.fit_transform(df['itemId'])

    N_USERS = len(user_encoder.classes_)
    N_ITEMS = len(item_encoder.classes_)

    # Temporal 80/20 train/test split per user (STRICTLY BEFORE metadata construction)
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

    eval_test_users = [u for u in test_ground_truth.keys() if len(test_ground_truth[u]) > 0][:args.eval_users]

    print(f"📊 Dataset stats ({args.category}): {N_USERS:,} users, {N_ITEMS:,} items, {len(df):,} interactions.")
    print(f"📊 Training set: {len(df_train):,} interactions | Test set: {len(df_test):,} interactions.")
    print(f"👥 Evaluating on {len(eval_test_users)} test users with Candidate Top-N = {args.top_n}.")

    # Build leak-free item metadata AFTER train/test split
    product_metadata = load_leak_free_product_metadata(
        category=args.category,
        df_train=df_train,
        all_asins=list(item_encoder.classes_),
        metadata_source=args.metadata_source,
    )

    # Build User Profiles strictly from df_train
    print("\n📝 Building User Profile strings strictly from training interactions...")
    user_profiles = build_user_profiles_amazon(df_train, product_metadata, item_encoder, category=args.category)

    # Map item_idx to leak-free metadata text
    item_idx_to_meta = {}
    for idx, raw_asin in enumerate(item_encoder.classes_):
        meta = product_metadata.get(raw_asin, {"text": f"ASIN: {raw_asin}"})
        item_idx_to_meta[idx] = meta['text']

    # Pre-encode item metadata if using dense semantic re-ranking
    item_emb_cache = None
    if args.llm_mode == "semantic_zero_shot":
        print("⚡ Pre-encoding product metadata for fast semantic re-ranking...")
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
    ubcf_rerank_recs = {}

    for uid in eval_test_users:
        candidates = ubcf.recommend(uid, top_n=args.top_n)
        if not candidates:
            continue
        ubcf_base_recs[uid] = candidates[:10]

        candidate_objs = [{'id': cid, 'text': item_idx_to_meta[cid]} for cid in candidates]
        u_profile = user_profiles.get(uid, f"User interested in {args.category} products.")

        reordered = reranker.rerank(u_profile, candidate_objs, top_k=10, item_emb_cache=item_emb_cache)
        ubcf_rerank_recs[uid] = reordered[:10]

    ubcf_base_metrics = evaluate_ranking(ubcf_base_recs, test_ground_truth, train_known_items, k=10)
    ubcf_rerank_metrics = evaluate_ranking(ubcf_rerank_recs, test_ground_truth, train_known_items, k=10)

    # ──────────────────────────────────────────────────────────────────────
    # 2. CANDIDATE GENERATOR: MATRIX FACTORIZATION (SVD)
    # ──────────────────────────────────────────────────────────────────────
    print("\n⏳ Fitting Matrix Factorization (Surprise SVD)...")
    mf = MatrixFactorizationSVD(n_factors=50, random_state=42)
    mf.fit(df_train, user_encoder, item_encoder)

    print(f"⏳ Generating MF candidates & performing {reranker.strategy_label}...")
    mf_base_recs = {}
    mf_rerank_recs = {}

    for uid in eval_test_users:
        candidates = mf.recommend(uid, top_n=args.top_n)
        if not candidates:
            continue
        mf_base_recs[uid] = candidates[:10]

        candidate_objs = [{'id': cid, 'text': item_idx_to_meta[cid]} for cid in candidates]
        u_profile = user_profiles.get(uid, f"User interested in {args.category} products.")

        reordered = reranker.rerank(u_profile, candidate_objs, top_k=10, item_emb_cache=item_emb_cache)
        mf_rerank_recs[uid] = reordered[:10]

    mf_base_metrics = evaluate_ranking(mf_base_recs, test_ground_truth, train_known_items, k=10)
    mf_rerank_metrics = evaluate_ranking(mf_rerank_recs, test_ground_truth, train_known_items, k=10)

    # ──────────────────────────────────────────────────────────────────────
    # FINAL METRICS EVALUATION SYNTHESIS
    # ──────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 92)
    print(f"🏆 AMAZON {args.category.upper()} ({args.metadata_source}) — {reranker.strategy_label.upper()} RESULTS")
    print("=" * 92)
    print(f"{'Pipeline / Strategy':<44} {'Precision@10':<12} {'Recall@10':<12} {'NDCG@10':<12} {'MAP@10':<12}")
    print("-" * 92)

    models = [
        ("UBCF (Base Top-10)", ubcf_base_metrics),
        (f"UBCF + {reranker.strategy_label}", ubcf_rerank_metrics),
        ("MF SVD (Base Top-10)", mf_base_metrics),
        (f"MF SVD + {reranker.strategy_label}", mf_rerank_metrics),
    ]

    for name, metrics in models:
        print(
            f"{name:<44} {metrics['Precision@10']:<12.4f} {metrics['Recall@10']:<12.4f} "
            f"{metrics['NDCG@10']:<12.4f} {metrics['MAP@10']:<12.4f}"
        )
    print("-" * 92)
    print(
        f"Δ UBCF   : NDCG@10 {_fmt_delta(ubcf_base_metrics['NDCG@10'], ubcf_rerank_metrics['NDCG@10'])} | "
        f"MAP@10 {_fmt_delta(ubcf_base_metrics['MAP@10'], ubcf_rerank_metrics['MAP@10'])}"
    )
    print(
        f"Δ MF SVD : NDCG@10 {_fmt_delta(mf_base_metrics['NDCG@10'], mf_rerank_metrics['NDCG@10'])} | "
        f"MAP@10 {_fmt_delta(mf_base_metrics['MAP@10'], mf_rerank_metrics['MAP@10'])}"
    )
    print("=" * 92 + "\n")


if __name__ == "__main__":
    main()
