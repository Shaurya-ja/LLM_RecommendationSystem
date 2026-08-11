##############################################################
# Code to precompute user embeddings for Amazon Beauty       #
# Adapted from: clustering-no-split/embeddings/             #
#               track_embeddings_no-split.py                #
#                                                           #
# Strategy:                                                 #
#  - Each product is represented as a text string (ASIN/ID  #
#    and item details from the 5-core review dataset).     #
#  - For each user, average the embeddings of all items     #
#    they have reviewed to build a user profile vector.     #
##############################################################

import os
import gzip
import json
import urllib.request
import pickle
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer


# ──────────────────────────────────────────────────────────────────────
# DATA LOADING HELPERS
# ──────────────────────────────────────────────────────────────────────

def download_and_parse_amazon_beauty(dest_dir="data"):
    """Downloads and extracts the Amazon Beauty 5-core dataset if not present."""
    os.makedirs(dest_dir, exist_ok=True)
    gz_path = os.path.join(dest_dir, "All_Beauty_5.json.gz")

    urls = [
        "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFilesSmall/All_Beauty_5.json.gz",
        "https://jmcauley.ucsd.edu/data/amazon_v2/categoryFilesSmall/All_Beauty_5.json.gz",
        "http://deepyeti.ucsd.edu/jianmo/amazon/categoryFilesSmall/All_Beauty_5.json.gz"
    ]

    if not os.path.exists(gz_path):
        download_success = False
        for url in urls:
            try:
                print(f"📥 Downloading Amazon Beauty 5-core dataset from {url}...")
                req = urllib.request.Request(
                    url,
                    headers={'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'}
                )
                with urllib.request.urlopen(req) as response, open(gz_path, 'wb') as out_file:
                    out_file.write(response.read())
                print("✅ Download complete.")
                download_success = True
                break
            except Exception as e:
                print(f"⚠️ Failed to download from {url}: {e}")

        if not download_success:
            raise RuntimeError("❌ CRITICAL ERROR: Could not download Amazon Beauty dataset from any mirror.")

    print("📦 Parsing gzipped JSON records...")
    user_item_texts = {}
    item_texts = {}

    with gzip.open(gz_path, 'rt', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                user_id = item['reviewerID']
                asin = item['asin']
                summary = item.get('summary', '')

                # Format product representation
                product_str = f"Product {asin} | {summary}".strip(" |")
                item_texts[asin] = product_str

                if user_id not in user_item_texts:
                    user_item_texts[user_id] = []
                user_item_texts[user_id].append(product_str)

    return user_item_texts, item_texts


# ──────────────────────────────────────────────────────────────────────
# EMBEDDING COMPUTATION
# ──────────────────────────────────────────────────────────────────────

def compute_product_embeddings(model, user_item_texts):
    """Embeds unique product text strings using SentenceBERT."""
    unique_texts = list(set(
        text for texts in user_item_texts.values() for text in texts
    ))
    print(f" -> Encoding {len(unique_texts):,} unique product text descriptions...")
    embedding_array = model.encode(
        unique_texts,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    product_embeddings = {text: emb for text, emb in zip(unique_texts, embedding_array)}
    return product_embeddings


def compute_user_embeddings(user_item_texts, product_embeddings):
    """Builds per-user embedding by averaging product embeddings."""
    user_embeddings = {}
    for uid, texts in tqdm(user_item_texts.items(), desc="Building user profiles", unit="user"):
        valid_embs = [product_embeddings[t] for t in texts if t in product_embeddings]
        if valid_embs:
            user_embeddings[uid] = np.mean(valid_embs, axis=0)
    return user_embeddings


# ──────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("AMAZON BEAUTY: USER PROFILE EMBEDDING GENERATION")
    print("=" * 60)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))
    print(f" -> Project Root: {project_root}")

    data_dir = os.path.join(project_root, "data")
    user_item_texts, item_texts = download_and_parse_amazon_beauty(data_dir)

    output_dir = os.path.join(project_root, "data", "amazon_beauty", "embeddings")
    output_file = os.path.join(output_dir, "user_embeddings.pkl")
    os.makedirs(output_dir, exist_ok=True)
    print(f" -> Output file: {output_file}")

    model = SentenceTransformer('sentence-transformers/all-mpnet-base-v2')

    product_embeddings = compute_product_embeddings(model, user_item_texts)
    user_embeddings = compute_user_embeddings(user_item_texts, product_embeddings)

    embeddings_data = {
        "user_embeddings": user_embeddings,
        "user_item_texts": user_item_texts,
        "item_texts": item_texts,
    }

    with open(output_file, 'wb') as f:
        pickle.dump(embeddings_data, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"\n🎉 SUCCESS! User embeddings saved to:\n {output_file}")
    print(f"   Total users embedded: {len(user_embeddings):,}")


if __name__ == "__main__":
    main()
