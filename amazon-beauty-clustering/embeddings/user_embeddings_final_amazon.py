##########################################################################
# Generate final user embeddings using the fine-tuned model            #
# Amazon Beauty version                                                #
# Adapted from: embeddings/playlists_embeddings_final.py               #
##########################################################################

import os
import gzip
import json
import urllib.request
import torch
import pickle
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer


def download_and_parse_amazon_beauty(dest_dir="data"):
    os.makedirs(dest_dir, exist_ok=True)
    gz_path = os.path.join(dest_dir, "All_Beauty_5.json.gz")
    urls = [
        "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFilesSmall/All_Beauty_5.json.gz",
        "https://jmcauley.ucsd.edu/data/amazon_v2/categoryFilesSmall/All_Beauty_5.json.gz",
        "http://deepyeti.ucsd.edu/jianmo/amazon/categoryFilesSmall/All_Beauty_5.json.gz"
    ]

    if not os.path.exists(gz_path):
        for url in urls:
            try:
                print(f"📥 Downloading Amazon Beauty 5-core from {url}...")
                req = urllib.request.Request(
                    url,
                    headers={'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'}
                )
                with urllib.request.urlopen(req) as response, open(gz_path, 'wb') as out_file:
                    out_file.write(response.read())
                print("✅ Download complete.")
                break
            except Exception as e:
                print(f"⚠️ Download failed: {e}")

    user_profiles = {}
    with gzip.open(gz_path, 'rt', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                uid = item['reviewerID']
                asin = item['asin']
                summary = item.get('summary', '')
                text = f"Product {asin} {summary}".strip()
                user_profiles.setdefault(uid, []).append(text)

    uid_to_profile = {
        uid: " ".join(texts) if texts else "Beauty Consumer"
        for uid, texts in user_profiles.items()
    }
    return uid_to_profile


def load_fine_tuned_model(model_dir):
    abs_model_dir = os.path.abspath(model_dir)
    if not os.path.exists(abs_model_dir):
        raise FileNotFoundError(
            f"❌ Local fine-tuned model path does not exist:\n {abs_model_dir}"
        )

    print(f" -> Loading model from: {abs_model_dir}")

    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'

    model = SentenceTransformer(abs_model_dir, device=device)
    model.eval()
    return model, device


def compute_and_save_user_embeddings(uid_to_profile, model, output_file):
    abs_output_dir = os.path.dirname(os.path.abspath(output_file))
    os.makedirs(abs_output_dir, exist_ok=True)

    uids = list(uid_to_profile.keys())
    profiles = [str(uid_to_profile[u]) for u in uids]

    user_embeddings = {}
    print(" -> Running batch encoding of user product profiles...")
    try:
        embeddings = model.encode(
            profiles,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        for idx, uid in enumerate(uids):
            user_embeddings[uid] = {
                "embedding": embeddings[idx],
                "product_profile": profiles[idx],
            }
    except Exception as e:
        print(f"⚠️ Batch encoding failed, falling back to sequential mode. Error: {e}")
        for uid, profile in tqdm(uid_to_profile.items(), desc="Encoding users"):
            try:
                emb = model.encode(profile, convert_to_numpy=True)
                user_embeddings[uid] = {"embedding": emb, "product_profile": profile}
            except Exception as err:
                print(f"   ↳ Skipped user {uid}: {err}")

    with open(output_file, 'wb') as f:
        pickle.dump(user_embeddings, f)

    print(f"🎉 SUCCESS! User embeddings saved to:\n {os.path.abspath(output_file)}")
    print(f"   Total users: {len(user_embeddings):,}")


def main():
    print("\n" + "=" * 60)
    print("AMAZON BEAUTY: FINAL USER EMBEDDING GENERATION")
    print("=" * 60)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = script_dir
    while os.path.basename(project_root) and \
          os.path.basename(project_root) != "1_LLM_Playlist":
        parent = os.path.dirname(project_root)
        if parent == project_root:
            break
        project_root = parent
    if os.path.basename(project_root) != "1_LLM_Playlist":
        project_root = os.getcwd()

    data_dir = os.path.join(project_root, "data")
    uid_to_profile = download_and_parse_amazon_beauty(data_dir)

    finetuned_model_dir = os.path.join(project_root, 'amazon_beauty_cross_entropy_model')
    output_file = os.path.join(
        project_root, 'data', 'amazon_beauty', 'embeddings',
        'final_embeddings', 'user_embeddings_finetuned.pkl'
    )

    try:
        model, device = load_fine_tuned_model(finetuned_model_dir)
        print(f" -> Active Compute Target: [{str(device).upper()}]")
        compute_and_save_user_embeddings(uid_to_profile, model, output_file)
    except Exception as err:
        print(f"\n❌ PIPELINE TERMINATED UNEXPECTEDLY:\n{err}")


if __name__ == "__main__":
    main()
