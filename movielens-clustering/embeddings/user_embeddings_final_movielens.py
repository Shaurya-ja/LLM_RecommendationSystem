##########################################################################
# Generate final user embeddings using the fine-tuned model            #
# MovieLens-100K version                                               #
# Adapted from: embeddings/playlists_embeddings_final.py               #
#                                                                       #
# Strategy:                                                             #
#  - For each user, build a "genre profile" string by concatenating    #
#    the genres of all movies they have rated.                         #
#  - Encode these strings with the fine-tuned SentenceBERT model.     #
#  - Save the resulting per-user embeddings to a pickle file.          #
#  - Mirrors playlists_embeddings_final.py where playlist titles are   #
#    encoded with the fine-tuned model.                                #
##########################################################################

import os
import zipfile
import urllib.request
import torch
import pickle
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer


# ──────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────

def download_and_extract_movielens(dest_dir="data"):
    """Downloads and extracts MovieLens-100K dataset if not already present."""
    os.makedirs(dest_dir, exist_ok=True)
    zip_path     = os.path.join(dest_dir, "ml-100k.zip")
    extract_path = os.path.join(dest_dir, "ml-100k")
    url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

    if not os.path.exists(os.path.join(extract_path, "u.data")):
        print(f"📥 Downloading MovieLens-100K from {url}...")
        urllib.request.urlretrieve(url, zip_path)
        print("📦 Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(dest_dir)
        if os.path.exists(zip_path):
            os.remove(zip_path)
        print("✅ Dataset ready.")
    else:
        print("✅ MovieLens-100K already present locally.")
    return extract_path


def load_fine_tuned_model(model_dir):
    """
    Loads the fine-tuned SentenceBERT model from a local directory.
    Mirrors load_fine_tuned_model() in playlists_embeddings_final.py.
    """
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


def build_user_genre_profiles(ratings_file, item_file):
    """
    Builds a dict: {user_id (str) -> genre_profile_string}

    The genre profile string is a space-separated list of all genre tokens
    from every movie the user has rated.  This is the MovieLens analogue of
    a playlist title: a short textual summary of what the user watches.

    Example: "Drama Comedy Thriller Action Drama"  (repeated genres are
    kept deliberately to reflect a user's taste intensity.)
    """
    # Parse genre names from u.item
    genre_names = [
        "unknown", "Action", "Adventure", "Animation", "Children's",
        "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
        "Film-Noir", "Horror", "Musical", "Mystery", "Romance",
        "Sci-Fi", "Thriller", "War", "Western"
    ]

    movie_genres = {}   # {movie_id -> [active_genre, ...]}
    with open(item_file, 'r', encoding='latin-1') as f:
        for line in f:
            parts = line.strip().split('|')
            if len(parts) < 24:
                continue
            mid   = parts[0]
            flags = parts[5:5 + len(genre_names)]
            active = [genre_names[i] for i, flag in enumerate(flags) if flag == '1']
            movie_genres[mid] = active

    user_genre_tokens = {}  # {user_id -> [genre_token, ...]}
    with open(ratings_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 2:
                continue
            uid, mid = parts[0], parts[1]
            genres = movie_genres.get(mid, [])
            user_genre_tokens.setdefault(uid, []).extend(genres)

    # Collapse to single string per user
    uid_to_profile = {
        uid: " ".join(tokens) if tokens else "Unknown"
        for uid, tokens in user_genre_tokens.items()
    }
    return uid_to_profile


def compute_and_save_user_embeddings(uid_to_profile, model, output_file):
    """
    Encodes each user's genre-profile string and saves embeddings.
    Mirrors compute_and_save_embeddings() from playlists_embeddings_final.py.
    """
    abs_output_dir = os.path.dirname(os.path.abspath(output_file))
    os.makedirs(abs_output_dir, exist_ok=True)

    uids     = list(uid_to_profile.keys())
    profiles = [str(uid_to_profile[u]) for u in uids]

    user_embeddings = {}
    print(" -> Running batch encoding of user genre profiles...")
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
                "genre_profile": profiles[idx],
            }
    except Exception as e:
        print(f"⚠️  Batch encoding failed, falling back to sequential mode. Error: {e}")
        for uid, profile in tqdm(uid_to_profile.items(), desc="Encoding users"):
            try:
                emb = model.encode(profile, convert_to_numpy=True)
                user_embeddings[uid] = {"embedding": emb, "genre_profile": profile}
            except Exception as err:
                print(f"   ↳ Skipped user {uid}: {err}")

    with open(output_file, 'wb') as f:
        pickle.dump(user_embeddings, f)

    print(f"🎉 SUCCESS! User embeddings saved to:\n {os.path.abspath(output_file)}")
    print(f"   Total users: {len(user_embeddings):,}")


# ──────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("MOVIELENS-100K: FINAL USER EMBEDDING GENERATION")
    print("=" * 60)

    # 1. Resolve project root
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = script_dir
    while os.path.basename(project_root) and \
          os.path.basename(project_root) != "1_LLM_Playlist":
        parent = os.path.dirname(project_root)
        if parent == project_root:
            break
        project_root = parent
    if os.path.basename(project_root) != "1_LLM_Playlist":
        project_root = os.getcwd()
    print(f" -> Project Root Location: {project_root}")

    # 2. Data paths
    data_dir     = os.path.join(project_root, "data")
    extract_path = download_and_extract_movielens(data_dir)

    ratings_file = os.path.join(extract_path, "u.data")
    item_file    = os.path.join(extract_path, "u.item")

    # 3. Model path — adjust to select cross-entropy or triplet model
    # Set to 'movielens_cross_entropy_model' or 'movielens_triplet_model'
    finetuned_model_dir = os.path.join(project_root, 'movielens_cross_entropy_model')

    output_file = os.path.join(
        project_root, 'data', 'movielens', 'embeddings',
        'final_embeddings', 'user_embeddings_finetuned.pkl'
    )

    try:
        model, device = load_fine_tuned_model(finetuned_model_dir)
        print(f" -> Active Compute Target: [{str(device).upper()}]")

        print(" -> Building user genre profiles from rating history...")
        uid_to_profile = build_user_genre_profiles(ratings_file, item_file)
        print(f" -> Successfully profiled {len(uid_to_profile):,} users.")

        compute_and_save_user_embeddings(uid_to_profile, model, output_file)

    except Exception as err:
        print(f"\n❌ PIPELINE TERMINATED UNEXPECTEDLY:\n{err}")


if __name__ == "__main__":
    main()
