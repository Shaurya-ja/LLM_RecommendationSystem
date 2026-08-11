##############################################################
# Code to precompute user embeddings for MovieLens-100K     #
# Adapted from: clustering-no-split/embeddings/             #
#               track_embeddings_no-split.py                #
#                                                           #
# Strategy:                                                 #
#  - Each movie is represented as a text string combining   #
#    its title and genres (e.g. "Toy Story | Animation,     #
#    Children's, Comedy")                                   #
#  - For each user, average the embeddings of all movies   #
#    they have rated to build a user profile vector.        #
#  - This mirrors the playlist pipeline where track        #
#    embeddings are averaged to form a playlist embedding.  #
##############################################################

import os
import zipfile
import urllib.request
import pickle
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer


# ──────────────────────────────────────────────────────────────────────
# DATA LOADING HELPERS
# ──────────────────────────────────────────────────────────────────────

def download_and_extract_movielens(dest_dir="data"):
    """Downloads and extracts MovieLens-100K dataset if not already present."""
    os.makedirs(dest_dir, exist_ok=True)
    zip_path = os.path.join(dest_dir, "ml-100k.zip")
    extract_path = os.path.join(dest_dir, "ml-100k")

    url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

    if not os.path.exists(os.path.join(extract_path, "u.data")):
        print(f"📥 MovieLens-100K dataset not found. Downloading from {url}...")
        urllib.request.urlretrieve(url, zip_path)
        print("📦 Extracting zip file...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(dest_dir)
        if os.path.exists(zip_path):
            os.remove(zip_path)
        print("✅ Dataset successfully downloaded and extracted.")
    else:
        print("✅ MovieLens-100K dataset already present locally.")

    return extract_path


def load_movie_titles_and_genres(item_file):
    """
    Loads movie metadata from u.item.
    Returns a dict: {movie_id (str) -> text_description (str)}

    The text description combines the movie title and its genres into a
    single natural-language string, analogous to a track's name in the
    playlist pipeline.  Example: "Toy Story (1995) | Animation, Children's"
    """
    movie_texts = {}
    # Genre list provided by MovieLens README (pipe-delimited binary flags)
    genre_names = [
        "unknown", "Action", "Adventure", "Animation", "Children's",
        "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
        "Film-Noir", "Horror", "Musical", "Mystery", "Romance",
        "Sci-Fi", "Thriller", "War", "Western"
    ]

    with open(item_file, 'r', encoding='latin-1') as f:
        for line in f:
            parts = line.strip().split('|')
            if len(parts) < 24:
                continue
            movie_id = parts[0]
            title = parts[1]
            # Genre flags start at column 5; pick active genres
            genre_flags = parts[5:5 + len(genre_names)]
            active_genres = [genre_names[i] for i, flag in enumerate(genre_flags) if flag == '1']
            genre_str = ", ".join(active_genres) if active_genres else "Unknown"
            movie_texts[movie_id] = f"{title} | {genre_str}"

    return movie_texts


def load_user_movie_texts(ratings_file, movie_texts):
    """
    Loads user–movie interactions from u.data and maps each
    movie ID to its text description.

    Returns a dict: {user_id (str) -> [movie_text_1, movie_text_2, ...]}

    This mirrors load_playlist_track_titles() in the playlist pipeline,
    where each playlist maps to a list of track-title strings.
    """
    user_movie_texts = {}

    with open(ratings_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 2:
                continue
            user_id, movie_id = parts[0], parts[1]
            text = movie_texts.get(movie_id)
            if text:
                if user_id not in user_movie_texts:
                    user_movie_texts[user_id] = []
                user_movie_texts[user_id].append(text)

    return user_movie_texts


# ──────────────────────────────────────────────────────────────────────
# EMBEDDING COMPUTATION
# ──────────────────────────────────────────────────────────────────────

def compute_movie_embeddings(model, user_movie_texts):
    """
    Embeds each unique movie text string using SentenceBERT.

    Returns a dict: {movie_text -> embedding_vector}

    Mirrors compute_track_embeddings() from the playlist pipeline.
    """
    unique_texts = list(set(
        text for texts in user_movie_texts.values() for text in texts
    ))
    print(f" -> Encoding {len(unique_texts):,} unique movie text descriptions...")
    embedding_array = model.encode(
        unique_texts,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    movie_embeddings = {text: emb for text, emb in zip(unique_texts, embedding_array)}
    return movie_embeddings


def compute_user_embeddings(user_movie_texts, movie_embeddings):
    """
    Builds a per-user embedding by averaging the embeddings of all
    movies that user has rated.

    Returns a dict: {user_id -> user_profile_embedding_vector}

    Mirrors compute_playlist_embeddings() from the playlist pipeline,
    where per-playlist embeddings are computed as mean track embeddings.
    """
    user_embeddings = {}
    for uid, texts in tqdm(user_movie_texts.items(), desc="Building user profiles", unit="user"):
        valid_embs = [movie_embeddings[t] for t in texts if t in movie_embeddings]
        if valid_embs:
            user_embeddings[uid] = np.mean(valid_embs, axis=0)
    return user_embeddings


# ──────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("MOVIELENS-100K: USER PROFILE EMBEDDING GENERATION")
    print("=" * 60)

    # Resolve project root from this script's location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Structure: <project_root>/movielens-clustering/embeddings/
    project_root = os.path.dirname(os.path.dirname(script_dir))
    print(f" -> Project Root: {project_root}")

    # Download dataset if needed
    data_dir = os.path.join(project_root, "data")
    extract_path = download_and_extract_movielens(data_dir)

    ratings_file = os.path.join(extract_path, "u.data")
    item_file    = os.path.join(extract_path, "u.item")

    output_dir  = os.path.join(project_root, "data", "movielens", "embeddings")
    output_file = os.path.join(output_dir, "user_embeddings.pkl")
    os.makedirs(output_dir, exist_ok=True)
    print(f" -> Output file: {output_file}")

    # Load a pre-trained SentenceBERT model (same model family as playlist pipeline)
    model = SentenceTransformer('sentence-transformers/all-mpnet-base-v2')

    print(" -> Loading movie metadata (titles + genres)...")
    movie_texts = load_movie_titles_and_genres(item_file)
    print(f" -> Loaded {len(movie_texts):,} movie descriptions.")

    print(" -> Loading user–movie rating interactions...")
    user_movie_texts = load_user_movie_texts(ratings_file, movie_texts)
    print(f" -> Loaded interaction profiles for {len(user_movie_texts):,} users.")

    movie_embeddings = compute_movie_embeddings(model, user_movie_texts)
    user_embeddings  = compute_user_embeddings(user_movie_texts, movie_embeddings)

    # Save in the same format as the playlist pipeline pickle
    embeddings_data = {
        "user_embeddings":   user_embeddings,    # {user_id -> vector}
        "user_movie_texts":  user_movie_texts,   # {user_id -> [movie_text, ...]}
        "movie_texts":       movie_texts,        # {movie_id -> text_description}
    }

    with open(output_file, 'wb') as f:
        pickle.dump(embeddings_data, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"\n🎉 SUCCESS! User embeddings saved to:\n {output_file}")
    print(f"   Total users embedded: {len(user_embeddings):,}")


if __name__ == "__main__":
    main()
