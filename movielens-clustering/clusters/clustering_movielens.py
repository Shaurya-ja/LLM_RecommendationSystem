##################################################################
# Code to cluster MovieLens-100K users via K-Means              #
# Adapted from: clustering-no-split/clusters/                   #
#               clustering-no-split.py                          #
#                                                               #
# Output columns mirror the playlist pipeline exactly:          #
#   Cluster ID | User ID | User Genre Profile | Movie Texts     #
#   (cf. Cluster ID | Playlist ID | Playlist Title | Tracks)    #
#                                                               #
# "User Genre Profile" = the user's top-3 genres by frequency, #
# playing the same role as "Playlist Title" — a concise text   #
# label that describes what the entity is "about".             #
##################################################################

import os
import csv
import pickle
import numpy as np
from collections import Counter
from sklearn.cluster import KMeans
from tqdm import tqdm


# ──────────────────────────────────────────────────────────────────────
# HELPER — build a short "genre title" per user
# ──────────────────────────────────────────────────────────────────────

def derive_user_genre_profile(movie_texts_list):
    """
    Builds a short, human-readable genre label for a user, analogous
    to the Playlist Title in the playlist pipeline.

    For each movie text (format: "Title | Genre1, Genre2"), extract
    genres, count them, and return the top-3 as a comma-separated string.

    Example: "Drama, Comedy, Thriller"
    """
    genre_counter = Counter()
    for text in movie_texts_list:
        if '|' in text:
            genre_part = text.split('|', 1)[1]
            for g in genre_part.split(','):
                g = g.strip()
                if g:
                    genre_counter[g] += 1
    top_genres = [g for g, _ in genre_counter.most_common(3)]
    return ", ".join(top_genres) if top_genres else "Unknown"


# ──────────────────────────────────────────────────────────────────────
# CLUSTERING FUNCTION
# ──────────────────────────────────────────────────────────────────────

def cluster_users(user_embeddings, num_clusters, user_movie_texts, output_file):
    """
    Applies K-Means to user profile embeddings and writes the result CSV.

    Output columns mirror the playlist pipeline exactly:
      Cluster ID | User ID | User Genre Profile | Movie Texts

    where "User Genre Profile" (top-3 genres) plays the role of
    "Playlist Title" — a short textual description of the entity.

    Parameters
    ----------
    user_embeddings  : dict  {user_id -> np.ndarray}
    num_clusters     : int   number of K-Means clusters
    user_movie_texts : dict  {user_id -> [movie_text, ...]}
    output_file      : str   path for the output CSV file
    """
    pids   = list(user_embeddings.keys())
    matrix = np.array([user_embeddings[u] for u in pids])

    print(f" -> Matrix prepared: {matrix.shape[0]} users x {matrix.shape[1]} embedding dims.")
    print(f" -> Initialising KMeans clustering for {num_clusters} target clusters...")

    kmeans = KMeans(n_clusters=num_clusters, random_state=0, n_init='auto')
    cluster_labels = kmeans.fit_predict(matrix)

    print(f" -> Writing cluster assignments to: {output_file}")
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # Header mirrors playlist pipeline exactly:
        # Cluster ID | User ID | User Genre Profile | Movie Texts
        #        (cf: Cluster ID | Playlist ID | Playlist Title | Tracks)
        writer.writerow(["Cluster ID", "User ID", "User Genre Profile", "Movie Texts"])
        for uid, label in tqdm(zip(pids, cluster_labels), total=len(pids),
                               desc="Writing clusters", unit="user"):
            movie_list = user_movie_texts.get(uid, [])
            genre_profile = derive_user_genre_profile(movie_list)
            movies_str = ";".join(movie_list)
            writer.writerow([label, uid, genre_profile, movies_str])


# ──────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("MOVIELENS-100K: USER K-MEANS CLUSTERING")
    print("=" * 60)

    current_working_dir = os.getcwd()

    # Mirror the playlist pipeline's directory convention under data/movielens/
    embeddings_dir = os.path.join(current_working_dir, "data", "movielens", "embeddings")
    output_dir     = os.path.join(current_working_dir, "data", "movielens", "clustering", "clusters", "50")

    embeddings_file = os.path.join(embeddings_dir, "user_embeddings.pkl")
    output_file     = os.path.join(output_dir, "clusters.csv")

    os.makedirs(output_dir, exist_ok=True)

    print(f" -> Source embeddings : {embeddings_file}")
    print(f" -> Target output CSV : {output_file}")
    print("=" * 60 + "\n")

    if not os.path.exists(embeddings_file):
        print(f"❌ ERROR: Could not locate embeddings file at:\n{embeddings_file}")
        print("Please run 'movie_embeddings_movielens.py' first.")
        return

    print(" -> Loading precomputed user embeddings...")
    with open(embeddings_file, 'rb') as f:
        data = pickle.load(f)

    user_embeddings  = data["user_embeddings"]
    user_movie_texts = data["user_movie_texts"]

    # Number of clusters: 50 is a sensible default for 943 MovieLens users.
    # Adjust NUM_CLUSTERS here as needed.
    NUM_CLUSTERS = 50

    cluster_users(
        user_embeddings  = user_embeddings,
        num_clusters     = NUM_CLUSTERS,
        user_movie_texts = user_movie_texts,
        output_file      = output_file,
    )

    print(f"\n🎉 SUCCESS! {len(user_embeddings):,} users assigned to {NUM_CLUSTERS} clusters.")
    print(f"   File saved to:\n   {output_file}\n")


if __name__ == "__main__":
    main()
