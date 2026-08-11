##################################################################
# Code to cluster Amazon Beauty users via K-Means                #
# Adapted from: clustering-no-split/clusters/                   #
#               clustering-no-split.py                          #
#                                                               #
# Output columns mirror the playlist pipeline exactly:          #
#   Cluster ID | User ID | User Product Profile | Item Texts    #
#   (cf. Cluster ID | Playlist ID | Playlist Title | Tracks)    #
##################################################################

import os
import csv
import pickle
import numpy as np
from collections import Counter
from sklearn.cluster import KMeans
from tqdm import tqdm


def derive_user_product_profile(item_texts_list):
    """
    Builds a short, human-readable profile for a user, analogous
    to Playlist Title in the playlist pipeline.
    """
    asins = []
    for text in item_texts_list:
        if 'Product ' in text:
            parts = text.split('|')[0].strip()
            asin = parts.replace('Product ', '')
            asins.append(asin)
    counts = Counter(asins)
    top_asins = [a for a, _ in counts.most_common(3)]
    return ", ".join(top_asins) if top_asins else "Beauty Consumer"


def cluster_users(user_embeddings, num_clusters, user_item_texts, output_file):
    """Applies K-Means to user embeddings and writes result CSV."""
    pids = list(user_embeddings.keys())
    matrix = np.array([user_embeddings[u] for u in pids])

    print(f" -> Matrix prepared: {matrix.shape[0]} users x {matrix.shape[1]} embedding dims.")
    print(f" -> Initialising KMeans clustering for {num_clusters} target clusters...")

    kmeans = KMeans(n_clusters=num_clusters, random_state=0, n_init='auto')
    cluster_labels = kmeans.fit_predict(matrix)

    print(f" -> Writing cluster assignments to: {output_file}")
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Cluster ID", "User ID", "User Product Profile", "Item Texts"])
        for uid, label in tqdm(zip(pids, cluster_labels), total=len(pids),
                               desc="Writing clusters", unit="user"):
            item_list = user_item_texts.get(uid, [])
            product_profile = derive_user_product_profile(item_list)
            items_str = ";".join(item_list)
            writer.writerow([label, uid, product_profile, items_str])


def main():
    print("\n" + "=" * 60)
    print("AMAZON BEAUTY: USER K-MEANS CLUSTERING")
    print("=" * 60)

    current_working_dir = os.getcwd()

    embeddings_dir = os.path.join(current_working_dir, "data", "amazon_beauty", "embeddings")
    output_dir = os.path.join(current_working_dir, "data", "amazon_beauty", "clustering", "clusters", "50")

    embeddings_file = os.path.join(embeddings_dir, "user_embeddings.pkl")
    output_file = os.path.join(output_dir, "clusters.csv")

    os.makedirs(output_dir, exist_ok=True)

    print(f" -> Source embeddings : {embeddings_file}")
    print(f" -> Target output CSV : {output_file}")

    if not os.path.exists(embeddings_file):
        print(f"❌ ERROR: Could not locate embeddings file at:\n{embeddings_file}")
        print("Please run 'product_embeddings_amazon.py' first.")
        return

    print(" -> Loading precomputed user embeddings...")
    with open(embeddings_file, 'rb') as f:
        data = pickle.load(f)

    user_embeddings = data["user_embeddings"]
    user_item_texts = data["user_item_texts"]

    NUM_CLUSTERS = 50

    cluster_users(
        user_embeddings=user_embeddings,
        num_clusters=NUM_CLUSTERS,
        user_item_texts=user_item_texts,
        output_file=output_file,
    )

    print(f"\n🎉 SUCCESS! {len(user_embeddings):,} users assigned to {NUM_CLUSTERS} clusters.")
    print(f"   File saved to:\n   {output_file}\n")


if __name__ == "__main__":
    main()
