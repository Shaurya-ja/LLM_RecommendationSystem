######################################################################
# Code to compute genre-match percentage for MovieLens clusters     #
# Adapted from: clustering-no-split/clusters/percent-no-split.py    #
#                                                                    #
# Mirrors the playlist pipeline output format exactly:              #
#   Cluster ID | User ID | User Genre Profile | Exact Match %       #
#                          | Movie Texts                            #
# (cf: Cluster ID | Playlist ID | Playlist Title | Exact Match % |  #
#      Tracks)                                                       #
#                                                                    #
# "Exact Match %" for MovieLens = percentage of users in the same   #
# cluster who share the same top-genre profile string.              #
# This exactly mirrors the playlist pipeline where the most common  #
# playlist title in a cluster determines the exact match %.         #
######################################################################

import os
import csv
from collections import Counter


# ──────────────────────────────────────────────────────────────────────
# ANALYSIS FUNCTION
# ──────────────────────────────────────────────────────────────────────

def analyze_clusters_with_exact_matches(input_file, output_file):
    """
    Reads clusters.csv, computes per-cluster Exact Match Percentage
    (based on the most frequent "User Genre Profile" value in each cluster),
    and writes an enriched CSV.

    Column layout mirrors the playlist pipeline:
      Cluster ID | User ID | User Genre Profile | Exact Match Percentage | Movie Texts

    The Exact Match % = (count of the most common User Genre Profile in
    the cluster / total users in the cluster) * 100  — identical logic to
    the playlist pipeline where the most common Playlist Title was counted.
    """
    cluster_profiles = {}   # {cluster_id -> [genre_profile_str, ...]}

    print(f" -> Reading cluster data from: {input_file}")
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cluster_id = row["Cluster ID"]
            profile    = row["User Genre Profile"]
            cluster_profiles.setdefault(cluster_id, []).append(profile)

    # Compute exact match percentage per cluster —
    # identical algorithm to the playlist percent-no-split.py
    exact_match_percentages = {}
    for cluster_id, profiles in cluster_profiles.items():
        title_counts        = Counter(profiles)
        most_frequent_count = max(title_counts.values())
        total               = len(profiles)
        exact_match_percentages[cluster_id] = (most_frequent_count / total) * 100

    # Inject the new "Exact Match Percentage" column after "User Genre Profile",
    # mirroring the column injection pattern of the playlist pipeline.
    print(f" -> Writing enriched analysis to: {output_file}")
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', newline='', encoding='utf-8') as f_out:

        reader = csv.reader(f_in)
        writer = csv.writer(f_out)

        header = next(reader)
        # New column injected after col index 2 ("User Genre Profile"),
        # matching the playlist pattern: [..., Playlist Title, Exact Match Percentage, Tracks]
        new_header = header[:3] + ["Exact Match Percentage"] + header[3:]
        writer.writerow(new_header)

        for row in reader:
            cluster_id  = row[0]
            exact_match = exact_match_percentages.get(cluster_id, 0.0)
            new_row     = row[:3] + [f"{exact_match:.2f}"] + row[3:]
            writer.writerow(new_row)

    print(f" -> Clusters processed: {len(exact_match_percentages)}")


# ──────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 50)
    print("MOVIELENS PIPELINE: EXACT MATCH PERCENTAGE")
    print("=" * 50)

    script_dir               = os.path.dirname(os.path.abspath(__file__))
    movielens_clustering_dir = os.path.dirname(script_dir)
    project_root             = os.path.dirname(movielens_clustering_dir)
    print(f" -> Project Root: {project_root}")

    input_dir  = os.path.join(project_root, "data", "movielens", "clustering", "clusters", "50")
    output_dir = os.path.join(project_root, "data", "movielens", "clustering", "analysis", "50")

    input_file  = os.path.join(input_dir,  "clusters.csv")
    output_file = os.path.join(output_dir, "clusters_with_exact_matches.csv")

    print(f" -> Target Output Directory:\n    {output_dir}")
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(input_file):
        print(f"\n❌ CRITICAL ERROR: Input clusters file not found at:\n{input_file}")
        print("Please run 'clustering_movielens.py' first.")
        return

    analyze_clusters_with_exact_matches(input_file, output_file)

    print("\n🎉 SUCCESS! The analysis directory and enriched CSV file were created.")
    print(f" File path: {output_file}\n")


if __name__ == "__main__":
    main()
