######################################################################
# Code to compute exact-match percentage for Amazon Beauty clusters #
# Adapted from: clustering-no-split/clusters/percent-no-split.py    #
######################################################################

import os
import csv
from collections import Counter


def analyze_clusters_with_exact_matches(input_file, output_file):
    cluster_profiles = {}

    print(f" -> Reading cluster data from: {input_file}")
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cluster_id = row["Cluster ID"]
            profile = row["User Product Profile"]
            cluster_profiles.setdefault(cluster_id, []).append(profile)

    exact_match_percentages = {}
    for cluster_id, profiles in cluster_profiles.items():
        title_counts = Counter(profiles)
        most_frequent_count = max(title_counts.values())
        total = len(profiles)
        exact_match_percentages[cluster_id] = (most_frequent_count / total) * 100

    print(f" -> Writing enriched analysis to: {output_file}")
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', newline='', encoding='utf-8') as f_out:

        reader = csv.reader(f_in)
        writer = csv.writer(f_out)

        header = next(reader)
        new_header = header[:3] + ["Exact Match Percentage"] + header[3:]
        writer.writerow(new_header)

        for row in reader:
            cluster_id = row[0]
            exact_match = exact_match_percentages.get(cluster_id, 0.0)
            new_row = row[:3] + [f"{exact_match:.2f}"] + row[3:]
            writer.writerow(new_row)

    print(f" -> Clusters processed: {len(exact_match_percentages)}")


def main():
    print("\n" + "=" * 50)
    print("AMAZON BEAUTY PIPELINE: EXACT MATCH PERCENTAGE")
    print("=" * 50)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    clustering_dir = os.path.dirname(script_dir)
    project_root = os.path.dirname(clustering_dir)

    input_dir = os.path.join(project_root, "data", "amazon_beauty", "clustering", "clusters", "50")
    output_dir = os.path.join(project_root, "data", "amazon_beauty", "clustering", "analysis", "50")

    input_file = os.path.join(input_dir, "clusters.csv")
    output_file = os.path.join(output_dir, "clusters_with_exact_matches.csv")

    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(input_file):
        print(f"\n❌ CRITICAL ERROR: Input clusters file not found at:\n{input_file}")
        print("Please run 'clustering_amazon.py' first.")
        return

    analyze_clusters_with_exact_matches(input_file, output_file)

    print("\n🎉 SUCCESS! Analysis directory and enriched CSV file created.")
    print(f" File path: {output_file}\n")


if __name__ == "__main__":
    main()
