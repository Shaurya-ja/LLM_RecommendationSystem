##########################################################################
# Code to remove miscellaneous clusters from MovieLens-100K pipeline   #
# Adapted from: clustering-no-split/clean/clean-clusters-no-split.py   #
#                                                                       #
# Reads clusters_with_exact_matches.csv (same name as playlist output) #
# and filters rows where Exact Match Percentage <= threshold (2%).      #
# Identical logic to the playlist pipeline.                             #
##########################################################################

import os
import csv


# ──────────────────────────────────────────────────────────────────────
# FILTERING FUNCTION
# ──────────────────────────────────────────────────────────────────────

def filter_clusters_by_exact_match(input_file, output_file, threshold=2.0):
    """
    Retains only rows whose 'Exact Match Percentage' exceeds `threshold`.

    Identical logic to the playlist pipeline's filter_clusters_by_exact_match().
    """
    print(f" -> Reading data from: {input_file}")

    with open(input_file, 'r', newline='', encoding='utf-8') as infile, \
         open(output_file, 'w', newline='', encoding='utf-8') as outfile:

        reader    = csv.DictReader(infile, delimiter=',')
        fieldnames = reader.fieldnames
        writer    = csv.DictWriter(outfile, fieldnames=fieldnames, delimiter=',')
        writer.writeheader()

        count = 0
        for row in reader:
            try:
                percentage = float(row["Exact Match Percentage"].replace('%', '').strip())
                if percentage > threshold:
                    writer.writerow(row)
                    count += 1
            except (ValueError, KeyError):
                continue

    print(f" -> Successfully filtered and retained {count} rows.")


# ──────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 50)
    print("MOVIELENS PIPELINE: FILTERING MISCELLANEOUS CLUSTERS")
    print("=" * 50)

    script_dir               = os.path.dirname(os.path.abspath(__file__))
    movielens_clustering_dir = os.path.dirname(script_dir)
    project_root             = os.path.dirname(movielens_clustering_dir)
    print(f" -> Project Root: {project_root}")

    # Reads from analysis (clusters_with_exact_matches.csv — same name as playlist pipeline)
    input_dir  = os.path.join(project_root, "data", "movielens", "clustering", "analysis", "50")
    output_dir = os.path.join(project_root, "data", "movielens", "clustering", "clean", "50")

    input_file  = os.path.join(input_dir,  "clusters_with_exact_matches.csv")
    output_file = os.path.join(output_dir, "clean_clusters.csv")

    print(f" -> Target Output Directory:\n    {output_dir}")
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(input_file):
        print(f"\n❌ CRITICAL ERROR: Input analysis file not found at:\n{input_file}")
        print("Please verify that 'percent_movielens.py' ran successfully first.")
        return

    filter_clusters_by_exact_match(input_file, output_file, threshold=2)

    print("\n🎉 SUCCESS! Filtered records generated safely.")
    print(f" Cleaned CSV saved to: {output_file}\n")


if __name__ == "__main__":
    main()
