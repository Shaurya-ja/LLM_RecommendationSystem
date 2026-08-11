##########################################################################
# Code to remove miscellaneous clusters from Amazon Beauty pipeline     #
# Adapted from: clustering-no-split/clean/clean-clusters-no-split.py   #
##########################################################################

import os
import csv


def filter_clusters_by_exact_match(input_file, output_file, threshold=2.0):
    print(f" -> Reading data from: {input_file}")

    with open(input_file, 'r', newline='', encoding='utf-8') as infile, \
         open(output_file, 'w', newline='', encoding='utf-8') as outfile:

        reader = csv.DictReader(infile, delimiter=',')
        fieldnames = reader.fieldnames
        writer = csv.DictWriter(outfile, fieldnames=fieldnames, delimiter=',')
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


def main():
    print("\n" + "=" * 50)
    print("AMAZON BEAUTY PIPELINE: FILTERING MISCELLANEOUS CLUSTERS")
    print("=" * 50)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    clustering_dir = os.path.dirname(script_dir)
    project_root = os.path.dirname(clustering_dir)

    input_dir = os.path.join(project_root, "data", "amazon_beauty", "clustering", "analysis", "50")
    output_dir = os.path.join(project_root, "data", "amazon_beauty", "clustering", "clean", "50")

    input_file = os.path.join(input_dir, "clusters_with_exact_matches.csv")
    output_file = os.path.join(output_dir, "clean_clusters.csv")

    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(input_file):
        print(f"\n❌ CRITICAL ERROR: Input analysis file not found at:\n{input_file}")
        print("Please verify that 'percent_amazon.py' ran successfully first.")
        return

    filter_clusters_by_exact_match(input_file, output_file, threshold=2)

    print("\n🎉 SUCCESS! Filtered records generated safely.")
    print(f" Cleaned CSV saved to: {output_file}\n")


if __name__ == "__main__":
    main()
