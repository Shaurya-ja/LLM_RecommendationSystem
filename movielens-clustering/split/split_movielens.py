##########################################################################
# Randomly split MovieLens-100K clusters into train / val / test sets  #
# Adapted from: clustering-no-split/split/split_represented.py         #
#                                                                       #
# Strategy:                                                             #
#  - Read the genre-enriched analysis CSV (clusters_with_genre_pct.csv)#
#  - For each cluster, shuffle its rows and apply a local 80/10/10     #
#    train/val/test split so that every cluster is represented in       #
#    every partition — identical to the playlist pipeline approach.     #
#  - Output three CSV files:                                            #
#      clusters_train.csv  (80 %)                                       #
#      clusters_val.csv    (10 %)                                       #
#      clusters_test.csv   (10 %)                                       #
##########################################################################

import os
import csv
import random
from tqdm import tqdm

# Reproducibility seed (same as playlist pipeline)
random.seed(1)


# ──────────────────────────────────────────────────────────────────────
# PATHS  (relative to project root / cwd, mirroring split_represented.py)
# ──────────────────────────────────────────────────────────────────────

input_dir  = 'data/movielens/clustering/analysis/50/'
output_dir = 'data/movielens/clustering/split/represented/'
os.makedirs(output_dir, exist_ok=True)

# Reads clusters_with_exact_matches.csv — same filename as playlist pipeline
input_clusters_file    = os.path.join(input_dir,  'clusters_with_exact_matches.csv')
output_clusters_train  = os.path.join(output_dir, 'clusters_train.csv')
output_clusters_val    = os.path.join(output_dir, 'clusters_val.csv')
output_clusters_test   = os.path.join(output_dir, 'clusters_test.csv')


# ──────────────────────────────────────────────────────────────────────
# LOAD
# ──────────────────────────────────────────────────────────────────────

clusters = {}   # {cluster_id -> [row_dict, ...]}

print(f"Reading clusters from: {input_clusters_file}")
with open(input_clusters_file, 'r', newline='', encoding='utf-8') as f:
    reader  = csv.DictReader(f)
    headers = reader.fieldnames

    for row in tqdm(reader, desc="Reading clusters_with_genre_pct.csv", unit="row"):
        cluster_id = row["Cluster ID"]
        clusters.setdefault(cluster_id, []).append(row)

print(f"Total clusters found: {len(clusters)}")


# ──────────────────────────────────────────────────────────────────────
# OPEN OUTPUT FILES
# ──────────────────────────────────────────────────────────────────────

train_file = open(output_clusters_train, 'w', newline='', encoding='utf-8')
val_file   = open(output_clusters_val,   'w', newline='', encoding='utf-8')
test_file  = open(output_clusters_test,  'w', newline='', encoding='utf-8')

train_writer = csv.DictWriter(train_file, fieldnames=headers)
val_writer   = csv.DictWriter(val_file,   fieldnames=headers)
test_writer  = csv.DictWriter(test_file,  fieldnames=headers)

train_writer.writeheader()
val_writer.writeheader()
test_writer.writeheader()


# ──────────────────────────────────────────────────────────────────────
# SPLIT  — 80 / 10 / 10 per cluster (mirrors split_represented.py)
# ──────────────────────────────────────────────────────────────────────

for cluster_id, rows in tqdm(clusters.items(), desc="Splitting clusters", unit="cluster"):
    random.shuffle(rows)
    nb_total = len(rows)

    nb_val   = int(0.1 * nb_total)
    nb_test  = int(0.1 * nb_total)
    nb_train = nb_total - nb_val - nb_test

    train_rows = rows[:nb_train]
    val_rows   = rows[nb_train: nb_train + nb_val]
    test_rows  = rows[nb_train + nb_val:]

    for r in train_rows:
        train_writer.writerow(r)
    for r in val_rows:
        val_writer.writerow(r)
    for r in test_rows:
        test_writer.writerow(r)


# ──────────────────────────────────────────────────────────────────────
# CLOSE FILES
# ──────────────────────────────────────────────────────────────────────

train_file.close()
val_file.close()
test_file.close()

print(f"\nTrain CSV : {output_clusters_train}")
print(f"Val CSV   : {output_clusters_val}")
print(f"Test CSV  : {output_clusters_test}")
