######################################################################
# Fine-tune SentenceBERT on MovieLens-100K clusters                 #
# using Softmax (Cross-Entropy) Loss                                 #
# Adapted from: finetuning/cross_entropy_model_finetuning.py        #
#                                                                    #
# Strategy:                                                          #
#  - Each user's "title" for fine-tuning is the dominant-genre      #
#    label of their cluster (e.g. "Drama", "Action").               #
#    This mirrors the playlist pipeline where the playlist title     #
#    is the supervised signal.                                       #
#  - SoftmaxLoss maps each user's movie-taste profile text to a     #
#    cluster label, teaching the model to produce genre-discriminant #
#    embeddings.                                                     #
######################################################################

import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
import sentence_transformers
from sentence_transformers import SentenceTransformer, InputExample, losses


# ──────────────────────────────────────────────────────────────────────
# VALIDATION EVALUATOR
# ──────────────────────────────────────────────────────────────────────

def get_similarity_evaluator(val_df):
    """
    Builds an EmbeddingSimilarityEvaluator from the validation split.

    For MovieLens the 'sentence' is the dominant genre label
    (e.g. "Drama") rather than a playlist title.  The logic is
    identical to the playlist pipeline evaluator.
    """
    try:
        if hasattr(sentence_transformers, 'evaluation') and \
           hasattr(sentence_transformers.evaluation, 'EmbeddingSimilarityEvaluator'):
            EvaluatorClass = sentence_transformers.evaluation.EmbeddingSimilarityEvaluator
        else:
            import importlib
            EvaluatorClass = importlib.import_module(
                'sentence_transformers.evaluation').EmbeddingSimilarityEvaluator

        sentences1, sentences2, scores = [], [], []
        # Use the Dominant Genre as the "title" text
        titles = val_df['Dominant Genre'].astype(str).tolist()

        if len(titles) >= 2:
            for i in range(len(titles)):
                # Positive: genre matches itself
                sentences1.append(str(titles[i]))
                sentences2.append(str(titles[i]))
                scores.append(1.0)
                # Negative: compare with the next genre in the list
                neg_idx = (i + 1) % len(titles)
                sentences1.append(str(titles[i]))
                sentences2.append(str(titles[neg_idx]))
                scores.append(0.0)

        return EvaluatorClass(sentences1, sentences2, scores, name='val-genre-similarity-eval')

    except Exception as e:
        print(f"⚠️  Warning building evaluator: {e}. Defaulting to Training-Only Mode.")
    return None


# ──────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("MOVIELENS-100K: CROSS-ENTROPY FINETUNING ENGINE")
    print("=" * 60)

    # 1. Resolve project root from this script's location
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

    # 2. Paths — read from the clustering pipeline's output
    MODEL_NAME   = 'sentence-transformers/all-MiniLM-L6-v2'
    clusters_csv = os.path.join(project_root, 'data', 'movielens', 'clustering',
                                'clusters', '50', 'clusters.csv')
    output_dir   = os.path.join(project_root, 'movielens_cross_entropy_model')

    batch_size    = 8
    epochs        = 5
    learning_rate = 2e-5

    # 3. Check file availability
    if not os.path.exists(clusters_csv):
        print(f"❌ CRITICAL ERROR: Target dataset missing.\n Path checked: {clusters_csv}")
        return

    print(" -> Loading cluster dataset into memory...")
    df = pd.read_csv(clusters_csv, low_memory=False)
    df['Cluster ID'] = df['Cluster ID'].astype(int)

    # 4. 80 / 20 train / validation split
    print(" -> Creating 80/20 train/validation split...")
    df_shuffled  = df.sample(frac=1, random_state=42).reset_index(drop=True)
    split_index  = int(len(df_shuffled) * 0.8)
    train_df = df_shuffled.iloc[:split_index].copy()
    val_df   = df_shuffled.iloc[split_index:].copy()

    # 5. Re-map cluster IDs to contiguous 0-based integer labels
    unique_train_labels = sorted(train_df['Cluster ID'].unique())
    label_mapping = {orig: new for new, orig in enumerate(unique_train_labels)}
    num_labels    = len(label_mapping)

    train_df['Mapped Label'] = train_df['Cluster ID'].map(label_mapping)

    # 6. Build SoftmaxLoss InputExamples
    #    The "text" fed to the model is the dominant genre of the cluster,
    #    serving the same role as the playlist title in the original pipeline.
    def create_input_examples(dataframe):
        examples = []
        for _, row in dataframe.iterrows():
            # Use Dominant Genre as the supervised genre "title"
            genre_text = str(row.get('Dominant Genre', str(row['Cluster ID'])))
            examples.append(InputExample(
                texts=[genre_text, genre_text],
                label=int(row['Mapped Label'])
            ))
        return examples

    train_examples  = create_input_examples(train_df)
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)

    # 7. Validation evaluator
    # Inject Dominant Genre column into val_df if not present
    if 'Dominant Genre' not in val_df.columns:
        val_df['Dominant Genre'] = val_df['Cluster ID'].astype(str)
    evaluator = get_similarity_evaluator(val_df)

    # 8. Hardware device selection (MPS → CUDA → CPU, matching playlist pipeline)
    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    print(f" -> Allocated Hardware Accelerator: [{device.upper()}]")

    print(f" -> Downloading base weights for: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, device=device)

    try:
        emb_dim = model.get_embedding_dimension()
    except AttributeError:
        emb_dim = model.get_sentence_embedding_dimension()

    train_loss = losses.SoftmaxLoss(
        model=model,
        sentence_embedding_dimension=emb_dim,
        num_labels=num_labels
    )

    os.makedirs(output_dir, exist_ok=True)

    # 9. Fine-tune
    fit_kwargs = {
        "train_objectives": [(train_dataloader, train_loss)],
        "epochs":           epochs,
        "warmup_steps":     100,
        "output_path":      output_dir,
        "optimizer_params": {'lr': learning_rate}
    }

    if evaluator is not None:
        fit_kwargs["evaluator"]       = evaluator
        fit_kwargs["evaluation_steps"] = 50
        print(" -> Validation metrics pipeline enabled.")
    else:
        print("⚠️  Evaluator undefined. Evaluation skipped.")

    print(f" 🚀 Starting cross-entropy fine-tuning for {epochs} epochs...")
    model.fit(**fit_kwargs)

    print(f"\n🎉 SUCCESS! Fine-tuned cross-entropy model saved to:\n{output_dir}\n")


if __name__ == "__main__":
    main()
