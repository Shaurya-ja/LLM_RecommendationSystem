######################################################################
# Fine-tune SentenceBERT on Amazon Beauty clusters                   #
# using Softmax (Cross-Entropy) Loss                                 #
# Adapted from: finetuning/cross_entropy_model_finetuning.py        #
######################################################################

import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
import sentence_transformers
from sentence_transformers import SentenceTransformer, InputExample, losses


def get_similarity_evaluator(val_df):
    try:
        if hasattr(sentence_transformers, 'evaluation') and \
           hasattr(sentence_transformers.evaluation, 'EmbeddingSimilarityEvaluator'):
            EvaluatorClass = sentence_transformers.evaluation.EmbeddingSimilarityEvaluator
        else:
            import importlib
            EvaluatorClass = importlib.import_module(
                'sentence_transformers.evaluation').EmbeddingSimilarityEvaluator

        sentences1, sentences2, scores = [], [], []
        titles = val_df['User Product Profile'].astype(str).tolist()

        if len(titles) >= 2:
            for i in range(len(titles)):
                sentences1.append(str(titles[i]))
                sentences2.append(str(titles[i]))
                scores.append(1.0)
                neg_idx = (i + 1) % len(titles)
                sentences1.append(str(titles[i]))
                sentences2.append(str(titles[neg_idx]))
                scores.append(0.0)

        return EvaluatorClass(sentences1, sentences2, scores, name='val-beauty-similarity-eval')

    except Exception as e:
        print(f"⚠️ Warning building evaluator: {e}. Defaulting to Training-Only Mode.")
    return None


def main():
    print("\n" + "=" * 60)
    print("AMAZON BEAUTY: CROSS-ENTROPY FINETUNING ENGINE")
    print("=" * 60)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = script_dir
    while os.path.basename(project_root) and \
          os.path.basename(project_root) != "1_LLM_Playlist":
        parent = os.path.dirname(project_root)
        if parent == project_root:
            break
        project_root = parent

    if os.path.basename(project_root) != "1_LLM_Playlist":
        project_root = os.getcwd()

    MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
    clusters_csv = os.path.join(project_root, 'data', 'amazon_beauty', 'clustering',
                                'clusters', '50', 'clusters.csv')
    output_dir = os.path.join(project_root, 'amazon_beauty_cross_entropy_model')

    batch_size = 8
    epochs = 5
    learning_rate = 2e-5

    if not os.path.exists(clusters_csv):
        print(f"❌ CRITICAL ERROR: Target dataset missing.\n Path checked: {clusters_csv}")
        return

    print(" -> Loading cluster dataset into memory...")
    df = pd.read_csv(clusters_csv, low_memory=False)
    df['Cluster ID'] = df['Cluster ID'].astype(int)

    print(" -> Creating 80/20 train/validation split...")
    df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
    split_index = int(len(df_shuffled) * 0.8)
    train_df = df_shuffled.iloc[:split_index].copy()
    val_df = df_shuffled.iloc[split_index:].copy()

    unique_train_labels = sorted(train_df['Cluster ID'].unique())
    label_mapping = {orig: new for new, orig in enumerate(unique_train_labels)}
    num_labels = len(label_mapping)

    train_df['Mapped Label'] = train_df['Cluster ID'].map(label_mapping)

    def create_input_examples(dataframe):
        examples = []
        for _, row in dataframe.iterrows():
            profile_text = str(row.get('User Product Profile', str(row['Cluster ID'])))
            examples.append(InputExample(
                texts=[profile_text, profile_text],
                label=int(row['Mapped Label'])
            ))
        return examples

    train_examples = create_input_examples(train_df)
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)

    if 'User Product Profile' not in val_df.columns:
        val_df['User Product Profile'] = val_df['Cluster ID'].astype(str)
    evaluator = get_similarity_evaluator(val_df)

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

    fit_kwargs = {
        "train_objectives": [(train_dataloader, train_loss)],
        "epochs": epochs,
        "warmup_steps": 100,
        "output_path": output_dir,
        "optimizer_params": {'lr': learning_rate}
    }

    if evaluator is not None:
        fit_kwargs["evaluator"] = evaluator
        fit_kwargs["evaluation_steps"] = 50
        print(" -> Validation metrics pipeline enabled.")

    print(f" 🚀 Starting cross-entropy fine-tuning for {epochs} epochs...")
    model.fit(**fit_kwargs)

    print(f"\n🎉 SUCCESS! Fine-tuned cross-entropy model saved to:\n{output_dir}\n")


if __name__ == "__main__":
    main()
