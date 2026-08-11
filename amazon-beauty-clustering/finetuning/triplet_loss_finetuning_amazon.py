##########################################################################
# Fine-tune SentenceBERT on Amazon Beauty clusters                      #
# using Triplet Loss (BatchAllTripletLoss)                             #
# Adapted from: finetuning/finetuning_triplet_loss.py                  #
##########################################################################

import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
import sentence_transformers
from sentence_transformers import SentenceTransformer, InputExample, losses


def get_triplet_evaluator():
    try:
        if hasattr(sentence_transformers, 'evaluation') and \
           hasattr(sentence_transformers.evaluation, 'TripletEvaluator'):
            return sentence_transformers.evaluation.TripletEvaluator
        if hasattr(sentence_transformers, 'evaluators') and \
           hasattr(sentence_transformers.evaluators, 'TripletEvaluator'):
            return sentence_transformers.evaluators.TripletEvaluator

        import importlib
        for mod_name in ['sentence_transformers.evaluation', 'sentence_transformers.evaluators']:
            try:
                mod = importlib.import_module(mod_name)
                if hasattr(mod, 'TripletEvaluator'):
                    return getattr(mod, 'TripletEvaluator')
            except ImportError:
                continue
    except Exception:
        pass
    return None


def main():
    print("\n" + "=" * 60)
    print("AMAZON BEAUTY: TRIPLET LOSS FINETUNING ENGINE")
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
    output_dir = os.path.join(project_root, 'amazon_beauty_triplet_model')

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

    train_df['Mapped Label'] = train_df['Cluster ID'].map(label_mapping)
    val_df = val_df[val_df['Cluster ID'].isin(label_mapping)].copy()
    val_df['Mapped Label'] = val_df['Cluster ID'].map(label_mapping)

    def create_input_examples(dataframe):
        examples = []
        for _, row in dataframe.iterrows():
            profile_text = str(row.get('User Product Profile', str(row['Cluster ID'])))
            examples.append(InputExample(
                texts=[profile_text],
                label=int(row['Mapped Label'])
            ))
        return examples

    train_examples = create_input_examples(train_df)
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)

    print(" -> Parsing anchor evaluation boundaries...")
    anchors, positives, negatives = [], [], []
    val_grouped = val_df.groupby('Mapped Label')
    cluster_keys = list(val_grouped.groups.keys())

    for label, group in val_grouped:
        titles = group['User Product Profile'].astype(str).tolist() \
                 if 'User Product Profile' in group.columns \
                 else group['Cluster ID'].astype(str).tolist()
        if len(titles) >= 2:
            neg_labels = [k for k in cluster_keys if k != label]
            if neg_labels:
                neg_group = val_grouped.get_group(neg_labels[0])
                neg_col = 'User Product Profile' if 'User Product Profile' in neg_group.columns else 'Cluster ID'
                neg_title = str(neg_group[neg_col].iloc[0])
                anchors.append(titles[0])
                positives.append(titles[1])
                negatives.append(neg_title)

    TripletEvaluatorClass = get_triplet_evaluator()
    evaluator = None
    if TripletEvaluatorClass and len(anchors) > 0:
        evaluator = TripletEvaluatorClass(
            anchors, positives, negatives,
            name='val-beauty-triplet-eval'
        )

    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    print(f" -> Allocated Hardware Accelerator: [{device.upper()}]")

    print(f" -> Downloading base weights for: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, device=device)
    train_loss = losses.BatchAllTripletLoss(model=model)

    os.makedirs(output_dir, exist_ok=True)

    print(f" 🚀 Starting triplet loss fine-tuning for {epochs} epochs...")
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        evaluator=evaluator,
        epochs=epochs,
        evaluation_steps=50,
        warmup_steps=100,
        output_path=output_dir,
        optimizer_params={'lr': learning_rate}
    )

    print(f"\n🎉 SUCCESS! Fine-tuned triplet model saved to:\n{output_dir}\n")


if __name__ == "__main__":
    main()
