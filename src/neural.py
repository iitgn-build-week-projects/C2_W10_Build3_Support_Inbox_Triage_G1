
import csv
import json
import random
import re
import copy
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = ROOT / "data/splits/train.csv"
VAL_PATH = ROOT / "data/splits/val.csv"

OOS_TRAIN_PATH = ROOT / "data/oos_train.csv"
OOS_VAL_PATH = ROOT / "data/oos_val.csv"

MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results/val"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "neural.pt"
HISTORY_PATH = RESULT_DIR / "neural_history.csv"

SEED = 42
BATCH_SIZE = 32
EMBEDDING_DIM = 64
HIDDEN_DIM = 64
MAX_LEN = 40

EPOCHS = 40
LEARNING_RATE = 0.001
PATIENCE = 5

CONFIDENCE_THRESHOLD = 0.55

QUEUES = [
    "FRAUD",
    "CARDS",
    "CHARGES",
    "TRANSFERS",
    "TOPUPS",
    "ACCOUNT",
    "CASH"
]

LABELS = QUEUES + ["OUT_OF_SCOPE"]

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


# --------------------------------------------------
# 2. REPRODUCIBILITY
# --------------------------------------------------

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# --------------------------------------------------
# 3. TEXT PREPROCESSING
# --------------------------------------------------

def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def tokenize(text):

    text = clean_text(text)

    if not text:
        return []

    return text.split()


# --------------------------------------------------
# 4. LOAD DATA
# --------------------------------------------------



def load_data():
    import pandas as pd

    train_path = ROOT / "data" / "splits" / "train.csv"
    val_path = ROOT / "data" / "splits" / "val.csv"
    mapping_path = ROOT / "client" / "intent_to_queue.csv"

    # Read datasets
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    # Check required text column
    for name, df in [("Training", train_df), ("Validation", val_df)]:
        if "text" not in df.columns:
            raise ValueError(
                f"{name} CSV must contain a 'text' column. "
                f"Found: {df.columns.tolist()}"
            )

    # Convert intent labels into banking queues if needed
    if "queue" not in train_df.columns or "queue" not in val_df.columns:

        if "label" not in train_df.columns or "label" not in val_df.columns:
            raise ValueError(
                "Both CSV files must contain either 'queue' "
                "or 'label' columns."
            )

        mapping_df = pd.read_csv(mapping_path)

        intent_to_queue = {
            str(intent).strip().lower(): str(queue).strip().upper()
            for intent, queue in zip(
                mapping_df["intent"],
                mapping_df["queue"]
            )
        }

        def convert_labels(df, dataset_name):
            df = df.copy()

            # Convert each intent into its queue
            def map_label(x):
                label = str(x).strip().lower()

                if label in ["oos", "out_of_scope"]:
                    return "OUT_OF_SCOPE"

                return intent_to_queue.get(label)

            df["queue"] = df["label"].apply(map_label)

            # Check for unmapped labels
            missing = df.loc[df["queue"].isna(), "label"].unique()

            if len(missing) > 0:
                raise ValueError(
                    f"Unmapped intents in {dataset_name}: "
                    f"{missing.tolist()}"
                )

            return df

        train_df = convert_labels(train_df, "training data")
        val_df = convert_labels(val_df, "validation data")

        # Create ID column if missing.
    if "id" not in train_df.columns:
        train_df.insert(0, "id", range(len(train_df)))

    if "id" not in val_df.columns:
        val_df.insert(0, "id", range(len(val_df)))

    return train_df, val_df



# --------------------------------------------------
# 5. BUILD VOCABULARY
# --------------------------------------------------

def build_vocabulary(texts, min_frequency=2):

    word_counts = Counter()

    for text in texts:

        word_counts.update(tokenize(text))

    vocabulary = {
        PAD_TOKEN: 0,
        UNK_TOKEN: 1
    }

    for word, count in word_counts.items():

        if count >= min_frequency:

            vocabulary[word] = len(vocabulary)

    print("\nVocabulary size:", len(vocabulary))

    return vocabulary


# --------------------------------------------------
# 6. CONVERT TEXT INTO NUMBERS
# --------------------------------------------------

def encode_text(text, vocabulary):

    tokens = tokenize(text)

    token_ids = [
        vocabulary.get(token, vocabulary[UNK_TOKEN])
        for token in tokens
    ]

    # Keep a maximum of MAX_LEN tokens.
    token_ids = token_ids[:MAX_LEN]

    # Padding.
    token_ids += [0] * (MAX_LEN - len(token_ids))

    return token_ids


# --------------------------------------------------
# 7. DATASET
# --------------------------------------------------

class MessageDataset(Dataset):

    def __init__(self, dataframe, vocabulary):

        self.texts = dataframe["text"].tolist()

        self.labels = [
            LABELS.index(label)
            for label in dataframe["queue"]
        ]

        self.encoded = [
            encode_text(text, vocabulary)
            for text in self.texts
        ]

    def __len__(self):

        return len(self.texts)

    def __getitem__(self, index):

        x = torch.tensor(
            self.encoded[index],
            dtype=torch.long
        )

        y = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return x, y


# --------------------------------------------------
# 8. NEURAL NETWORK
# --------------------------------------------------

class NeuralNetwork(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        hidden_dim,
        num_classes
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.fc1 = nn.Linear(
            embedding_dim,
            hidden_dim
        )

        self.relu = nn.ReLU()

        self.dropout = nn.Dropout(0.3)

        self.fc2 = nn.Linear(
            hidden_dim,
            num_classes
        )

    def forward(self, x):

        # Convert word IDs into embeddings.
        embedded = self.embedding(x)

        # Ignore padding tokens.
        mask = (x != 0).unsqueeze(-1).float()

        # Mean pooling.
        summed = (embedded * mask).sum(dim=1)

        lengths = mask.sum(dim=1).clamp(min=1)

        x = summed / lengths

        # Hidden layer.
        x = self.fc1(x)

        x = self.relu(x)

        x = self.dropout(x)

        # Output layer.
        x = self.fc2(x)

        return x


# --------------------------------------------------
# 9. EVALUATION
# --------------------------------------------------

def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0

    all_predictions = []
    all_targets = []

    with torch.no_grad():

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            outputs = model(X_batch)

            loss = criterion(
                outputs,
                y_batch
            )

            total_loss += loss.item() * len(y_batch)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_targets.extend(
                y_batch.cpu().numpy()
            )

    avg_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(
        all_targets,
        all_predictions
    )

    macro_f1 = f1_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return avg_loss, accuracy, macro_f1


# --------------------------------------------------
# 10. TRAINING LOOP WITH EARLY STOPPING
# --------------------------------------------------

def train_model(model, train_loader, val_loader, criterion):

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")

    best_weights = None

    patience_counter = 0

    history = []

    for epoch in range(EPOCHS):

        model.train()

        total_train_loss = 0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(X_batch)

            loss = criterion(
                outputs,
                y_batch
            )

            loss.backward()

            optimizer.step()

            total_train_loss += (
                loss.item() * len(y_batch)
            )

        train_loss = (
            total_train_loss / len(train_loader.dataset)
        )

        val_loss, val_accuracy, val_f1 = evaluate(
            model,
            val_loader,
            criterion
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_macro_f1": val_f1
        })

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.4f} | "
            f"Val F1: {val_f1:.4f}"
        )

        # Save the best model.
        if val_loss < best_val_loss - 1e-4:

            best_val_loss = val_loss

            best_weights = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:

            patience_counter += 1

        # Early stopping.
        if patience_counter >= PATIENCE:

            print(
                f"\nEarly stopping at epoch {epoch + 1}"
            )

            break

    if best_weights is None:
        raise RuntimeError("No best model weights were saved.")

    model.load_state_dict(best_weights)

    pd.DataFrame(history).to_csv(
        HISTORY_PATH,
        index=False
    )

    print("\nTraining history saved:", HISTORY_PATH)

    return model, best_val_loss


# --------------------------------------------------
# 11. GENERATE VALIDATION PREDICTIONS
# --------------------------------------------------

def generate_predictions(
    model,
    dataframe,
    vocabulary,
    threshold
):

    model.eval()

    results = []

    with torch.no_grad():

        for _, row in dataframe.iterrows():

            encoded = encode_text(
                row["text"],
                vocabulary
            )

            x = torch.tensor(
                [encoded],
                dtype=torch.long
            ).to(DEVICE)

            outputs = model(x)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[0]

            confidence, predicted_index = (
                torch.max(probabilities, dim=0)
            )

            predicted_label = LABELS[
                predicted_index.item()
            ]

            confidence = confidence.item()

            # Do not automatically route OOS messages.
            if predicted_label == "OUT_OF_SCOPE":

                final_queue = "HUMAN"

            # Low-confidence messages go to a person.
            elif confidence < threshold:

                final_queue = "HUMAN"

            else:

                final_queue = predicted_label

            results.append({
                "id": row["id"],
                "queue": final_queue,
                "confidence": confidence
            })

    return pd.DataFrame(results)


# --------------------------------------------------
# 12. MAIN
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--threshold",
        type=float,
        default=CONFIDENCE_THRESHOLD
    )

    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    print("\nLoading data...")

    train_df, val_df = load_data()

    # Build vocabulary using training data only.
    vocabulary = build_vocabulary(
        train_df["text"].tolist()
    )

    # Create datasets.
    train_dataset = MessageDataset(
        train_df,
        vocabulary
    )

    val_dataset = MessageDataset(
        val_df,
        vocabulary
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Calculate class weights to account for imbalance.
    counts = train_df["queue"].value_counts()

    class_weights = torch.tensor(
        [
            len(train_df) / (
                len(LABELS) * counts[label]
            )
            for label in LABELS
        ],
        dtype=torch.float32
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # Initialize model.
    model = NeuralNetwork(
        vocab_size=len(vocabulary),
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        num_classes=len(LABELS)
    ).to(DEVICE)

    print("\nStarting neural network training...")

    model, best_loss = train_model(
        model,
        train_loader,
        val_loader,
        criterion
    )

    # Save model and vocabulary together.
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocabulary": vocabulary,
            "labels": LABELS,
            "max_len": MAX_LEN,
            "embedding_dim": EMBEDDING_DIM,
            "hidden_dim": HIDDEN_DIM,
            "best_val_loss": best_loss,
            "seed": SEED
        },
        MODEL_PATH
    )

    print("\nBest model saved:", MODEL_PATH)

    # Evaluate the best model.
    val_loss, val_accuracy, val_f1 = evaluate(
        model,
        val_loader,
        criterion
    )

    print("\nFinal validation results")
    print("------------------------")
    print("Validation Loss:", round(val_loss, 4))
    print("Validation Accuracy:", round(val_accuracy, 4))
    print("Validation Macro F1:", round(val_f1, 4))

    # Classification report before HUMAN thresholding.
    model.eval()

    all_predictions = []
    all_targets = []

    with torch.no_grad():

        for X_batch, y_batch in val_loader:

            X_batch = X_batch.to(DEVICE)

            outputs = model(X_batch)

            all_predictions.extend(
                outputs.argmax(dim=1).cpu().numpy()
            )

            all_targets.extend(
                y_batch.numpy()
            )

    print("\nClassification Report:")
    print(
        classification_report(
            all_targets,
            all_predictions,
            labels=list(range(len(LABELS))),
            target_names=LABELS,
            zero_division=0
        )
    )

    # Create acceptance-scorer-compatible predictions.
    predictions = generate_predictions(
        model,
        val_df,
        vocabulary,
        args.threshold
    )

    predictions.to_csv(
        RESULT_DIR / "neural.csv",
        index=False
    )

    # Save matching gold file for the acceptance scorer.
    gold = val_df[["id", "queue"]].copy()

    gold.to_csv(
        RESULT_DIR / "neural_gold.csv",
        index=False
    )

    print("\nValidation predictions saved.")
    print("Threshold:", args.threshold)
    print("Predictions:", RESULT_DIR / "neural.csv")
    print("Gold labels:", RESULT_DIR / "neural_gold.csv")

    print("\nNeural model training completed!")


if __name__ == "__main__":

    main()
