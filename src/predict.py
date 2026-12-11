
import re
from pathlib import Path

import torch
import torch.nn as nn


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "neural.pt"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CONFIDENCE_THRESHOLD = 0.55


# --------------------------------------------------
# 2. TEXT PREPROCESSING
# --------------------------------------------------

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"[^a-z0-9\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def tokenize(text):

    text = clean_text(text)

    if not text:
        return []

    return text.split()


def encode_text(text, vocabulary, max_len):

    tokens = tokenize(text)

    token_ids = [
        vocabulary.get(token, vocabulary["<UNK>"])
        for token in tokens
    ]

    token_ids = token_ids[:max_len]

    token_ids += [0] * (max_len - len(token_ids))

    return token_ids


# --------------------------------------------------
# 3. NEURAL NETWORK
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

        embedded = self.embedding(x)

        mask = (x != 0).unsqueeze(-1).float()

        summed = (embedded * mask).sum(dim=1)

        lengths = mask.sum(dim=1).clamp(min=1)

        x = summed / lengths

        x = self.fc1(x)

        x = self.relu(x)

        x = self.dropout(x)

        x = self.fc2(x)

        return x


# --------------------------------------------------
# 4. LOAD SAVED MODEL
# --------------------------------------------------

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            "Please train neural.py first."
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    vocabulary = checkpoint["vocabulary"]

    labels = checkpoint["labels"]

    max_len = checkpoint["max_len"]

    model = NeuralNetwork(
        vocab_size=len(vocabulary),
        embedding_dim=checkpoint["embedding_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        num_classes=len(labels)
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Saved neural model loaded successfully!")
    print("Device:", DEVICE)
    print("Vocabulary size:", len(vocabulary))

    return model, vocabulary, labels, max_len


# --------------------------------------------------
# 5. PREDICT NEW MESSAGE
# --------------------------------------------------

def predict_message(
    message,
    model,
    vocabulary,
    labels,
    max_len,
    threshold=CONFIDENCE_THRESHOLD
):

    if not message.strip():
        raise ValueError("Please enter a non-empty message.")

    encoded = encode_text(
        message,
        vocabulary,
        max_len
    )

    x = torch.tensor(
        [encoded],
        dtype=torch.long
    ).to(DEVICE)

    model.eval()

    with torch.no_grad():

        outputs = model(x)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]

        confidence, predicted_index = torch.max(
            probabilities,
            dim=0
        )

    predicted_label = labels[predicted_index.item()]

    confidence = confidence.item()

    # Routing decision
    if predicted_label == "OUT_OF_SCOPE":

        final_queue = "HUMAN"

    elif confidence < threshold:

        final_queue = "HUMAN"

    else:

        final_queue = predicted_label

    return {
        "message": message,
        "predicted_label": predicted_label,
        "confidence": confidence,
        "final_queue": final_queue
    }


# --------------------------------------------------
# 6. MAIN
# --------------------------------------------------

def main():

    model, vocabulary, labels, max_len = load_model()

    print("\n" + "=" * 50)
    print("BANKING MESSAGE NEURAL PREDICTION")
    print("=" * 50)

    print("\nEnter a customer message.")
    print("Type 'exit' to stop.\n")

    while True:

        message = input("Customer message: ").strip()

        if message.lower() == "exit":
            print("\nPrediction session ended.")
            break

        try:

            result = predict_message(
                message,
                model,
                vocabulary,
                labels,
                max_len
            )

            print("\nPrediction Results")
            print("-" * 35)

            print(
                "Predicted label:",
                result["predicted_label"]
            )

            print(
                "Confidence:",
                f"{result['confidence']:.2%}"
            )

            print(
                "Final routing queue:",
                result["final_queue"]
            )

            print("-" * 35 + "\n")

        except ValueError as error:

            print("Error:", error)


if __name__ == "__main__":

    main()
