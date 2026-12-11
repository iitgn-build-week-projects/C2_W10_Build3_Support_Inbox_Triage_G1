
import pandas as pd
import re
import subprocess
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report
)

# ==================================================
# 1. FILE PATHS AND SETTINGS
# ==================================================

TRAIN_FILE = "data/splits/train.csv"
VAL_FILE = "data/splits/val.csv"

OOS_TRAIN_FILE = "data/oos_train.csv"
OOS_VAL_FILE = "data/oos_val.csv"

MAPPING_FILE = "client/intent_to_queue.csv"
RULES_FILE = "client/keyword_rules.csv"

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

CONFIDENCE_THRESHOLD = 0.70

QUEUES = [
    "FRAUD",
    "CARDS",
    "CHARGES",
    "TRANSFERS",
    "TOPUPS",
    "ACCOUNT",
    "CASH"
]

METRIC_LABELS = QUEUES + ["OUT_OF_SCOPE"]


# ==================================================
# 2. LOAD DATA
# ==================================================

train = pd.read_csv(TRAIN_FILE)
val = pd.read_csv(VAL_FILE)

oos_train = pd.read_csv(OOS_TRAIN_FILE)
oos_val = pd.read_csv(OOS_VAL_FILE)

mapping_df = pd.read_csv(MAPPING_FILE)
rules_df = pd.read_csv(RULES_FILE)

intent_to_queue = dict(
    zip(mapping_df["intent"], mapping_df["queue"])
)

print("Training banking/OOS rows:", len(train))
print("Additional OOS training rows:", len(oos_train))
print("Validation rows:", len(val))
print("OOS validation rows:", len(oos_val))


# ==================================================
# 3. HANDLE OOS LABELS AND CHECK MAPPINGS
# ==================================================

def normalize_label(label):

    if str(label).strip().lower() in ["oos", "out_of_scope"]:
        return "OUT_OF_SCOPE"

    return intent_to_queue.get(label)


# Check that every training label can be handled
missing = {
    label for label in train["label"].unique()
    if normalize_label(label) is None
}

if missing:
    raise ValueError(f"Missing queue mappings: {missing}")


# ==================================================
# 4. PREPARE VALIDATION GOLD DATA
# ==================================================

bank_val = val.copy()

bank_val["queue"] = bank_val["label"].apply(normalize_label)

bank_val["id"] = [
    f"VAL_{i}" for i in range(len(bank_val))
]

oos_val_gold = oos_val.copy()

oos_val_gold["queue"] = "OUT_OF_SCOPE"

oos_val_gold["id"] = [
    f"OOS_{i}" for i in range(len(oos_val_gold))
]

gold = pd.concat(
    [
        bank_val[["id", "queue"]],
        oos_val_gold[["id", "queue"]]
    ],
    ignore_index=True
)

gold.to_csv(
    RESULTS_DIR / "val_gold.csv",
    index=False
)

print("\nValidation gold file created.")
print("Total validation messages:", len(gold))
print("\nActual queue distribution:")
print(gold["queue"].value_counts())


# ==================================================
# 5. PREPARE VALIDATION TEXT
# ==================================================

all_val_text = pd.concat(
    [
        val["text"],
        oos_val["text"]
    ],
    ignore_index=True
)


# ==================================================
# 6. KEYWORD-BASED ROUTER
# ==================================================

rules_df = rules_df.sort_values("order")


def keyword_predict(message):

    message = str(message).lower()

    for _, rule in rules_df.iterrows():

        pattern = str(rule["pattern"])

        if re.search(
            pattern,
            message,
            flags=re.IGNORECASE
        ):

            return rule["queue"], 1.0

    # No rule matched
    return "HUMAN", 0.0


keyword_results = [
    keyword_predict(message)
    for message in all_val_text
]

keyword_predictions = pd.DataFrame({

    "id": gold["id"],

    "queue": [
        result[0] for result in keyword_results
    ],

    "confidence": [
        result[1] for result in keyword_results
    ]

})

keyword_file = RESULTS_DIR / "keyword_predictions.csv"

keyword_predictions.to_csv(
    keyword_file,
    index=False
)

print("\nKeyword predictions created.")


# ==================================================
# 7. TF-IDF + LOGISTIC REGRESSION
# ==================================================

# Convert the existing training labels
# from intents into queue labels.

train_labels = train["label"].apply(normalize_label)

# Add additional out-of-scope training messages.
# They are assigned the OUT_OF_SCOPE label.

X_train = pd.concat(
    [
        train["text"],
        oos_train["text"]
    ],
    ignore_index=True
)

y_train = pd.concat(
    [
        train_labels,
        pd.Series(
            ["OUT_OF_SCOPE"] * len(oos_train)
        )
    ],
    ignore_index=True
)

# TF-IDF converts text into numerical features.

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)

# Train Logistic Regression.

model = LogisticRegression(
    C=10,
    max_iter=2000,
    random_state=42
)

model.fit(
    X_train_tfidf,
    y_train
)

print("\nTF-IDF + Logistic Regression model trained.")


# ==================================================
# 8. PREDICT VALIDATION MESSAGES
# ==================================================

X_val_tfidf = vectorizer.transform(all_val_text)

probabilities = model.predict_proba(X_val_tfidf)

# Combine intent probabilities into queue probabilities.
# This is important because multiple intents map to
# the same banking queue.

queue_probabilities = {}

for i, class_label in enumerate(model.classes_):

    class_label = str(class_label)

    if class_label.upper() in QUEUES:
        queue = class_label.upper()

    elif class_label.lower() in ["oos", "out_of_scope"]:
        queue = "OUT_OF_SCOPE"

    elif class_label in intent_to_queue:
        queue = intent_to_queue[class_label]

    else:
        raise ValueError(
            f"Unknown model class: {class_label}"
        )

    if queue not in queue_probabilities:
        queue_probabilities[queue] = probabilities[:, i].copy()

    else:
        queue_probabilities[queue] += probabilities[:, i]



queue_names = list(queue_probabilities.keys())

queue_probability_matrix = pd.DataFrame(
    queue_probabilities
).to_numpy()

best_indices = queue_probability_matrix.argmax(axis=1)

best_queues = [
    queue_names[i] for i in best_indices
]

best_confidences = queue_probability_matrix.max(axis=1)


# Apply the confidence threshold.
# Low-confidence predictions go to HUMAN.

tfidf_queues = []

for queue, confidence in zip(
    best_queues,
    best_confidences
):

    if confidence < CONFIDENCE_THRESHOLD:
        tfidf_queues.append("HUMAN")

    elif queue == "OUT_OF_SCOPE":
        tfidf_queues.append("HUMAN")

    else:
        tfidf_queues.append(queue)


tfidf_predictions = pd.DataFrame({

    "id": gold["id"],

    "queue": tfidf_queues,

    "confidence": best_confidences

})

tfidf_file = RESULTS_DIR / "tfidf_predictions.csv"

tfidf_predictions.to_csv(
    tfidf_file,
    index=False
)

print("TF-IDF predictions created.")


# ==================================================
# 9. STANDARD ML EVALUATION METRICS
# ==================================================

def evaluate_model(name, predictions):

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    y_true = gold["queue"]
    y_pred = predictions["queue"]

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=METRIC_LABELS,
            average="macro",
            zero_division=0
        )
    )

    print("Accuracy:", round(accuracy, 4))
    print("Macro Precision:", round(precision, 4))
    print("Macro Recall:", round(recall, 4))
    print("Macro F1-score:", round(f1, 4))

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=METRIC_LABELS,
            zero_division=0
        )
    )


evaluate_model(
    "KEYWORD ROUTER",
    keyword_predictions
)

evaluate_model(
    "TF-IDF + LOGISTIC REGRESSION",
    tfidf_predictions
)


# ==================================================
# 10. OFFICIAL BANK ACCEPTANCE SCORER
# ==================================================

def run_official_scorer(name, prediction_file):

    output_file = RESULTS_DIR / f"{name}_acceptance.json"

    command = [
        sys.executable,
        "client/accept.py",
        "score",
        "--gold",
        str(RESULTS_DIR / "val_gold.csv"),
        "--pred",
        str(prediction_file),
        "--out",
        str(output_file)
    ]

    print("\n" + "=" * 65)
    print("OFFICIAL BANK SCORER:", name)
    print("=" * 65)

    subprocess.run(
        command,
        check=True
    )


run_official_scorer(
    "keyword",
    keyword_file
)

run_official_scorer(
    "tfidf",
    tfidf_file
)


# ==================================================
# 11. FINISH
# ==================================================

print("\n" + "=" * 65)
print("COMPARISON COMPLETED")
print("=" * 65)

print("\nGenerated files:")

print("1. results/val_gold.csv")
print("2. results/keyword_predictions.csv")
print("3. results/tfidf_predictions.csv")
print("4. results/keyword_acceptance.json")
print("5. results/tfidf_acceptance.json")
