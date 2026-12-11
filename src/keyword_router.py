import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)

# ==================================================
# 1. PATHS AND SETTINGS
# ==================================================

# Works whether this file is saved in the project root or in src/.
ROOT = Path(__file__).resolve().parent
if not (ROOT / "data").exists() and (ROOT.parent / "data").exists():
    ROOT = ROOT.parent

VAL_FILE = ROOT / "data/splits/val.csv"
OOS_VAL_FILE = ROOT / "data/oos_val.csv"
RULES_FILE = ROOT / "client/keyword_rules.csv"

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

QUEUES = [
    "FRAUD",
    "CARDS",
    "CHARGES",
    "TRANSFERS",
    "TOPUPS",
    "ACCOUNT",
    "CASH",
]
METRIC_LABELS = QUEUES + ["OUT_OF_SCOPE", "HUMAN"]


# ==================================================
# 2. LOAD VALIDATION DATA AND KEYWORD RULES
# ==================================================

def require_columns(df, required, filename):
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{filename} is missing columns: {sorted(missing)}")


val = pd.read_csv(VAL_FILE)
oos_val = pd.read_csv(OOS_VAL_FILE)
rules_df = pd.read_csv(RULES_FILE)

require_columns(val, ["text", "label"], str(VAL_FILE))
require_columns(oos_val, ["text"], str(OOS_VAL_FILE))
require_columns(rules_df, ["pattern", "queue", "order"], str(RULES_FILE))

rules_df = rules_df.sort_values("order").reset_index(drop=True)


# ==================================================
# 3. CREATE VALIDATION GOLD FILE
# ==================================================

# The intent-to-queue mapping is not needed by the keyword
# prediction logic, but the gold file needs the real queue labels.
MAPPING_FILE = ROOT / "client/intent_to_queue.csv"
mapping_df = pd.read_csv(MAPPING_FILE)
require_columns(mapping_df, ["intent", "queue"], str(MAPPING_FILE))

intent_to_queue = {
    str(intent).strip(): str(queue).strip().upper()
    for intent, queue in zip(mapping_df["intent"], mapping_df["queue"])
}


def normalize_label(label):
    label = str(label).strip()
    if label.lower() in {"oos", "out_of_scope"}:
        return "OUT_OF_SCOPE"
    return intent_to_queue.get(label)


val_labels = val["label"].apply(normalize_label)
missing_val = sorted(val.loc[val_labels.isna(), "label"].astype(str).unique())
if missing_val:
    raise ValueError(f"Validation labels have no queue mapping: {missing_val}")

bank_val_gold = pd.DataFrame({
    "id": [f"VAL_{i}" for i in range(len(val))],
    "queue": val_labels.to_numpy(),
})
oos_val_gold = pd.DataFrame({
    "id": [f"OOS_{i}" for i in range(len(oos_val))],
    "queue": ["OUT_OF_SCOPE"] * len(oos_val),
})

gold = pd.concat([bank_val_gold, oos_val_gold], ignore_index=True)
gold.to_csv(RESULTS_DIR / "val_gold.csv", index=False)

all_val_text = pd.concat(
    [val["text"], oos_val["text"]],
    ignore_index=True,
).fillna("").astype(str)

print("Banking validation rows:", len(val))
print("OOS validation rows:", len(oos_val))
print("Total validation rows:", len(gold))
print("Keyword rules loaded:", len(rules_df))

# ==================================================
# 4. KEYWORD-BASED ROUTER
# ==================================================

def keyword_predict(message):
    message = str(message)

    # Check rules in their configured priority order.
    for _, rule in rules_df.iterrows():
        pattern = str(rule["pattern"])
        if re.search(pattern, message, flags=re.IGNORECASE):
            queue = str(rule["queue"]).strip().upper()
            return queue, 1.0

    # If no keyword rule matches, send the message for human review.
    return "HUMAN", 0.0


keyword_results = [keyword_predict(message) for message in all_val_text]

keyword_predictions = pd.DataFrame({
    "id": gold["id"],
    "queue": [result[0] for result in keyword_results],
    "confidence": [result[1] for result in keyword_results],
})

prediction_file = RESULTS_DIR / "keyword_predictions.csv"
keyword_predictions.to_csv(prediction_file, index=False)
print("\nKeyword predictions saved to:", prediction_file)


# ==================================================
# 5. EVALUATION
# ==================================================

y_true = gold["queue"]
y_pred = keyword_predictions["queue"]

accuracy = accuracy_score(y_true, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(
    y_true,
    y_pred,
    labels=METRIC_LABELS,
    average="macro",
    zero_division=0,
)

print("\n" + "=" * 60)
print("KEYWORD ROUTER VALIDATION RESULTS")
print("=" * 60)
print("Accuracy:", round(accuracy, 4))
print("Macro precision:", round(precision, 4))
print("Macro recall:", round(recall, 4))
print("Macro F1:", round(f1, 4))
print("\nClassification report:")
print(classification_report(
    y_true,
    y_pred,
    labels=METRIC_LABELS,
    zero_division=0,
))


# ==================================================
# 6. OFFICIAL BANK ACCEPTANCE SCORER
# ==================================================

acceptance_file = RESULTS_DIR / "keyword_acceptance.json"
command = [
    sys.executable,
    str(ROOT / "client/accept.py"),
    "score",
    "--gold",
    str(RESULTS_DIR / "val_gold.csv"),
    "--pred",
    str(prediction_file),
    "--out",
    str(acceptance_file),
]

print("\nRunning official acceptance scorer...")
subprocess.run(command, cwd=ROOT, check=True)

print("\nDone. Generated files:")
print("- results/val_gold.csv")
print("- results/keyword_predictions.csv")
print("- results/keyword_acceptance.json")
