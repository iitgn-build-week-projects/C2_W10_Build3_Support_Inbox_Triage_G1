
import pandas as pd
import json

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# -----------------------------------
# 1. LOAD FILES
# -----------------------------------

gold = pd.read_csv("results/val_gold.csv")

keyword = pd.read_csv("results/keyword_predictions.csv")
tfidf = pd.read_csv("results/tfidf_predictions.csv")

with open("results/keyword_acceptance.json") as f:
    keyword_bank = json.load(f)

with open("results/tfidf_acceptance.json") as f:
    tfidf_bank = json.load(f)


# -----------------------------------
# 2. CALCULATE STANDARD ML METRICS
# -----------------------------------

LABELS = [
    "FRAUD", "CARDS", "CHARGES", "TRANSFERS",
    "TOPUPS", "ACCOUNT", "CASH", "OUT_OF_SCOPE"
]


def calculate_metrics(name, predictions, bank_results):

    # Match predictions with actual labels using ID
    data = gold.merge(
        predictions,
        on="id",
        suffixes=("_actual", "_predicted"),
        validate="one_to_one"
    )

    actual = data["queue_actual"]
    predicted = data["queue_predicted"]

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual, predicted,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        actual, predicted,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        actual, predicted,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    # Bank operational metrics
    total = bank_results["n"]
    automation = bank_results["auto"] / total * 100

    return {
        "Model": name,
        "Accuracy (%)": round(accuracy * 100, 2),
        "Macro Precision (%)": round(precision * 100, 2),
        "Macro Recall (%)": round(recall * 100, 2),
        "Macro F1 (%)": round(f1 * 100, 2),
        "Auto-routed (%)": round(automation, 2),
        "Misroutes": bank_results["mis"],
        "Fraud wrong queue": bank_results["fraud_missed"],
        "OOS auto-routed": bank_results["oos_auto"],
        "Human handoffs": bank_results["humans"],
        "Cost / 1000 (Rs)": bank_results["cost"],
        "Terms passed": sum(bank_results["terms"].values()),
        "Overall acceptance": (
            "PASS" if bank_results["all_terms_pass"] else "FAIL"
        )
    }


# -----------------------------------
# 3. COMPARE BOTH MODELS
# -----------------------------------

results = []

results.append(
    calculate_metrics(
        "Keyword Router",
        keyword,
        keyword_bank
    )
)

results.append(
    calculate_metrics(
        "TF-IDF + Logistic Regression",
        tfidf,
        tfidf_bank
    )
)

comparison = pd.DataFrame(results)

print("\n========== MODEL PERFORMANCE COMPARISON ==========\n")

print(comparison.to_string(index=False))

comparison.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\nComparison saved to results/model_comparison.csv")


# -----------------------------------
# 4. CONFUSION MATRICES
# -----------------------------------

for name, predictions in [
    ("keyword", keyword),
    ("tfidf", tfidf)
]:

    data = gold.merge(
        predictions,
        on="id",
        suffixes=("_actual", "_predicted"),
        validate="one_to_one"
    )

    matrix = confusion_matrix(
        data["queue_actual"],
        data["queue_predicted"],
        labels=LABELS + ["HUMAN"]
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS + ["HUMAN"]
    )

    matrix_df.to_csv(
        f"results/{name}_confusion_matrix.csv"
    )

print("\nConfusion matrices saved.")
