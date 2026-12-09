
import re
import pandas as pd
from pathlib import Path


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

RULES_PATH = ROOT / "client" / "keyword_rules.csv"

INPUT_PATH = ROOT / "data" / "processed" / "val_ready.csv"

OUTPUT_PATH = ROOT / "results" / "keyword_predictions.csv"


# --------------------------------------------------
# 2. Load keyword rules
# --------------------------------------------------

def load_rules():

    rules_df = pd.read_csv(RULES_PATH)

    # Sort rules by priority
    rules_df = rules_df.sort_values("order")

    rules = []

    for _, row in rules_df.iterrows():

        pattern = re.compile(
            row["pattern"],
            flags=re.IGNORECASE
        )

        rules.append({
            "queue": row["queue"],
            "pattern": pattern
        })

    return rules


# --------------------------------------------------
# 3. Predict queue for one message
# --------------------------------------------------

def predict_queue(text, rules):

    if pd.isna(text):
        return "HUMAN"

    text = str(text)

    # Check rules in priority order
    for rule in rules:

        if rule["pattern"].search(text):

            return rule["queue"]

    # No keyword matched
    return "HUMAN"


# --------------------------------------------------
# 4. Main function
# --------------------------------------------------

def main():

    # Load validation data
    df = pd.read_csv(INPUT_PATH)

    # Check required columns
    required_columns = {"id", "text"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Validation data must contain id and text columns."
        )

    # Load rules
    rules = load_rules()

    # Predict queues
    df["queue"] = df["text"].apply(
        lambda text: predict_queue(text, rules)
    )

    # Create prediction dataframe
    predictions = df[["id", "queue"]].copy()

    # Create results folder
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save predictions
    predictions.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # Display results
    print("\nKeyword routing completed!")

    print("\nTotal messages:", len(predictions))

    print("\nPredicted queue distribution:")
    print(predictions["queue"].value_counts())

    print("\nPredictions saved at:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
