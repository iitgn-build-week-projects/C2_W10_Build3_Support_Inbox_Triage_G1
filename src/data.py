
import pandas as pd
from pathlib import Path


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = ROOT / "data" / "splits" / "train.csv"
VAL_PATH = ROOT / "data" / "splits" / "val.csv"

OOS_TRAIN_PATH = ROOT / "data" / "oos_train.csv"
OOS_VAL_PATH = ROOT / "data" / "oos_val.csv"

MAPPING_PATH = ROOT / "client" / "intent_to_queue.csv"

OUTPUT_DIR = ROOT / "data" / "processed"


# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

def load_data():

    train = pd.read_csv(TRAIN_PATH)
    val = pd.read_csv(VAL_PATH)

    oos_train = pd.read_csv(OOS_TRAIN_PATH)
    oos_val = pd.read_csv(OOS_VAL_PATH)

    mapping = pd.read_csv(MAPPING_PATH)

    return train, val, oos_train, oos_val, mapping


# --------------------------------------------------
# 3. Convert intent labels into queue labels
# --------------------------------------------------

def map_intents(train, val, mapping):

    # Check mapping column names
    print("Mapping columns:", mapping.columns.tolist())

    # Expected mapping columns: intent and queue
    intent_to_queue = dict(
        zip(mapping["intent"], mapping["queue"])
    )

    train["queue"] = train["label"].map(intent_to_queue)
    val["queue"] = val["label"].map(intent_to_queue)

    # Check for missing mappings
    if train["queue"].isna().any():
        raise ValueError("Some training intents have no queue mapping.")

    if val["queue"].isna().any():
        raise ValueError("Some validation intents have no queue mapping.")

    return train, val


# --------------------------------------------------
# 4. Prepare training data
# --------------------------------------------------

def prepare_training_data(train, oos_train):

    # Keep only the required columns
    train = train[["text", "queue"]].copy()

    oos_train = oos_train[["text"]].copy()
    oos_train["queue"] = "OUT_OF_SCOPE"

    # Combine Banking77 and OOS examples
    train_ready = pd.concat(
        [train, oos_train],
        ignore_index=True
    )

    return train_ready


# --------------------------------------------------
# 5. Prepare validation data
# --------------------------------------------------

def prepare_validation_data(val, oos_val):

    val = val[["text", "queue"]].copy()

    oos_val = oos_val[["text"]].copy()
    oos_val["queue"] = "OUT_OF_SCOPE"

    # Combine both validation datasets
    val_ready = pd.concat(
        [val, oos_val],
        ignore_index=True
    )

    # Generate unique IDs
    val_ready.insert(
        0,
        "id",
        [f"VAL{i:06d}" for i in range(1, len(val_ready) + 1)]
    )

    return val_ready


# --------------------------------------------------
# 6. Main function
# --------------------------------------------------

def main():

    train, val, oos_train, oos_val, mapping = load_data()

    train, val = map_intents(train, val, mapping)

    train_ready = prepare_training_data(train, oos_train)

    val_ready = prepare_validation_data(val, oos_val)

    # Create output folder
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save processed datasets
    train_ready.to_csv(
        OUTPUT_DIR / "train_ready.csv",
        index=False
    )

    val_ready.to_csv(
        OUTPUT_DIR / "val_ready.csv",
        index=False
    )

    # Save gold labels for the official scorer
    val_ready[["id", "queue"]].to_csv(
        OUTPUT_DIR / "val_gold.csv",
        index=False
    )

    # Display results
    print("\nData preparation completed!")

    print("\nTraining shape:", train_ready.shape)
    print("Validation shape:", val_ready.shape)

    print("\nTraining queue distribution:")
    print(train_ready["queue"].value_counts())

    print("\nValidation queue distribution:")
    print(val_ready["queue"].value_counts())

    print("\nFiles saved inside:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
