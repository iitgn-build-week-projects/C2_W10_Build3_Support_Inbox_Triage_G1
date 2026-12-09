
import re
import shutil
import hashlib
from datetime import datetime
from pathlib import Path

import pandas as pd

# ROOT = Path(__file__).resolve().parents[1]

# TRAIN_FILE = ROOT / "data" / "splits" / "train.csv"
# FROZEN_FILE = ROOT / "data" / "frozen_test.csv"

# EXPECTED_FROZEN_SHA256 = (
#     "6f0c377fd64357efea5d4944f2467b506bc5f1dc2727f1149f512e2e615f3fc8"
# )

def normalise_text(text):
    return re.sub(
        r"\s+",
        " ",
        re.sub(r"[^a-z0-9 ]", " ", str(text).lower())
    ).strip()

def calculate_sha256(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def check_frozen_test():
    if not FROZEN_FILE.exists():
        raise FileNotFoundError(
            f"Frozen test file not found: {FROZEN_FILE}"
        )

    actual_hash = calculate_sha256(FROZEN_FILE)

    print("\nFROZEN TEST INTEGRITY CHECK")
    print("---------------------------")
    print("Expected SHA-256:", EXPECTED_FROZEN_SHA256)
    print("Actual SHA-256:  ", actual_hash)

    if actual_hash != EXPECTED_FROZEN_SHA256:
        raise RuntimeError(
            "Frozen test integrity check failed. "
            "Cleaning has been stopped. Do not modify the frozen test."
        )

    print("Frozen test integrity: PASS")


def check_columns(train, frozen):
    required_train = {"text", "label"}
    required_frozen = {"text", "intent"}

    missing_train = required_train - set(train.columns)
    missing_frozen = required_frozen - set(frozen.columns)

    if missing_train:
        raise ValueError(
            f"Training file is missing columns: {missing_train}"
        )

    if missing_frozen:
        raise ValueError(
            f"Frozen test is missing columns: {missing_frozen}"
        )


def main():

    print("\nSTARTING TRAINING DATA CLEANING")
    print("================================")

    check_frozen_test()

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training file not found: {TRAIN_FILE}"
        )

    train = pd.read_csv(r"C:\Users\radhe\OneDrive\Documents\Desktop\AI&ML PGD\Build week 3\C2_W10_Build3_Kit\C2_W10_Build3_Kit\repo-starter\data\raw\banking77_train.csv")
    frozen = pd.read_csv(r"C:\Users\radhe\OneDrive\Documents\Desktop\AI&ML PGD\Build week 3\C2_W10_Build3_Kit\C2_W10_Build3_Kit\repo-starter\data\frozen_test.csv")

    check_columns(train, frozen)

    original_count = len(train)

    print("\nINITIAL DATASET")
    print("----------------")
    print("Training rows:", original_count)
    print("Frozen test rows:", len(frozen))

    train["_normalised_text"] = train["text"].apply(normalise_text)
    frozen["_normalised_text"] = frozen["text"].apply(normalise_text)

    print("\nTRAINING-FROZEN-TEST OVERLAP AUDIT")
    print("----------------------------------")

    frozen_texts = set(frozen["_normalised_text"])

    overlap_mask = train["_normalised_text"].isin(frozen_texts)

    overlap_rows = train[overlap_mask].copy()

    print("Training rows overlapping with frozen test:",
          len(overlap_rows))

    if len(overlap_rows) > 0:

        frozen_intents = (
            frozen.groupby("_normalised_text")["intent"]
            .apply(lambda values: sorted(set(values.astype(str))))
            .to_dict()
        )

        print("\nOverlapping examples:")

        for _, row in overlap_rows.iterrows():
            key = row["_normalised_text"]

            print("\nTraining text:", row["text"])
            print("Training label:", row["label"])
            print("Frozen-test intent(s):", frozen_intents.get(key, []))

    train = train[~overlap_mask].copy()

    removed_overlap_count = original_count - len(train)

    print("\nTraining rows removed due to frozen-test overlap:",
          removed_overlap_count)

    print("\nREPEATED TRAINING TEXT AUDIT")
    print("----------------------------")

    repeated_before = (
        len(train) - train["_normalised_text"].nunique()
    )

    print("Repeated occurrences before duplicate cleaning:",
          repeated_before)

    rows_to_keep = []
    same_label_duplicates_removed = 0
    conflicting_groups = 0
    conflicting_extra_occurrences = 0

    for normalised_text, group in train.groupby(
        "_normalised_text",
        sort=False,
        dropna=False
    ):

        unique_labels = group["label"].astype(str).unique()

        if len(unique_labels) == 1:

            rows_to_keep.append(group.index[0])

            same_label_duplicates_removed += len(group) - 1

        else:

            rows_to_keep.extend(group.index.tolist())

            conflicting_groups += 1
            conflicting_extra_occurrences += len(group) - 1

            print("\nCONFLICTING LABELS FOUND")
            print("Normalised text:", normalised_text)
            print("Original examples:")

            for _, row in group.iterrows():
                print(
                    "Text:", row["text"],
                    "| Label:", row["label"]
                )

    train = train.loc[rows_to_keep].copy()

    train = train.sort_index()

    print("\nDUPLICATE CLEANING RESULTS")
    print("--------------------------")
    print("Same-label duplicate rows removed:",
          same_label_duplicates_removed)
    print("Conflicting-label groups retained:",
          conflicting_groups)
    print("Extra occurrences retained in conflicting groups:",
          conflicting_extra_occurrences)

    empty_text_count = (
        train["_normalised_text"].eq("").sum()
    )

    print("\nEMPTY NORMALISED TEXT CHECK")
    print("---------------------------")
    print("Rows with empty normalised text:", empty_text_count)

    if empty_text_count > 0:
        print(
            "Warning: These rows have been retained for investigation."
        )

    final_repeated_count = (
        len(train) - train["_normalised_text"].nunique()
    )

    train.drop(columns=["_normalised_text"], inplace=True)

    final_count = len(train)

    print("\nFINAL CLEANING SUMMARY")
    print("======================")
    print("Original training rows:", original_count)
    print("Frozen-test overlap rows removed:",
          removed_overlap_count)
    print("Same-label duplicate rows removed:",
          same_label_duplicates_removed)
    print("Final training rows:", final_count)
    print("Repeated occurrences remaining:",
          final_repeated_count)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    backup_file = TRAIN_FILE.with_name(
        f"train_backup_{timestamp}.csv"
    )

    shutil.copy2(TRAIN_FILE, backup_file)

    print("\nBackup created:")
    print(backup_file)

    train.to_csv(TRAIN_FILE, index=False)

    print("\nCleaned training dataset saved:")
    print(TRAIN_FILE)

    final_frozen_hash = calculate_sha256(FROZEN_FILE)

    print("\nFINAL FROZEN TEST INTEGRITY CHECK")
    print("---------------------------------")

    if final_frozen_hash != EXPECTED_FROZEN_SHA256:
        raise RuntimeError(
            "Frozen test hash changed unexpectedly."
        )

    print("Frozen test unchanged: PASS")

    print("\nCLEANING COMPLETED")


if __name__ == "__main__":
    main()
