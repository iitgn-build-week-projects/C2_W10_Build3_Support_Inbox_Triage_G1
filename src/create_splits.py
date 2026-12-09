
"""
SUPPORT INBOX TRIAGE
Leak-aware dataset splitting script.

INPUTS:
    data/raw/banking77_train.csv
    data/raw/clinc150.json
    data/frozen_test.csv
    data/field_a.csv
    data/field_b.csv (optional until collected)

OUTPUTS:
    data/splits/train.csv
    data/splits/val.csv
    data/splits/frozen_test.csv
    data/splits/field_a.csv
    data/splits/field_b.csv (if available)
    data/splits/split_report.json

IMPORTANT:
    - Never modify client/accept.py.
    - Never train on the frozen test.
    - Never tune on Field A or Field B.
    - CLINC150 oos_train IS allowed in training.
    - CLINC150 oos_val MUST be included in validation.
"""

import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


# =========================================================
# 1. PATHS AND CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"
DATA_DIR = ROOT / "data"
OUTPUT_DIR = DATA_DIR / "splits"

BANKING77_PATH = RAW_DIR / "banking77_train.csv"
CLINC_PATH = RAW_DIR / "clinc150_data_full.json"

FROZEN_TEST_PATH = DATA_DIR / "frozen_test.csv"
FIELD_A_PATH = DATA_DIR / "field_a.csv"
FIELD_B_PATH = DATA_DIR / "field_b.csv"

RANDOM_STATE = 42
N_SPLITS = 5

EXPECTED_BANKING77 = 10003
EXPECTED_CLINC_OOS_TRAIN = 100
EXPECTED_CLINC_OOS_VAL = 100
EXPECTED_FROZEN_TEST = 3380
EXPECTED_FIELD_A = 360
EXPECTED_FIELD_B = 40


# =========================================================
# 2. TEXT NORMALIZATION
# =========================================================

def normalize_text(text):
    """
    Exactly match the normalization used by client/accept.py.

    1. Convert to lowercase.
    2. Replace punctuation/special characters with spaces.
    3. Collapse repeated whitespace.
    4. Remove leading/trailing spaces.
    """

    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# =========================================================
# 3. GENERAL VALIDATION FUNCTIONS
# =========================================================

def find_column(df, possible_names, description):

    for name in possible_names:
        if name in df.columns:
            return name

    raise ValueError(
        f"Could not find {description} column.\n"
        f"Available columns: {list(df.columns)}\n"
        f"Expected one of: {possible_names}"
    )


def validate_dataframe(df, dataset_name):

    if df.empty:
        raise ValueError(f"{dataset_name} is empty.")

    if "text" not in df.columns:
        raise ValueError(
            f"{dataset_name} must contain a text column."
        )

    if "label" not in df.columns:
        raise ValueError(
            f"{dataset_name} must contain a label column."
        )

    if df["text"].isna().any():
        raise ValueError(
            f"{dataset_name} contains missing text."
        )

    if df["label"].isna().any():
        raise ValueError(
            f"{dataset_name} contains missing labels."
        )

    df = df.copy()

    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()

    if (df["text"] == "").any():
        raise ValueError(
            f"{dataset_name} contains empty messages."
        )

    if (df["label"] == "").any():
        raise ValueError(
            f"{dataset_name} contains empty labels."
        )

    if df["text"].apply(normalize_text).eq("").any():
        raise ValueError(
            f"{dataset_name} contains messages that become "
            "empty after normalization."
        )

    return df[["text", "label"]].reset_index(drop=True)


def check_expected_count(df, expected, dataset_name):

    if len(df) != expected:
        raise ValueError(
            f"{dataset_name}: expected {expected} messages, "
            f"but found {len(df)}."
        )


# =========================================================
# 4. LOAD BANKING77 TRAINING DATA
# =========================================================

def load_banking77():

    if not BANKING77_PATH.exists():
        raise FileNotFoundError(
            f"Banking77 file not found: {BANKING77_PATH}"
        )

    df = pd.read_csv(BANKING77_PATH)

    text_col = find_column(
        df,
        ["text", "sentence", "message"],
        "Banking77 text"
    )

    label_col = find_column(
        df,
        ["category", "label", "intent"],
        "Banking77 intent"
    )

    result = pd.DataFrame({
        "text": df[text_col],
        "label": df[label_col]
    })

    result = validate_dataframe(result, "Banking77")

    check_expected_count(
        result,
        EXPECTED_BANKING77,
        "Banking77 training data"
    )

    print("\nBANKING77 LOADED")
    print("----------------")
    print("Messages:", len(result))
    print("Intents:", result["label"].nunique())

    return result


# =========================================================
# 5. SPLIT BANKING77 INTO TRAIN AND VALIDATION
# =========================================================

def create_banking77_split(df):

    df = df.copy()

    # Identical normalized messages receive the same group ID.
    groups = df["text"].apply(normalize_text)

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    train_indices, val_indices = next(
        splitter.split(
            X=df["text"],
            y=df["label"],
            groups=groups
        )
    )

    train_df = df.iloc[train_indices].copy()
    val_df = df.iloc[val_indices].copy()

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    print("\nBANKING77 SPLIT COMPLETED")
    print("-------------------------")
    print("Banking77 train:", len(train_df))
    print("Banking77 validation:", len(val_df))

    return train_df, val_df


# =========================================================
# 6. LOAD CLINC150 OOS DATA
# =========================================================

def load_clinc_oos(split_name, expected_count):

    if not CLINC_PATH.exists():
        raise FileNotFoundError(
            f"CLINC150 file not found: {CLINC_PATH}"
        )

    with open(CLINC_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    if split_name not in data:
        raise KeyError(
            f"CLINC150 key '{split_name}' not found.\n"
            f"Available keys: {list(data.keys())}"
        )

    records = data[split_name]

    rows = []

    for record in records:

        if isinstance(record, (list, tuple)) and len(record) >= 2:
            text = record[0]

        elif isinstance(record, dict):
            text = record.get("text")

        else:
            raise ValueError(
                f"Unexpected CLINC record format: {record}"
            )

        # All CLINC out-of-scope examples use one OOS label.
        rows.append({
            "text": text,
            "label": "oos"
        })

    result = pd.DataFrame(rows)

    result = validate_dataframe(
        result,
        f"CLINC150 {split_name}"
    )

    check_expected_count(
        result,
        expected_count,
        f"CLINC150 {split_name}"
    )

    print(f"\nCLINC150 {split_name} loaded.")
    print("Messages:", len(result))

    return result


# =========================================================
# 7. LOAD FROZEN TEST AND FIELD SAMPLES
# =========================================================

def load_protected_dataset(path, dataset_name, expected_count):

    if not path.exists():
        raise FileNotFoundError(
            f"{dataset_name} not found: {path}"
        )

    df = pd.read_csv(path)

    text_col = find_column(
        df,
        ["text", "sentence", "message"],
        f"{dataset_name} text"
    )

    label_col = find_column(
        df,
        ["label", "category", "intent"],
        f"{dataset_name} label"
    )

    result = pd.DataFrame({
        "text": df[text_col],
        "label": df[label_col]
    })

    result = validate_dataframe(result, dataset_name)

    check_expected_count(
        result,
        expected_count,
        dataset_name
    )

    print(f"\n{dataset_name} loaded.")
    print("Messages:", len(result))

    return result


# =========================================================
# 8. CREATE FINAL TRAINING DATA
# =========================================================

def combine_training(banking_train, clinc_oos_train):

    final_train = pd.concat(
        [banking_train, clinc_oos_train],
        ignore_index=True
    )

    final_train = validate_dataframe(
        final_train,
        "Final training"
    )

    print("\nFINAL TRAINING CREATED")
    print("----------------------")
    print("Banking77 training:", len(banking_train))
    print("CLINC150 OOS training:", len(clinc_oos_train))
    print("Total training:", len(final_train))

    return final_train


# =========================================================
# 9. CREATE FINAL VALIDATION DATA
# =========================================================

def combine_validation(banking_val, clinc_oos_val):

    final_val = pd.concat(
        [banking_val, clinc_oos_val],
        ignore_index=True
    )

    final_val = validate_dataframe(
        final_val,
        "Final validation"
    )

    print("\nFINAL VALIDATION CREATED")
    print("------------------------")
    print("Banking77 validation:", len(banking_val))
    print("CLINC150 OOS validation:", len(clinc_oos_val))
    print("Total validation:", len(final_val))

    return final_val


# =========================================================
# 10. DUPLICATE AUDIT
# =========================================================

def find_duplicate_messages(df):

    normalized = df["text"].apply(normalize_text)

    duplicates = normalized[
        normalized.duplicated(keep=False)
    ]

    return sorted(set(duplicates.tolist()))


def find_cross_split_duplicates(datasets):

    results = []

    names = list(datasets.keys())

    normalized_sets = {
        name: set(
            df["text"].apply(normalize_text).tolist()
        )
        for name, df in datasets.items()
    }

    for i in range(len(names)):

        for j in range(i + 1, len(names)):

            name1 = names[i]
            name2 = names[j]

            overlap = (
                normalized_sets[name1]
                & normalized_sets[name2]
            )

            for message in sorted(overlap):

                results.append({
                    "split_1": name1,
                    "split_2": name2,
                    "normalized_text": message
                })

    return results


# =========================================================
# 11. CONFLICTING LABEL AUDIT
# =========================================================

def find_conflicting_labels(datasets):

    label_map = {}

    for dataset_name, df in datasets.items():

        for _, row in df.iterrows():

            normalized = normalize_text(row["text"])
            label = str(row["label"])

            if normalized not in label_map:
                label_map[normalized] = set()

            label_map[normalized].add(label)

    conflicts = []

    for message, labels in label_map.items():

        if len(labels) > 1:

            conflicts.append({
                "normalized_text": message,
                "labels": sorted(labels)
            })

    return conflicts


# =========================================================
# 12. BLOCKING LEAKAGE CHECKS
# =========================================================

def check_required_leakage(datasets):

    train_texts = set(
        datasets["train"]["text"].apply(normalize_text)
    )

    val_texts = set(
        datasets["validation"]["text"].apply(normalize_text)
    )

    blocking_issues = []

    # Training and validation must not overlap.
    train_val_overlap = sorted(
        train_texts & val_texts
    )

    if train_val_overlap:

        blocking_issues.append({
            "check": "train_vs_validation",
            "count": len(train_val_overlap),
            "messages": train_val_overlap
        })

    # Training must not contain Field A or Field B messages.
    for field_name in ["field_a", "field_b"]:

        if field_name not in datasets:
            continue

        field_texts = set(
            datasets[field_name]["text"].apply(normalize_text)
        )

        overlap = sorted(train_texts & field_texts)

        if overlap:

            blocking_issues.append({
                "check": f"train_vs_{field_name}",
                "count": len(overlap),
                "messages": overlap
            })

    return blocking_issues


# =========================================================
# 13. SAVE SPLIT FILES
# =========================================================

def save_splits(datasets):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_names = {
        "train": "train.csv",
        "validation": "val.csv",
        "frozen_test": "frozen_test.csv",
        "field_a": "field_a.csv",
        "field_b": "field_b.csv"
    }

    for dataset_name, df in datasets.items():

        output_name = output_names[dataset_name]
        output_path = OUTPUT_DIR / output_name

        df[["text", "label"]].to_csv(
            output_path,
            index=False
        )

        print(
            f"Saved: {output_path.relative_to(ROOT)}"
        )


# =========================================================
# 14. GENERATE AUDIT REPORT
# =========================================================

def generate_report(datasets, blocking_issues):

    report = {

        "method": "StratifiedGroupKFold",

        "random_state": RANDOM_STATE,

        "n_splits": N_SPLITS,

        "dataset_sizes": {
            name: len(df)
            for name, df in datasets.items()
        },

        "label_counts": {
            name: {
                str(label): int(count)
                for label, count in
                df["label"].value_counts().items()
            }
            for name, df in datasets.items()
        },

        "repeated_texts_inside_training":
            find_duplicate_messages(datasets["train"]),

        "cross_split_duplicates":
            find_cross_split_duplicates(datasets),

        "conflicting_labels":
            find_conflicting_labels(datasets),

        "blocking_issues":
            blocking_issues,

        "status":
            "PASS" if not blocking_issues else "FAIL"
    }

    report_path = OUTPUT_DIR / "split_report.json"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nAudit report saved.")

    return report


# =========================================================
# 15. MAIN EXECUTION
# =========================================================

def main():

    print("=" * 60)
    print("SUPPORT INBOX TRIAGE")
    print("LEAK-AWARE DATA SPLIT CREATION")
    print("=" * 60)

    # STEP 1: Load Banking77.
    banking77 = load_banking77()

    # STEP 2: Split Banking77.
    banking_train, banking_val = create_banking77_split(
        banking77
    )

    # STEP 3: Load CLINC150 OOS training.
    clinc_oos_train = load_clinc_oos(
        "oos_train",
        EXPECTED_CLINC_OOS_TRAIN
    )

    # STEP 4: Load CLINC150 OOS validation.
    clinc_oos_val = load_clinc_oos(
        "oos_val",
        EXPECTED_CLINC_OOS_VAL
    )

    # STEP 5: Combine training data.
    final_train = combine_training(
        banking_train,
        clinc_oos_train
    )

    # STEP 6: Combine validation data.
    final_val = combine_validation(
        banking_val,
        clinc_oos_val
    )

    # STEP 7: Load frozen test.
    frozen_test = load_protected_dataset(
        FROZEN_TEST_PATH,
        "Frozen test",
        EXPECTED_FROZEN_TEST
    )

    # STEP 8: Load Field A.
    field_a = load_protected_dataset(
        FIELD_A_PATH,
        "Field A",
        EXPECTED_FIELD_A
    )

    # STEP 9: Prepare final datasets.
    datasets = {
        "train": final_train,
        "validation": final_val,
        "frozen_test": frozen_test,
        "field_a": field_a
    }

    # STEP 10: Load Field B if it has been collected.
    if FIELD_B_PATH.exists():

        field_b = load_protected_dataset(
            FIELD_B_PATH,
            "Field B",
            EXPECTED_FIELD_B
        )

        datasets["field_b"] = field_b

    else:

        print(
            "\nField B not found yet. "
            "It will be added when data/field_b.csv is created."
        )

    # STEP 11: Check blocking leakage conditions.
    blocking_issues = check_required_leakage(
        datasets
    )

    # STEP 12: Save all datasets.
    save_splits(datasets)

    # STEP 13: Generate audit report.
    report = generate_report(
        datasets,
        blocking_issues
    )

    # STEP 14: Print summary.
    print("\n" + "=" * 60)
    print("FINAL DATASET SUMMARY")
    print("=" * 60)

    for name, df in datasets.items():

        print(
            f"{name:15s}: {len(df)} messages"
        )

    print("\nBLOCKING LEAKAGE ISSUES")

    if blocking_issues:

        for issue in blocking_issues:

            print(
                f"{issue['check']}: "
                f"{issue['count']} overlapping messages"
            )

    else:

        print("No blocking leakage found.")

    print("\nCUSTOM AUDIT STATUS:", report["status"])

    print("\nNEXT: Run the official acceptance checker:")

    print(
        "python client/accept.py leaks "
        "--train data/splits/train.csv "
        "--val data/splits/val.csv"
    )

    print("=" * 60)


if __name__ == "__main__":
    main()
