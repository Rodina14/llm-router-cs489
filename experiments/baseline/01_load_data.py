"""Baseline Step 1: Load and validate labeled datasets."""

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


# 1. Project paths
ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "dataset"
OUT_DIR = ROOT / "results" / "baseline" / "aws"

OUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATASET_DIR / "router_dataset.csv"
TEST_PATH = DATASET_DIR / "final_test_predictions.csv"


# 2. Helper functions
def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_csv(path):
    return pd.read_csv(
        path,
        dtype={
            "sample_id": str,
            "question": str,
            "task": str,
        },
        keep_default_na=False,
    )


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# 3. Dataset validation
def validate_labeled_data(data, name):

    required = {
        "sample_id",
        "question",
        "task",
        "label",
        "correctness_small",
        "correctness_large",
        "latency_seconds_small",
        "latency_seconds_large",
    }

    missing = required - set(data.columns)

    require(not missing, f"{name}: missing columns {missing}")
    require(len(data) > 0, f"{name}: empty dataset")

    require(
        data["sample_id"].is_unique,
        f"{name}: duplicate sample_id",
    )

    for col in ["sample_id", "question", "task"]:
        require(
            data[col].str.strip().ne("").all(),
            f"{name}: empty values in {col}",
        )

    # Validate binary columns
    for col in ["label", "correctness_small", "correctness_large"]:
        data[col] = pd.to_numeric(data[col], errors="raise")

        require(
            data[col].isin([0, 1]).all(),
            f"{name}: non-binary values in {col}",
        )

    # Validate latency columns
    for col in ["latency_seconds_small", "latency_seconds_large"]:
        data[col] = pd.to_numeric(data[col], errors="raise")

        require(
            np.isfinite(data[col]).all()
            and data[col].ge(0).all(),
            f"{name}: invalid latency in {col}",
        )

    # Verify routing label definition
    expected = (
        (data["correctness_small"] == 0)
        & (data["correctness_large"] == 1)
    ).astype(int)

    require(
        data["label"].eq(expected).all(),
        f"{name}: inconsistent routing labels",
    )

    print(f"{name}: validation passed.")


# 4. Load training and validation dataset
df_router = load_csv(TRAIN_PATH)

validate_labeled_data(df_router, "router_dataset")

require(
    "split" in df_router.columns,
    "router_dataset: missing split column",
)

splits = set(df_router["split"].unique())

require(
    splits in [{"train", "val"}, {"train", "validation"}],
    f"Unexpected dataset splits: {splits}",
)

val_name = "val" if "val" in splits else "validation"

df_train = df_router[df_router["split"] == "train"]
df_val = df_router[df_router["split"] == val_name]


# 5. Load and validate test dataset
src_test = load_csv(TEST_PATH)

test_columns = {
    "sample_id",
    "question",
    "task",
    "latency_seconds_small",
    "latency_seconds_large",
    "correctness_small_final",
    "correctness_large_final",
    "final_label",
}

missing = test_columns - set(src_test.columns)

require(not missing, f"Test dataset: missing columns {missing}")

# Standardize test column names for validation only
df_test = src_test[sorted(test_columns)].rename(columns={
    "correctness_small_final": "correctness_small",
    "correctness_large_final": "correctness_large",
    "final_label": "label",
})

validate_labeled_data(df_test, "test_dataset")


# 6. Data leakage checks
datasets = {
    "train": df_train,
    "validation": df_val,
    "test": df_test,
}

leakage_checks = {}

for first, second in [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test"),
]:

    a = datasets[first]
    b = datasets[second]

    overlapping_ids = set(a["sample_id"]) & set(b["sample_id"])

    overlapping_questions = (
        set(a["question"].str.strip())
        & set(b["question"].str.strip())
    )

    key = f"{first}_vs_{second}"

    leakage_checks[key] = {
        "overlapping_ids": len(overlapping_ids),
        "overlapping_questions": len(overlapping_questions),
    }

    require(
        not overlapping_ids,
        f"Data leakage: overlapping IDs in {key}",
    )

    if overlapping_questions:
        print(
            f"WARNING: {key} contains "
            f"{len(overlapping_questions)} overlapping questions."
        )


# 7. Generate dataset summary
summary = {
    "experiment": "baseline",
    "execution_environment": "AWS EC2 t3.medium (Docker python:3.12-slim)",

    "router_dataset_rows": int(len(df_router)),
    "train_rows": int(len(df_train)),
    "validation_rows": int(len(df_val)),
    "test_rows": int(len(df_test)),

    "split_counts": df_router["split"].value_counts().to_dict(),

    "label_rate_by_split": (
        df_router.groupby("split")["label"]
        .mean()
        .round(4)
        .to_dict()
    ),

    "test_label_rate": round(float(df_test["label"].mean()), 4),

    "task_counts": df_router["task"].value_counts().to_dict(),

    "test_task_counts": df_test["task"].value_counts().to_dict(),

    "leakage_checks": leakage_checks,

    "dataset_fingerprints": {
        TRAIN_PATH.name: file_hash(TRAIN_PATH),
        TEST_PATH.name: file_hash(TEST_PATH),
    },

    "latency_source": "Previously recorded dataset latency",

    "validation_status": "passed",
}


# 8. Save inspection results
output_path = OUT_DIR / "01_data_summary.json"

output_path.write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8",
)

print("\n===== DATASET SUMMARY =====")
print(json.dumps(summary, indent=2))

print("\n===== DATA LOADING COMPLETED =====")
