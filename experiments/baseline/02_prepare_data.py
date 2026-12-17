"""Baseline Step 2: Prepare train, validation and test datasets."""

import json
import hashlib
from pathlib import Path

import pandas as pd


# 1. Project paths
ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = ROOT / "dataset"
PREP_DIR = DATASET_DIR / "prepared"
OUT_DIR = ROOT / "results" / "baseline" / "aws"

PREP_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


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


# 3. Verify source datasets have not changed
previous_summary = json.loads(
    (OUT_DIR / "01_data_summary.json").read_text()
)

for filename, expected_hash in (
    previous_summary["dataset_fingerprints"].items()
):
    actual_hash = file_hash(DATASET_DIR / filename)

    require(
        actual_hash == expected_hash,
        f"Dataset changed since validation: {filename}",
    )

print("Source dataset fingerprints verified.")


# 4. Define the shared dataset schema
COLUMNS = [
    "sample_id",
    "question",
    "task",
    "label",
    "correctness_small",
    "correctness_large",
    "latency_seconds_small",
    "latency_seconds_large",
]


# 5. Prepare training and validation sets
df_router = load_csv(
    DATASET_DIR / "router_dataset.csv"
)

val_name = (
    "validation"
    if "validation" in df_router["split"].values
    else "val"
)

df_train = df_router.loc[
    df_router["split"] == "train",
    COLUMNS,
].reset_index(drop=True)

df_val = df_router.loc[
    df_router["split"] == val_name,
    COLUMNS,
].reset_index(drop=True)


# 6. Prepare the reviewed test set
src_test = load_csv(
    DATASET_DIR / "final_test_predictions.csv"
)

df_test = src_test.rename(columns={
    "correctness_small_final": "correctness_small",
    "correctness_large_final": "correctness_large",
    "final_label": "label",
})

# Explicitly select the reviewed columns
# to avoid using previous predictions.
df_test = src_test[
    [
        "sample_id",
        "question",
        "task",
        "correctness_small_final",
        "correctness_large_final",
        "final_label",
        "latency_seconds_small",
        "latency_seconds_large",
    ]
].rename(columns={
    "correctness_small_final": "correctness_small",
    "correctness_large_final": "correctness_large",
    "final_label": "label",
})[COLUMNS].reset_index(drop=True)


# 7. Validate prepared datasets
datasets = {
    "train": df_train,
    "validation": df_val,
    "test": df_test,
}

expected_sizes = {
    "train": 900,
    "validation": 300,
    "test": 300,
}

for name, data in datasets.items():

    require(
        len(data) == expected_sizes[name],
        f"{name}: unexpected size {len(data)}",
    )

    require(
        data["sample_id"].is_unique,
        f"{name}: duplicate sample IDs",
    )

    for col in [
        "label",
        "correctness_small",
        "correctness_large",
    ]:
        data[col] = pd.to_numeric(
            data[col], errors="raise"
        )

        require(
            data[col].isin([0, 1]).all(),
            f"{name}: invalid values in {col}",
        )

    expected = (
        (data["correctness_small"] == 0)
        & (data["correctness_large"] == 1)
    ).astype(int)

    require(
        data["label"].eq(expected).all(),
        f"{name}: routing label mismatch",
    )

    print(f"{name}: validation passed.")


# 8. Save prepared datasets
for name, data in datasets.items():
    path = PREP_DIR / f"{name}.csv"
    data.to_csv(path, index=False)

    print(f"Created: {path.name}")


# 9. Generate preparation summary
summary = {}

for name, data in datasets.items():

    summary[name] = {
        "rows": int(len(data)),

        "label_distribution": (
            data["label"].value_counts()
            .sort_index().to_dict()
        ),

        "label_rate": round(
            float(data["label"].mean()), 4
        ),

        "small_acc": round(
            float(data["correctness_small"].mean()), 4
        ),

        "large_acc": round(
            float(data["correctness_large"].mean()), 4
        ),

        "prepared_file_sha256": file_hash(
            PREP_DIR / f"{name}.csv"
        ),
    }

summary["total_samples"] = sum(
    len(data) for data in datasets.values()
)

summary["columns"] = COLUMNS

summary["source_datasets_unchanged"] = True

summary["latency_source"] = (
    "Previously recorded dataset latency"
)

summary["validation_status"] = "passed"


# 10. Save summary
output_path = OUT_DIR / "02_prepared_summary.json"

output_path.write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8",
)

print("\n===== PREPARED DATA SUMMARY =====")
print(json.dumps(summary, indent=2))

print("\n===== DATA PREPARATION COMPLETED =====")
