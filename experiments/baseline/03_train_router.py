"""Baseline V1: TF-IDF + Logistic Regression."""

import json
import hashlib
import platform
from time import perf_counter
from pathlib import Path

import joblib
import sklearn
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# 1. Project paths
ROOT = Path(__file__).resolve().parents[2]

PREP_DIR = ROOT / "dataset" / "prepared"
MODELS_DIR = ROOT / "models" / "baseline"
OUT_DIR = ROOT / "results" / "baseline" / "aws"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.5


# 2. Verify prepared datasets
prepared_summary = json.loads(
    (OUT_DIR / "02_prepared_summary.json").read_text()
)

def load_verified_data(name):

    path = PREP_DIR / f"{name}.csv"

    actual_hash = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    expected_hash = prepared_summary[name][
        "prepared_file_sha256"
    ]

    if actual_hash != expected_hash:
        raise ValueError(
            f"{name}: prepared dataset has changed."
        )

    return pd.read_csv(
        path,
        dtype={"sample_id": str, "question": str},
        keep_default_na=False,
    )


# 3. Load training and validation data
df_train = load_verified_data("train")
df_val = load_verified_data("validation")

if set(df_train["label"].unique()) != {0, 1}:
    raise ValueError("Training requires both classes.")

print("Training samples:", len(df_train))
print("Validation samples:", len(df_val))

print("\n===== Training Label Distribution =====")
print(df_train["label"].value_counts().sort_index())


# 4. Build original baseline pipeline
pipeline = Pipeline([

    ("tfidf", TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=10000,
        min_df=2,
        sublinear_tf=True,
        lowercase=True,
        norm="l2",
        token_pattern=r"(?u)\b\w+\b",
    )),

    ("clf", LogisticRegression(
        solver="lbfgs",
        C=1.0,
        max_iter=1000,
    )),

])


# 5. Train the router
start = perf_counter()

pipeline.fit(
    df_train["question"],
    df_train["label"],
)

training_seconds = perf_counter() - start

feature_count = len(
    pipeline.named_steps["tfidf"]
    .get_feature_names_out()
)

iterations = int(
    pipeline.named_steps["clf"].n_iter_.max()
)

print("\n===== Training Information =====")
print("TF-IDF features:", feature_count)
print("Training time:", round(training_seconds, 4), "seconds")
print("Solver iterations:", iterations)

if iterations >= pipeline.named_steps["clf"].max_iter:
    print("WARNING: Solver reached its iteration limit.")


# 6. Evaluation function
def label_metrics(data):

    y = data["label"].to_numpy()

    probabilities = pipeline.predict_proba(
        data["question"]
    )[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    return {
        "accuracy": accuracy_score(y, predictions),

        "balanced_accuracy": balanced_accuracy_score(
            y, predictions
        ),

        "precision_large": precision_score(
            y, predictions, zero_division=0
        ),

        "recall_large": recall_score(
            y, predictions, zero_division=0
        ),

        "f1_large": f1_score(
            y, predictions, zero_division=0
        ),

        "macro_f1": f1_score(
            y, predictions,
            labels=[0, 1],
            average="macro",
            zero_division=0,
        ),

        "roc_auc": (
            roc_auc_score(y, probabilities)
            if np.unique(y).size == 2
            else None
        ),

        "majority_class_accuracy": max(
            y.mean(), 1 - y.mean()
        ),

        "actual_large_rate": y.mean(),

        "predicted_large_rate": predictions.mean(),
    }


# 7. Evaluate training and validation
metrics = {
    "train": label_metrics(df_train),
    "validation": label_metrics(df_val),
}

accuracy_gap = (
    metrics["train"]["accuracy"]
    - metrics["validation"]["accuracy"]
)

metrics = {
    name: {
        key: round(float(value), 4)
        if value is not None else None
        for key, value in values.items()
    }
    for name, values in metrics.items()
}

print("\n===== Router Metrics =====")
print(json.dumps(metrics, indent=2))

print(
    "\nTrain-validation accuracy gap:",
    round(accuracy_gap * 100, 2),
    "percentage points"
)


# 8. Save trained model
model_path = MODELS_DIR / "baseline_router.joblib"

joblib.dump(
    {
        "pipeline": pipeline,
        "threshold": THRESHOLD,
        "sklearn_version": sklearn.__version__,
    },
    model_path,
    compress=3,
)


# 9. Save metrics
(OUT_DIR / "03_train_metrics.json").write_text(
    json.dumps(metrics, indent=2),
    encoding="utf-8",
)


# 10. Save experiment metadata
metadata = {
    "experiment": "Baseline V1",
    "algorithm": "TF-IDF + Logistic Regression",
    "environment": "AWS EC2 t3.medium (Docker python:3.12-slim)",
    "python_version": platform.python_version(),
    "sklearn_version": sklearn.__version__,
    "threshold": THRESHOLD,
    "training_samples": len(df_train),
    "validation_samples": len(df_val),
    "tfidf_features": feature_count,
    "training_seconds": round(training_seconds, 6),
    "solver_iterations": iterations,
    "accuracy_gap": round(accuracy_gap, 4),
    "model_size_bytes": model_path.stat().st_size,
    "train_sha256": prepared_summary["train"][
        "prepared_file_sha256"
    ],
    "validation_sha256": prepared_summary["validation"][
        "prepared_file_sha256"
    ],
    "test_dataset_used": False,
    "hyperparameters": {
        "tfidf": pipeline.named_steps["tfidf"].get_params(),
        "classifier": pipeline.named_steps["clf"].get_params(),
    },
}

(OUT_DIR / "03_training_metadata.json").write_text(
    json.dumps(metadata, indent=2, default=str),
    encoding="utf-8",
)

print("\nModel saved:", model_path)
print("===== BASELINE TRAINING COMPLETED =====")
