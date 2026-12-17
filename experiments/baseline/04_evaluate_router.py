"""Baseline V1: Validation and independent test evaluation."""

import json
import hashlib
import time
from pathlib import Path

import joblib
import sklearn
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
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

OUT_DIR.mkdir(parents=True, exist_ok=True)


# 2. Load trained router
model_path = MODELS_DIR / "baseline_router.joblib"

bundle = joblib.load(model_path)

pipeline = bundle["pipeline"]
THRESHOLD = bundle["threshold"]

if bundle["sklearn_version"] != sklearn.__version__:
    raise RuntimeError(
        "Scikit-learn version differs from training."
    )

print("Model loaded successfully.")
print("Routing threshold:", THRESHOLD)


# 3. Verify prepared datasets
prepared_summary = json.loads(
    (OUT_DIR / "02_prepared_summary.json").read_text()
)

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified_data(name):

    path = PREP_DIR / f"{name}.csv"

    expected_hash = prepared_summary[name][
        "prepared_file_sha256"
    ]

    if file_hash(path) != expected_hash:
        raise ValueError(
            f"{name}: dataset fingerprint mismatch."
        )

    return pd.read_csv(
        path,
        dtype={"sample_id": str, "question": str},
        keep_default_na=False,
    )


# 4. Calculate routing policy outcomes
def policy_outcome(data, use_large):

    use_large = np.asarray(use_large, dtype=bool)

    correct = np.where(
        use_large,
        data["correctness_large"],
        data["correctness_small"],
    )

    latency = np.where(
        use_large,
        data["latency_seconds_large"],
        data["latency_seconds_small"],
    )

    return (
        float(correct.mean() * 100),
        float(latency.mean()),
        float(use_large.mean() * 100),
    )


# 5. Measure actual AWS router latency
def measure_router_latency(questions):

    # Warm-up, excluded from measurements
    pipeline.predict_proba(list(questions[:5]))

    durations = []

    for question in questions:

        start = time.perf_counter()

        pipeline.predict_proba([question])

        durations.append(
            time.perf_counter() - start
        )

    return np.asarray(durations)


def safe_ratio(numerator, denominator):

    if denominator == 0:
        return np.nan

    return numerator / denominator


# 6. Evaluate one dataset split
def evaluate(data, name):

    y = data["label"].to_numpy()

    probabilities = pipeline.predict_proba(
        data["question"]
    )[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)


    # 6.1 Router classification metrics
    labels = {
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

        "always_small_label_accuracy": float(
            (y == 0).mean()
        ),

        "actual_large_rate": float(y.mean()),

        "predicted_large_rate": float(
            predictions.mean()
        ),
    }

    labels = {
        key: round(float(value), 4)
        if value is not None else None
        for key, value in labels.items()
    }

    cm = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).tolist()


    # 6.2 Router latency
    durations = measure_router_latency(
        data["question"].tolist()
    )

    router_lat = float(durations.mean())

    latency_stats = {
        "mean_ms": float(durations.mean() * 1000),
        "median_ms": float(np.median(durations) * 1000),
        "p95_ms": float(
            np.percentile(durations, 95) * 1000
        ),
        "std_ms": float(durations.std() * 1000),
    }


    # 6.3 Define routing policies
    oracle = (
        (data["correctness_small"] == 0)
        & (data["correctness_large"] == 1)
    ).to_numpy()

    policies = {
        "Always small": np.zeros(len(data), dtype=bool),

        "Always large": np.ones(len(data), dtype=bool),

        "Baseline V1 router": predictions.astype(bool),

        "Oracle (true labels)": oracle,
    }


    # 6.4 Compare routing policies
    rows = []

    for policy_name, use_large in policies.items():

        acc, lat, large_rate = policy_outcome(
            data, use_large
        )

        overhead = (
            router_lat
            if policy_name == "Baseline V1 router"
            else 0.0
        )

        rows.append({
            "policy": policy_name,
            "answer_accuracy_pct": acc,
            "avg_model_latency_s": lat,
            "router_overhead_s": overhead,
            "avg_system_latency_s": lat + overhead,
            "large_selected_pct": large_rate,
        })

    table = pd.DataFrame(rows)

    large_ref = table.set_index("policy").loc[
        "Always large"
    ]

    table["latency_reduction_vs_large_pct"] = [
        (
            1 - safe_ratio(
                latency,
                large_ref["avg_system_latency_s"],
            )
        ) * 100
        for latency in table["avg_system_latency_s"]
    ]

    table["accuracy_retained_vs_large_pct"] = [
        safe_ratio(
            accuracy,
            large_ref["answer_accuracy_pct"],
        ) * 100
        for accuracy in table["answer_accuracy_pct"]
    ]


    # 6.5 Per-task evaluation
    evaluated = data.assign(
        router_probability=probabilities,
        router_prediction=predictions,
        router_latency_ms=durations * 1000,
    )

    per_task = []

    for task, group in evaluated.groupby("task"):

        acc, lat, large_rate = policy_outcome(
            group,
            group["router_prediction"].astype(bool),
        )

        overhead = float(
            group["router_latency_ms"].mean() / 1000
        )

        per_task.append({
            "task": task,
            "n": len(group),

            "label_accuracy_pct": float(
                (
                    group["label"]
                    == group["router_prediction"]
                ).mean() * 100
            ),

            "router_answer_accuracy_pct": acc,
            "router_avg_latency_s": lat,
            "router_overhead_s": overhead,
            "router_avg_system_latency_s": lat + overhead,
            "large_selected_pct": large_rate,

            "small_acc_pct": float(
                group["correctness_small"].mean() * 100
            ),

            "large_acc_pct": float(
                group["correctness_large"].mean() * 100
            ),
        })

    per_task_df = pd.DataFrame(per_task)


    # 6.6 Save detailed results
    table.round(4).to_csv(
        OUT_DIR / f"04_policy_comparison_{name}.csv",
        index=False,
    )

    per_task_df.round(4).to_csv(
        OUT_DIR / f"04_per_task_{name}.csv",
        index=False,
    )

    evaluated[[
        "sample_id",
        "task",
        "label",
        "router_probability",
        "router_prediction",
        "router_latency_ms",
        "correctness_small",
        "correctness_large",
        "latency_seconds_small",
        "latency_seconds_large",
    ]].to_csv(
        OUT_DIR / f"04_predictions_{name}.csv",
        index=False,
    )


    # 6.7 Display evaluation results
    print(f"\n===== {name.upper()} EVALUATION =====")

    print("\nRouter classification metrics:")
    print(json.dumps(labels, indent=2))

    print("\nConfusion matrix [[TN, FP], [FN, TP]]:")
    print(cm)

    print("\nAWS router latency:")
    print(json.dumps(latency_stats, indent=2))

    print("\nRouting policy comparison:")
    print(table.round(3).to_string(index=False))

    print("\nPer-task evaluation:")
    print(per_task_df.round(3).to_string(index=False))

    return {
        "label_metrics": labels,
        "confusion_matrix": cm,
        "router_latency_ms": round(router_lat * 1000, 6),
        "router_latency_statistics": latency_stats,
        "threshold": THRESHOLD,
        "samples": len(data),
    }


# 7. Evaluate validation and test sets
results = {
    "validation": evaluate(
        load_verified_data("validation"),
        "validation",
    ),

    "test": evaluate(
        load_verified_data("test"),
        "test",
    ),
}


# 8. Save evaluation metrics
(OUT_DIR / "04_metrics.json").write_text(
    json.dumps(results, indent=2, allow_nan=False),
    encoding="utf-8",
)


# 9. Save evaluation methodology
metadata = {
    "experiment": "Baseline V1",
    "environment": "AWS EC2 t3.medium (Docker python:3.12-slim)",
    "model_sha256": file_hash(model_path),
    "sklearn_version": sklearn.__version__,
    "threshold": THRESHOLD,

    "router_latency_source": (
        "Measured on AWS EC2 t3.medium (Docker python:3.12-slim)"
    ),

    "router_latency_method": (
        "Single-question TF-IDF and predict_proba; "
        "one warm-up batch excluded; "
        "one timed prediction per question"
    ),

    "llm_inference_latency_source": (
        "Previously recorded local dataset latency"
    ),

    "system_latency_type": (
        "Hybrid estimate, not measured AWS end-to-end"
    ),

    "cost_evaluated": False,

    "validation_sha256": file_hash(
        PREP_DIR / "validation.csv"
    ),

    "test_sha256": file_hash(
        PREP_DIR / "test.csv"
    ),

    "model_retrained": False,
    "threshold_optimized_on_test": False,
}

(OUT_DIR / "04_evaluation_metadata.json").write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8",
)

print("\n===== BASELINE EVALUATION COMPLETED =====")
