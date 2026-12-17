import sys
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cost_aware_router import is_mc

DATA = ROOT / "dataset/prepared"
RESULTS = ROOT / "results/proposed/aws"

# Load the trained routers
baseline_bundle = joblib.load(
    ROOT / "models/baseline/baseline_router.joblib"
)

baseline = baseline_bundle["pipeline"]
threshold = baseline_bundle["threshold"]

proposed_bundle = joblib.load(
    ROOT / "models/proposed/cost_aware_router.joblib"
)

router = proposed_bundle["router"]
lam = proposed_bundle["lambda"]

print("Baseline threshold:", threshold)
print("Proposed lambda:", lam)


def build_policies(d):

    questions = d.question

    probabilities = baseline.predict_proba(questions)[
        :, list(baseline.classes_).index(1)
    ]

    return {
        "Always Small": np.zeros(len(d), bool),

        "Always Large": np.ones(len(d), bool),

        "Baseline V1": probabilities >= threshold,

        "Format Rule": questions.map(is_mc).values,

        "Proposed": router.route(questions, lam),

        "Oracle": (
            (d.correctness_large == 1)
            & (d.correctness_small == 0)
        ).values
    }


def evaluate(d, selected):

    correct = np.where(
        selected,
        d.correctness_large,
        d.correctness_small
    )

    latency = np.where(
        selected,
        d.latency_seconds_large,
        d.latency_seconds_small
    )

    return {
        "Answer Accuracy (%)": correct.mean() * 100,
        "Correct Answers": int(correct.sum()),
        "Avg Inference Latency (s)": latency.mean(),
        "Large Selected (%)": selected.mean() * 100,
        "Router Accuracy (%)": accuracy_score(
            d.label, selected
        ) * 100,
        "Balanced Accuracy (%)": balanced_accuracy_score(
            d.label, selected
        ) * 100,
        "Macro F1": f1_score(
            d.label,
            selected,
            average="macro",
            zero_division=0
        )
    }


def compare(d, split):

    policies = build_policies(d)
    predictions = d.copy()
    rows = []

    for name, selected in policies.items():

        rows.append({
            "Policy": name,
            **evaluate(d, selected)
        })

        key = name.lower().replace(" ", "_")

        predictions[key + "_selected_large"] = (
            selected.astype(int)
        )

        predictions[key + "_correct"] = np.where(
            selected,
            d.correctness_large,
            d.correctness_small
        )

        predictions[key + "_inference_s"] = np.where(
            selected,
            d.latency_seconds_large,
            d.latency_seconds_small
        )

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        RESULTS / f"04_{split}_comparison.csv",
        index=False
    )

    predictions.to_csv(
        RESULTS / f"04_{split}_predictions.csv",
        index=False
    )

    print(f"\n===== {split.upper()} COMPARISON =====")
    print(comparison.round(4).to_string(index=False))

    return comparison, policies


validation = pd.read_csv(DATA / "validation.csv")
test = pd.read_csv(DATA / "test.csv")

assert len(validation) == 300
assert len(test) == 300

val_cmp, _ = compare(validation, "validation")
test_cmp, policies = compare(test, "test")

# Per-task comparison
rows = []

for task, group in test.groupby("task"):

    indices = group.index.to_numpy()

    base = evaluate(
        group,
        policies["Baseline V1"][indices]
    )

    prop = evaluate(
        group,
        policies["Proposed"][indices]
    )

    rows.append({
        "Task": task,
        "Questions": len(group),
        "Small Accuracy (%)": (
            group.correctness_small.mean() * 100
        ),
        "Large Accuracy (%)": (
            group.correctness_large.mean() * 100
        ),
        "Baseline Accuracy (%)": base["Answer Accuracy (%)"],
        "Proposed Accuracy (%)": prop["Answer Accuracy (%)"],
        "Baseline Latency (s)": base["Avg Inference Latency (s)"],
        "Proposed Latency (s)": prop["Avg Inference Latency (s)"],
        "Proposed Large Usage (%)": prop["Large Selected (%)"]
    })

tasks = pd.DataFrame(rows)

tasks.to_csv(
    RESULTS / "04_test_task_comparison.csv",
    index=False
)

print("\n===== PER-TASK COMPARISON =====")
print(tasks.round(4).to_string(index=False))

# Improvement summary
base = test_cmp.set_index("Policy").loc["Baseline V1"]
prop = test_cmp.set_index("Policy").loc["Proposed"]
large = test_cmp.set_index("Policy").loc["Always Large"]

accuracy_gain = (
    prop["Answer Accuracy (%)"]
    - base["Answer Accuracy (%)"]
)

latency_reduction = (
    1 - prop["Avg Inference Latency (s)"]
    / large["Avg Inference Latency (s)"]
) * 100

print("\n===== CONTRIBUTION SUMMARY =====")

print("Accuracy improvement:", round(accuracy_gain, 2),
      "percentage points")

print("Additional correct answers:",
      prop["Correct Answers"] - base["Correct Answers"])

print("Latency reduction vs Always Large:",
      round(latency_reduction, 2), "%")

print("\nEvaluation completed successfully.")
