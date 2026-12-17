import sys
import time
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cost_aware_router import is_mc

DATA = ROOT / "dataset/prepared"
RESULTS = ROOT / "results/proposed/aws"

# Load both trained routers
base_bundle = joblib.load(
    ROOT / "models/baseline/baseline_router.joblib"
)

baseline = base_bundle["pipeline"]
threshold = base_bundle["threshold"]

bundle = joblib.load(
    ROOT / "models/proposed/cost_aware_router.joblib"
)

router = bundle["router"]
lam = bundle["lambda"]

test = pd.read_csv(DATA / "test.csv")

questions = test.question.tolist()

large_index = list(baseline.classes_).index(1)


def baseline_route(q):

    return (
        baseline.predict_proba([q])[0, large_index]
        >= threshold
    )


def proposed_route(q):

    return router.route([q], lam)[0]


# Warm up both routers
for q in questions[:5]:
    baseline_route(q)
    proposed_route(q)

baseline_times = []
proposed_times = []

# Measure per-question routing latency
for q in questions:

    start = time.perf_counter()
    baseline_route(q)
    baseline_times.append(
        (time.perf_counter() - start) * 1000
    )

    start = time.perf_counter()
    proposed_route(q)
    proposed_times.append(
        (time.perf_counter() - start) * 1000
    )


def summarize(name, times):

    return {
        "Router": name,
        "Mean latency (ms)": np.mean(times),
        "Median latency (ms)": np.median(times),
        "P95 latency (ms)": np.percentile(times, 95),
        "Max latency (ms)": np.max(times),
        "Min latency (ms)": np.min(times)
    }


summary = pd.DataFrame([
    summarize("Baseline V1", baseline_times),
    summarize("Proposed", proposed_times)
])

summary.to_csv(
    RESULTS / "07_router_overhead.csv",
    index=False
)

print("===== ROUTER OVERHEAD =====")
print(summary.round(4).to_string(index=False))

# Save individual measurements
measurements = pd.DataFrame({
    "sample_id": test.sample_id,
    "task": test.task,
    "baseline_router_ms": baseline_times,
    "proposed_router_ms": proposed_times
})

measurements.to_csv(
    RESULTS / "07_per_question_overhead.csv",
    index=False
)

# Explainability examples
examples = [
    "What is 1+1?",
    "What is the capital of France?\n"
    "A) Paris\nB) Rome\nC) Oslo\nD) Madrid",
    test[~test.question.map(is_mc)].question.iloc[0],
    test[~test.question.map(is_mc)].question.iloc[1]
]

explanations = []

print("\n===== EXPLAINABILITY =====")

for q in examples:

    explanation = router.explain(q, lam)

    record = {
        "question": q,
        "lambda": lam,
        **explanation
    }

    explanations.append(record)

    print(json.dumps(record, indent=2))

(RESULTS / "07_explanations.json").write_text(
    json.dumps(explanations, indent=2)
)

# Compare router overhead with replay inference latency
comparison = pd.read_csv(
    RESULTS / "04_test_comparison.csv"
)

comparison["Avg Router Latency (ms)"] = 0.0

comparison.loc[
    comparison.Policy == "Baseline V1",
    "Avg Router Latency (ms)"
] = np.mean(baseline_times)

comparison.loc[
    comparison.Policy == "Proposed",
    "Avg Router Latency (ms)"
] = np.mean(proposed_times)

comparison = comparison[
    comparison.Policy.isin([
        "Always Small",
        "Baseline V1",
        "Proposed",
        "Always Large"
    ])
].copy()

comparison["Avg Replay Total Latency (s)"] = (
    comparison["Avg Inference Latency (s)"]
    + comparison["Avg Router Latency (ms)"] / 1000
)

comparison.to_csv(
    RESULTS / "07_final_comparison.csv",
    index=False
)

print("\n===== FINAL COMPARISON =====")
print(comparison.round(4).to_string(index=False))

print("\nExperiment completed successfully.")
