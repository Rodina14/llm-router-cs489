import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cost_aware_router import is_mc

DATA = ROOT / "dataset/prepared"
RESULTS = ROOT / "results/proposed/aws"
REPORTS = ROOT / "reports/proposed/aws"

REPORTS.mkdir(parents=True, exist_ok=True)

bundle = joblib.load(
    ROOT / "models/proposed/cost_aware_router.joblib"
)

router = bundle["router"]
chosen_lam = bundle["lambda"]

test = pd.read_csv(DATA / "test.csv")

stats = router.stats(test.question)
mc = test.question.map(is_mc).values

rows = []

for lam in np.round(np.arange(0, 0.301, 0.01), 3):

    selected = router.route(
        test.question, lam, stats
    )

    accuracy = np.where(
        selected,
        test.correctness_large,
        test.correctness_small
    ).mean() * 100

    latency = np.where(
        selected,
        test.latency_seconds_large,
        test.latency_seconds_small
    ).mean()

    rows.append({
        "lambda": lam,
        "accuracy": accuracy,
        "latency": latency,
        "large_usage": selected.mean() * 100,
        "mc_to_large": selected[mc].mean() * 100,
        "math_to_large": selected[~mc].mean() * 100
    })

frontier = pd.DataFrame(rows)

frontier.to_csv(
    RESULTS / "05_test_frontier.csv",
    index=False
)

chosen = frontier[
    np.isclose(frontier["lambda"], chosen_lam)
].iloc[0]

print("===== ACCURACY-LATENCY FRONTIER =====")
print(frontier.round(4).to_string(index=False))

print("\n===== SELECTED OPERATING POINT =====")
print(chosen.to_string())

# Load comparison results
comparison = pd.read_csv(
    RESULTS / "04_test_comparison.csv"
)

# Accuracy-latency visualization
fig, ax = plt.subplots(figsize=(10, 6))

ordered = frontier.sort_values("latency")

ax.plot(
    ordered.latency,
    ordered.accuracy,
    "o-",
    color="royalblue",
    label="Proposed Router Sweep"
)

for _, row in comparison.iterrows():

    if row["Policy"] == "Proposed":
        continue

    ax.scatter(
        row["Avg Inference Latency (s)"],
        row["Answer Accuracy (%)"],
        s=90,
        label=row["Policy"]
    )

ax.scatter(
    chosen.latency,
    chosen.accuracy,
    marker="*",
    color="red",
    s=300,
    zorder=5,
    label=f"Selected Lambda = {chosen_lam}"
)

ax.axvline(
    bundle["latency_budget_s"],
    linestyle="--",
    color="gray",
    label="Latency Budget"
)

ax.set_xlabel("Average Inference Latency (seconds)")
ax.set_ylabel("Answer Accuracy (%)")
ax.set_title("Accuracy-Latency Trade-off")
ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()

fig.savefig(
    REPORTS / "05_accuracy_latency_frontier.png",
    dpi=200
)

plt.close(fig)

# Lambda effect visualization
fig, ax1 = plt.subplots(figsize=(10, 6))

ax1.plot(
    frontier["lambda"],
    frontier.accuracy,
    color="royalblue",
    label="Accuracy"
)

ax1.set_xlabel("Lambda")
ax1.set_ylabel("Answer Accuracy (%)")

ax2 = ax1.twinx()

ax2.plot(
    frontier["lambda"],
    frontier.latency,
    color="darkorange",
    label="Latency"
)

ax2.set_ylabel("Average Latency (seconds)")

ax1.axvline(
    chosen_lam,
    color="red",
    linestyle="--",
    label="Selected Lambda"
)

ax1.legend(loc="upper right")
ax2.legend(loc="lower left")
ax1.grid(alpha=0.2)

fig.suptitle("Effect of Lambda on Accuracy and Latency")
fig.tight_layout()

fig.savefig(
    REPORTS / "05_lambda_tradeoff.png",
    dpi=200
)

plt.close(fig)

print("\nFrontier experiment completed.")
print("Both visualizations saved.")
