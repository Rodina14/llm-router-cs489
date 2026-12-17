import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/proposed/aws"
REPORTS = ROOT / "reports/proposed/aws"

REPORTS.mkdir(parents=True, exist_ok=True)

comparison = pd.read_csv(
    RESULTS / "07_final_comparison.csv"
)

order = [
    "Always Small",
    "Baseline V1",
    "Proposed",
    "Always Large"
]

comparison = comparison.set_index(
    "Policy"
).loc[order].reset_index()

colors = [
    "#94a3b8",
    "#3b82f6",
    "#16a34a",
    "#f59e0b"
]

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})


def bar_chart(column, title, ylabel, filename, fmt):

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        comparison.Policy,
        comparison[column],
        color=colors
    )

    ax.bar_label(bars, fmt=fmt, padding=5)

    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)

    ax.set_ylim(
        0, comparison[column].max() * 1.2
    )

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(REPORTS / filename, dpi=250)
    plt.close(fig)


# 1. Answer accuracy
bar_chart(
    "Answer Accuracy (%)",
    "Held-Out Test Answer Accuracy",
    "Accuracy (%)",
    "08_answer_accuracy.png",
    "%.2f%%"
)

# 2. Total replay latency
bar_chart(
    "Avg Replay Total Latency (s)",
    "Average Replay Total Latency",
    "Latency (seconds)",
    "08_total_latency.png",
    "%.3f"
)

# 3. Large model usage
bar_chart(
    "Large Selected (%)",
    "Large Model Usage",
    "Requests routed to large (%)",
    "08_large_model_usage.png",
    "%.2f%%"
)

# 4. Router overhead
overhead = pd.read_csv(
    RESULTS / "07_router_overhead.csv"
)

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    overhead.Router,
    overhead["Mean latency (ms)"],
    color=["#3b82f6", "#16a34a"]
)

ax.bar_label(bars, fmt="%.3f ms", padding=5)

ax.set_title(
    "Router Processing Overhead on AWS",
    fontweight="bold"
)

ax.set_ylabel("Milliseconds")
ax.set_ylim(
    0, overhead["Mean latency (ms)"].max() * 1.25
)

ax.grid(axis="y", alpha=0.2)
fig.tight_layout()

fig.savefig(
    REPORTS / "08_router_overhead.png",
    dpi=250
)

plt.close(fig)

# 5. Per-task accuracy
tasks = pd.read_csv(
    RESULTS / "04_test_task_comparison.csv"
)

x = np.arange(len(tasks))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 5))

b1 = ax.bar(
    x - width / 2,
    tasks["Baseline Accuracy (%)"],
    width,
    label="Baseline",
    color="#3b82f6"
)

b2 = ax.bar(
    x + width / 2,
    tasks["Proposed Accuracy (%)"],
    width,
    label="Proposed",
    color="#16a34a"
)

ax.bar_label(b1, fmt="%.0f%%", padding=4)
ax.bar_label(b2, fmt="%.0f%%", padding=4)

ax.set_xticks(x, tasks.Task)
ax.set_ylim(0, 100)
ax.set_ylabel("Answer accuracy (%)")
ax.set_title(
    "Accuracy by Question Category",
    fontweight="bold"
)

ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    REPORTS / "08_per_task_accuracy.png",
    dpi=250
)

plt.close(fig)

# 6. Ablation confidence intervals
ablation = pd.read_csv(
    RESULTS / "06_math_ablation.csv"
)

points = ablation["Gain over random mixing (pts)"]

errors = np.vstack([
    points - ablation["95% CI low"],
    ablation["95% CI high"] - points
])

labels = [
    "Random",
    "Cost only",
    "Difficulty only",
    "Proposed",
    "True latency reference"
]

fig, ax = plt.subplots(figsize=(10, 5))

ax.errorbar(
    points,
    np.arange(len(labels)),
    xerr=errors,
    fmt="o",
    color="#2563eb",
    capsize=5
)

ax.set_yticks(np.arange(len(labels)), labels)
ax.axvline(0, color="gray", linestyle="--")
ax.set_xlabel("Accuracy gain over random (percentage points)")
ax.set_title(
    "Math Ablation Study — 95% Confidence Intervals",
    fontweight="bold"
)

ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(
    REPORTS / "08_ablation_confidence_intervals.png",
    dpi=250
)

plt.close(fig)

print("===== GENERATED VISUALIZATIONS =====")

for file in sorted(REPORTS.glob("*.png")):
    print(file.name)

print("\nVisualization completed successfully.")
