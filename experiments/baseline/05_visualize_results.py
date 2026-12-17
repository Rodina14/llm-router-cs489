"""Baseline V1: Generate figures and an evaluation report."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# 1. Project paths
ROOT = Path(__file__).resolve().parents[2]

RES = ROOT / "results" / "baseline" / "aws"
REP = ROOT / "reports" / "baseline" / "aws"

REP.mkdir(parents=True, exist_ok=True)


# 2. Load saved evaluation results
metrics = json.loads(
    (RES / "04_metrics.json").read_text()
)

train_metrics = json.loads(
    (RES / "03_train_metrics.json").read_text()
)

training_metadata = json.loads(
    (RES / "03_training_metadata.json").read_text()
)

policy = pd.read_csv(
    RES / "04_policy_comparison_test.csv"
)

per_task = pd.read_csv(
    RES / "04_per_task_test.csv"
)

pred = pd.read_csv(
    RES / "04_predictions_test.csv"
)

threshold = metrics["test"]["threshold"]


# 3. Consistent visual settings
COLORS = {
    "Always small": "#3498DB",
    "Always large": "#E67E22",
    "Baseline V1 router": "#C0392B",
    "Oracle (true labels)": "#7F8C8D",
}

SHORT_NAMES = {
    "Always small": "Always Small",
    "Always large": "Always Large",
    "Baseline V1 router": "Baseline V1",
    "Oracle (true labels)": "Oracle",
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        REP / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Created: {filename}")


# 4. Confusion matrix
cm = np.array(
    metrics["test"]["confusion_matrix"]
)

fig, ax = plt.subplots(figsize=(6, 5))

im = ax.imshow(
    cm,
    cmap="Blues",
    vmin=0,
)

for (i, j), value in np.ndenumerate(cm):

    ax.text(
        j, i, int(value),
        ha="center",
        va="center",
        fontsize=19,
        fontweight="bold",
        color=(
            "white"
            if value > cm.max() / 2
            else "black"
        ),
    )

ax.set(
    xticks=[0, 1],
    yticks=[0, 1],
    xticklabels=["Small", "Large"],
    yticklabels=["Small", "Large"],
    xlabel="Predicted routing label",
    ylabel="True routing label",
    title="Baseline V1: Test Confusion Matrix",
)

fig.colorbar(im, ax=ax)

save_figure(fig, "confusion_matrix_test.png")


# 5. Routing policy comparison
names = [
    SHORT_NAMES[name]
    for name in policy["policy"]
]

colors = [
    COLORS[name]
    for name in policy["policy"]
]

x = np.arange(len(names))

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5),
)

axes[0].bar(
    x,
    policy["answer_accuracy_pct"],
    color=colors,
)

axes[0].set(
    ylabel="Answer accuracy (%)",
    title="Answer Accuracy",
    ylim=(0, 100),
)

axes[1].bar(
    x,
    policy["avg_system_latency_s"],
    color=colors,
)

axes[1].set(
    ylabel="Estimated system latency (s)",
    title="Accuracy-Latency Comparison",
    ylim=(
        0,
        policy["avg_system_latency_s"].max() * 1.15,
    ),
)

for ax, col in zip(
    axes,
    ["answer_accuracy_pct", "avg_system_latency_s"],
):

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    for i, value in enumerate(policy[col]):

        label = (
            f"{value:.1f}%"
            if col == "answer_accuracy_pct"
            else f"{value:.3f}s"
        )

        ax.annotate(
            label,
            (i, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=10,
        )

fig.suptitle(
    "Baseline V1 vs. Reference Policies — Test Set",
    fontsize=15,
    fontweight="bold",
)

save_figure(fig, "policy_comparison_test.png")


# 6. Accuracy versus latency
fig, ax = plt.subplots(figsize=(8, 5.5))

for _, row in policy.iterrows():

    name = row["policy"]

    ax.scatter(
        row["avg_system_latency_s"],
        row["answer_accuracy_pct"],
        s=150,
        color=COLORS[name],
        label=SHORT_NAMES[name],
        edgecolors="black",
        linewidths=0.5,
        zorder=3,
    )

ax.set(
    xlabel="Estimated average system latency (s)",
    ylabel="Answer accuracy (%)",
    title="Test Set: Accuracy-Latency Trade-off",
    xlim=(
        0,
        policy["avg_system_latency_s"].max() * 1.15,
    ),
    ylim=(0, 100),
)

ax.grid(alpha=0.25)
ax.legend(loc="lower right")

save_figure(fig, "accuracy_vs_latency_test.png")


# 7. Predicted probability distribution
fig, ax = plt.subplots(figsize=(8, 5))

# Identical bins for a fair comparison
bins = np.linspace(0, 1, 26)

for label, color, name in [
    (0, "#3498DB", "True label: Small"),
    (1, "#E67E22", "True label: Large"),
]:

    probabilities = pred.loc[
        pred["label"] == label,
        "router_probability",
    ]

    ax.hist(
        probabilities,
        bins=bins,
        alpha=0.6,
        color=color,
        label=f"{name} (n={len(probabilities)})",
        edgecolor="white",
    )

ax.axvline(
    threshold,
    color="black",
    linestyle="--",
    linewidth=2,
    label=f"Threshold = {threshold}",
)

ax.set(
    xlabel="Predicted probability of needing large model",
    ylabel="Number of questions",
    title="Test Set: Router Probability Distribution",
    xlim=(0, 1),
)

ax.legend()
ax.grid(axis="y", alpha=0.2)

save_figure(fig, "probability_distribution_test.png")


# 8. Per-task answer accuracy
fig, ax = plt.subplots(figsize=(9, 5.5))

x = np.arange(len(per_task))
w = 0.25

bars = [
    ax.bar(
        x - w,
        per_task["small_acc_pct"],
        w,
        label="Always Small",
        color=COLORS["Always small"],
    ),

    ax.bar(
        x,
        per_task["router_answer_accuracy_pct"],
        w,
        label="Baseline V1",
        color=COLORS["Baseline V1 router"],
    ),

    ax.bar(
        x + w,
        per_task["large_acc_pct"],
        w,
        label="Always Large",
        color=COLORS["Always large"],
    ),
]

for bar in bars:

    ax.bar_label(
        bar,
        fmt="%.0f%%",
        padding=3,
        fontsize=10,
    )

ax.set(
    xticks=x,
    xticklabels=per_task["task"],
    ylabel="Answer accuracy (%)",
    title="Test Set: Answer Accuracy by Task",
    ylim=(0, 100),
)

ax.legend()
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_figure(fig, "per_task_accuracy_test.png")


# 9. Generate Markdown tables without tabulate
def markdown_table(headers, rows):

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in rows:

        lines.append(
            "| " + " | ".join(map(str, row)) + " |"
        )

    return "\n".join(lines)


# 10. Extract report metrics
t = metrics["test"]["label_metrics"]
v = metrics["validation"]["label_metrics"]
tr = train_metrics["train"]

p = policy.set_index("policy")

baseline = p.loc["Baseline V1 router"]
small = p.loc["Always small"]
large = p.loc["Always large"]
oracle = p.loc["Oracle (true labels)"]

tn, fp, fn, tp = cm.ravel()

missed_large = (
    fn / (fn + tp) * 100
    if fn + tp > 0 else 0
)

accuracy_gap = (
    tr["accuracy"] - v["accuracy"]
) * 100


def fmt_metric(value, decimals=4):

    return (
        f"{value:.{decimals}f}"
        if value is not None
        else "N/A"
    )


policy_table = markdown_table(
    [
        "Policy",
        "Answer accuracy",
        "Estimated latency (s)",
        "Large selected",
    ],
    [
        [
            row["policy"],
            f"{row['answer_accuracy_pct']:.2f}%",
            f"{row['avg_system_latency_s']:.4f}",
            f"{row['large_selected_pct']:.2f}%",
        ]
        for _, row in policy.iterrows()
    ],
)

task_table = markdown_table(
    [
        "Task",
        "Samples",
        "Always Small",
        "Baseline V1",
        "Always Large",
        "Large selected",
    ],
    [
        [
            row["task"],
            int(row["n"]),
            f"{row['small_acc_pct']:.1f}%",
            f"{row['router_answer_accuracy_pct']:.1f}%",
            f"{row['large_acc_pct']:.1f}%",
            f"{row['large_selected_pct']:.1f}%",
        ]
        for _, row in per_task.iterrows()
    ],
)


# 11. Generate final baseline report
report = f"""# Baseline V1 - TF-IDF + Logistic Regression

## 1. Experiment Objective

Reproduce the traditional routing baseline on
AWS and evaluate its routing accuracy, answer quality
and latency efficiency.

## 2. Cloud Environment

- Provider: Amazon Web Services (AWS Academy Sandbox, us-east-1)
- Environment: EC2 t3.medium, Docker python:3.12-slim
- Storage: Amazon EBS (private S3 bucket for checkpoints)
- Dedicated VM: EC2 t3.medium (2 vCPU, 4 GiB)
- Python: {training_metadata['python_version']}
- Scikit-learn: {training_metadata['sklearn_version']}

## 3. Methodology

- Feature extraction: TF-IDF
- N-gram range: (1, 2)
- Maximum features: 10000
- Actual features: {training_metadata['tfidf_features']}
- Classifier: Logistic Regression
- Solver: lbfgs
- C: 1.0
- Threshold: {threshold}
- Training samples: {training_metadata['training_samples']}
- Validation samples: {metrics['validation']['samples']}
- Test samples: {metrics['test']['samples']}
- Training time: {training_metadata['training_seconds']:.4f}s

The router predicts whether the large model is needed
to correct an answer that the small model gets wrong.

Only question text is used as the input feature.

## 4. Router Classification Results

| Metric | Training | Validation | Test |
|---|---:|---:|---:|
| Accuracy | {tr['accuracy']*100:.2f}% | {v['accuracy']*100:.2f}% | {t['accuracy']*100:.2f}% |
| Balanced accuracy | {tr['balanced_accuracy']*100:.2f}% | {v['balanced_accuracy']*100:.2f}% | {t['balanced_accuracy']*100:.2f}% |
| Macro F1 | {tr['macro_f1']:.4f} | {v['macro_f1']:.4f} | {t['macro_f1']:.4f} |
| Large-model precision | {tr['precision_large']*100:.2f}% | {v['precision_large']*100:.2f}% | {t['precision_large']*100:.2f}% |
| Large-model recall | {tr['recall_large']*100:.2f}% | {v['recall_large']*100:.2f}% | {t['recall_large']*100:.2f}% |
| ROC-AUC | {fmt_metric(tr['roc_auc'])} | {fmt_metric(v['roc_auc'])} | {fmt_metric(t['roc_auc'])} |

Training-validation accuracy gap:
{accuracy_gap:.2f} percentage points.

## 5. Test Confusion Matrix

| Actual / Predicted | Small | Large |
|---|---:|---:|
| Small | {tn} | {fp} |
| Large | {fn} | {tp} |

The router misses {missed_large:.2f}% of the questions
where the large model would correct the small model.

## 6. Test Routing Policy Comparison

{policy_table}

## 7. Latency Results

- AWS mean router latency:
  {metrics['test']['router_latency_ms']:.4f} ms
- AWS median router latency:
  {metrics['test']['router_latency_statistics']['median_ms']:.4f} ms
- AWS P95 router latency:
  {metrics['test']['router_latency_statistics']['p95_ms']:.4f} ms
- Estimated latency reduction versus Always Large:
  {baseline['latency_reduction_vs_large_pct']:.2f}%

## 8. Results by Task

{task_table}

## 9. Accuracy-Latency Trade-off

Compared with Always Small:

- Answer accuracy improvement:
  {baseline['answer_accuracy_pct'] - small['answer_accuracy_pct']:.2f} percentage points.
- Estimated latency difference:
  {(baseline['avg_system_latency_s'] - small['avg_system_latency_s'])*1000:.2f} ms.

Compared with Always Large:

- Answer accuracy loss:
  {large['answer_accuracy_pct'] - baseline['answer_accuracy_pct']:.2f} percentage points.
- Estimated latency reduction:
  {baseline['latency_reduction_vs_large_pct']:.2f}%.

## 10. Research Findings

- The traditional router is computationally lightweight.
- The training-validation gap suggests overfitting.
- Large-model recall is low.
- The router favors the small model.
- Answer quality improves only modestly over Always Small.
- The baseline sacrifices substantial answer accuracy
  compared with Always Large.
- These weaknesses motivate an improved routing approach.

## 11. Research Limitations

- LLM inference latency was previously recorded locally.
- Router latency was measured on AWS EC2 (t3.medium).
- System latency is a hybrid estimate, not a measured
  AWS end-to-end inference latency.
- Router latency was measured in one session using
  sequential predictions, not concurrent production traffic.
- Monetary inference cost was not evaluated.
- The oracle uses known correctness outcomes and is
  not a deployable routing policy.
- No hyperparameters were optimized using the test set.

## 12. Figures

### Test Confusion Matrix

![Confusion Matrix](confusion_matrix_test.png)

### Policy Comparison

![Policy Comparison](policy_comparison_test.png)

### Accuracy-Latency Trade-off

![Accuracy Latency](accuracy_vs_latency_test.png)

### Probability Distribution

![Probability Distribution](probability_distribution_test.png)

### Per-Task Accuracy

![Per Task](per_task_accuracy_test.png)

## 13. Conclusion

Baseline V1 provides a reproducible traditional routing
reference with very low router execution overhead, but
limited generalization and insufficient large-model recall.

The baseline is preserved unchanged for comparison
with the proposed contribution.
"""

(REP / "baseline_report.md").write_text(
    report,
    encoding="utf-8",
)

print("Created: baseline_report.md")

print("\n===== GENERATED REPORT FILES =====")

for file in sorted(REP.iterdir()):

    if file.is_file():
        print(f"{file.name}: {file.stat().st_size:,} bytes")

print("\n===== VISUALIZATION COMPLETED =====")
