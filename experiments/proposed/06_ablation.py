import sys
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cost_aware_router import is_mc

DATA = ROOT / "dataset/prepared"
RESULTS = ROOT / "results/proposed/aws"

bundle = joblib.load(
    ROOT / "models/proposed/cost_aware_router.joblib"
)

router = bundle["router"]

test = pd.read_csv(DATA / "test.csv")

# Select math questions only
m_te = test[
    ~test.question.map(is_mc)
].reset_index(drop=True)

s_te = router.stats(test.question)

s_te = s_te[
    ~s_te.is_mc
].reset_index(drop=True)

assert len(m_te) == 100

cs = m_te.correctness_small.values
cl = m_te.correctness_large.values

ls = m_te.latency_seconds_small.values
ll = m_te.latency_seconds_large.values

rng = np.random.RandomState(0)

true_dt = np.maximum(ll - ls, 1e-3)

# Original ablation configurations
SCORES = {
    "Random ranking (noise floor)":
        rng.rand(len(m_te)),

    "Cheapest extra latency first (cost only)":
        -s_te.extra_latency.values,

    "Largest expected gain first (difficulty only)":
        s_te.exp_gain.values,

    "Gain per extra second (cost-aware, ours)":
        s_te.exp_gain.values /
        np.maximum(s_te.extra_latency.values, 1e-3),

    "Gain per second with TRUE latency (upper bound)":
        s_te.exp_gain.values / true_dt
}

FRACS = np.linspace(0.1, 0.9, 9)


def frontier_gain(idx, score):

    cs_ = cs[idx]
    cl_ = cl[idx]
    ls_ = ls[idx]
    ll_ = ll[idx]

    sc = score[idx]

    n = len(idx)
    order = np.argsort(-sc)

    gains = []

    for f in FRACS:

        k = int(round(f * n))

        selected = np.zeros(n, bool)
        selected[order[:k]] = True

        accuracy = np.where(
            selected, cl_, cs_
        ).mean() * 100

        latency = np.where(
            selected, ll_, ls_
        ).mean()

        fraction = (
            (latency - ls_.mean())
            / (ll_.mean() - ls_.mean())
        )

        random_accuracy = (
            cs_.mean()
            + (cl_.mean() - cs_.mean()) * fraction
        ) * 100

        gains.append(
            accuracy - random_accuracy
        )

    return float(np.mean(gains))


# Bootstrap uncertainty analysis
B = 1000

boot_rng = np.random.RandomState(1)

boots = [
    boot_rng.randint(0, len(m_te), len(m_te))
    for _ in range(B)
]

rows = []

for name, score in SCORES.items():

    point = frontier_gain(
        np.arange(len(m_te)),
        score
    )

    bootstrap_scores = np.array([
        frontier_gain(idx, score)
        for idx in boots
    ])

    rows.append({
        "Math ranking rule": name,
        "Gain over random mixing (pts)": point,
        "95% CI low": np.percentile(
            bootstrap_scores, 2.5
        ),
        "95% CI high": np.percentile(
            bootstrap_scores, 97.5
        )
    })

results = pd.DataFrame(rows)

results.to_csv(
    RESULTS / "06_math_ablation.csv",
    index=False
)

print("===== ABLATION STUDY =====")
print("Test math questions:", len(m_te))
print("Bootstrap iterations:", B)
print("Routing fractions:", FRACS)

print("\n", results.round(2).to_string(index=False))

print("\nAblation study completed successfully.")
