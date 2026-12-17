import sys
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cost_aware_router import is_mc

DATA = ROOT / "dataset/prepared"
MODELS = ROOT / "models/proposed"
RESULTS = ROOT / "results/proposed/aws"

router = joblib.load(
    MODELS / "proposed_router_unoptimized.joblib"
)

validation = pd.read_csv(
    DATA / "validation.csv",
    dtype={"sample_id": str},
    keep_default_na=False
)

assert len(validation) == 300

LATENCY_BUDGET_S = 1.0
LAMS = np.round(np.arange(0.0, 0.301, 0.01), 3)


def outcome(d, use_large):

    use_large = np.asarray(use_large, bool)

    acc = np.where(
        use_large,
        d.correctness_large,
        d.correctness_small
    ).mean() * 100

    lat = np.where(
        use_large,
        d.latency_seconds_large,
        d.latency_seconds_small
    ).mean()

    return acc, lat


def random_mix_acc(d, lat):

    fm = d["question"].map(is_mc).values

    n = len(d)
    c, m = d[fm], d[~fm]

    ls = m.latency_seconds_small.sum()
    ll = m.latency_seconds_large.sum()

    f = np.clip(
        ((lat * n - c.latency_seconds_large.sum()) - ls)
        / (ll - ls),
        0, 1
    )

    return (
        c.correctness_large.sum()
        + m.correctness_small.sum()
        + (
            m.correctness_large.sum()
            - m.correctness_small.sum()
        ) * f
    ) / n * 100


def sweep_lambda(r, d, lams):

    s = r.stats(d["question"])
    fm = d["question"].map(is_mc).values

    rows = []

    for lam in lams:

        ul = r.route(d["question"], lam, s)

        acc, lat = outcome(d, ul)

        rows.append({
            "lam": lam,
            "accuracy": acc,
            "latency": lat,
            "mc_to_large": ul[fm].mean() * 100,
            "math_to_large": ul[~fm].mean() * 100,
            "random_mix_acc": random_mix_acc(d, lat)
        })

    out = pd.DataFrame(rows)

    out["gain_vs_random"] = (
        out.accuracy - out.random_mix_acc
    )

    return out


val_sweep = sweep_lambda(
    router,
    validation,
    LAMS
)

val_sweep.to_csv(
    RESULTS / "03_validation_lambda_sweep.csv",
    index=False
)

print("===== VALIDATION LAMBDA SWEEP =====")

print(
    val_sweep[
        val_sweep.lam.isin(
            [0, .05, .08, .10, .12, .14, .16, .20, .30]
        )
    ].round(3).to_string(index=False)
)

eligible = val_sweep[
    val_sweep.latency <= LATENCY_BUDGET_S
]

if eligible.empty:
    raise ValueError(
        "No lambda meets the original latency budget."
    )

best = eligible.sort_values(
    ["accuracy", "latency"],
    ascending=[False, True]
).iloc[0]

CHOSEN_LAM = float(best.lam)

print("\n===== OPTIMAL OPERATING POINT =====")
print("Latency budget:", LATENCY_BUDGET_S)
print("Chosen lambda:", CHOSEN_LAM)
print("Validation accuracy:", best.accuracy)
print("Average latency:", best.latency)
print("MC to large (%):", best.mc_to_large)
print("Math to large (%):", best.math_to_large)

metadata = {
    "lambda": CHOSEN_LAM,
    "latency_budget_s": LATENCY_BUDGET_S,
    "validation_samples": len(validation),
    "lambda_candidates": len(LAMS),
    "eligible_candidates": len(eligible),
    "validation_accuracy_percent": float(best.accuracy),
    "validation_latency_seconds": float(best.latency),
    "mc_to_large_percent": float(best.mc_to_large),
    "math_to_large_percent": float(best.math_to_large),
    "test_dataset_used": False,
    "latency_source": "Recorded local inference latency"
}

(RESULTS / "03_lambda_optimization.json").write_text(
    json.dumps(metadata, indent=2)
)

bundle = {
    "router": router,
    "lambda": CHOSEN_LAM,
    "latency_budget_s": LATENCY_BUDGET_S
}

model_path = MODELS / "cost_aware_router.joblib"

joblib.dump(bundle, model_path)

restored = joblib.load(model_path)

np.testing.assert_array_equal(
    router.route(validation.question, CHOSEN_LAM),
    restored["router"].route(
        validation.question,
        restored["lambda"]
    )
)

print("\nOptimized router saved.")
print("Model reload verification: PASSED")
print("Lambda optimization completed.")
