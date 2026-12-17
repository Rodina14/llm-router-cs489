import sys
import time
import json
import joblib
import hashlib
import platform
import sklearn
import pandas as pd
import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cost_aware_router import CostAwareRouter, is_mc

DATA = ROOT / "dataset/prepared"
MODELS = ROOT / "models/proposed"
RESULTS = ROOT / "results/proposed/aws"

MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

# Load training data only
train = pd.read_csv(
    DATA / "train.csv",
    dtype={"sample_id": str},
    keep_default_na=False
)

assert len(train) == 900

mc = train.question.map(is_mc)

print("===== TRAINING DATA =====")
print("Total samples:", len(train))
print("Multiple choice:", mc.sum())
print("Math word problems:", (~mc).sum())

# Train the original proposed router
start = time.perf_counter()

router = CostAwareRouter().fit(train)

training_seconds = time.perf_counter() - start

print("\n===== MULTIPLE CHOICE STATISTICS =====")
print("Expected accuracy gain:", router.mc_["gain"])
print("Small model latency:", router.mc_["ts"])
print("Large model latency:", router.mc_["tl"])

print("\n===== MATH CONDITIONAL PROBABILITIES =====")
print("P(Large correct | Small wrong):", router.gain_if_sw_)
print("P(Large wrong | Small correct):", router.loss_if_sok_)

print("\n===== TRAINED COMPONENTS =====")
print("Logistic Regression:", router.sw_)
print("Small latency Ridge:", router.ts_)
print("Large latency Ridge:", router.tl_)

# Verify estimated statistics
stats = router.stats(train.question)

assert np.isfinite(
    stats[["exp_gain", "t_small", "t_large", "extra_latency"]]
).all().all()

print("\n===== ESTIMATED STATISTICS =====")
print(stats.describe().round(4).to_string())

# Save fitted router before lambda optimization
model_path = MODELS / "proposed_router_unoptimized.joblib"

joblib.dump(router, model_path)

# Verify saved model
restored = joblib.load(model_path)

pd.testing.assert_frame_equal(
    stats,
    restored.stats(train.question)
)

metadata = {
    "experiment": "Proposed Contribution",
    "algorithm": "Expected Utility Routing",
    "environment": "AWS EC2 t3.medium (Docker python:3.12-slim)",
    "python_version": platform.python_version(),
    "sklearn_version": sklearn.__version__,
    "training_samples": len(train),
    "multiple_choice_samples": int(mc.sum()),
    "math_samples": int((~mc).sum()),
    "training_seconds": training_seconds,
    "multiple_choice_statistics": router.mc_,
    "gain_if_small_wrong": float(router.gain_if_sw_),
    "loss_if_small_correct": float(router.loss_if_sok_),
    "logistic_regression_C": 1.0,
    "ridge_alpha": 3.0,
    "number_of_features": 10,
    "lambda_optimized": False,
    "validation_dataset_used": False,
    "test_dataset_used": False,
    "latency_source": "Recorded local inference latency",
    "model_size_bytes": model_path.stat().st_size,
    "train_sha256": hashlib.sha256(
        (DATA / "train.csv").read_bytes()
    ).hexdigest()
}

(RESULTS / "02_training_metadata.json").write_text(
    json.dumps(metadata, indent=2, default=str)
)

print("\n===== TRAINING COMPLETE =====")
print("Training time:", round(training_seconds, 4), "seconds")
print("Model size:", model_path.stat().st_size, "bytes")
print("Model reload check: PASSED")
print("Saved:", model_path)
