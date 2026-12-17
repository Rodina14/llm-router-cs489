import time
import joblib
from pathlib import Path

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models/baseline/baseline_router.joblib"
)

artifact = joblib.load(MODEL_PATH)

pipeline = artifact["pipeline"]
threshold = artifact["threshold"]

large_class_index = list(pipeline.classes_).index(1)


def route(question):
    start = time.perf_counter()

    probability = float(
        pipeline.predict_proba([question])[0][large_class_index]
    )

    selected_model = (
        "large-llm" if probability >= threshold
        else "small-llm"
    )

    latency_ms = (time.perf_counter() - start) * 1000

    return {
        "selected_model": selected_model,
        "large_model_probability": probability,
        "threshold": threshold,
        "router_latency_ms": latency_ms
    }
