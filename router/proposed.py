import time
import joblib

from pathlib import Path

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models/proposed/cost_aware_router.joblib"
)

artifact = joblib.load(MODEL_PATH)

router = artifact["router"]
lam = artifact["lambda"]


def route(question):

    start = time.perf_counter()

    explanation = router.explain(question, lam)

    selected_model = (
        "large-llm"
        if explanation["route_to"] == "large"
        else "small-llm"
    )

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    return {
        "selected_model": selected_model,
        "lambda": lam,
        **explanation,
        "router_latency_ms": latency_ms
    }
