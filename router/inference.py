import json
import time
import urllib.request

ENDPOINTS = {
    "small-llm": "http://small-llm-std:8080/v1/chat/completions",
    "large-llm": "http://large-llm-std:8080/v1/chat/completions"
}


def generate(question, model, max_tokens=128):

    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": question}
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False
    }

    request = urllib.request.Request(
        ENDPOINTS[model],
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}
    )

    start = time.perf_counter()

    with urllib.request.urlopen(
        request, timeout=180
    ) as response:
        result = json.load(response)

    latency = time.perf_counter() - start

    return {
        "answer": result["choices"][0]["message"]["content"],
        "finish_reason": result["choices"][0]["finish_reason"],
        "inference_latency_seconds": latency,
        "usage": result.get("usage", {}),
        "timings": result.get("timings", {})
    }
