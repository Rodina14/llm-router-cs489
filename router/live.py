import time
import json

from router.baseline import route
from router.inference import generate


def predict(question):

    start = time.perf_counter()

    decision = route(question)

    response = generate(
        question,
        decision["selected_model"]
    )

    total_latency = time.perf_counter() - start

    return {
        "question": question,
        **decision,
        **response,
        "total_latency_seconds": total_latency
    }


if __name__ == "__main__":

    print("AWS Baseline Router")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nQuestion: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:
            result = predict(question)
            print(json.dumps(result, indent=2))

        except Exception as error:
            print("Error:", error)
