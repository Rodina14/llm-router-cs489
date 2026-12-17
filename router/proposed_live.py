import time
import json

from router.proposed import route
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

    print("AWS Proposed Cost-Aware Router")

    while True:

        question = input("\nEnter question: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:
            print(json.dumps(
                predict(question),
                indent=2
            ))

        except Exception as error:
            print("Error:", error)
