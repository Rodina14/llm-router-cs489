import json
import urllib.request

from http.server import (
    BaseHTTPRequestHandler,
    ThreadingHTTPServer
)

ROUTERS = {
    "baseline": "http://baseline-router:8000/predict",
    "proposed": "http://proposed-router:8000/predict"
}


def predict(question, router):

    if router not in ROUTERS:
        raise ValueError("Invalid router")

    payload = json.dumps({
        "question": question
    }).encode("utf-8")

    request = urllib.request.Request(
        ROUTERS[router],
        data=payload,
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    with urllib.request.urlopen(
        request, timeout=210
    ) as response:

        result = json.load(response)

    return {
        "router": router,
        **result
    }


class Handler(BaseHTTPRequestHandler):

    def send_json(self, data, status=200):

        body = json.dumps(data).encode("utf-8")

        self.send_response(status)
        self.send_header(
            "Content-Type", "application/json"
        )
        self.send_header(
            "Content-Length", str(len(body))
        )
        self.end_headers()

        self.wfile.write(body)


    def do_GET(self):

        if self.path == "/health":

            self.send_json({
                "status": "ok",
                "service": "llm-router-gateway"
            })

        else:

            self.send_json({
                "error": "Not found"
            }, 404)


    def do_POST(self):

        if self.path != "/api/predict":

            self.send_json({
                "error": "Not found"
            }, 404)

            return

        try:

            length = int(
                self.headers.get("Content-Length", 0)
            )

            if not 0 < length <= 32768:
                raise ValueError("Invalid request size")

            data = json.loads(
                self.rfile.read(length)
            )

            question = data.get("question", "")
            router = data.get("router", "")

            if not isinstance(question, str) or not question.strip():
                raise ValueError("Question is required")

            if router not in ROUTERS:
                raise ValueError("Invalid router")

        except (ValueError, AttributeError, TypeError) as error:

            self.send_json({
                "error": str(error)
            }, 400)

            return

        try:

            result = predict(question, router)

            self.send_json(result)

        except Exception as error:

            print("Gateway error:", error, flush=True)

            self.send_json({
                "error": "Router service unavailable"
            }, 502)


if __name__ == "__main__":

    server = ThreadingHTTPServer(
        ("0.0.0.0", 8000),
        Handler
    )

    print("Website Gateway running on port 8000")

    server.serve_forever()
