import json

from http.server import (
    BaseHTTPRequestHandler,
    ThreadingHTTPServer
)

from router.proposed_live import predict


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
                "router": "proposed"
            })

        else:
            self.send_json({
                "error": "Not found"
            }, 404)


    def do_POST(self):

        if self.path != "/predict":

            self.send_json({
                "error": "Not found"
            }, 404)

            return

        try:

            length = int(
                self.headers.get("Content-Length", 0)
            )

            data = json.loads(
                self.rfile.read(length)
            )

            question = data.get("question", "")

            if not isinstance(question, str) or not question.strip():

                self.send_json({
                    "error": "Question is required"
                }, 400)

                return

        except (ValueError, AttributeError):

            self.send_json({
                "error": "Invalid request"
            }, 400)

            return

        try:

            result = predict(question)

            self.send_json(result)

        except Exception as error:

            print("Inference error:", error)

            self.send_json({
                "error": "Inference failed"
            }, 500)


if __name__ == "__main__":

    server = ThreadingHTTPServer(
        ("0.0.0.0", 8000),
        Handler
    )

    print("Proposed Router API running on port 8000")

    server.serve_forever()
