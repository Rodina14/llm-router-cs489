import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from router.live import predict


class RouterAPI(BaseHTTPRequestHandler):

    def respond(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.respond({"status": "ok"})
        else:
            self.respond({"error": "Not found"}, 404)

    def do_POST(self):
        if self.path != "/predict":
            self.respond({"error": "Not found"}, 404)
            return

        try:
            length = int(self.headers["Content-Length"])
            data = json.loads(self.rfile.read(length))
            question = data["question"].strip()

            if not question:
                self.respond({"error": "Empty question"}, 400)
                return

            self.respond(predict(question))

        except Exception as error:
            self.respond({"error": str(error)}, 500)


if __name__ == "__main__":
    print("Baseline Router API started on port 8000")
    HTTPServer(("0.0.0.0", 8000), RouterAPI).serve_forever()
