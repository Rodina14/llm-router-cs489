import csv
import mimetypes

from pathlib import Path
from http.server import ThreadingHTTPServer

from website.gateway import Handler

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"

CHARTS = {
    "05_accuracy_latency_frontier.png":
        "Accuracy-Latency Frontier",

    "05_lambda_tradeoff.png":
        "Lambda Trade-off",

    "08_answer_accuracy.png":
        "Answer Accuracy",

    "08_total_latency.png":
        "Replay Total Latency",

    "08_large_model_usage.png":
        "Large Model Usage",

    "08_router_overhead.png":
        "Router Processing Overhead",

    "08_per_task_accuracy.png":
        "Per-Task Accuracy",

    "08_ablation_confidence_intervals.png":
        "Ablation Study"
}


class WebsiteHandler(Handler):

    def serve_file(self, path):

        if not path.is_file():
            self.send_json({"error": "Not found"}, 404)
            return

        body = path.read_bytes()

        content_type = (
            mimetypes.guess_type(str(path))[0]
            or "application/octet-stream"
        )

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()

        self.wfile.write(body)


    def do_GET(self):

        if self.path == "/":
            self.serve_file(STATIC / "index.html")
            return

        if self.path == "/static/style.css":
            self.serve_file(STATIC / "style.css")
            return

        if self.path == "/static/app.js":
            self.serve_file(STATIC / "app.js")
            return

        if self.path.startswith("/static/charts/"):

            filename = self.path.removeprefix(
                "/static/charts/"
            )

            if filename in CHARTS:
                self.serve_file(STATIC / "charts" / filename)
            else:
                self.send_json({"error": "Not found"}, 404)

            return

        if self.path == "/api/experiments":

            with open(ROOT / "data/comparison.csv") as f:
                comparison = list(csv.DictReader(f))

            self.send_json({
                "comparison": comparison,
                "charts": [
                    {
                        "title": title,
                        "url": "/static/charts/" + filename
                    }
                    for filename, title in CHARTS.items()
                ]
            })

            return

        super().do_GET()


if __name__ == "__main__":

    server = ThreadingHTTPServer(
        ("0.0.0.0", 8000),
        WebsiteHandler
    )

    print("LLM Router Website running on port 8000", flush=True)

    server.serve_forever()
