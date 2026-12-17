import os
import hmac
import base64
import threading
from urllib.parse import urlsplit

from http.server import ThreadingHTTPServer

from website.server import WebsiteHandler

INFERENCE_LOCK = threading.BoundedSemaphore(1)


class SecureHandler(WebsiteHandler):

    def authenticated(self):

        password = os.environ.get("WEBSITE_PASSWORD")

        if not password:
            return False

        expected = base64.b64encode(
            f"admin:{password}".encode()
        ).decode()

        provided = self.headers.get(
            "Authorization", ""
        )

        return hmac.compare_digest(
            provided.encode(),
            f"Basic {expected}".encode()
        )


    def require_auth(self):

        if self.authenticated():
            return True

        self.send_response(401)

        self.send_header(
            "WWW-Authenticate",
            'Basic realm="LLM Router Dashboard"'
        )

        self.send_header("Content-Length", "0")
        self.end_headers()

        return False


    def end_headers(self):

        self.send_header(
            "X-Content-Type-Options", "nosniff"
        )

        self.send_header(
            "X-Frame-Options", "DENY"
        )

        self.send_header(
            "Cache-Control", "no-store"
        )

        super().end_headers()


    def do_GET(self):
        self.path = urlsplit(self.path).path

        if self.path == "/health":
            super().do_GET()
            return

        if self.require_auth():
            super().do_GET()


    def do_POST(self):

        if not self.require_auth():
            return

        if self.headers.get("X-Router-Request") != "1":

            self.send_json({
                "error": "Invalid request header"
            }, 403)

            return

        if self.headers.get_content_type() != "application/json":

            self.send_json({
                "error": "JSON required"
            }, 415)

            return

        if not INFERENCE_LOCK.acquire(blocking=False):

            self.send_json({
                "error": "Router busy. Try again shortly."
            }, 429)

            return

        try:
            super().do_POST()

        finally:
            INFERENCE_LOCK.release()


if __name__ == "__main__":

    if not os.environ.get("WEBSITE_PASSWORD"):
        raise RuntimeError("Website password is missing")

    server = ThreadingHTTPServer(
        ("0.0.0.0", 8000),
        SecureHandler
    )

    print("Secure LLM Router Website running on port 8000",
          flush=True)

    server.serve_forever()
