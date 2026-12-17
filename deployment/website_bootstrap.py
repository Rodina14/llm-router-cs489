import os
import sys
import time
import json
import urllib.request
import urllib.parse

from pathlib import Path

ROOT = Path("/app")
ROOT.mkdir(parents=True, exist_ok=True)

BASE_URL = (
    "https://YOUR_STORAGE_ACCOUNT.blob.core.windows.net/"
    "project-workspace/"
)

FILES = [
    "website/gateway.py",
    "website/server.py",
    "website/secure_server.py",
    "website/data/comparison.csv",
    "website/static/index.html",
    "website/static/style.css",
    "website/static/app.js"
]

CHARTS = [
    "05_accuracy_latency_frontier.png",
    "05_lambda_tradeoff.png",
    "08_answer_accuracy.png",
    "08_total_latency.png",
    "08_large_model_usage.png",
    "08_router_overhead.png",
    "08_per_task_accuracy.png",
    "08_ablation_confidence_intervals.png"
]

FILES += [
    "website/static/charts/" + name
    for name in CHARTS
]


def get_token():

    params = urllib.parse.urlencode({
        "api-version": "2019-08-01",
        "resource": "https://storage.azure.com/",
        "client_id": os.environ["AZURE_CLIENT_ID"]
    })

    request = urllib.request.Request(
        os.environ["IDENTITY_ENDPOINT"] + "?" + params,
        headers={
            "X-IDENTITY-HEADER":
                os.environ["IDENTITY_HEADER"]
        }
    )

    with urllib.request.urlopen(
        request, timeout=30
    ) as response:

        return json.load(response)["access_token"]


def download_files():

    token = get_token()

    for file in FILES:

        destination = ROOT / file

        destination.parent.mkdir(
            parents=True, exist_ok=True
        )

        request = urllib.request.Request(
            BASE_URL + urllib.parse.quote(file),
            headers={
                "Authorization": "Bearer " + token,
                "x-ms-version": "2023-11-03"
            }
        )

        with urllib.request.urlopen(
            request, timeout=60
        ) as response:

            destination.write_bytes(response.read())

        print("Downloaded:", file, flush=True)


for attempt in range(6):

    try:
        download_files()
        break

    except Exception as error:

        print("Download failed:", error, flush=True)

        if attempt == 5:
            raise

        time.sleep(10)


os.chdir(ROOT)

print("Starting secure website", flush=True)

os.execv(sys.executable, [
    sys.executable,
    "-u",
    "-m",
    "website.secure_server"
])
