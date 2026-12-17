import os
import sys
import time
import json
import subprocess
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
    "cost_aware_router.py",
    "router/proposed_requirements.txt",
    "router/proposed.py",
    "router/proposed_live.py",
    "router/proposed_api.py",
    "router/inference.py",
    "models/proposed/cost_aware_router.joblib"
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
            "X-IDENTITY-HEADER": os.environ["IDENTITY_HEADER"]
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

        print("Download attempt failed:", error, flush=True)

        if attempt == 5:
            raise

        time.sleep(10)


subprocess.check_call([
    sys.executable,
    "-m", "pip", "install",
    "--no-cache-dir",
    "-r",
    str(ROOT / "router/proposed_requirements.txt")
])

os.chdir(ROOT)

print("Starting Proposed Router API", flush=True)

os.execv(sys.executable, [
    sys.executable,
    "-u",
    "-m",
    "router.proposed_api"
])
