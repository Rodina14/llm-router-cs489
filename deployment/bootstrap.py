import os
import sys
import json
import time
import subprocess
import urllib.request
import urllib.parse
from pathlib import Path

os.makedirs("/app", exist_ok=True)
os.chdir("/app")

params = urllib.parse.urlencode({
    "resource": "https://storage.azure.com/",
    "api-version": "2019-08-01",
    "client_id": os.environ["AZURE_CLIENT_ID"]
})

request = urllib.request.Request(
    os.environ["IDENTITY_ENDPOINT"] + "?" + params,
    headers={
        "X-IDENTITY-HEADER": os.environ["IDENTITY_HEADER"]
    }
)

with urllib.request.urlopen(request, timeout=30) as response:
    token = json.load(response)["access_token"]

base_url = (
    "https://YOUR_STORAGE_ACCOUNT.blob.core.windows.net/"
    "project-workspace/"
)

files = [
    "router/requirements.txt",
    "router/baseline.py",
    "router/inference.py",
    "router/live.py",
    "router/api.py",
    "models/baseline/baseline_router.joblib"
]

for file in files:
    path = Path(file)
    path.parent.mkdir(parents=True, exist_ok=True)

    request = urllib.request.Request(
        base_url + file,
        headers={
            "Authorization": "Bearer " + token,
            "x-ms-version": "2023-11-03"
        }
    )

    for attempt in range(6):
        try:
            with urllib.request.urlopen(
                request, timeout=30
            ) as response:
                path.write_bytes(response.read())
            break
        except Exception:
            if attempt == 5:
                raise
            time.sleep(5)

    print("Downloaded:", file, flush=True)

subprocess.check_call([
    sys.executable, "-m", "pip", "install",
    "--no-cache-dir",
    "-r", "router/requirements.txt"
])

os.execv(sys.executable, [
    sys.executable, "-u", "-m", "router.api"
])
