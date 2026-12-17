import json
import getpass
import tempfile
import subprocess

from pathlib import Path

password = getpass.getpass(
    "Choose website password (at least 16 characters): "
)

if len(password) < 16:
    raise ValueError("Password is too short.")

confirm = getpass.getpass("Confirm password: ")

if password != confirm:
    raise ValueError("Passwords do not match.")

config = json.loads(
    Path("deployment/website-template.yaml").read_text()
)

config["properties"]["configuration"]["secrets"] = [
    {
        "name": "website-password",
        "value": password
    }
]

with tempfile.TemporaryDirectory() as directory:

    path = Path(directory) / "website.yaml"

    path.touch(mode=0o600)

    path.write_text(
        json.dumps(config, indent=2)
    )

    subprocess.run([
        "az", "containerapp", "create",
        "--name", "llm-router-website",
        "--resource-group", "YOUR_RESOURCE_GROUP",
        "--yaml", str(path),
        "--output", "table"
    ], check=True)

print("Website deployed successfully.")
