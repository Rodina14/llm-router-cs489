#!/usr/bin/env bash
# Usage: deployment/aws/scripts/make_checkpoint.sh 01
set -euo pipefail
N="${1:?usage: make_checkpoint.sh NN}"
cd "$HOME/llm-router"
OUT="$HOME/checkpoints"
mkdir -p "$OUT"
ZIP="$OUT/LLM_Router_AWS_CP${N}.zip"
rm -f "$ZIP" "$ZIP.sha256"
sed -i "s|^- Latest checkpoint:.*|- Latest checkpoint: CP${N} ($(date -u +%Y-%m-%dT%H:%MZ))|" PROJECT_STATE.md
zip -qr "$ZIP" . \
  -x '.venv/*' '*/.venv/*' '*/__pycache__/*' '__pycache__/*' '*.pyc' \
     '*.gguf' 'models/qwen/*' '.env' '*/.env' '*.pem' '*.ppk' '*.key' \
     'LLM_Router_AWS_CP*.zip' 'tmp/*' '*.tmp' '.git/*'
sha256sum "$ZIP" | tee "$ZIP.sha256"
ls -lh "$ZIP"
aws s3 cp "$ZIP" "s3://llm-router-aws-14/checkpoints/" --only-show-errors && echo "S3 copy OK" || echo "S3 copy FAILED (local copy still valid)"
