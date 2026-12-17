#!/usr/bin/env bash
# Run a command inside the experiments image with the project mounted at /app
set -euo pipefail
cd "$HOME/llm-router"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$HOME/llm-router:/app" -w /app llm-router-exp "$@"
