#!/usr/bin/env bash
# Fresh Amazon Linux 2023 t3.medium. Project must be in ~/llm-router.
# Usage: WEBSITE_PASSWORD='...' bash deployment/aws/scripts/setup.sh
set -euo pipefail
: "${WEBSITE_PASSWORD:?set WEBSITE_PASSWORD first}"
cd "$HOME/llm-router"
sudo dnf install -y docker zip unzip
sudo systemctl enable --now docker
sudo mkdir -p /usr/local/lib/docker/cli-plugins
sudo curl -fsSL -o /usr/local/lib/docker/cli-plugins/docker-compose \
  https://github.com/docker/compose/releases/download/v5.8.1/docker-compose-linux-x86_64
sudo chmod +x /usr/local/lib/docker/cli-plugins/docker-compose
if [ ! -f /swapfile ]; then
  sudo dd if=/dev/zero of=/swapfile bs=1M count=4096
  sudo chmod 600 /swapfile; sudo mkswap /swapfile; sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi
mkdir -p models/qwen
get() { [ -f "models/qwen/$2" ] || { curl -fL -o "models/qwen/$2.part" "https://huggingface.co/Qwen/$1/resolve/main/$2" && mv "models/qwen/$2.part" "models/qwen/$2"; }; }
get Qwen2.5-0.5B-Instruct-GGUF qwen2.5-0.5b-instruct-q4_k_m.gguf
get Qwen2.5-3B-Instruct-GGUF qwen2.5-3b-instruct-q4_k_m.gguf
sudo docker build -f deployment/aws/Dockerfile.baseline-router -t llm-router-baseline:aws .
sudo docker build -f deployment/aws/Dockerfile.proposed-router -t llm-router-proposed:aws .
sudo docker build -f deployment/aws/Dockerfile.website -t llm-router-website:aws .
sudo docker build -f deployment/aws/Dockerfile.experiments -t llm-router-exp .
sudo WEBSITE_PASSWORD="$WEBSITE_PASSWORD" docker compose -f deployment/aws/docker-compose.yml up -d --no-build
sudo usermod -aG docker "$USER"
echo "Done. Log out and in again before running other docker commands."
