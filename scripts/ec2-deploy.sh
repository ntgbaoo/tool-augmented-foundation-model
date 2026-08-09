#!/usr/bin/env bash
set -euo pipefail

DEPLOY_DIR="${DEPLOY_DIR:-$HOME/app}"
APP_IMAGE="${APP_IMAGE:?APP_IMAGE is required}"
DB_PASSWORD="${DB_PASSWORD:?DB_PASSWORD is required}"
GHCR_USER="${GHCR_USER:?GHCR_USER is required}"
GHCR_TOKEN="${GHCR_TOKEN:?GHCR_TOKEN is required}"

if ! command -v docker >/dev/null 2>&1; then
  sudo apt-get update
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io docker-compose-plugin curl
  sudo systemctl enable docker
  sudo systemctl start docker
fi

mkdir -p "${DEPLOY_DIR}"
cd "${DEPLOY_DIR}"

cat > .env <<EOF
APP_IMAGE=${APP_IMAGE}
HTTP_SERVER_PORT=8000
DB_USER=tool_augmented_foundation_model
DB_PASSWORD=${DB_PASSWORD}
DB_NAME=tool_augmented_foundation_model
CELERY_BROKER_URL=redis://redis:6379/0
CELERY_RESULT_BACKEND=redis://redis:6379/0
EOF

echo "${GHCR_TOKEN}" | sudo docker login ghcr.io -u "${GHCR_USER}" --password-stdin
sudo docker compose -f docker-compose.prod.yml pull
sudo docker compose -f docker-compose.prod.yml up -d

sleep 10
curl -f "http://localhost:8000/health"
