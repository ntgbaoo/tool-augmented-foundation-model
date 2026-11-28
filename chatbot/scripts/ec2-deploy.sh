#!/usr/bin/env bash
set -euo pipefail

DEPLOY_DIR="${DEPLOY_DIR:-$HOME/app}"
APP_IMAGE="${APP_IMAGE:?APP_IMAGE is required}"
DB_PASSWORD="${DB_PASSWORD:?DB_PASSWORD is required}"
GHCR_USER="${GHCR_USER:?GHCR_USER is required}"
GHCR_TOKEN="${GHCR_TOKEN:?GHCR_TOKEN is required}"
GOOGLE_API_KEY="${GOOGLE_API_KEY:?GOOGLE_API_KEY is required}"
LANGSMITH_API_KEY="${LANGSMITH_API_KEY:?LANGSMITH_API_KEY is required}"
LANGSMITH_TRACING="${LANGSMITH_TRACING:-true}"
LANGSMITH_ENDPOINT="${LANGSMITH_ENDPOINT:-https://api.smith.langchain.com}"
LANGSMITH_PROJECT="${LANGSMITH_PROJECT:-tool-augmented-foundation-model}"
LANGSMITH_AGENT_ENVIRONMENT="${LANGSMITH_AGENT_ENVIRONMENT:-production}"
CORS_ALLOWED_ORIGINS="${CORS_ALLOWED_ORIGINS:?CORS_ALLOWED_ORIGINS is required}"
AWS_REGION="${AWS_REGION:-us-east-1}"
S3_BUCKET_NAME="${S3_BUCKET_NAME:-}"
HEALTH_TIMEOUT_SECONDS="${HEALTH_TIMEOUT_SECONDS:-300}"

install_docker_compose_plugin() {
  if sudo docker compose version >/dev/null 2>&1; then
    return
  fi

  sudo mkdir -p /usr/local/lib/docker/cli-plugins
  sudo curl -SL "https://github.com/docker/compose/releases/download/v2.24.6/docker-compose-linux-$(uname -m)" \
    -o /usr/local/lib/docker/cli-plugins/docker-compose
  sudo chmod +x /usr/local/lib/docker/cli-plugins/docker-compose
}

install_docker() {
  if command -v docker >/dev/null 2>&1; then
    install_docker_compose_plugin
    return
  fi

  if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io curl
    install_docker_compose_plugin
  elif command -v dnf >/dev/null 2>&1; then
    # Amazon Linux 2023 ships curl-minimal; installing curl conflicts with it.
    sudo dnf install -y docker
    install_docker_compose_plugin
  elif command -v yum >/dev/null 2>&1; then
    sudo yum install -y docker
    install_docker_compose_plugin
  else
    echo "Unsupported OS: no apt-get, dnf, or yum found"
    exit 1
  fi

  sudo systemctl enable docker
  sudo systemctl start docker
}

install_docker

mkdir -p "${DEPLOY_DIR}/chatbot"
cd "${DEPLOY_DIR}"

cat > chatbot/.env <<EOF
APP_IMAGE=${APP_IMAGE}
HTTP_SERVER_PORT=8000
LOG_LEVEL=INFO
CORS_ALLOWED_ORIGINS=${CORS_ALLOWED_ORIGINS}
DB_HOST=chatbot-db
DB_PORT=5432
DB_USER=tool_augmented_foundation_model
DB_PASSWORD=${DB_PASSWORD}
DB_NAME=tool_augmented_foundation_model
CELERY_BROKER_URL=redis://chatbot-redis:6379/0
CELERY_RESULT_BACKEND=redis://chatbot-redis:6379/0
GOOGLE_API_KEY=${GOOGLE_API_KEY}
LANGSMITH_TRACING=${LANGSMITH_TRACING}
LANGSMITH_ENDPOINT=${LANGSMITH_ENDPOINT}
LANGSMITH_API_KEY=${LANGSMITH_API_KEY}
LANGSMITH_PROJECT=${LANGSMITH_PROJECT}
LANGSMITH_AGENT_ENVIRONMENT=${LANGSMITH_AGENT_ENVIRONMENT}
AWS_REGION=${AWS_REGION}
S3_BUCKET_NAME=${S3_BUCKET_NAME}
PUBLISHED_MEDIA_S3_PREFIX=prod/published_media
EOF
chmod 600 chatbot/.env

echo "${GHCR_TOKEN}" | sudo docker login ghcr.io -u "${GHCR_USER}" --password-stdin
sudo docker compose --env-file chatbot/.env -f chatbot/docker-compose.prod.yml pull

# The previous deploy used ~/app/docker-compose.prod.yml and still holds port 8000.
if [ -f "${DEPLOY_DIR}/docker-compose.prod.yml" ]; then
  sudo docker compose -p app -f "${DEPLOY_DIR}/docker-compose.prod.yml" down --remove-orphans || true
fi
sudo docker ps -q --filter publish=8000 | xargs -r sudo docker rm -f

if ! sudo docker compose --env-file chatbot/.env -f chatbot/docker-compose.prod.yml up -d --remove-orphans; then
  echo "docker compose up failed; printing chatbot-api and chatbot-db logs"
  sudo docker compose --env-file chatbot/.env -f chatbot/docker-compose.prod.yml logs --tail=200 chatbot-api chatbot-db
  exit 1
fi

deadline=$((SECONDS + HEALTH_TIMEOUT_SECONDS))
until curl -fsS "http://localhost:8000/health"; do
  if [ "${SECONDS}" -ge "${deadline}" ]; then
    echo "Server did not become healthy within ${HEALTH_TIMEOUT_SECONDS}s"
    sudo docker compose --env-file chatbot/.env -f chatbot/docker-compose.prod.yml ps
    sudo docker compose --env-file chatbot/.env -f chatbot/docker-compose.prod.yml logs --tail=200 chatbot-api chatbot-db
    exit 1
  fi
  sleep 5
done

sudo docker image prune -f
