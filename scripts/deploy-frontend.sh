#!/usr/bin/env bash
# Build the client and publish it to s3://WEB_BUCKET/WEB_PREFIX/.
set -euo pipefail

API_BASE_URL="${API_BASE_URL:?API_BASE_URL is required, e.g. http://<ec2-ip>:8000}"
WEB_BUCKET="${WEB_BUCKET:?WEB_BUCKET is required}"
WEB_PREFIX="${WEB_PREFIX:-chat}"
AWS_REGION="${AWS_REGION:-us-east-1}"

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DIST_DIR="${ROOT_DIR}/frontend/dist"
TARGET="s3://${WEB_BUCKET}/${WEB_PREFIX}"

cd "${ROOT_DIR}/frontend"
npm ci
VITE_API_BASE_URL="${API_BASE_URL}" VITE_BASE_PATH="/${WEB_PREFIX}/" npm run build

# Hashed assets can be cached forever; index.html must always be revalidated
# so a new deploy picks up the new asset hashes.
aws s3 sync "${DIST_DIR}" "${TARGET}" \
  --delete \
  --exclude index.html \
  --cache-control 'public,max-age=31536000,immutable'
aws s3 cp "${DIST_DIR}/index.html" "${TARGET}/index.html" \
  --cache-control 'no-cache' \
  --content-type 'text/html'

echo "Client URL: http://${WEB_BUCKET}.s3-website-${AWS_REGION}.amazonaws.com/${WEB_PREFIX}/"
