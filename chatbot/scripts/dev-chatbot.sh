#!/usr/bin/env bash
# Start the API and the Celery worker in this terminal. Ctrl+C stops both.
set -u

root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"

pids=()

kill_tree() {
  local pid="$1"
  local child
  for child in $(pgrep -P "$pid" 2>/dev/null || true); do
    kill_tree "$child"
  done
  kill "$pid" 2>/dev/null || true
}

stop() {
  local pid
  for pid in "${pids[@]}"; do
    kill_tree "$pid"
  done
  wait
  exit 0
}

trap stop INT TERM

uv run --project chatbot python -m chatbot.src.main &
pids+=($!)
uv run --project chatbot celery -A chatbot.src.celery_app:celery worker --loglevel=info --pool=solo &
pids+=($!)

echo "API and worker started. Ctrl+C stops both."

while true; do
  for pid in "${pids[@]}"; do
    if ! kill -0 "$pid" 2>/dev/null; then
      stop
    fi
  done
  sleep 1
done
