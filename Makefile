.PHONY: infra server worker scheduler flower test artifacts

infra:
	docker compose up -d db redis pgadmin

server:
	uv run python -m server.src.main

worker:
	uv run celery -A server.src.celery_app:celery worker --loglevel=info --pool=solo

scheduler:
	uv run celery -A server.src.celery_app:celery beat --loglevel=info

flower:
	uv run celery -A server.src.celery_app:celery flower --port=5555

test:
	uv run pytest server/test -q

artifacts:
	uv run python scripts/generate_test_artifacts.py
