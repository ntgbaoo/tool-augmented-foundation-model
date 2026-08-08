.PHONY: infra server worker scheduler flower

infra:
	docker compose up -d db redis pgadmin

server:
	uv run uvicorn server.src.main:create_app --factory --host 0.0.0.0 --port 8000 --reload

worker:
	uv run celery -A server.src.celery_app:celery worker --loglevel=info

scheduler:
	uv run celery -A server.src.celery_app:celery beat --loglevel=info

flower:
	uv run celery -A server.src.celery_app:celery flower --port=5555
