.PHONY: infra server worker scheduler flower test artifacts client sync

UV = uv run --project server

sync:
	uv sync --directory server --frozen
	npm install --prefix client

infra:
	docker compose up -d db redis pgadmin

server:
	$(UV) python -m server.src.main

client:
	npm run dev --prefix client

worker:
	$(UV) celery -A server.src.celery_app:celery worker --loglevel=info --pool=solo

scheduler:
	$(UV) celery -A server.src.celery_app:celery beat --loglevel=info

flower:
	$(UV) celery -A server.src.celery_app:celery flower --port=5555

test:
	$(UV) pytest server/test -q

artifacts:
	$(UV) python scripts/generate_test_artifacts.py
