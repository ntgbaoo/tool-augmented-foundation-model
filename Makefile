.PHONY: chatbot-infra model-service-infra chatbot-api model-service model-service-worker model-service-integration chatbot chatbot-worker chatbot-scheduler chatbot-flower test artifacts frontend sync

UV = uv run --project chatbot

sync:
	uv sync --directory chatbot --frozen
	npm install --prefix frontend

chatbot-infra:
	docker compose --env-file chatbot/.env -f chatbot/docker-compose.yml up -d chatbot-db chatbot-redis
	docker compose --env-file chatbot/.env -f docker-compose.yml up -d pgadmin

model-service-infra:
	docker compose --env-file model_service/.env -f model_service/docker-compose.yml up -d model-service-db model-service-redis

chatbot-api:
	$(UV) python -m chatbot.src.main

model-service:
	uv run --project model_service python -m model_service.src.main

model-service-worker:
	uv run --project model_service celery -A model_service.src.celery_app:celery worker --loglevel=info --pool=solo

model-service-integration:
	uv run --project model_service python -m pytest model_service/integration_test -q

chatbot:
	bash chatbot/scripts/dev-chatbot.sh

frontend:
	npm run dev --prefix frontend

chatbot-worker:
	$(UV) celery -A chatbot.src.celery_app:celery worker --loglevel=info --pool=solo

chatbot-scheduler:
	$(UV) celery -A chatbot.src.celery_app:celery beat --loglevel=info --schedule chatbot/.build/celerybeat-schedule

chatbot-flower:
	$(UV) celery -A chatbot.src.celery_app:celery flower --port=5555

test:
	$(UV) pytest chatbot/test -q

artifacts:
	$(UV) python chatbot/scripts/generate_test_artifacts.py
