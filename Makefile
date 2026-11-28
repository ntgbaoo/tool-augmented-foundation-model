.PHONY: infra chatbot-api chatbot chatbot-worker chatbot-scheduler chatbot-flower test artifacts frontend sync

UV = uv run --project chatbot

sync:
	uv sync --directory chatbot --frozen
	npm install --prefix frontend

infra:
	docker compose --env-file .env -f chatbot/docker-compose.yml up -d chatbot-db chatbot-redis
	docker compose --env-file .env -f docker-compose.yml up -d pgadmin

chatbot-api:
	$(UV) python -m chatbot.src.main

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
