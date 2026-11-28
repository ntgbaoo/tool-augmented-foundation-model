from celery import Celery

from chatbot.src.global_config import GlobalConfig

config = GlobalConfig()

celery = Celery(
    'tool_augmented_foundation_model',
    broker=config.celery_broker_url,
    backend=config.celery_result_backend,
)

celery.conf.update(
    task_track_started=True,
    task_serializer='json',
    result_serializer='json',
    accept_content=['json'],
)

celery.autodiscover_tasks(['chatbot.src.tasks'])
