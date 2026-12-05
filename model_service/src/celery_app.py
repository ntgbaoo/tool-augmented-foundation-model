from celery import Celery
from celery.signals import worker_ready

from model_service.src.global_config import GlobalConfig

config = GlobalConfig()

celery = Celery(
    'model_service',
    broker=config.celery_broker_url,
    backend=config.celery_result_backend,
)

celery.conf.update(
    task_track_started=True,
    task_serializer='json',
    result_serializer='json',
    accept_content=['json'],
)

celery.autodiscover_tasks(['model_service.src.tasks'])


@worker_ready.connect
def ensure_schema_on_worker_ready(**_kwargs: object) -> None:
    from model_service.src.db.schema_migration import ensure_schema

    ensure_schema()
