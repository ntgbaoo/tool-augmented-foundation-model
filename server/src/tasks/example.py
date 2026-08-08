from server.src.celery_app import celery


@celery.task(name='server.src.tasks.example.ping')
def ping() -> str:
    return 'pong'
