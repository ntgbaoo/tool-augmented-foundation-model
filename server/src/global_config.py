import logging
import os

from dotenv import load_dotenv


class GlobalConfig:
    instance = None

    def __new__(cls):
        if cls.instance is None:
            cls.instance = super(GlobalConfig, cls).__new__(cls)

        return cls.instance

    def __init__(self):
        load_dotenv(override=True)
        logging.info('Loaded environment variables from .env file')
        # App
        self.worker_per_core = int(os.getenv('WORKER_PER_CORE', '1'))
        self.http_server_port = int(os.getenv('HTTP_SERVER_PORT', '8000'))

        # Celery
        self.celery_broker_url = os.getenv(
            'CELERY_BROKER_URL',
            'redis://localhost:6379/0',
        )
        self.celery_result_backend = os.getenv(
            'CELERY_RESULT_BACKEND',
            'redis://localhost:6379/0',
        )
