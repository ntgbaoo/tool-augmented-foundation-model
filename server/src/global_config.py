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
