import logging

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine


class PostgresClient:
    """Runs SQL against the model-service database."""

    def __init__(self, database_url: str):
        self._engine: Engine = create_engine(
            database_url,
            pool_pre_ping=True,
        )
        logging.info('PostgresClient: engine initialized')

    def execute(self, query: str) -> None:
        logging.info('PostgresClient: executing query')
        with self._engine.begin() as connection:
            connection.execute(text(query))

    def close(self) -> None:
        self._engine.dispose()
