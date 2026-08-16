import logging
import uuid
from typing import Any, Optional, Sequence

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import Row

DEFAULT_POOL_SIZE = 5
DEFAULT_MAX_OVERFLOW = 5


class PostgresClient:
    @staticmethod
    def _normalize_row(row: Row) -> dict[str, Any]:
        return {
            key: str(value) if isinstance(value, uuid.UUID) else value
            for key, value in row._mapping.items()
        }

    def __init__(self, database_url: str):
        self._engine: Engine = create_engine(
            database_url,
            pool_size=DEFAULT_POOL_SIZE,
            max_overflow=DEFAULT_MAX_OVERFLOW,
            pool_pre_ping=True,
        )
        logging.info('PostgresClient: engine initialized')

    def execute(
        self,
        query: str,
        params: Optional[dict[str, Any]] = None,
    ) -> int:
        logging.info(
            'PostgresClient: executing query: %s and params: %s',
            query,
            params,
        )
        with self._engine.begin() as conn:
            result = conn.execute(text(query), params or {})
            return result.rowcount

    def executemany(
        self,
        query: str,
        params_list: Sequence[dict[str, Any]],
    ) -> None:
        logging.info(
            'PostgresClient: executing query: %s and params_list: %s',
            query,
            params_list,
        )
        with self._engine.begin() as conn:
            conn.execute(text(query), params_list)

    def execute_and_fetch_one(
        self,
        query: str,
        params: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        logging.info(
            'PostgresClient: executing query: %s and params: %s',
            query,
            params,
        )
        with self._engine.begin() as conn:
            result = conn.execute(text(query), params or {})
            row = result.first()
            if row is None:
                return None
            return self._normalize_row(row)

    def execute_and_fetch_all(
        self,
        query: str,
        params: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        logging.info(
            'PostgresClient: executing query: %s and params: %s',
            query,
            params,
        )
        with self._engine.begin() as conn:
            result = conn.execute(text(query), params or {})
            return [self._normalize_row(row) for row in result.fetchall()]

    def dispose(self) -> None:
        self._engine.dispose()
        logging.info('PostgresClient: engine disposed')
