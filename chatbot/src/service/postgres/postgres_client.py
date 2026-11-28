import logging
import uuid
from contextlib import contextmanager
from typing import Any, Optional, Sequence

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from sqlalchemy import Connection, Engine, create_engine, event, text
from sqlalchemy.engine import Row

from chatbot.src.exception.postgres_exception import PostgresException

DEFAULT_POOL_SIZE = 5
DEFAULT_MAX_OVERFLOW = 5
_VECTOR_TYPE_MISSING = 'vector type not found'


def _register_pgvector(dbapi_connection: Any, _connection_record: Any) -> None:
    r"""Register the pgvector type, creating the extension when it is absent.

    ``register_vector`` looks up the ``vector`` type as soon as the connection
    opens, which is before schema SQL can run ``CREATE EXTENSION``.
    """
    try:
        register_vector(dbapi_connection)
    except psycopg.ProgrammingError as exc:
        if _VECTOR_TYPE_MISSING not in str(exc):
            raise
        previous_autocommit = dbapi_connection.autocommit
        dbapi_connection.autocommit = True
        try:
            with dbapi_connection.cursor() as cursor:
                cursor.execute('CREATE EXTENSION IF NOT EXISTS vector')
        finally:
            dbapi_connection.autocommit = previous_autocommit
        register_vector(dbapi_connection)


class PostgresClient:
    r"""SQLAlchemy-backed Postgres access with connection pooling.

    Registers pgvector types on each new DBAPI connection so ``vector`` columns
    bind and deserialize as Python sequences.

    Args:
        database_url (str): SQLAlchemy URL (for example ``postgresql+psycopg://...``).
    """

    @staticmethod
    def _normalize_row(row: Row) -> dict[str, Any]:
        r"""Convert a SQLAlchemy row into JSON-friendly Python values.

        Args:
            row (Row): Mapping of column names to driver values.

        Returns:
            dict[str, Any]: UUID values as strings and pgvector ``Vector`` values
            as ``list[float]``.
        """
        normalized_row: dict[str, Any] = {}
        for key, value in row._mapping.items():
            if isinstance(value, uuid.UUID):
                normalized_row[key] = str(value)
            elif isinstance(value, Vector):
                normalized_row[key] = value.to_list()
            else:
                normalized_row[key] = value

        return normalized_row

    def __init__(self, database_url: str):
        self._engine: Engine = create_engine(
            database_url,
            pool_size=DEFAULT_POOL_SIZE,
            max_overflow=DEFAULT_MAX_OVERFLOW,
            pool_pre_ping=True,
        )
        logging.info('PostgresClient: engine initialized')

        event.listens_for(self._engine, 'connect')(_register_pgvector)
        logging.info('PostgresClient: registered vector functionality')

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

    def executemany_and_fetch_all(
        self,
        query: str,
        params_list: Sequence[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        logging.info(
            'PostgresClient: executing query: %s and params_list: %s',
            query,
            params_list,
        )
        rows = []
        with self._engine.begin() as conn:
            for params in params_list:
                result = conn.execute(text(query), params)
                row = result.first()
                if row is not None:
                    rows.append(self._normalize_row(row))
                else:
                    raise PostgresException(
                        f'PostgresClient: No row returned for query: {query} '
                        f'and params: {params}',
                    )

        if len(rows) != len(params_list):
            raise PostgresException(
                'PostgresClient: Number of rows returned does not match '
                f'number of params: expected {len(params_list)}, got {len(rows)}',
            )
        return rows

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

    @contextmanager
    def transaction(self):
        with self._engine.begin() as conn:
            yield conn

    def execute_and_fetch_one_on(
        self,
        conn: Connection,
        query: str,
        params: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        result = conn.execute(text(query), params or {})
        row = result.first()
        if row is None:
            return None
        return self._normalize_row(row)

    def executemany_and_fetch_all_on(
        self,
        conn: Connection,
        query: str,
        params_list: Sequence[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        rows = []
        for params in params_list:
            result = conn.execute(text(query), params)
            row = result.first()
            if row is None:
                raise PostgresException(
                    f'PostgresClient: No row returned for query: {query} '
                    f'and params: {params}',
                )
            rows.append(self._normalize_row(row))

        if len(rows) != len(params_list):
            raise PostgresException(
                'PostgresClient: Number of rows returned does not match '
                f'number of params: expected {len(params_list)}, got {len(rows)}',
            )
        return rows
