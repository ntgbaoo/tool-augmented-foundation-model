import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Optional, Sequence

from sqlalchemy import Connection, Row, create_engine, text
from sqlalchemy.engine import Engine

from model_service.src.exception.postgres_exception import PostgresException

DEFAULT_POOL_SIZE = 5
DEFAULT_MAX_OVERFLOW = 5


class PostgresClient:
    r"""SQLAlchemy-backed Postgres access with connection pooling.

    Args:
        database_url (str): SQLAlchemy URL (for example ``postgresql+psycopg://...``).
    """

    @staticmethod
    def _normalize_row(row: Row) -> dict[str, Any]:
        r"""Convert a SQLAlchemy row into JSON-friendly Python values.

        Args:
            row (Row): Mapping of column names to driver values.

        Returns:
            dict[str, Any]: UUID values as strings.
        """
        normalized_row: dict[str, Any] = {}
        for key, value in row._mapping.items():
            if isinstance(value, uuid.UUID):
                normalized_row[key] = str(value)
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

    def execute(
        self,
        query: str,
        params: Optional[dict[str, Any]] = None,
        conn: Optional[Connection] = None,
    ) -> None:
        """Run one statement and discard the result."""
        logging.info(
            'PostgresClient: executing query: %s and params: %s',
            query,
            params,
        )

        def _execute(conn: Connection) -> None:
            conn.execute(text(query), params or {})
            return

        if conn is not None:
            return _execute(conn)
        else:
            with self._engine.begin() as conn:
                return _execute(conn)

    @contextmanager
    def transaction(self) -> Iterator[Connection]:
        """Yield a connection and commit it when the block finishes."""
        with self._engine.begin() as conn:
            yield conn

    def executemany(
        self,
        query: str,
        params_list: Sequence[dict[str, Any]],
        conn: Optional[Connection] = None,
    ) -> None:
        """Run one statement for each parameter mapping."""
        logging.info(
            'PostgresClient: executing query: %s and params_list: %s',
            query,
            params_list,
        )

        def _execute(conn: Connection) -> None:
            conn.execute(text(query), params_list)

        if conn is not None:
            _execute(conn)
        else:
            with self._engine.begin() as conn:
                _execute(conn)

    def executemany_and_fetch_all(
        self,
        query: str,
        params_list: Sequence[dict[str, Any]],
        conn: Optional[Connection] = None,
    ) -> list[dict[str, Any]]:
        """Run one statement per parameter mapping and return the first row of each."""
        logging.info(
            'PostgresClient: executing query: %s and params_list: %s',
            query,
            params_list,
        )

        def _execute(conn: Connection) -> list[dict[str, Any]]:
            rows = []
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

            return rows

        rows = []
        if conn is not None:
            rows = _execute(conn)
        else:
            with self._engine.begin() as conn:
                rows = _execute(conn)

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
        conn: Optional[Connection] = None,
    ) -> Optional[dict[str, Any]]:
        """Run one statement and return the first row, or ``None``."""
        logging.info(
            'PostgresClient: executing query: %s and params: %s',
            query,
            params,
        )

        def _execute(conn: Connection) -> Optional[dict[str, Any]]:
            result = conn.execute(text(query), params or {})
            row = result.first()
            if row is None:
                return None
            return self._normalize_row(row)

        if conn is not None:
            return _execute(conn)
        else:
            with self._engine.begin() as conn:
                return _execute(conn)

    def execute_and_fetch_all(
        self,
        query: str,
        params: Optional[dict[str, Any]] = None,
        conn: Optional[Connection] = None,
    ) -> list[dict[str, Any]]:
        """Run one statement and return every row."""
        logging.info(
            'PostgresClient: executing query: %s and params: %s',
            query,
            params,
        )

        def _execute(conn: Connection) -> list[dict[str, Any]]:
            result = conn.execute(text(query), params or {})
            return [self._normalize_row(row) for row in result.fetchall()]

        if conn is not None:
            return _execute(conn)
        else:
            with self._engine.begin() as conn:
                return _execute(conn)

    def dispose(self) -> None:
        """Close the connection pool."""
        self._engine.dispose()
        logging.info('PostgresClient: engine disposed')
