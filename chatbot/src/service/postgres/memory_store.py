import logging
from typing import Any

from langgraph.store.postgres import PostgresStore
from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from chatbot.src.service.postgres.postgres_client import DEFAULT_POOL_SIZE

DEFAULT_STORE_POOL_MIN_SIZE = 1


def create_memory_store(conninfo: str) -> PostgresStore:
    """Create a pooled Postgres-backed LangGraph store and run migrations.

    Args:
        conninfo (str): Psycopg connection string (``postgresql://...``, not SQLAlchemy).

    Returns:
        PostgresStore: Long-lived store for cross-conversation user memories.
    """
    pool: ConnectionPool[Connection[dict[str, Any]]] = ConnectionPool(
        conninfo=conninfo,
        min_size=DEFAULT_STORE_POOL_MIN_SIZE,
        max_size=DEFAULT_POOL_SIZE,
        kwargs={
            'autocommit': True,
            'prepare_threshold': 0,
            'row_factory': dict_row,
        },
    )
    store = PostgresStore(conn=pool)
    store.setup()
    logging.info('PostgresStore: schema ready')
    return store
