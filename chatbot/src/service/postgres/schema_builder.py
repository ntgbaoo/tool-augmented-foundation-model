import logging
from pathlib import Path

from chatbot.src.service.postgres.postgres_client import PostgresClient


class SchemaBuilder:
    def __init__(self, postgres_client: PostgresClient):
        self._postgres_client = postgres_client
        self._schema_files: list[Path] = []

    def register(self, sql_file_path: str | Path) -> None:
        path = Path(sql_file_path)
        if not path.is_file():
            raise FileNotFoundError(f'SQL file not found: {path}')
        if path.suffix.lower() != '.sql':
            raise ValueError(f'Expected a .sql file: {path}')
        if path not in self._schema_files:
            self._schema_files.append(path)
            logging.info('SchemaBuilder: registered %s', path)

    def build(self) -> None:
        if not self._schema_files:
            logging.info('SchemaBuilder: no schema files registered')
            return

        for path in self._schema_files:
            sql = path.read_text(encoding='utf-8')
            logging.info('SchemaBuilder: running %s', path)
            self._postgres_client.execute(sql)
