from server.src.db.schema_migration import schema_and_migrate_db
from server.src.global_config import GlobalConfig
from server.src.service.postgres.postgres_client import PostgresClient
from server.src.utils.logging_config import configure_logging


def main() -> None:
    config = GlobalConfig()
    configure_logging(config.log_level)
    schema_and_migrate_db(PostgresClient(config.postgres_database_url))


if __name__ == '__main__':
    main()
