import logging

import uvicorn
from fastapi import FastAPI

from src.controller.health_check_controller import HealthyCheckController
from src.db.schema_migration import ensure_schema
from src.global_config import GlobalConfig
from src.utils.logging_config import configure_logging

GLOBAL_CONFIG = GlobalConfig()


def create_app() -> FastAPI:
    configure_logging(GLOBAL_CONFIG.log_level)
    ensure_schema()
    app = FastAPI()
    controllers = [
        HealthyCheckController(),
    ]

    for controller in controllers:
        app.add_api_route(
            path=controller.path,
            endpoint=controller.handle,
            methods=controller.methods,
            include_in_schema=True,
            description=controller.description,
            dependencies=[],
            tags=controller.tags,  # type: ignore[arg-type]
            deprecated=False,
        )

    return app


def main():
    configure_logging(GLOBAL_CONFIG.log_level)
    logging.info(
        'Starting server on http://0.0.0.0:%s (log level: %s)',
        GLOBAL_CONFIG.http_server_port,
        GLOBAL_CONFIG.log_level,
    )
    uvicorn.run(
        'src.main:create_app',
        host='0.0.0.0',
        port=GLOBAL_CONFIG.http_server_port,
        workers=1,
        factory=True,
        access_log=False,
        log_level='critical',
    )


if __name__ == '__main__':
    main()
