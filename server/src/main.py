import logging
import os

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from server.src.controller.health_check_controller import HealthyCheckController
from server.src.controller.prompt_controller import PromptController
from server.src.global_config import GlobalConfig
from server.src.service.postgres.postgres_client import PostgresClient
from server.src.service.postgres.schema_builder import SchemaBuilder
from server.src.service.ServiceContainter import ServiceContainer
from server.src.utils.logging_config import configure_logging

GLOBAL_CONFIG = GlobalConfig()


def schema_and_migrate_db(postgres_client: PostgresClient) -> None:
    schema_prefix = 'server/src/db/schema/'
    builder = SchemaBuilder(postgres_client)

    files = [
        f'{schema_prefix}prompt_request.sql',
        f'{schema_prefix}prompt_response.sql',
    ]

    for file in files:
        builder.register(file)

    builder.build()


async def log_unhandled_exceptions(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    logging.exception(
        'Unhandled exception on %s %s',
        request.method,
        request.url.path,
    )
    return JSONResponse(
        status_code=500,
        content={'detail': str(exc)},
    )


def create_app() -> FastAPI:
    configure_logging(GLOBAL_CONFIG.log_level)
    service_container = ServiceContainer.get()
    app = FastAPI()
    app.add_exception_handler(Exception, log_unhandled_exceptions)

    controllers = [
        HealthyCheckController(),
        PromptController(service_container.prompt_repository),
    ]

    for controller in controllers:
        app.add_api_route(
            path=controller.path,
            endpoint=controller.handle,
            methods=controller.methods,
            include_in_schema=True,
            description=controller.description,
            response_model=controller.response_model,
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
    schema_and_migrate_db(ServiceContainer.get().postgres_client)

    uvicorn.run(
        'server.src.main:create_app',
        host='0.0.0.0',
        port=GLOBAL_CONFIG.http_server_port,
        workers=GLOBAL_CONFIG.worker_per_core * os.cpu_count(),
        factory=True,
        access_log=False,
        log_level='critical',
    )


if __name__ == '__main__':
    main()
