import logging
import os

import uvicorn
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from server.src.controller.embedding_controller import EmbeddingController
from server.src.controller.health_check_controller import HealthyCheckController
from server.src.controller.prompt_controller import PromptController
from server.src.controller.prompt_response_streaming_controller import (
    PromptResponseStreamingController,
)
from server.src.exception.base import AppError, ErrorCode
from server.src.global_config import GlobalConfig
from server.src.service.postgres.postgres_client import PostgresClient
from server.src.service.postgres.schema_builder import SchemaBuilder
from server.src.service.service_container import ServiceContainer
from server.src.utils.logging_config import configure_logging

GLOBAL_CONFIG = GlobalConfig()


def schema_and_migrate_db(postgres_client: PostgresClient) -> None:
    schema_prefix = 'server/src/db/schema/'
    builder = SchemaBuilder(postgres_client)

    files = [
        f'{schema_prefix}vector_extension.sql',
        f'{schema_prefix}prompt_request.sql',
        f'{schema_prefix}prompt_event.sql',
        f'{schema_prefix}prompt_response.sql',
        f'{schema_prefix}request_media.sql',
        f'{schema_prefix}networkX_function_doc_vector_store.sql',
    ]

    for file in files:
        builder.register(file)

    builder.build()


def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    if isinstance(exc, AppError):
        logging.exception(
            f'Exception on {request.method} {request.url.path}: {exc.internal_error_message}',
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                'code': exc.error_code.value,
                'detail': exc.user_error_message,
            },
        )
    logging.exception(
        f'Unhandled exception on {request.method} {request.url.path}: {exc}',
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            'code': ErrorCode.INTERNAL_ERROR.value,
            'detail': 'Internal server error',
        },
    )


def create_app() -> FastAPI:
    configure_logging(GLOBAL_CONFIG.log_level)
    service_container = ServiceContainer.get()
    app = FastAPI()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=GLOBAL_CONFIG.cors_allowed_origins,
        allow_credentials=True,
        allow_methods=['*'],
        allow_headers=['*'],
    )
    app.add_exception_handler(Exception, global_exception_handler)

    controllers = [
        HealthyCheckController(),
        PromptController(service_container.prompt_repository),
        PromptResponseStreamingController(
            redis_client=service_container.redis_client,
            prompt_repository=service_container.prompt_repository,
        ),
        EmbeddingController(service_container.networkX_functions_embedding_api_client),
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
