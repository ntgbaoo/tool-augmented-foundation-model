import logging

import uvicorn
from fastapi import FastAPI

from model_service.src.controller.finetune_controller import FinetuneController
from model_service.src.controller.health_check_controller import HealthyCheckController
from model_service.src.controller.inference_controller import InferenceController
from model_service.src.db.schema_migration import ensure_schema
from model_service.src.global_config import GlobalConfig
from model_service.src.service.service_container import ServiceContainer
from model_service.src.utils.logging_config import configure_logging

GLOBAL_CONFIG = GlobalConfig()


def create_app() -> FastAPI:
    configure_logging(GLOBAL_CONFIG.log_level)
    service_container = ServiceContainer.get()
    ensure_schema()
    app = FastAPI()
    controllers = [
        HealthyCheckController(),
        InferenceController(
            inference_repository=service_container.inference_repository
        ),
        FinetuneController(
            model_service=service_container.inference_service,
            api_token=GLOBAL_CONFIG.finetune_api_token,
        ),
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
        'model_service.src.main:create_app',
        host='0.0.0.0',
        port=GLOBAL_CONFIG.http_server_port,
        workers=1,
        factory=True,
        access_log=False,
        log_level='critical',
    )


if __name__ == '__main__':
    main()
