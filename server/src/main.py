import os

import uvicorn
from fastapi import FastAPI

from server.src.controller.HealthCheckController import HealthyCheckController
from server.src.global_config import GlobalConfig


def create_app() -> FastAPI:
    app = FastAPI()
    health_controller = HealthyCheckController()

    app.add_api_route(
        path='/health',
        endpoint=health_controller.handle,
        methods=health_controller.methods,
        include_in_schema=True,
        description='Health check endpoint',
        response_model=health_controller.response_model,
        dependencies=[],
        tags=['v1'],
        deprecated=False,
    )

    return app


def main():
    global_config = GlobalConfig()
    uvicorn.run(
        'server.src.main:create_app',
        host='0.0.0.0',
        port=global_config.http_server_port,
        workers=global_config.worker_per_core * os.cpu_count(),
        factory=True,
    )


if __name__ == '__main__':
    main()
