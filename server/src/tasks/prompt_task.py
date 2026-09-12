import logging

from server.src.celery_app import celery
from server.src.dto.response.prompt_response import PromptResponse
from server.src.global_config import GlobalConfig
from server.src.model.prompt_model import PromptRequestStatus
from server.src.service.llm.config.register import get_agent_runtime_config
from server.src.service.media_artifacts.runtime_media_repository import (
    RuntimeMediaRepository,
)
from server.src.service.ServiceContainter import ServiceContainer


@celery.task(name='server.src.tasks.prompt_task.process_prompt_request')
def process_prompt_request(prompt_request_id: str) -> dict[str, str]:
    global_config = GlobalConfig()
    service_container = ServiceContainer.get()
    prompt_repository = service_container.prompt_repository
    media_repository = service_container.media_repository

    prompt_request_model = prompt_repository.get_prompt_request(prompt_request_id)
    media_request_models = media_repository.get_media(prompt_request_id)

    logging.info(
        f'process_prompt_request: Retrieved {len(media_request_models)} media files for request {prompt_request_model.prompt_request_id}'
    )

    runtime_media_repository = RuntimeMediaRepository.from_media_models(
        media_request_models
    )

    logging.info(
        'process_prompt_request: processing %s',
        prompt_request_model.prompt_request_id,
    )

    agent_runtime_config = get_agent_runtime_config(
        global_config.orchestrator_agent_runtime_config
    )

    tools = service_container.tool_registry.get_tools()

    response = service_container.llm_service.generate_agent_response(
        prompt=prompt_request_model.prompt,
        spec=agent_runtime_config.model_spec,
        tools=tools,
        runtime_media_repository=runtime_media_repository,
        prompt_request_id=prompt_request_id,
    )

    prompt_response_model = prompt_repository.save_prompt_response(
        response=response,
        prompt_request_id=prompt_request_model.prompt_request_id,
    )

    prompt_repository.update_prompt_request_status(
        prompt_request_model.prompt_request_id,
        PromptRequestStatus.COMPLETED,
    )

    return PromptResponse.from_prompt_response_model(prompt_response_model).model_dump(
        mode='json'
    )
