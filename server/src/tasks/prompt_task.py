import logging

from server.src.celery_app import celery
from server.src.dto.response.prompt_response import PromptResponse
from server.src.model.prompt_model import PromptRequestStatus
from server.src.service.llm.chain.base import ChainType
from server.src.service.llm.model.model_hyperparameters import ModelProvider, ModelSpec
from server.src.service.ServiceContainter import ServiceContainer


@celery.task(name='server.src.tasks.prompt_task.process_prompt_request')
def process_prompt_request(prompt_request_id: str) -> dict[str, str]:
    service_container = ServiceContainer.get()
    service_container.llm_service
    repository = service_container.prompt_repository
    prompt_request_model = repository.get_prompt_request(prompt_request_id)

    logging.info(
        'process_prompt_request: processing %s',
        prompt_request_model.prompt_request_id,
    )

    response = service_container.llm_service.generate_response(
        prompt=prompt_request_model.prompt,
        spec=ModelSpec(
            provider=ModelProvider.GEMINI,
            model_name='gemini-3.1-flash-lite',
            temperature=0.2,
            max_tokens=1000,
        ),
        chain_type=ChainType.SIMPLE_CHAIN,
    )

    prompt_response_model = repository.save_prompt_response(
        response=response,
        prompt_request_id=prompt_request_model.prompt_request_id,
    )

    repository.update_prompt_request_status(
        prompt_request_model.prompt_request_id,
        PromptRequestStatus.COMPLETED,
    )

    return PromptResponse.from_prompt_response_model(prompt_response_model).model_dump(
        mode='json'
    )
