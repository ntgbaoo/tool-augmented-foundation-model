import logging

from server.src.celery_app import celery
from server.src.dto.response.prompt_response import PromptResponse
from server.src.model.prompt_model import PromptRequestStatus
from server.src.service.ServiceContainter import ServiceContainer


@celery.task(name='server.src.tasks.prompt_task.process_prompt_request')
def process_prompt_request(prompt_request_id: str) -> dict[str, str]:
    repository = ServiceContainer.get().prompt_repository
    prompt_request_model = repository.get_prompt_request(prompt_request_id)

    logging.info(
        'process_prompt_request: processing %s',
        prompt_request_model.prompt_request_id,
    )

    result = f'Processed prompt: {prompt_request_model.prompt}'

    prompt_response_model = repository.save_prompt_response(
        response=result,
        prompt_request_id=prompt_request_model.prompt_request_id,
    )

    repository.update_prompt_request_status(
        prompt_request_model.prompt_request_id,
        PromptRequestStatus.COMPLETED,
    )

    return PromptResponse.from_prompt_response_model(prompt_response_model).model_dump(
        mode='json'
    )
