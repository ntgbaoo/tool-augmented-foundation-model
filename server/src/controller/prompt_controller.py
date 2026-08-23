import logging
from typing import List, Optional, Type

from celery.exceptions import TimeoutError
from fastapi import status
from fastapi.responses import JSONResponse
from server.src.controller.controller_base import ControllerBase, HttpMethod
from server.src.dto.request.prompt_request import PromptRequest
from server.src.dto.response.prompt_response import PromptResponse
from server.src.dto.response.response_base import ResponseBase
from server.src.exception.task_exception import PromptTaskTimeoutException
from server.src.repository.prompt_repository import PromptRepositoryBase
from server.src.tasks.prompt_task import process_prompt_request

PROMPT_TASK_TIMEOUT_SECONDS = 300


class PromptController(ControllerBase[PromptRequest]):
    """Controller for the prompt endpoint: /prompt."""

    def __init__(self, prompt_repository: PromptRepositoryBase):
        self._prompt_repository = prompt_repository

    @property
    def path(self) -> str:
        return '/prompt'

    @property
    def description(self) -> str:
        return 'Prompt endpoint'

    @property
    def tags(self) -> List[str]:
        return ['v1']

    @property
    def response_model(self) -> Optional[Type[ResponseBase]]:
        return PromptResponse

    @property
    def methods(self) -> List[str]:
        return [HttpMethod.POST.value]

    def handle(self, request: PromptRequest) -> JSONResponse:
        logging.info('PromptController: Received prompt request: %s', request.prompt)

        prompt_request_model, attachments = (
            self._prompt_repository.initialize_prompt_request(
                request,
            )
        )
        logging.info(
            'PromptController: Initialized prompt request: %s with %s attachments',
            prompt_request_model,
            len(attachments),
        )

        async_result = process_prompt_request.delay(
            prompt_request_model.prompt_request_id,
        )

        try:
            logging.info(
                f'PromptController: waiting for task result for {prompt_request_model.prompt_request_id}',
            )
            task_result = async_result.get(timeout=PROMPT_TASK_TIMEOUT_SECONDS)
        except TimeoutError as e:
            logging.error(
                f'PromptController: task timed out for {prompt_request_model.prompt_request_id}',
            )
            raise PromptTaskTimeoutException(
                f'Internal server error. Please try again later.',
            ) from e
        except Exception as e:
            logging.error(
                f'PromptController: unexpected error for {prompt_request_model.prompt_request_id}: {e}',
            )
            raise e from e

        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=task_result,
        )
