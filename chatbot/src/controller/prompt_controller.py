import logging
from typing import List, Optional, Type

from fastapi import status
from fastapi.responses import JSONResponse

from chatbot.src.controller.controller_base import ControllerBase, HttpMethod
from chatbot.src.dto.request.prompt_request import PromptRequest
from chatbot.src.dto.response.prompt_response import PromptResponse
from chatbot.src.dto.response.response_base import ResponseBase
from chatbot.src.repository.prompt_repository import PromptRepositoryBase
from chatbot.src.tasks.prompt_task import process_prompt_request

PROMPT_TASK_TIMEOUT_SECONDS = 300


class PromptController(ControllerBase[PromptRequest]):
    """Controller for the prompt endpoint: /prompt."""

    def __init__(self, prompt_repository: PromptRepositoryBase):
        self._prompt_repository = prompt_repository

    @property
    def path(self) -> str:
        return '/prompt/submit'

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
        """Persist the prompt and enqueue the Celery agent task.

        Args:
            request (PromptRequest): Submit body with fingerprint, prompt, optional
                conversation id, and media.

        Returns:
            JSONResponse: ``PromptResponse`` with ``prompt_request_id`` and
            ``conversation_id``.
        """
        logging.info('PromptController: Received prompt request: %s', request.prompt)

        prompt_request_model, media = self._prompt_repository.initialize_prompt_request(
            request,
        )
        logging.info(
            'PromptController: Initialized prompt request: %s with %s media item(s)',
            prompt_request_model,
            len(media),
        )

        process_prompt_request.delay(
            prompt_request_model.prompt_request_id,
        )

        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=PromptResponse(
                prompt_request_id=prompt_request_model.prompt_request_id,
                conversation_id=prompt_request_model.conversation_id,
            ).model_dump(mode='json'),
        )
