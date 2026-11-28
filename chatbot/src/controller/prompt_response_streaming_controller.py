from collections.abc import Iterator
from typing import Annotated, List, Optional, Type

from fastapi import Query, status
from fastapi.responses import JSONResponse, StreamingResponse
from redis import Redis

from chatbot.src.controller.controller_base import HttpMethod, StreamingControllerBase
from chatbot.src.dto.request.prompt_streaming_request import PromptStreamingRequest
from chatbot.src.dto.response.prompt_streaming_response import PromptStreamEventType
from chatbot.src.dto.response.response_base import ResponseBase
from chatbot.src.model.prompt_model import PromptEventModel
from chatbot.src.repository.prompt_repository import PromptRepositoryBase
from chatbot.src.tasks.prompt_task import REDIS_PROMPT_TASK_PUBSUB_PREFIX
from chatbot.src.utils.celery import get_redis_pubsub_topic


class PromptResponseStreamingController(
    StreamingControllerBase[PromptStreamingRequest]
):
    """Streams prompt task progress over SSE for a submitted request.

    Replays persisted events from Postgres, then follows Redis pub/sub notifications
    until a terminal ``complete_response`` or ``failed`` event is emitted.

    Args:
        redis_client (Redis): Client used to subscribe to per-request pub/sub channels.
        prompt_repository (PromptRepositoryBase): Source of truth for stored stream events.
    """

    def __init__(
        self,
        redis_client: Redis,
        prompt_repository: PromptRepositoryBase,
    ) -> None:
        self.redis_client = redis_client
        self.prompt_repository = prompt_repository

    @property
    def path(self) -> str:
        return '/prompt/stream'

    @property
    def description(self) -> str:
        return 'Stream prompt progress as server-sent events'

    @property
    def tags(self) -> List[str]:
        return ['v1']

    @property
    def response_model(self) -> Optional[Type[ResponseBase]]:
        return None

    @property
    def methods(self) -> List[str]:
        return [HttpMethod.GET.value]

    def handle(
        self,
        request: Annotated[PromptStreamingRequest, Query()],
    ) -> StreamingResponse | JSONResponse:
        """Opens an SSE stream for the given prompt request.

        Args:
            request (PromptStreamingRequest): Identifies the prompt request to follow.

        Returns:
            StreamingResponse | JSONResponse: ``text/event-stream`` body, or 404 JSON if
            the prompt request does not exist.
        """
        prompt_request_id = request.prompt_request_id
        try:
            self.prompt_repository.get_prompt_request(prompt_request_id)
        except RuntimeError:
            return JSONResponse(
                status_code=status.HTTP_404_NOT_FOUND,
                content={'detail': 'Prompt request does not exist'},
            )

        return StreamingResponse(
            self._event_stream(prompt_request_id),
            media_type='text/event-stream',
            headers={
                'Cache-Control': 'no-cache',
                'Connection': 'keep-alive',
                'X-Accel-Buffering': 'no',
            },
        )

    def _event_stream(self, prompt_request_id: str) -> Iterator[str]:
        pubsub = self.redis_client.pubsub()
        pubsub_topic = get_redis_pubsub_topic(
            pubsub_prefix=REDIS_PROMPT_TASK_PUBSUB_PREFIX,
            pubsub_id=prompt_request_id,
        )
        pubsub.subscribe(pubsub_topic)

        try:
            buffered: list[PromptEventModel] = []
            for message in pubsub.listen():
                if message['type'] == 'subscribe':
                    break
                if message['type'] == 'message':
                    buffered.append(
                        PromptEventModel.model_validate_json(message['data']),
                    )

            prompt_event_models = self.prompt_repository.get_all_prompt_events(
                prompt_request_id,
            )
            buffer: list[PromptEventModel] = [
                model for model in prompt_event_models
            ] + buffered
            published_seq = set()

            while True:
                for event_model in buffer:
                    if event_model.seq not in published_seq:
                        yield self.format_sse_frame(
                            event_model.event.event_type.value,
                            event_model.event.model_dump_json(),
                            event_model.seq,
                        )
                        published_seq.add(event_model.seq)

                    if event_model.event.event_type in (
                        PromptStreamEventType.COMPLETE_RESPONSE,
                        PromptStreamEventType.FAILED,
                    ):
                        return
                message = pubsub.get_message(timeout=1.0)
                if message and message['type'] == 'message':
                    buffer = [
                        PromptEventModel.model_validate_json(message['data']),
                    ]
                else:
                    buffer = []
        finally:
            pubsub.close()
