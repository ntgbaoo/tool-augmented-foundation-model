from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

from redis import Redis

from chatbot.src.dto.response.prompt_streaming_response import (
    PromptStreamEventType,
    ResponseDeltaEvent,
)
from chatbot.src.model.prompt_model import PromptEventModel
from chatbot.src.repository.prompt_repository import PromptRepositoryBase
from chatbot.src.service.llm.StreamingUpdatePublisher import (
    RedisStreamingUpdatePublisher,
)


def test_publish_persists_event_and_notifies_redis() -> None:
    prompt_request_id = str(uuid4())
    event = ResponseDeltaEvent(
        event_type=PromptStreamEventType.RESPONSE_DELTA,
        response_delta='hi',
    )
    stored = PromptEventModel(
        prompt_request_id=prompt_request_id,
        seq=1,
        event=event,
        created_at=datetime.now(timezone.utc),
    )

    prompt_repository = MagicMock(spec=PromptRepositoryBase)
    prompt_repository.add_prompt_event.return_value = stored
    redis_client = MagicMock(spec=Redis)

    publisher = RedisStreamingUpdatePublisher(
        redis_client=redis_client,
        prompt_repository=prompt_repository,
        topic='prompt',
        id=prompt_request_id,
    )
    publisher.publish(event)

    prompt_repository.add_prompt_event.assert_called_once_with(
        event=event,
        prompt_request_id=prompt_request_id,
    )
    redis_client.publish.assert_called_once()
    channel, payload = redis_client.publish.call_args.args
    assert channel == f'prompt:{prompt_request_id}'
    assert prompt_request_id in payload
