import json
from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

from fastapi import status

from chatbot.src.controller.prompt_response_streaming_controller import (
    PromptResponseStreamingController,
)
from chatbot.src.dto.request.prompt_streaming_request import PromptStreamingRequest
from chatbot.src.dto.response.prompt_streaming_response import (
    CompleteResponseEvent,
    PromptStreamEventType,
)
from chatbot.src.model.prompt_model import PromptEventModel


def test_format_sse_frame_includes_event_data_and_id() -> None:
    controller = PromptResponseStreamingController(MagicMock(), MagicMock())

    frame = controller.format_sse_frame('response_delta', '{"ok":true}', '3')

    assert frame == 'event: response_delta\ndata: {"ok":true}\nid: 3\n\n'


def test_handle_returns_404_when_prompt_request_missing() -> None:
    repository = MagicMock()
    repository.get_prompt_request.side_effect = RuntimeError('missing')
    controller = PromptResponseStreamingController(MagicMock(), repository)

    response = controller.handle(
        PromptStreamingRequest(prompt_request_id=str(uuid4())),
    )

    assert response.status_code == status.HTTP_404_NOT_FOUND
    assert json.loads(response.body) == {
        'detail': 'Prompt request does not exist',
    }


def test_event_stream_replays_events_and_stops_on_complete() -> None:
    prompt_request_id = str(uuid4())
    complete_event = CompleteResponseEvent(
        event_type=PromptStreamEventType.COMPLETE_RESPONSE,
        complete_response='final answer',
    )
    event_model = PromptEventModel(
        prompt_request_id=prompt_request_id,
        seq=1,
        event=complete_event,
        created_at=datetime.now(timezone.utc),
    )

    repository = MagicMock()
    repository.get_prompt_request.return_value = MagicMock()
    repository.get_all_prompt_events.return_value = [event_model]

    pubsub = MagicMock()
    pubsub.listen.return_value = [{'type': 'subscribe'}]
    pubsub.get_message.return_value = None

    redis_client = MagicMock()
    redis_client.pubsub.return_value = pubsub

    controller = PromptResponseStreamingController(redis_client, repository)
    frames = list(controller._event_stream(prompt_request_id))

    assert len(frames) == 1
    assert 'event: complete_response' in frames[0]
    assert 'final answer' in frames[0]
    assert 'id: 1' in frames[0]
    pubsub.close.assert_called_once()
