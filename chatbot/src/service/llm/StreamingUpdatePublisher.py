from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict
from redis import Redis

from chatbot.src.dto.response.prompt_streaming_response import (
    PromptStreamingEventResponse,
)
from chatbot.src.repository.prompt_repository import PromptRepositoryBase
from chatbot.src.utils.celery import get_redis_pubsub_topic


@runtime_checkable
class StreamingUpdatePublisher(Protocol):
    """Persists and notifies subscribers of prompt stream events."""

    def publish(self, event: PromptStreamingEventResponse) -> None: ...


class RedisStreamingUpdatePublisher(BaseModel):
    """Writes stream events to Postgres and publishes on a Redis channel.

    Args:
        redis_client (Redis): Used to notify SSE clients on the request channel.
        prompt_repository (PromptRepositoryBase): Appends events to the event log.
        topic (str): Pub/sub namespace prefix (e.g. ``prompt``).
        id (str): ``prompt_request_id`` scoped to this publisher instance.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    redis_client: Redis
    prompt_repository: PromptRepositoryBase
    topic: str
    id: str

    def publish(self, event: PromptStreamingEventResponse) -> None:
        """Persists ``event`` and notifies subscribers with the stored row JSON."""
        stored = self.prompt_repository.add_prompt_event(
            event=event,
            prompt_request_id=self.id,
        )
        channel = get_redis_pubsub_topic(pubsub_prefix=self.topic, pubsub_id=self.id)
        self.redis_client.publish(channel, stored.model_dump_json())
