from chatbot.src.utils.celery import get_redis_pubsub_topic


def test_get_redis_pubsub_topic_formats_channel_name() -> None:
    assert get_redis_pubsub_topic('prompt', 'abc-123') == 'prompt:abc-123'
