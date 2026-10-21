def get_redis_pubsub_topic(pubsub_prefix: str, pubsub_id: str) -> str:
    r"""Builds the Redis pub/sub channel name for a scoped resource.

    Args:
        pubsub_prefix (str): Namespace prefix shared by all channels of this kind.
        pubsub_id (str): Unique id within that namespace (e.g. ``prompt_request_id``).

    Returns:
        str: Channel name in the form ``{pubsub_prefix}:{pubsub_id}``.
    """
    return f'{pubsub_prefix}:{pubsub_id}'
