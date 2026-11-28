import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

from fastapi import status

from chatbot.src.controller.controller_base import HttpMethod
from chatbot.src.controller.embedding_controller import EmbeddingController


def test_handle_resets_embeddings_and_returns_ok() -> None:
    client = MagicMock()
    client.reset_embedding = AsyncMock()
    controller = EmbeddingController(client)

    response = asyncio.run(controller.handle(MagicMock()))

    assert response.status_code == status.HTTP_200_OK
    assert json.loads(response.body) == {'status': 'resetted'}
    client.reset_embedding.assert_awaited_once_with()


def test_controller_is_post_reset_path() -> None:
    controller = EmbeddingController(MagicMock())

    assert controller.path == '/embedding/reset'
    assert controller.methods == [HttpMethod.POST.value]
