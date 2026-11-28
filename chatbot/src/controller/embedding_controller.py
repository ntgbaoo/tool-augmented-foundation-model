import logging
from typing import List, Optional, Type

from fastapi import Request, status
from fastapi.responses import JSONResponse

from chatbot.src.controller.controller_base import ControllerBase, HttpMethod
from chatbot.src.dto.response.response_base import ResponseBase
from chatbot.src.service.embedding.networkX_function_embedding_client import (
    NetworkXFunctionsEmbeddingAPIClient,
)


class EmbeddingController(ControllerBase):
    r"""HTTP API to re-index NetworkX function documentation embeddings.

    Args:
        networkX_function_embedding_client (NetworkXFunctionsEmbeddingAPIClient):
            Client that embeds allowlisted docs and writes the pgvector table.
    """

    def __init__(
        self,
        networkX_function_embedding_client: NetworkXFunctionsEmbeddingAPIClient,
    ):
        self.networkX_function_embedding_client = networkX_function_embedding_client

    @property
    def path(self) -> str:
        return '/embedding/reset'

    @property
    def description(self) -> str:
        return 'Endpoint to reset embedding'

    @property
    def tags(self) -> List[str]:
        return ['v1']

    @property
    def response_model(self) -> Optional[Type[ResponseBase]]:
        return None

    @property
    def methods(self) -> List[str]:
        return [HttpMethod.POST.value]

    async def handle(self, request: Request) -> JSONResponse:
        r"""Trigger a full rebuild of the NetworkX function doc vector index.

        Args:
            request (Request): Incoming FastAPI request (unused).

        Returns:
            JSONResponse: HTTP 200 with a status payload on success.
        """
        logging.info('EmbeddingController: Resetting embedding')
        await self.networkX_function_embedding_client.reset_embedding()
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={'status': 'resetted'},
        )
