from abc import ABC, abstractmethod
from collections.abc import Awaitable
from enum import Enum
from typing import Generic, List, Optional, Type, TypeVar

from fastapi.responses import JSONResponse, StreamingResponse

from chatbot.src.dto.request.request_base import RequestBase
from chatbot.src.dto.response.response_base import ResponseBase

TRequest = TypeVar('TRequest', bound=RequestBase)


class HttpMethod(Enum):
    GET = 'GET'
    POST = 'POST'
    PUT = 'PUT'
    DELETE = 'DELETE'
    PATCH = 'PATCH'


class ControllerBase(ABC, Generic[TRequest]):
    @property
    @abstractmethod
    def path(self) -> str: ...

    @property
    @abstractmethod
    def description(self) -> str: ...

    @property
    @abstractmethod
    def tags(self) -> List[str]: ...

    @property
    @abstractmethod
    def response_model(self) -> Optional[Type[ResponseBase]]: ...

    @property
    @abstractmethod
    def methods(self) -> List[str]: ...

    @abstractmethod
    def handle(
        self, request: TRequest
    ) -> (
        JSONResponse | StreamingResponse | Awaitable[JSONResponse | StreamingResponse]
    ): ...


class StreamingControllerBase(ControllerBase[TRequest]):
    """Base controller for endpoints that return Server-Sent Events (SSE)."""

    def format_sse_frame(self, event: str, data: str, event_id: str | int) -> str:
        """Formats one SSE message frame for the HTTP response body.

        Args:
            event (str): SSE ``event`` field (event name for the client).
            data (str): SSE ``data`` field payload (typically JSON).
            event_id (str): SSE ``id`` field for replay and deduplication.

        Returns:
            str: A complete SSE frame terminated by a blank line.
        """
        return f'event: {event}\ndata: {data}\nid: {event_id}\n\n'
