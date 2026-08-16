from abc import ABC, abstractmethod
from enum import Enum
from typing import Generic, List, Optional, Type, TypeVar

from fastapi.responses import JSONResponse
from server.src.dto.request.request_base import RequestBase
from server.src.dto.response.response_base import ResponseBase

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
    def handle(self, request: TRequest) -> JSONResponse: ...
