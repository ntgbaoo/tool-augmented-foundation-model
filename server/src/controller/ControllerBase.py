from abc import ABC, abstractmethod
from enum import Enum
from typing import List, Optional, Type

from fastapi import Request, Response

from server.src.dto.response.ResponseBase import ResponseBase


class HttpMethod(Enum):
    GET = 'GET'
    POST = 'POST'
    PUT = 'PUT'
    DELETE = 'DELETE'
    PATCH = 'PATCH'


class ControllerBase(ABC):
    @property
    @abstractmethod
    def response_model(self) -> Optional[Type[ResponseBase]]: ...

    @property
    @abstractmethod
    def methods(self) -> List[str]: ...

    @abstractmethod
    def handle(self, request: Request) -> Response: ...
