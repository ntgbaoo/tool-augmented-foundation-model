from abc import ABC, abstractmethod
from enum import Enum
from typing import List

from fastapi import Request
from fastapi.responses import JSONResponse


class HttpMethod(Enum):
    GET = 'GET'
    POST = 'POST'
    PUT = 'PUT'
    DELETE = 'DELETE'
    PATCH = 'PATCH'


class ControllerBase(ABC):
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
    def methods(self) -> List[str]: ...

    @abstractmethod
    def handle(self, request: Request) -> JSONResponse: ...
