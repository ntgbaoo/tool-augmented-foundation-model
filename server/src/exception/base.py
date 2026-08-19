from enum import Enum
from http import HTTPStatus


class ErrorCode(Enum):
    INTERNAL_ERROR = 'INTERNAL_ERROR'
    TASK_TIMEOUT = 'TASK_TIMEOUT'


class AppError(Exception):
    """Base exception for the application."""

    status_code: HTTPStatus = HTTPStatus.INTERNAL_SERVER_ERROR
    code: ErrorCode = ErrorCode.INTERNAL_ERROR

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)
