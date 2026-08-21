from enum import Enum

from fastapi import status


class ErrorCode(Enum):
    r"""Error codes for the application."""

    INTERNAL_ERROR = 'INTERNAL_ERROR'
    TASK_TIMEOUT = 'TASK_TIMEOUT'


class AppError(Exception):
    """Base exception for the application."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    code: ErrorCode = ErrorCode.INTERNAL_ERROR

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)
