from typing import ClassVar

from fastapi import status

from model_service.src.exception.base import (
    INTERNAL_USER_ERROR_MESSAGE,
    AppError,
    ErrorCode,
)


class PostgresException(AppError):
    """Exception raised when a Postgres error occurs."""

    status_code: ClassVar[int] = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: ClassVar[ErrorCode] = ErrorCode.INTERNAL_ERROR
    default_user_error_message: ClassVar[str] = INTERNAL_USER_ERROR_MESSAGE
