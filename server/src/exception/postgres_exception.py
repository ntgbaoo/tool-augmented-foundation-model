from fastapi import status
from server.src.exception.base import AppError, ErrorCode


class PostgresException(AppError):
    """Exception raised when a Postgres error occurs."""

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    code = ErrorCode.INTERNAL_ERROR
