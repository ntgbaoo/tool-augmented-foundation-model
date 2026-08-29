from fastapi import status
from server.src.exception.base import AppError, ErrorCode


class S3Exception(AppError):
    """Raised when an S3 operation fails."""

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    code = ErrorCode.INTERNAL_ERROR
