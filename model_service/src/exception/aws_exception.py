from typing import ClassVar

from fastapi import status

from model_service.src.exception.base import AppError, ErrorCode

AWS_USER_ERROR_MESSAGE = 'Internal error. Please try again later.'


class S3Exception(AppError):
    """Raised when an S3 operation fails."""

    status_code: ClassVar[int] = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: ClassVar[ErrorCode] = ErrorCode.INTERNAL_ERROR
    default_user_error_message: ClassVar[str] = AWS_USER_ERROR_MESSAGE


class SageMakerException(AppError):
    """Raised when an SageMaker operation fails."""

    status_code: ClassVar[int] = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: ClassVar[ErrorCode] = ErrorCode.INTERNAL_ERROR
    default_user_error_message: ClassVar[str] = AWS_USER_ERROR_MESSAGE
