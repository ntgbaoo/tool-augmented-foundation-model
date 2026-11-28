from typing import ClassVar

from fastapi import status

from chatbot.src.exception.base import (
    INTERNAL_USER_ERROR_MESSAGE,
    AppError,
    ErrorCode,
)


class LLMProviderException(AppError):
    """Raised when an LLM provider call fails."""

    status_code: ClassVar[int] = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: ClassVar[ErrorCode] = ErrorCode.INTERNAL_ERROR
    default_user_error_message: ClassVar[str] = INTERNAL_USER_ERROR_MESSAGE


class LLMUnsupportedProviderException(AppError):
    """Raised when the requested LLM provider is not registered."""

    status_code: ClassVar[int] = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: ClassVar[ErrorCode] = ErrorCode.INTERNAL_ERROR
    default_user_error_message: ClassVar[str] = INTERNAL_USER_ERROR_MESSAGE


class LLMUnsupportedChainException(AppError):
    """Raised when the requested chain is not registered."""

    status_code: ClassVar[int] = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: ClassVar[ErrorCode] = ErrorCode.INTERNAL_ERROR
    default_user_error_message: ClassVar[str] = INTERNAL_USER_ERROR_MESSAGE


class LLMUnknownAgentRuntimeConfigException(AppError):
    """Raised when the requested agent runtime configuration is not registered."""

    status_code: ClassVar[int] = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: ClassVar[ErrorCode] = ErrorCode.INTERNAL_ERROR
    default_user_error_message: ClassVar[str] = INTERNAL_USER_ERROR_MESSAGE


class EmbeddingModelUnsupportedProviderException(AppError):
    """Raised when the requested Embedding model provider is not registered."""

    status_code: ClassVar[int] = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: ClassVar[ErrorCode] = ErrorCode.INTERNAL_ERROR
    default_user_error_message: ClassVar[str] = INTERNAL_USER_ERROR_MESSAGE
