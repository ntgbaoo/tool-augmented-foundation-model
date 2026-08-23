from fastapi import status
from server.src.exception.base import AppError, ErrorCode


class LLMProviderException(AppError):
    """Raised when an LLM provider call fails."""

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    code = ErrorCode.INTERNAL_ERROR


class LLMUnsupportedProviderException(AppError):
    """Raised when the requested LLM provider is not registered."""

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    code = ErrorCode.INTERNAL_ERROR


class LLMUnsupportedChainException(AppError):
    """Raised when the requested chain is not registered."""

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    code = ErrorCode.INTERNAL_ERROR


class LLMUnknownAgentRuntimeConfigException(AppError):
    """Raised when the requested agent runtime configuration is not registered."""

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    code = ErrorCode.INTERNAL_ERROR
