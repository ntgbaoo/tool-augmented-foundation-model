from http import HTTPStatus

from server.src.exception.base import AppError, ErrorCode


class PromptTaskTimeoutException(AppError):
    """Raised when a prompt task times out."""

    status_code = HTTPStatus.GATEWAY_TIMEOUT
    code = ErrorCode.TASK_TIMEOUT
