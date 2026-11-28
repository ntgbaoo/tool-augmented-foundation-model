from typing import ClassVar

from fastapi import status

from chatbot.src.exception.base import AppError, ErrorCode


class ConversationNotOwnedException(AppError):
    """Raised when a conversation id is not bound to the given fingerprint.

    Maps to HTTP 400 with ``ErrorCode.CONVERSATION_NOT_OWNED``.
    """

    status_code: ClassVar[int] = status.HTTP_400_BAD_REQUEST
    error_code: ClassVar[ErrorCode] = ErrorCode.CONVERSATION_NOT_OWNED
    default_user_error_message: ClassVar[str] = (
        'Conversation id does not belong to this fingerprint'
    )
