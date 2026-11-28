from fastapi import FastAPI, status
from fastapi.testclient import TestClient

from chatbot.src.exception.base import (
    INTERNAL_USER_ERROR_MESSAGE,
    ErrorCode,
)
from chatbot.src.exception.llm_exception import (
    LLMProviderException,
    LLMUnsupportedProviderException,
)
from chatbot.src.exception.postgres_exception import PostgresException
from chatbot.src.exception.prompt_exception import ConversationNotOwnedException
from chatbot.src.exception.task_exception import (
    TASK_TIMEOUT_USER_ERROR_MESSAGE,
    PromptTaskTimeoutException,
)
from chatbot.src.main import global_exception_handler


def test_app_error_subclass_has_fixed_status_and_code() -> None:
    exc = LLMProviderException('Gemini failed')

    assert exc.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    assert exc.error_code == ErrorCode.INTERNAL_ERROR
    assert exc.internal_error_message == 'Gemini failed'
    assert exc.user_error_message == INTERNAL_USER_ERROR_MESSAGE
    assert str(exc) == 'Gemini failed'


def test_postgres_exception_message() -> None:
    exc = PostgresException('database failed')

    assert exc.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    assert exc.error_code == ErrorCode.INTERNAL_ERROR
    assert exc.internal_error_message == 'database failed'
    assert exc.user_error_message == INTERNAL_USER_ERROR_MESSAGE


def test_prompt_task_timeout_exception_message() -> None:
    exc = PromptTaskTimeoutException('request-id timed out')

    assert exc.status_code == status.HTTP_504_GATEWAY_TIMEOUT
    assert exc.error_code == ErrorCode.TASK_TIMEOUT
    assert exc.internal_error_message == 'request-id timed out'
    assert exc.user_error_message == TASK_TIMEOUT_USER_ERROR_MESSAGE


def test_app_error_uses_custom_user_error_message_when_provided() -> None:
    exc = LLMProviderException(
        'Gemini failed',
        user_error_message='Model is temporarily unavailable.',
    )

    assert exc.internal_error_message == 'Gemini failed'
    assert exc.user_error_message == 'Model is temporarily unavailable.'


def test_global_exception_handler_returns_custom_user_error_message() -> None:
    app = FastAPI()
    app.add_exception_handler(Exception, global_exception_handler)

    @app.get('/llm-error-custom')
    def llm_error_custom() -> None:
        raise LLMUnsupportedProviderException(
            'bad provider',
            user_error_message='Unsupported model provider.',
        )

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get('/llm-error-custom')

    assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    assert response.json() == {
        'code': ErrorCode.INTERNAL_ERROR.value,
        'detail': 'Unsupported model provider.',
    }


def test_global_exception_handler_returns_app_error_payload() -> None:
    app = FastAPI()
    app.add_exception_handler(Exception, global_exception_handler)

    @app.get('/llm-error')
    def llm_error() -> None:
        raise LLMUnsupportedProviderException('bad provider')

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get('/llm-error')

    assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    assert response.json() == {
        'code': ErrorCode.INTERNAL_ERROR.value,
        'detail': INTERNAL_USER_ERROR_MESSAGE,
    }


def test_global_exception_handler_returns_500_for_unhandled_errors() -> None:
    app = FastAPI()
    app.add_exception_handler(Exception, global_exception_handler)

    @app.get('/boom')
    def boom() -> None:
        raise RuntimeError('something broke')

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get('/boom')

    assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    assert response.json() == {
        'code': ErrorCode.INTERNAL_ERROR.value,
        'detail': 'Internal server error',
    }


def test_conversation_not_owned_exception_is_bad_request() -> None:
    exc = ConversationNotOwnedException('unowned conversation')

    assert exc.status_code == status.HTTP_400_BAD_REQUEST
    assert exc.error_code == ErrorCode.CONVERSATION_NOT_OWNED
    assert exc.internal_error_message == 'unowned conversation'
    assert exc.user_error_message == (
        'Conversation id does not belong to this fingerprint'
    )


def test_global_exception_handler_returns_400_for_unowned_conversation() -> None:
    app = FastAPI()
    app.add_exception_handler(Exception, global_exception_handler)

    @app.get('/unowned')
    def unowned() -> None:
        raise ConversationNotOwnedException('unowned conversation')

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get('/unowned')

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert response.json() == {
        'code': ErrorCode.CONVERSATION_NOT_OWNED.value,
        'detail': 'Conversation id does not belong to this fingerprint',
    }


def test_global_exception_handler_returns_504_for_task_timeout() -> None:
    app = FastAPI()
    app.add_exception_handler(Exception, global_exception_handler)

    @app.get('/timeout')
    def timeout() -> None:
        raise PromptTaskTimeoutException('timed out waiting for task')

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get('/timeout')

    assert response.status_code == status.HTTP_504_GATEWAY_TIMEOUT
    assert response.json() == {
        'code': ErrorCode.TASK_TIMEOUT.value,
        'detail': TASK_TIMEOUT_USER_ERROR_MESSAGE,
    }
