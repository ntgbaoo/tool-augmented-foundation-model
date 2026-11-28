from unittest.mock import MagicMock, patch

import pytest

from chatbot.src.exception.llm_exception import LLMUnsupportedProviderException
from chatbot.src.service.llm.credentials import LLMCredentials
from chatbot.src.service.llm.model.factory import create_chat_model
from chatbot.src.service.llm.model.model_spec import LLMModelProvider, LLMModelSpec


def _model_spec() -> LLMModelSpec:
    return LLMModelSpec(
        provider=LLMModelProvider.GEMINI,
        model_name='gemini-3.1-flash-lite',
        temperature=0.7,
    )


def test_create_chat_model_delegates_to_registered_provider() -> None:
    credentials = LLMCredentials(api_keys={'gemini': 'test-key'})
    mock_model = MagicMock()
    mock_provider = MagicMock()
    mock_provider.build_model.return_value = mock_model

    with patch(
        'chatbot.src.service.llm.model.factory._LLM_PROVIDERS',
        {LLMModelProvider.GEMINI: mock_provider},
    ):
        model = create_chat_model(_model_spec(), credentials)

    assert model is mock_model
    mock_provider.build_model.assert_called_once_with(_model_spec(), credentials)


def test_create_chat_model_raises_for_unsupported_provider() -> None:
    credentials = LLMCredentials(api_keys={'gemini': 'test-key'})

    with patch(
        'chatbot.src.service.llm.model.factory._LLM_PROVIDERS',
        {},
    ):
        with pytest.raises(LLMUnsupportedProviderException):
            create_chat_model(_model_spec(), credentials)
