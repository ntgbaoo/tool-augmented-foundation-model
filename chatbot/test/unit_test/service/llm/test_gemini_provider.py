from unittest.mock import MagicMock, patch

from chatbot.src.service.llm.credentials import LLMCredentials
from chatbot.src.service.llm.model.model_spec import LLMModelProvider, LLMModelSpec
from chatbot.src.service.llm.model.providers.gemini import GeminiLLMProvider


def test_build_model_creates_chat_google_generative_ai() -> None:
    spec = LLMModelSpec(
        provider=LLMModelProvider.GEMINI,
        model_name='gemini-3.1-flash-lite',
        temperature=0.5,
        max_tokens=256,
    )
    credentials = LLMCredentials(api_keys={'gemini': 'secret-key'})
    mock_model = MagicMock()

    with patch(
        'chatbot.src.service.llm.model.providers.gemini.ChatGoogleGenerativeAI',
        return_value=mock_model,
    ) as mock_chat_cls:
        model = GeminiLLMProvider().build_model(spec, credentials)

    assert model is mock_model
    mock_chat_cls.assert_called_once_with(
        model='gemini-3.1-flash-lite',
        google_api_key='secret-key',
        temperature=0.5,
        max_output_tokens=256,
    )
