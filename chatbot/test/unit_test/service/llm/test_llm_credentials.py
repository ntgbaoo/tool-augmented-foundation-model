from unittest.mock import MagicMock

from chatbot.src.service.llm.credentials import LLMCredentials
from chatbot.src.service.llm.model.model_spec import LLMModelProvider


def test_from_global_config_loads_gemini_api_key() -> None:
    global_config = MagicMock()
    global_config.llm_api_key_vault = {'gemini': 'test-key'}

    credentials = LLMCredentials.from_global_config(global_config)

    assert credentials.get_api_key(LLMModelProvider.GEMINI) == 'test-key'


def test_get_api_key_returns_empty_string_for_missing_key() -> None:
    credentials = LLMCredentials(api_keys={})

    assert credentials.get_api_key(LLMModelProvider.GEMINI) == ''
