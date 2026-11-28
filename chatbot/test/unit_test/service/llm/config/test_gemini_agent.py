import chatbot.src.service.llm.config.gemini_agent  # noqa: F401
from chatbot.src.service.llm.chain.base import ChainType
from chatbot.src.service.llm.config.register import get_agent_runtime_config
from chatbot.src.service.llm.model.model_spec import (
    GeminiModel,
    LLMModelProvider,
)


def test_gemini_simple_chain_profile_is_registered() -> None:
    config = get_agent_runtime_config('gemini_simple_chain')

    assert config.chain_type == ChainType.SIMPLE_CHAIN
    assert config.model_spec.provider == LLMModelProvider.GEMINI
    assert config.model_spec.model_name == GeminiModel.GEMINI_3_1_FLASH_LITE
    assert config.model_spec.temperature == 0.2
    assert config.model_spec.max_tokens == 1000
