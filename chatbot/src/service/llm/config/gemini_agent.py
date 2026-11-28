from chatbot.src.service.llm.chain.base import ChainType
from chatbot.src.service.llm.config.register import (
    AgentRuntimeConfiguration,
    register_agent_runtime_config,
)
from chatbot.src.service.llm.model.model_spec import (
    GeminiModel,
    LLMModelProvider,
    LLMModelSpec,
)


@register_agent_runtime_config('gemini_simple_chain')
class GeminiAgentConfig(AgentRuntimeConfiguration):
    """Gemini agent configuration.

    Attributes:
        model_spec: The model specification.
        chain_type: The chain type.
    """

    model_spec: LLMModelSpec = LLMModelSpec(
        provider=LLMModelProvider.GEMINI,
        model_name=GeminiModel.GEMINI_3_1_FLASH_LITE,
        temperature=0.2,
        max_tokens=1000,
    )
    chain_type: ChainType = ChainType.SIMPLE_CHAIN
