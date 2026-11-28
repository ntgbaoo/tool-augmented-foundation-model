from dataclasses import dataclass

from chatbot.src.global_config import GlobalConfig
from chatbot.src.service.llm.model.model_spec import LLMModelProvider


@dataclass(frozen=True)
class LLMCredentials:
    """r
    Provider API keys for LLM integrations.

    This class is responsible for storing and managing the API keys for the LLM integrations.

    The API keys are stored in a dictionary with the model provider as the key and the API key as the value.

    The API keys are loaded from the global configuration.
    """

    api_keys: dict[str, str]

    @classmethod
    def from_global_config(cls, global_config: GlobalConfig) -> 'LLMCredentials':
        return cls(api_keys=dict(global_config.llm_api_key_vault))

    def get_api_key(self, provider: LLMModelProvider) -> str:
        return self.api_keys.get(provider.value, '')
