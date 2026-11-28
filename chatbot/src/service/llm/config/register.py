from collections.abc import Callable

from pydantic import BaseModel, ConfigDict

from chatbot.src.exception.llm_exception import LLMUnknownAgentRuntimeConfigException
from chatbot.src.service.llm.chain.base import ChainType
from chatbot.src.service.llm.model.model_spec import LLMModelSpec


class AgentRuntimeConfiguration(BaseModel):
    """Agent runtime configuration.

    Attributes:
        model_spec: The model specification.
        chain_type: The chain type to use for inference.
    """

    model_config = ConfigDict(frozen=True)

    model_spec: LLMModelSpec
    chain_type: ChainType


AgentRuntimeConfigFactory = Callable[[], AgentRuntimeConfiguration]


class AgentRuntimeConfigRegistry:
    """Registry of named agent runtime configurations."""

    def __init__(self) -> None:
        self._configs: dict[str, AgentRuntimeConfiguration] = {}

    def register(self, name: str, config: AgentRuntimeConfiguration) -> None:
        if name in self._configs:
            raise ValueError(
                f'Agent runtime configuration already registered: {name}',
            )
        self._configs[name] = config

    def get(self, name: str) -> AgentRuntimeConfiguration:
        try:
            return self._configs[name]
        except KeyError as exc:
            raise LLMUnknownAgentRuntimeConfigException(
                f'AgentRuntimeConfigRegistry: Unknown configuration: {name}',
            ) from exc

    def names(self) -> frozenset[str]:
        return frozenset(self._configs)

    def register_factory(
        self,
        name: str,
        factory: AgentRuntimeConfigFactory,
    ) -> AgentRuntimeConfigFactory:
        self.register(name, factory())
        return factory


DEFAULT_AGENT_RUNTIME_CONFIG_REGISTRY = AgentRuntimeConfigRegistry()


def register_agent_runtime_config(
    name: str,
) -> Callable[[AgentRuntimeConfigFactory], AgentRuntimeConfigFactory]:
    """Register an agent runtime configuration under a unique name.

    Example:
        @register_agent_runtime_config('gemini-flash-lite')
        def gemini_flash_lite() -> AgentRuntimeConfiguration:
            return AgentRuntimeConfiguration(
                model_spec=LLMModelSpec(...),
                chain_type=ChainType.SIMPLE_CHAIN,
            )
    """

    def decorator(
        factory: AgentRuntimeConfigFactory,
    ) -> AgentRuntimeConfigFactory:
        DEFAULT_AGENT_RUNTIME_CONFIG_REGISTRY.register_factory(name, factory)
        return factory

    return decorator


def get_agent_runtime_config(name: str) -> AgentRuntimeConfiguration:
    """Return a registered agent runtime configuration by name."""
    return DEFAULT_AGENT_RUNTIME_CONFIG_REGISTRY.get(name)


def list_agent_runtime_config_names() -> frozenset[str]:
    """Return the names of all registered agent runtime configurations."""
    return DEFAULT_AGENT_RUNTIME_CONFIG_REGISTRY.names()
