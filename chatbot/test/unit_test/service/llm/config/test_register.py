from unittest.mock import patch

import pytest

from chatbot.src.exception.llm_exception import LLMUnknownAgentRuntimeConfigException
from chatbot.src.service.llm.chain.base import ChainType
from chatbot.src.service.llm.config.register import (
    AgentRuntimeConfigRegistry,
    AgentRuntimeConfiguration,
    get_agent_runtime_config,
    list_agent_runtime_config_names,
    register_agent_runtime_config,
)
from chatbot.src.service.llm.model.model_spec import LLMModelProvider, LLMModelSpec


def _agent_runtime_config() -> AgentRuntimeConfiguration:
    return AgentRuntimeConfiguration(
        model_spec=LLMModelSpec(
            provider=LLMModelProvider.GEMINI,
            model_name='gemini-3.1-flash-lite',
            temperature=0.2,
            max_tokens=1000,
        ),
        chain_type=ChainType.SIMPLE_CHAIN,
    )


def test_register_and_get_returns_config() -> None:
    registry = AgentRuntimeConfigRegistry()
    config = _agent_runtime_config()

    registry.register('test-profile', config)

    assert registry.get('test-profile') is config
    assert registry.names() == frozenset({'test-profile'})


def test_register_raises_for_duplicate_name() -> None:
    registry = AgentRuntimeConfigRegistry()
    config = _agent_runtime_config()

    registry.register('duplicate-profile', config)

    with pytest.raises(ValueError, match='already registered'):
        registry.register('duplicate-profile', config)


def test_get_raises_for_unknown_name() -> None:
    registry = AgentRuntimeConfigRegistry()

    with pytest.raises(LLMUnknownAgentRuntimeConfigException):
        registry.get('missing-profile')


def test_register_factory_registers_config_from_callable() -> None:
    registry = AgentRuntimeConfigRegistry()
    config = _agent_runtime_config()

    registry.register_factory('factory-profile', lambda: config)

    assert registry.get('factory-profile') is config


def test_register_agent_runtime_config_decorator_registers_profile() -> None:
    registry = AgentRuntimeConfigRegistry()
    config = _agent_runtime_config()

    with patch(
        'chatbot.src.service.llm.config.register.DEFAULT_AGENT_RUNTIME_CONFIG_REGISTRY',
        registry,
    ):

        @register_agent_runtime_config('decorated-profile')
        def decorated_profile() -> AgentRuntimeConfiguration:
            return config

        assert decorated_profile() is config
        assert get_agent_runtime_config('decorated-profile') is config
        assert list_agent_runtime_config_names() == frozenset({'decorated-profile'})
