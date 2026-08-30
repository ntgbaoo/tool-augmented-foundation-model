from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from server.src.exception.llm_exception import (
    LLMProviderException,
    LLMUnsupportedChainException,
)
from server.src.service.llm.chain.base import ChainType
from server.src.service.llm.llm_service import LLMService
from server.src.service.llm.model.model_hyperparameters import ModelProvider, ModelSpec
from server.src.service.llm.prompt_templates.system_prompt import SYSTEM_PROMPT


def _model_spec() -> ModelSpec:
    return ModelSpec(
        provider=ModelProvider.GEMINI,
        model_name='gemini-3.1-flash-lite',
        temperature=0.7,
    )


def test_generate_response_returns_chain_output() -> None:
    credentials = MagicMock()
    chain_factory = MagicMock()
    mock_model = MagicMock()
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = 'generated text'
    chain_factory.create.return_value = mock_chain

    service = LLMService(credentials, chain_factory)

    with patch(
        'server.src.service.llm.llm_service.create_chat_model',
        return_value=mock_model,
    ) as mock_create_model:
        result = service.generate_response(
            'hello',
            _model_spec(),
            ChainType.SIMPLE_CHAIN,
        )

    assert result == 'generated text'
    mock_create_model.assert_called_once_with(_model_spec(), credentials)
    chain_factory.create.assert_called_once_with(ChainType.SIMPLE_CHAIN, mock_model)
    mock_chain.invoke.assert_called_once_with({'input': 'hello'})


def test_generate_response_reraises_app_error() -> None:
    credentials = MagicMock()
    chain_factory = MagicMock()
    chain_factory.create.return_value = MagicMock()
    chain_factory.create.return_value.invoke.side_effect = LLMUnsupportedChainException(
        'unsupported chain',
    )

    service = LLMService(credentials, chain_factory)

    with patch(
        'server.src.service.llm.llm_service.create_chat_model', return_value=MagicMock()
    ):
        with pytest.raises(LLMUnsupportedChainException):
            service.generate_response('hello', _model_spec(), ChainType.SIMPLE_CHAIN)


def test_generate_agent_response_returns_agent_output() -> None:
    credentials = MagicMock()
    chain_factory = MagicMock()
    mock_model = MagicMock()
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {
        'messages': [AIMessage(content='agent reply')],
    }
    mock_tools = [MagicMock()]

    service = LLMService(credentials, chain_factory)

    with (
        patch(
            'server.src.service.llm.llm_service.create_chat_model',
            return_value=mock_model,
        ) as mock_create_model,
        patch(
            'server.src.service.llm.llm_service.create_agent',
            return_value=mock_agent,
        ) as mock_create_agent,
    ):
        result = service.generate_agent_response(
            'hello',
            _model_spec(),
            mock_tools,
        )

    assert result == 'agent reply'
    mock_create_model.assert_called_once_with(_model_spec(), credentials)
    mock_create_agent.assert_called_once_with(
        mock_model,
        tools=mock_tools,
        system_prompt=SYSTEM_PROMPT,
    )
    mock_agent.invoke.assert_called_once_with(
        {'messages': [HumanMessage(content='hello')]},
    )


def test_generate_agent_response_wraps_unexpected_errors() -> None:
    credentials = MagicMock()
    chain_factory = MagicMock()
    mock_agent = MagicMock()
    mock_agent.invoke.side_effect = RuntimeError('agent down')

    service = LLMService(credentials, chain_factory)

    with (
        patch(
            'server.src.service.llm.llm_service.create_chat_model',
            return_value=MagicMock(),
        ),
        patch(
            'server.src.service.llm.llm_service.create_agent',
            return_value=mock_agent,
        ),
    ):
        with pytest.raises(
            LLMProviderException,
            match='LLMService: Exception occurred for agent prompt',
        ):
            service.generate_agent_response('hello', _model_spec(), [])


def test_generate_response_wraps_unexpected_errors() -> None:
    credentials = MagicMock()
    chain_factory = MagicMock()
    chain_factory.create.return_value = MagicMock()
    chain_factory.create.return_value.invoke.side_effect = RuntimeError('provider down')

    service = LLMService(credentials, chain_factory)

    with patch(
        'server.src.service.llm.llm_service.create_chat_model', return_value=MagicMock()
    ):
        with pytest.raises(
            LLMProviderException, match='LLMService: Exception occurred for prompt'
        ):
            service.generate_response('hello', _model_spec(), ChainType.SIMPLE_CHAIN)
