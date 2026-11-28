from unittest.mock import MagicMock

import pytest
from langchain_core.language_models.chat_models import BaseChatModel

from chatbot.src.exception.llm_exception import LLMUnsupportedChainException
from chatbot.src.service.llm.chain.base import ChainFactory, ChainType


def test_create_returns_built_chain() -> None:
    model = MagicMock(spec=BaseChatModel)
    builder = MagicMock()
    expected_chain = MagicMock()
    builder.build.return_value = expected_chain
    factory = ChainFactory({ChainType.SIMPLE_CHAIN: builder})

    chain = factory.create(ChainType.SIMPLE_CHAIN, model)

    assert chain is expected_chain
    builder.build.assert_called_once_with(model)


def test_create_raises_for_unsupported_chain_type() -> None:
    factory = ChainFactory({})

    with pytest.raises(LLMUnsupportedChainException):
        factory.create(ChainType.SIMPLE_CHAIN, MagicMock(spec=BaseChatModel))
