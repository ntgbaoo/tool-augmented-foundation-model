import logging
from abc import ABC, abstractmethod
from enum import Enum

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable
from server.src.exception.llm_exception import LLMUnsupportedChainException


class ChainType(Enum):
    r"""Chain types for the application."""

    SIMPLE_CHAIN = 'simple_chain'


class BaseChainBuilder(ABC):
    r"""Base class for chain builders."""

    @abstractmethod
    def build(self, model: BaseChatModel) -> Runnable[dict, str]:
        """Build a runnable mapping chain inputs to response text."""


class ChainFactory:
    r"""Factory for creating chains."""

    def __init__(self, builders: dict[ChainType, BaseChainBuilder]):
        self._builders = builders

    def create(
        self, chain_type: ChainType, model: BaseChatModel
    ) -> Runnable[dict, str]:
        r"""Create a chain.

        Args:
            chain_type: The type of chain to create.
            model: The model to use for the chain.

        Returns:
            A runnable mapping chain inputs to response text.

        Raises:
            LLMUnsupportedChainException: If the chain type is not supported.
        """
        if chain_type not in self._builders:
            logging.error(f'ChainFactory: Unsupported chain: {chain_type}')
            raise LLMUnsupportedChainException(
                f'Internal server error. Please try again later.'
            )

        return self._builders[chain_type].build(model)
