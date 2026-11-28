from unittest.mock import MagicMock, patch

import pytest

from chatbot.src.exception.llm_exception import (
    EmbeddingModelUnsupportedProviderException,
)
from chatbot.src.service.llm.credentials import LLMCredentials
from chatbot.src.service.llm.embedding.factory import create_embeddings
from chatbot.src.service.llm.embedding.model_spec import (
    EmbeddingModelProvider,
    EmbeddingModelSpec,
    GeminiEmbeddingModel,
)


def _spec() -> EmbeddingModelSpec:
    return EmbeddingModelSpec(
        provider=EmbeddingModelProvider.GEMINI,
        model=GeminiEmbeddingModel.GEMINI_001,
    )


def test_create_embeddings_delegates_to_registered_provider() -> None:
    import chatbot.src.service.llm.embedding.provider.gemini  # noqa: F401

    credentials = LLMCredentials(api_keys={'gemini': 'test-key'})
    mock_embeddings = MagicMock()
    mock_provider = MagicMock()
    mock_provider.build_embedding_model.return_value = mock_embeddings

    with patch.dict(
        'chatbot.src.service.llm.embedding.factory._EMBEDDING_MODELS',
        {EmbeddingModelProvider.GEMINI: mock_provider},
    ):
        embeddings = create_embeddings(_spec(), credentials)

    assert embeddings is mock_embeddings
    mock_provider.build_embedding_model.assert_called_once_with(_spec(), credentials)


def test_create_embeddings_raises_for_unsupported_provider() -> None:
    import chatbot.src.service.llm.embedding.provider.gemini  # noqa: F401

    credentials = LLMCredentials(api_keys={'gemini': 'test-key'})

    with patch.dict(
        'chatbot.src.service.llm.embedding.factory._EMBEDDING_MODELS',
        {},
        clear=True,
    ):
        with pytest.raises(EmbeddingModelUnsupportedProviderException):
            create_embeddings(_spec(), credentials)
