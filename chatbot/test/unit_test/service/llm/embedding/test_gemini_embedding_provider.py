from unittest.mock import MagicMock, patch

from pydantic import SecretStr

from chatbot.src.service.llm.credentials import LLMCredentials
from chatbot.src.service.llm.embedding.model_spec import (
    EmbeddingModelProvider,
    EmbeddingModelSpec,
    GeminiEmbeddingModel,
)
from chatbot.src.service.llm.embedding.provider.gemini import (
    GeminiEmbeddingModelProvider,
)


def test_build_embedding_model_creates_google_generative_ai_embeddings() -> None:
    spec = EmbeddingModelSpec(
        provider=EmbeddingModelProvider.GEMINI,
        model=GeminiEmbeddingModel.GEMINI_001,
    )
    credentials = LLMCredentials(api_keys={'gemini': 'secret-key'})
    mock_embeddings = MagicMock()

    with patch(
        'chatbot.src.service.llm.embedding.provider.gemini.GoogleGenerativeAIEmbeddings',
        return_value=mock_embeddings,
    ) as mock_cls:
        embeddings = GeminiEmbeddingModelProvider().build_embedding_model(
            spec,
            credentials,
        )

    assert embeddings is mock_embeddings
    mock_cls.assert_called_once_with(
        model='gemini-embedding-001',
        api_key=SecretStr('secret-key'),
    )
