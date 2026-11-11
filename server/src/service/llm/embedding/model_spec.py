from enum import Enum
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class EmbeddingModelProvider(str, Enum):
    """Registered vendors for text embedding models."""

    GEMINI = 'gemini'


class GeminiEmbeddingModel(str, Enum):
    """Gemini embedding model identifiers passed to the API."""

    GEMINI_001 = 'gemini-embedding-001'
    GEMINI_2 = 'gemini-embedding-2'


class EmbeddingModelSpec(BaseModel):
    r"""Configuration for constructing a LangChain ``Embeddings`` client.

    Attributes:
        provider: Embedding vendor (API key lookup).
        model: Gemini embedding model id (output dimension must match pgvector).
    """

    provider: EmbeddingModelProvider = Field(
        ...,
        description='Embedding vendor, e.g. gemini.',
    )
    model: GeminiEmbeddingModel = Field(
        ...,
        description='Provider model id, e.g. gemini-embedding-001.',
    )

    @classmethod
    def from_yaml(cls, path: Path) -> 'EmbeddingModelSpec':
        r"""Load a spec from a YAML file with ``provider`` and ``model`` keys.

        Args:
            path (Path): YAML file path.

        Returns:
            EmbeddingModelSpec: Validated spec.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            ValueError: If the file is not a mapping or a value is not a
                supported provider or model.
        """
        with path.open(encoding='utf-8') as file:
            raw = yaml.safe_load(file)
        if not isinstance(raw, dict):
            raise ValueError(f'Embedding config {path} must be a YAML mapping.')
        return cls.model_validate(raw)
