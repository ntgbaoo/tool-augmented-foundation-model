from pathlib import Path

import pytest
from pydantic import ValidationError

from chatbot.src.service.llm.embedding.model_spec import (
    EmbeddingModelProvider,
    EmbeddingModelSpec,
    GeminiEmbeddingModel,
)


def test_from_yaml_loads_provider_and_model(tmp_path: Path) -> None:
    path = tmp_path / 'embedding.yaml'
    path.write_text('provider: gemini\nmodel: gemini-embedding-001\n', encoding='utf-8')

    spec = EmbeddingModelSpec.from_yaml(path)

    assert spec.provider == EmbeddingModelProvider.GEMINI
    assert spec.model == GeminiEmbeddingModel.GEMINI_001


def test_from_yaml_raises_when_file_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        EmbeddingModelSpec.from_yaml(tmp_path / 'missing.yaml')


def test_from_yaml_raises_when_not_a_mapping(tmp_path: Path) -> None:
    path = tmp_path / 'embedding.yaml'
    path.write_text('- gemini\n', encoding='utf-8')

    with pytest.raises(ValueError, match='must be a YAML mapping'):
        EmbeddingModelSpec.from_yaml(path)


def test_from_yaml_raises_for_unknown_model(tmp_path: Path) -> None:
    path = tmp_path / 'embedding.yaml'
    path.write_text('provider: gemini\nmodel: not-a-model\n', encoding='utf-8')

    with pytest.raises(ValidationError):
        EmbeddingModelSpec.from_yaml(path)
