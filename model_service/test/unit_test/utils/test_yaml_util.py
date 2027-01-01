from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from model_service.src.utils.yaml_util import load_config


class SampleConfig(BaseModel):
    name: str
    count: int


def test_load_config_validates_yaml(tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text('name: demo\ncount: 2\n', encoding='utf-8')

    loaded = load_config(config_path, SampleConfig)

    assert loaded == SampleConfig(name='demo', count=2)


def test_load_config_rejects_invalid_yaml_shape(tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    config_path.write_text('name: demo\n', encoding='utf-8')

    with pytest.raises(ValidationError):
        load_config(config_path, SampleConfig)
