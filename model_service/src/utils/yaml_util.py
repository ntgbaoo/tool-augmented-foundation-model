from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel

TModel = TypeVar('TModel', bound=BaseModel)


def load_config(file_path: Path, model: type[TModel]) -> TModel:
    """Load a YAML file and validate it against a Pydantic model.

    Args:
        file_path: Path to the YAML config file.
        model: Pydantic model used to validate the loaded mapping.

    Returns:
        TModel: Validated config instance.
    """
    with file_path.open('r', encoding='utf-8') as f:
        raw_data = yaml.safe_load(f)

    return model.model_validate(raw_data)
