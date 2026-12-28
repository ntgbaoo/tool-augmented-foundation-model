"""Import model modules so ``@register_model`` runs before schema unions are built."""

from model_service.src.service.model.model_definition.efficientnet.EfficientNet import (
    EfficientNet,
)

__all__ = ['EfficientNet']
