"""Import Lambda definitions so ``@register_lambda`` runs."""

from model_service.src.service.aws_lambda.definitions.tafm_register_finetune import (
    TafmRegisterFinetuneLambda,
)

__all__ = ['TafmRegisterFinetuneLambda']
