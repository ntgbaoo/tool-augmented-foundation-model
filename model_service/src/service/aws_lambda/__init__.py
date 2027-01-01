"""Lambda definition registry and deploy helpers."""

from model_service.src.service.aws_lambda.registry import (
    DEFAULT_LAMBDA_REGISTRY,
    register_lambda,
)

__all__ = ['DEFAULT_LAMBDA_REGISTRY', 'register_lambda']
