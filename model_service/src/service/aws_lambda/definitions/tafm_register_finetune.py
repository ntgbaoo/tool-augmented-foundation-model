"""Deploy configuration for the fine-tune register Lambda."""

import os
from pathlib import Path

from model_service.src.service.aws_lambda.base import (
    LAMBDA_SCRIPT_DIR,
    LambdaDefinition,
)
from model_service.src.service.aws_lambda.registry import register_lambda

_DEFAULT_INFERENCE_IMAGE = (
    '763104351884.dkr.ecr.us-east-1.amazonaws.com/'
    'huggingface-pytorch-inference:2.6.0-transformers4.51.3-cpu-py312-ubuntu22.04'
)


@register_lambda
class TafmRegisterFinetuneLambda(LambdaDefinition):
    """Registers a completed SageMaker fine-tune job in Model Registry."""

    @classmethod
    def handler_script(cls) -> Path:
        return LAMBDA_SCRIPT_DIR / 'tafm_register_finetune.py'

    @classmethod
    def role_arn(cls) -> str:
        return cls.required_env('LAMBDA_REGISTER_ROLE_ARN')

    @classmethod
    def environment(cls) -> dict[str, str]:
        return {
            'INFERENCE_IMAGE': os.getenv(
                'LAMBDA_REGISTER_INFERENCE_IMAGE',
                _DEFAULT_INFERENCE_IMAGE,
            )
        }
