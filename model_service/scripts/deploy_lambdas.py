"""Create or update every registered Lambda function."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import boto3
from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODEL_SERVICE_ROOT = Path(__file__).resolve().parents[1]
_ENV_FILE = _MODEL_SERVICE_ROOT / '.env'
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from model_service.src.service.aws_lambda.deployer import LambdaDeployer  # noqa: E402
from model_service.src.service.aws_lambda.registry import (  # noqa: E402
    DEFAULT_LAMBDA_REGISTRY,
)


def main() -> None:
    """Deploy each ``@register_lambda`` definition using ``model_service/.env``."""
    load_dotenv(_ENV_FILE, override=True)
    region = os.getenv('AWS_REGION', '').strip()
    if not region:
        raise RuntimeError(f'AWS_REGION is missing from {_ENV_FILE}')

    definitions = DEFAULT_LAMBDA_REGISTRY.get_registered()
    if not definitions:
        raise RuntimeError('No Lambda definitions are registered')

    deployer = LambdaDeployer(boto3.client('lambda', region_name=region))
    for definition in definitions:
        print(deployer.deploy(definition))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'Failed to deploy Lambdas: {exc}', file=sys.stderr)
        raise SystemExit(1) from exc
