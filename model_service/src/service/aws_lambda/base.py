"""Base definition for a deployable Lambda function."""

import os
from abc import ABC, abstractmethod
from pathlib import Path

LAMBDA_SCRIPT_DIR = Path(__file__).resolve().parent / 'script'


class LambdaDefinition(ABC):
    """Configuration for one Lambda function and its handler script."""

    runtime: str = 'python3.11'
    timeout_seconds: int = 60
    memory_mb: int = 256

    @classmethod
    @abstractmethod
    def handler_script(cls) -> Path:
        """Return the local handler script deployed to Lambda."""
        ...

    @classmethod
    def function_name(cls) -> str:
        """Return the AWS function name, matching the handler file stem."""
        return cls.handler_script().stem

    @classmethod
    def handler(cls) -> str:
        """Return the Lambda handler path ``module.handler``."""
        return f'{cls.function_name()}.handler'

    @classmethod
    @abstractmethod
    def role_arn(cls) -> str:
        """Return the execution role ARN for this function."""
        ...

    @classmethod
    def environment(cls) -> dict[str, str]:
        """Return Lambda environment variables."""
        return {}

    @classmethod
    def required_env(cls, name: str) -> str:
        """Return a required environment variable or raise."""
        value = os.getenv(name, '').strip()
        if not value:
            raise RuntimeError(f'{name} is missing from the environment')
        return value
