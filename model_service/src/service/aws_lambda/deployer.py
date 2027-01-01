"""Create or update registered Lambda functions from local handler scripts."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

from botocore.exceptions import ClientError

from model_service.src.service.aws_lambda.base import LambdaDefinition


class LambdaDeployer:
    """Deploys one Lambda definition to AWS."""

    def __init__(self, client: Any) -> None:
        self._client = client

    def deploy(self, definition: type[LambdaDefinition]) -> str:
        """Create or update ``definition`` and return a status message."""
        handler_script = definition.handler_script()
        if not handler_script.is_file():
            raise FileNotFoundError(f'Lambda handler not found: {handler_script}')

        function_name = definition.function_name()
        zip_bytes = self._build_zip(handler_script)
        environment = {'Variables': definition.environment()}

        if self._function_exists(function_name):
            self._update_function(definition, zip_bytes, environment)
            return f'Updated Lambda function {function_name}'

        self._client.create_function(
            FunctionName=function_name,
            Runtime=definition.runtime,
            Role=definition.role_arn(),
            Handler=definition.handler(),
            Code={'ZipFile': zip_bytes},
            Timeout=definition.timeout_seconds,
            MemorySize=definition.memory_mb,
            Environment=environment,
            Publish=True,
        )
        self._client.get_waiter('function_active_v2').wait(FunctionName=function_name)
        return f'Created Lambda function {function_name}'

    def _function_exists(self, function_name: str) -> bool:
        try:
            self._client.get_function(FunctionName=function_name)
            return True
        except ClientError as exc:
            if exc.response['Error']['Code'] == 'ResourceNotFoundException':
                return False
            raise

    def _update_function(
        self,
        definition: type[LambdaDefinition],
        zip_bytes: bytes,
        environment: dict[str, dict[str, str]],
    ) -> None:
        function_name = definition.function_name()
        self._client.update_function_code(
            FunctionName=function_name,
            ZipFile=zip_bytes,
            Publish=True,
        )
        self._client.get_waiter('function_updated_v2').wait(FunctionName=function_name)
        self._client.update_function_configuration(
            FunctionName=function_name,
            Role=definition.role_arn(),
            Handler=definition.handler(),
            Runtime=definition.runtime,
            Timeout=definition.timeout_seconds,
            MemorySize=definition.memory_mb,
            Environment=environment,
        )
        self._client.get_waiter('function_updated_v2').wait(FunctionName=function_name)

    @staticmethod
    def _build_zip(handler_script: Path) -> bytes:
        buffer = io.BytesIO()
        with zipfile.ZipFile(
            buffer,
            'w',
            compression=zipfile.ZIP_DEFLATED,
        ) as archive:
            archive.write(handler_script, arcname=handler_script.name)
        return buffer.getvalue()
