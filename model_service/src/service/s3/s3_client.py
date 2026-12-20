import logging
from collections.abc import Callable
from typing import TypeVar

import boto3
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    NoCredentialsError,
    ParamValidationError,
    PartialCredentialsError,
    ReadTimeoutError,
)

from model_service.src.exception.aws_exception import S3Exception
from model_service.src.exception.base import AppError

T = TypeVar('T')


class S3Client:
    """S3 client for reading objects used by model inference."""

    def __init__(self, bucket_name: str, region_name: str) -> None:
        self._bucket_name = bucket_name
        self._region_name = region_name
        self._s3_client = self._try_catch(
            'client initialization',
            lambda: boto3.client('s3', region_name=region_name),
        )

    def get_object_bytes(self, key: str, bucket_name: str | None = None) -> bytes:
        r"""Download an object body from S3.

        Args:
            key: Object key inside the bucket.
            bucket_name: Bucket to read from. Defaults to the bucket this client
                was constructed with.

        Returns:
            The raw object bytes.

        Raises:
            S3Exception: If the key is empty or the download fails.
        """
        bucket = bucket_name or self._bucket_name
        if not key:
            raise S3Exception('S3Client: object key is empty.')

        logging.info('S3Client: downloading s3://%s/%s', bucket, key)

        def _download() -> bytes:
            response = self._s3_client.get_object(Bucket=bucket, Key=key)
            body = response['Body']
            try:
                return body.read()
            finally:
                body.close()

        return self._try_catch('get object', _download)

    def _try_catch(self, operation: str, action: Callable[[], T]) -> T:
        r"""Try to execute the action and catch any exceptions.

        Args:
            operation: The operation being performed.
            action: The action to perform.

        Returns:
            The result of the action.
        """
        try:
            return action()
        except AppError:
            raise

        except (NoCredentialsError, PartialCredentialsError) as exc:
            raise S3Exception(
                f'S3Client: invalid credentials for {operation}. error: {exc}',
            ) from exc

        except ParamValidationError as exc:
            raise S3Exception(
                f'S3Client: invalid parameters for {operation}. error: {exc}',
            ) from exc

        except (
            EndpointConnectionError,
            ConnectTimeoutError,
            ReadTimeoutError,
            ConnectionClosedError,
        ) as exc:
            raise S3Exception(
                f'S3Client: {operation} failed due to connection issues. error: {exc}',
            ) from exc

        except (ClientError, BotoCoreError) as exc:
            raise S3Exception(
                f'S3Client: {operation} failed due to AWS API error. error: {exc}',
            ) from exc

        except Exception as exc:
            raise S3Exception(
                f'S3Client: {operation} failed with unexpected error: {exc}',
            ) from exc
