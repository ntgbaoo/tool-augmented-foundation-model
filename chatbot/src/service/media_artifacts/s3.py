import asyncio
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

from chatbot.src.dto.request.media import Media
from chatbot.src.exception.aws_exception import S3Exception
from chatbot.src.exception.base import AppError

T = TypeVar('T')


class S3Client:
    """S3 client for uploading media artifacts.

    This handles all types of media artifacts, including images, audio, and csv files on S3.
    """

    def __init__(self, bucket_name: str, region_name: str):
        self._bucket_name = bucket_name
        self._region_name = region_name
        self._s3_client = self._try_catch(
            'client initialization',
            lambda: boto3.client('s3', region_name=region_name),
        )

    def upload_media_artifact(self, media_artifact: Media, key: str) -> None:
        r"""Upload a media artifact to S3.

        Args:
            media_artifact: The media artifact to upload.
            key: The key to upload the media artifact to.

        Returns:
            The URL of the uploaded media artifact.
        """
        logging.info(
            f'S3Client: uploading {media_artifact.content_type}({media_artifact.kind}) artifact to {key}'
        )
        self._try_catch(
            'upload artifact',
            lambda: self._s3_client.put_object(
                Bucket=self._bucket_name,
                Key=key,
                Body=media_artifact.data,
                ContentType=media_artifact.content_type,
            ),
        )

    async def upload_media_artifact_async(
        self, media_artifact: Media, key: str
    ) -> None:
        r"""Upload a media artifact to S3 without blocking the event loop.

        Args:
            media_artifact (Media): The media artifact to upload.
            key (str): The S3 object key.

        Raises:
            S3Exception: If the upload fails due to AWS or connectivity errors.
        """
        logging.info(
            f'S3Client: async uploading {media_artifact.content_type}({media_artifact.kind}) artifact to {key}'
        )
        await self._try_catch_async(
            'upload artifact',
            lambda: self._s3_client.put_object(
                Bucket=self._bucket_name,
                Key=key,
                Body=media_artifact.data,
                ContentType=media_artifact.content_type,
            ),
        )

    def presigned_get_url(self, key: str, expires_in: int = 3600) -> str:
        r"""Generate a presigned URL for getting an object from S3.

        Args:
            key: The key of the object to get.
            expires_in: The number of seconds the URL should be valid for.

        Returns:
            The presigned URL.
        """
        logging.info(
            f'S3Client: generating presigned URL for {key} with expires in {expires_in} seconds'
        )
        return self._try_catch(
            'presigned URL generation',
            lambda: self._s3_client.generate_presigned_url(
                'get_object',
                Params={'Bucket': self._bucket_name, 'Key': key},
                ExpiresIn=expires_in,
            ),
        )

    async def presigned_get_url_async(self, key: str, expires_in: int = 3600) -> str:
        r"""Generate a presigned GET URL asynchronously.

        Args:
            key (str): The key of the object to get.
            expires_in (int): The number of seconds the URL should be valid for.

        Returns:
            str: The presigned URL.

        Raises:
            S3Exception: If URL generation fails due to AWS or connectivity errors.
        """
        return await self._try_catch_async(
            'presigned URL generation',
            lambda: self._s3_client.generate_presigned_url(
                'get_object',
                Params={'Bucket': self._bucket_name, 'Key': key},
                ExpiresIn=expires_in,
            ),
        )

    async def _try_catch_async(self, operation: str, action: Callable[[], T]) -> T:
        return await asyncio.to_thread(self._try_catch, operation, action)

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
