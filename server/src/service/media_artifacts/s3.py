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
from server.src.dto.request.attachment import Attachment
from server.src.exception.aws_exception import S3Exception
from server.src.exception.base import AppError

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

    def upload_media_artifact(self, media_artifact: Attachment, key: str) -> None:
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
            logging.error(
                f'S3Client: invalid credentials for {operation}. error: {exc}'
            )
            raise S3Exception('Internal error. Please try again later.') from exc

        except ParamValidationError as exc:
            logging.error(f'S3Client: invalid parameters for {operation}. error: {exc}')
            raise S3Exception('Internal error. Please try again later.') from exc

        except (
            EndpointConnectionError,
            ConnectTimeoutError,
            ReadTimeoutError,
            ConnectionClosedError,
        ) as exc:
            logging.error(
                f'S3Client: {operation} failed due to connection issues. error: {exc}'
            )
            raise S3Exception('Internal error. Please try again later.') from exc

        except (ClientError, BotoCoreError) as exc:
            logging.error(
                f'S3Client: {operation} failed due to AWS API error. error: {exc}'
            )
            raise S3Exception('Internal error. Please try again later.') from exc

        except Exception as exc:
            logging.error(f'S3Client: {operation} failed with unexpected error: {exc}')
            raise S3Exception('Internal error. Please try again later.') from exc
