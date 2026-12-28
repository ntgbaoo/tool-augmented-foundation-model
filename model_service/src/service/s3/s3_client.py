import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, TypeVar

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
    """S3 client for reading and uploading objects used by model jobs."""

    def __init__(self, bucket_name: str, region_name: str) -> None:
        self._bucket_name = bucket_name
        self._region_name = region_name
        self._s3_client = self._try_catch(
            's3 client initialization',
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

    def upload_file(self, key: str, source: Path) -> None:
        r"""Upload a local file to S3.

        Args:
            key: Object key inside the bucket.
            source: Local file to upload.

        Raises:
            S3Exception: If the key is empty, the source is not a file, or the
                upload fails.
        """
        if not key or not key.strip():
            raise S3Exception('S3Client: object key is empty.')

        if not source.is_file():
            raise S3Exception(f'S3Client: source is not a file: {source}')

        logging.info(
            'S3Client: uploading %s to s3://%s/%s',
            source,
            self._bucket_name,
            key,
        )

        def _upload() -> None:
            self._s3_client.upload_file(str(source), self._bucket_name, key)

        self._try_catch('upload file', _upload)

    def download_file(self, key: str, dst: Path) -> None:
        """Download one S3 object to a local file.

        Args:
            key: Object key inside the bucket.
            dst: Local destination path. Parent directories are created as needed.
        """
        dst.parent.mkdir(parents=True, exist_ok=True)

        def _execute() -> None:
            self._s3_client.download_file(self._bucket_name, key, str(dst))

        self._try_catch('download file', _execute)

    def download_prefix(self, prefix: str, dst: Path) -> None:
        """Download every object under ``prefix`` into ``dst``.

        Args:
            prefix: S3 key prefix to download.
            dst: Local directory that receives the objects.
        """
        normalized_prefix = self._normalize_prefix(prefix)
        dst.mkdir(parents=True, exist_ok=True)

        def _execute() -> None:
            for item in self._list_prefix_objects(normalized_prefix):
                key = item['Key']
                if key.endswith('/'):
                    continue
                relative = key[len(normalized_prefix) :]
                if not relative:
                    continue
                self.download_file(key, dst / relative)

        self._try_catch('download prefix', _execute)

    def upload_prefix(self, prefix: str, source: Path) -> None:
        """Upload every file under ``source`` to ``prefix``.

        Args:
            prefix: S3 key prefix that receives the files.
            source: Local directory whose files are uploaded.

        Raises:
            S3Exception: If ``source`` is not a directory.
        """
        if not source.is_dir():
            raise S3Exception(f'S3Client: source is not a directory: {source}')

        normalized_prefix = self._normalize_prefix(prefix)

        def _execute() -> None:
            for path in source.rglob('*'):
                if not path.is_file():
                    continue
                relative = path.relative_to(source).as_posix()
                self._s3_client.upload_file(
                    str(path),
                    self._bucket_name,
                    f'{normalized_prefix}{relative}',
                )

        self._try_catch('upload prefix', _execute)

    def delete_prefix(self, prefix: str) -> None:
        """Delete every object under ``prefix``.

        Args:
            prefix: S3 key prefix whose objects are deleted.
        """
        normalized_prefix = self._normalize_prefix(prefix)

        def _execute() -> None:
            keys = [
                {'Key': item['Key']}
                for item in self._list_prefix_objects(normalized_prefix)
            ]
            if not keys:
                return
            for index in range(0, len(keys), 1000):
                self._s3_client.delete_objects(
                    Bucket=self._bucket_name,
                    Delete={'Objects': keys[index : index + 1000]},
                )

        self._try_catch('delete prefix', _execute)

    def get_last_modified(
        self, key: str, bucket_name: Optional[str] = None
    ) -> datetime:
        """Return ``LastModified`` for one S3 object.

        Args:
            key: Object key inside the bucket.
            bucket_name: Bucket to read from. Defaults to this client's bucket.

        Returns:
            datetime: Object last-modified timestamp.

        Raises:
            S3Exception: If ``LastModified`` is missing from the head response.
        """
        bucket_name = bucket_name if bucket_name is not None else self._bucket_name

        def _execute_head_object() -> Dict[str, Any]:
            return self._s3_client.head_object(Bucket=bucket_name, Key=key)

        metadata = self._try_catch('head object', _execute_head_object)
        last_modified = metadata.get('LastModified', None)
        if last_modified is None:
            raise S3Exception(
                "S3Client: LastModified attribute can't be found from "
                's3.head_object response. (potentially API changes)'
            )
        return last_modified

    def get_prefix_last_modified(self, prefix: str) -> datetime:
        """Return the newest ``LastModified`` among objects under ``prefix``.

        Args:
            prefix: S3 key prefix to inspect.

        Returns:
            datetime: Newest last-modified timestamp under the prefix.

        Raises:
            S3Exception: If no objects exist under ``prefix``.
        """
        objects = self._list_prefix_objects(self._normalize_prefix(prefix))
        timestamps = [
            item['LastModified']
            for item in objects
            if item.get('LastModified') is not None
        ]
        if not timestamps:
            raise S3Exception(
                f'S3Client: no objects found under prefix {prefix}',
            )
        return max(timestamps)

    def check_key_exists(self, key: str, bucket_name: Optional[str] = None) -> bool:
        """Return whether one S3 object exists.

        Args:
            key: Object key inside the bucket.
            bucket_name: Bucket to read from. Defaults to this client's bucket.

        Returns:
            bool: ``True`` when the object exists.
        """
        bucket_name = bucket_name if bucket_name is not None else self._bucket_name
        try:
            self._s3_client.head_object(Bucket=bucket_name, Key=key)
            return True
        except ClientError as e:
            error_code = str(e.response['Error']['Code'])
            if error_code in {'404', 'NoSuchKey', 'NotFound'}:
                return False
            raise S3Exception(
                f'S3Client: check key exists failed due to AWS API error. error: {e}',
            ) from e

    def check_prefix_exists(self, prefix: str) -> bool:
        """Return whether any object exists under ``prefix``.

        Args:
            prefix: S3 key prefix to inspect.

        Returns:
            bool: ``True`` when at least one object exists under the prefix.
        """
        return bool(self._list_prefix_objects(self._normalize_prefix(prefix), limit=1))

    def copy_folder(
        self,
        source_key: str,
        dst_key: str,
        bucket_name: Optional[str] = None,
    ) -> None:
        """Copy every object under ``source_key`` to ``dst_key``.

        Args:
            source_key: Source S3 key prefix.
            dst_key: Destination S3 key prefix.
            bucket_name: Bucket to copy within. Defaults to this client's bucket.

        Raises:
            S3Exception: If the source prefix does not exist.
        """
        bucket_name = bucket_name if bucket_name is not None else self._bucket_name
        source_prefix = self._normalize_prefix(source_key)
        destination_prefix = self._normalize_prefix(dst_key)
        if not self._list_prefix_objects(
            source_prefix, bucket_name=bucket_name, limit=1
        ):
            raise S3Exception(
                f'S3Client: source prefix does not exist: {source_key}',
            )

        def _execute() -> None:
            for obj in self._list_prefix_objects(
                source_prefix, bucket_name=bucket_name
            ):
                src_key = obj['Key']
                if src_key.endswith('/'):
                    continue
                relative = src_key[len(source_prefix) :]
                if not relative:
                    continue
                self._s3_client.copy_object(
                    Bucket=bucket_name,
                    Key=f'{destination_prefix}{relative}',
                    CopySource={'Bucket': bucket_name, 'Key': src_key},
                )

        self._try_catch('copy folder', _execute)

    def _normalize_prefix(self, prefix: str) -> str:
        """Return ``prefix`` with a trailing slash and no leading slash."""
        stripped = prefix.strip().strip('/')
        if not stripped:
            raise S3Exception('S3Client: prefix is empty.')
        return f'{stripped}/'

    def _list_prefix_objects(
        self,
        prefix: str,
        bucket_name: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> list[Dict[str, Any]]:
        """Return objects under ``prefix``, optionally capped by ``limit``."""
        bucket = bucket_name if bucket_name is not None else self._bucket_name

        def _execute() -> list[Dict[str, Any]]:
            objects: list[Dict[str, Any]] = []
            paginator = self._s3_client.get_paginator('list_objects_v2')
            for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
                for item in page.get('Contents', []):
                    objects.append(item)
                    if limit is not None and len(objects) >= limit:
                        return objects
            return objects

        return self._try_catch('list prefix', _execute)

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
