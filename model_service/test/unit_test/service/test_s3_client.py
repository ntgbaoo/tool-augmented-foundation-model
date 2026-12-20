from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import NoCredentialsError

from model_service.src.exception.aws_exception import S3Exception
from model_service.src.service.s3.s3_client import S3Client


@pytest.fixture
def s3_client() -> tuple[S3Client, MagicMock]:
    boto_client = MagicMock()
    with patch(
        'model_service.src.service.s3.s3_client.boto3.client',
        return_value=boto_client,
    ):
        client = S3Client(bucket_name='test-bucket', region_name='us-east-1')
    return client, boto_client


def test_get_object_bytes_reads_and_closes_body(
    s3_client: tuple[S3Client, MagicMock],
) -> None:
    client, boto_client = s3_client
    body = MagicMock()
    body.read.return_value = b'image-bytes'
    boto_client.get_object.return_value = {'Body': body}

    assert client.get_object_bytes('images/cat.jpg') == b'image-bytes'
    boto_client.get_object.assert_called_once_with(
        Bucket='test-bucket',
        Key='images/cat.jpg',
    )
    body.close.assert_called_once()


def test_get_object_bytes_rejects_empty_key(
    s3_client: tuple[S3Client, MagicMock],
) -> None:
    client, boto_client = s3_client

    with pytest.raises(S3Exception, match='object key is empty'):
        client.get_object_bytes('')

    boto_client.get_object.assert_not_called()


def test_get_object_bytes_wraps_credential_errors(
    s3_client: tuple[S3Client, MagicMock],
) -> None:
    client, boto_client = s3_client
    boto_client.get_object.side_effect = NoCredentialsError()

    with pytest.raises(S3Exception, match='invalid credentials'):
        client.get_object_bytes('images/cat.jpg')
