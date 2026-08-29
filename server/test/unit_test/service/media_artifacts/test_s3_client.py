from unittest.mock import MagicMock, patch

import pytest
from server.src.dto.request.attachment import ImageAttachment
from server.src.service.media_artifacts.s3 import S3Client

BUCKET_NAME = 'test-bucket'
REGION_NAME = 'us-east-1'


@pytest.fixture
def s3_mocks() -> tuple[S3Client, MagicMock, MagicMock]:
    mock_s3_client = MagicMock(
        put_object=MagicMock(),
        generate_presigned_url=MagicMock(return_value='https://example.com/presigned'),
    )
    with patch(
        'server.src.service.media_artifacts.s3.boto3.client',
        return_value=mock_s3_client,
    ) as mock_boto3:
        client = S3Client(bucket_name=BUCKET_NAME, region_name=REGION_NAME)
        yield client, mock_s3_client, mock_boto3


def test_init_creates_boto3_s3_client(
    s3_mocks: tuple[S3Client, MagicMock, MagicMock],
) -> None:
    client, mock_s3_client, mock_boto3 = s3_mocks

    mock_boto3.assert_called_once_with('s3', region_name=REGION_NAME)
    assert client._s3_client is mock_s3_client


def test_upload_media_artifact_calls_put_object(
    s3_mocks: tuple[S3Client, MagicMock, MagicMock],
) -> None:
    client, mock_s3_client, _ = s3_mocks
    attachment = ImageAttachment(content_type='image/png', data=b'png-bytes')

    client.upload_media_artifact(attachment, 'smoke-tests/demo.png')

    mock_s3_client.put_object.assert_called_once_with(
        Bucket=BUCKET_NAME,
        Key='smoke-tests/demo.png',
        Body=b'png-bytes',
        ContentType='image/png',
    )


def test_presigned_get_url_returns_generated_url(
    s3_mocks: tuple[S3Client, MagicMock, MagicMock],
) -> None:
    client, mock_s3_client, _ = s3_mocks

    url = client.presigned_get_url('smoke-tests/demo.png', expires_in=300)

    assert url == 'https://example.com/presigned'
    mock_s3_client.generate_presigned_url.assert_called_once_with(
        'get_object',
        Params={'Bucket': BUCKET_NAME, 'Key': 'smoke-tests/demo.png'},
        ExpiresIn=300,
    )


def test_presigned_get_url_default_expiry(
    s3_mocks: tuple[S3Client, MagicMock, MagicMock],
) -> None:
    client, mock_s3_client, _ = s3_mocks

    client.presigned_get_url('artifacts/object.png')

    mock_s3_client.generate_presigned_url.assert_called_once_with(
        'get_object',
        Params={'Bucket': BUCKET_NAME, 'Key': 'artifacts/object.png'},
        ExpiresIn=3600,
    )
