import asyncio
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import (
    ClientError,
    ConnectionClosedError,
    ConnectTimeoutError,
    DataNotFoundError,
    EndpointConnectionError,
    NoCredentialsError,
    ParamValidationError,
    PartialCredentialsError,
    ReadTimeoutError,
)

from chatbot.src.dto.request.media import ImageMedia
from chatbot.src.exception.aws_exception import S3_USER_ERROR_MESSAGE, S3Exception
from chatbot.src.exception.base import AppError, ErrorCode
from chatbot.src.service.media_artifacts.s3 import S3Client

BUCKET_NAME = 'test-bucket'
REGION_NAME = 'us-east-1'


@pytest.fixture
def s3_mocks() -> tuple[S3Client, MagicMock, MagicMock]:
    mock_s3_client = MagicMock(
        put_object=MagicMock(),
        generate_presigned_url=MagicMock(return_value='https://example.com/presigned'),
    )
    with patch(
        'chatbot.src.service.media_artifacts.s3.boto3.client',
        return_value=mock_s3_client,
    ) as mock_boto3:
        client = S3Client(bucket_name=BUCKET_NAME, region_name=REGION_NAME)
        yield client, mock_s3_client, mock_boto3


def _client_error(code: str, message: str) -> ClientError:
    return ClientError(
        {'Error': {'Code': code, 'Message': message}, 'ResponseMetadata': {}},
        'S3Operation',
    )


def _image_media() -> ImageMedia:
    return ImageMedia(content_type='image/png', data=b'png-bytes')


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
    media = _image_media()

    client.upload_media_artifact(media, 'smoke-tests/demo.png')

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


@pytest.mark.parametrize(
    'side_effect',
    [
        NoCredentialsError(),
        PartialCredentialsError(provider='env', cred_var='AWS_SECRET_ACCESS_KEY'),
    ],
)
def test_upload_raises_s3_exception_for_credential_errors(
    s3_mocks: tuple[S3Client, MagicMock, MagicMock],
    side_effect: Exception,
) -> None:
    client, mock_s3_client, _ = s3_mocks
    mock_s3_client.put_object.side_effect = side_effect

    with pytest.raises(
        S3Exception, match='invalid credentials for upload artifact'
    ) as exc_info:
        client.upload_media_artifact(_image_media(), 'smoke-tests/demo.png')

    assert exc_info.value.__cause__ is side_effect
    assert exc_info.value.user_error_message == S3_USER_ERROR_MESSAGE


def test_upload_raises_s3_exception_for_param_validation_error(
    s3_mocks: tuple[S3Client, MagicMock, MagicMock],
) -> None:
    client, mock_s3_client, _ = s3_mocks
    error = ParamValidationError(report='invalid bucket')
    mock_s3_client.put_object.side_effect = error

    with pytest.raises(
        S3Exception, match='invalid parameters for upload artifact'
    ) as exc_info:
        client.upload_media_artifact(_image_media(), 'smoke-tests/demo.png')

    assert exc_info.value.__cause__ is error


@pytest.mark.parametrize(
    'side_effect',
    [
        EndpointConnectionError(endpoint_url='https://s3.amazonaws.com'),
        ConnectTimeoutError(endpoint_url='https://s3.amazonaws.com'),
        ReadTimeoutError(endpoint_url='https://s3.amazonaws.com'),
        ConnectionClosedError(endpoint_url='https://s3.amazonaws.com'),
    ],
)
def test_upload_raises_s3_exception_for_connection_errors(
    s3_mocks: tuple[S3Client, MagicMock, MagicMock],
    side_effect: Exception,
) -> None:
    client, mock_s3_client, _ = s3_mocks
    mock_s3_client.put_object.side_effect = side_effect

    with pytest.raises(S3Exception, match='connection issues') as exc_info:
        client.upload_media_artifact(_image_media(), 'smoke-tests/demo.png')

    assert exc_info.value.__cause__ is side_effect


def test_upload_raises_s3_exception_for_client_error(
    s3_mocks: tuple[S3Client, MagicMock, MagicMock],
) -> None:
    client, mock_s3_client, _ = s3_mocks
    error = _client_error('AccessDenied', 'Access Denied')
    mock_s3_client.put_object.side_effect = error

    with pytest.raises(S3Exception, match='AWS API error') as exc_info:
        client.upload_media_artifact(_image_media(), 'smoke-tests/demo.png')

    assert exc_info.value.__cause__ is error


def test_upload_raises_s3_exception_for_botocore_error(
    s3_mocks: tuple[S3Client, MagicMock, MagicMock],
) -> None:
    client, mock_s3_client, _ = s3_mocks
    error = DataNotFoundError(data_path='missing-config')
    mock_s3_client.put_object.side_effect = error

    with pytest.raises(S3Exception, match='AWS API error') as exc_info:
        client.upload_media_artifact(_image_media(), 'smoke-tests/demo.png')

    assert exc_info.value.__cause__ is error


def test_upload_raises_s3_exception_for_unexpected_error(
    s3_mocks: tuple[S3Client, MagicMock, MagicMock],
) -> None:
    client, mock_s3_client, _ = s3_mocks
    error = RuntimeError('network down')
    mock_s3_client.put_object.side_effect = error

    with pytest.raises(S3Exception, match='unexpected error') as exc_info:
        client.upload_media_artifact(_image_media(), 'smoke-tests/demo.png')

    assert exc_info.value.__cause__ is error


def test_upload_reraises_app_error(
    s3_mocks: tuple[S3Client, MagicMock, MagicMock],
) -> None:
    client, mock_s3_client, _ = s3_mocks

    class CustomAppError(AppError):
        error_code = ErrorCode.INTERNAL_ERROR
        status_code = 500
        default_user_error_message = 'Internal server error'

    error = CustomAppError('already handled')
    mock_s3_client.put_object.side_effect = error

    with pytest.raises(CustomAppError, match='already handled'):
        client.upload_media_artifact(_image_media(), 'smoke-tests/demo.png')


def test_presigned_get_url_raises_s3_exception_for_client_error(
    s3_mocks: tuple[S3Client, MagicMock, MagicMock],
) -> None:
    client, mock_s3_client, _ = s3_mocks
    error = _client_error('InvalidAccessKeyId', 'invalid key')
    mock_s3_client.generate_presigned_url.side_effect = error

    with pytest.raises(S3Exception, match='AWS API error') as exc_info:
        client.presigned_get_url('smoke-tests/demo.png')

    assert exc_info.value.__cause__ is error


def test_upload_media_artifact_async_calls_put_object(
    s3_mocks: tuple[S3Client, MagicMock, MagicMock],
) -> None:
    client, mock_s3_client, _ = s3_mocks
    media = _image_media()

    asyncio.run(client.upload_media_artifact_async(media, 'async/demo.png'))

    mock_s3_client.put_object.assert_called_once_with(
        Bucket=BUCKET_NAME,
        Key='async/demo.png',
        Body=b'png-bytes',
        ContentType='image/png',
    )


def test_presigned_get_url_async_returns_generated_url(
    s3_mocks: tuple[S3Client, MagicMock, MagicMock],
) -> None:
    client, mock_s3_client, _ = s3_mocks

    url = asyncio.run(
        client.presigned_get_url_async('async/object.png', expires_in=120),
    )

    assert url == 'https://example.com/presigned'
    mock_s3_client.generate_presigned_url.assert_called_once_with(
        'get_object',
        Params={'Bucket': BUCKET_NAME, 'Key': 'async/object.png'},
        ExpiresIn=120,
    )


def test_init_raises_s3_exception_when_boto3_client_fails() -> None:
    error = NoCredentialsError()
    with patch(
        'chatbot.src.service.media_artifacts.s3.boto3.client',
        side_effect=error,
    ):
        with pytest.raises(
            S3Exception, match='invalid credentials for client initialization'
        ) as exc_info:
            S3Client(bucket_name=BUCKET_NAME, region_name=REGION_NAME)

    assert exc_info.value.__cause__ is error
