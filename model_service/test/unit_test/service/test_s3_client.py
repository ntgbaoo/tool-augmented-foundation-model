from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError, NoCredentialsError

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


def _client_error(code: str) -> ClientError:
    return ClientError({'Error': {'Code': code, 'Message': code}}, 'HeadObject')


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


def test_upload_file_uploads_existing_file(
    s3_client: tuple[S3Client, MagicMock],
    tmp_path: Path,
) -> None:
    client, boto_client = s3_client
    source = tmp_path / 'script.py'
    source.write_text('print(1)', encoding='utf-8')

    client.upload_file('jobs/script.py', source)

    boto_client.upload_file.assert_called_once_with(
        str(source),
        'test-bucket',
        'jobs/script.py',
    )


def test_upload_file_rejects_missing_source(
    s3_client: tuple[S3Client, MagicMock],
    tmp_path: Path,
) -> None:
    client, boto_client = s3_client

    with pytest.raises(S3Exception, match='source is not a file'):
        client.upload_file('jobs/script.py', tmp_path / 'missing.py')

    boto_client.upload_file.assert_not_called()


def test_download_file_creates_parent_directories(
    s3_client: tuple[S3Client, MagicMock],
    tmp_path: Path,
) -> None:
    client, boto_client = s3_client
    destination = tmp_path / 'nested' / 'model.tar.gz'

    client.download_file('models/model.tar.gz', destination)

    boto_client.download_file.assert_called_once_with(
        'test-bucket',
        'models/model.tar.gz',
        str(destination),
    )
    assert destination.parent.is_dir()


def test_download_prefix_skips_folder_placeholders(
    s3_client: tuple[S3Client, MagicMock],
    tmp_path: Path,
) -> None:
    client, boto_client = s3_client
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {
            'Contents': [
                {'Key': 'models/demo/'},
                {'Key': 'models/demo/config.json'},
            ]
        }
    ]
    boto_client.get_paginator.return_value = paginator

    client.download_prefix('models/demo', tmp_path / 'local')

    boto_client.download_file.assert_called_once_with(
        'test-bucket',
        'models/demo/config.json',
        str(tmp_path / 'local' / 'config.json'),
    )


def test_upload_prefix_uploads_nested_files(
    s3_client: tuple[S3Client, MagicMock],
    tmp_path: Path,
) -> None:
    client, boto_client = s3_client
    source = tmp_path / 'weights'
    nested = source / 'nested'
    nested.mkdir(parents=True)
    (source / 'config.json').write_text('{}', encoding='utf-8')
    (nested / 'model.bin').write_bytes(b'weights')

    client.upload_prefix('models/demo', source)

    uploaded = {call.args[2] for call in boto_client.upload_file.call_args_list}
    assert uploaded == {
        'models/demo/config.json',
        'models/demo/nested/model.bin',
    }


def test_upload_prefix_rejects_missing_directory(
    s3_client: tuple[S3Client, MagicMock],
    tmp_path: Path,
) -> None:
    client, _ = s3_client

    with pytest.raises(S3Exception, match='source is not a directory'):
        client.upload_prefix('models/demo', tmp_path / 'missing')


def test_delete_prefix_deletes_listed_keys(
    s3_client: tuple[S3Client, MagicMock],
) -> None:
    client, boto_client = s3_client
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {'Contents': [{'Key': 'models/demo/config.json'}]}
    ]
    boto_client.get_paginator.return_value = paginator

    client.delete_prefix('models/demo')

    boto_client.delete_objects.assert_called_once_with(
        Bucket='test-bucket',
        Delete={'Objects': [{'Key': 'models/demo/config.json'}]},
    )


def test_delete_prefix_skips_empty_listing(
    s3_client: tuple[S3Client, MagicMock],
) -> None:
    client, boto_client = s3_client
    paginator = MagicMock()
    paginator.paginate.return_value = [{}]
    boto_client.get_paginator.return_value = paginator

    client.delete_prefix('models/demo')

    boto_client.delete_objects.assert_not_called()


def test_get_last_modified_returns_timestamp(
    s3_client: tuple[S3Client, MagicMock],
) -> None:
    client, boto_client = s3_client
    modified = datetime(2026, 1, 2, tzinfo=timezone.utc)
    boto_client.head_object.return_value = {'LastModified': modified}

    assert client.get_last_modified('models/demo/config.json') == modified


def test_get_last_modified_requires_timestamp(
    s3_client: tuple[S3Client, MagicMock],
) -> None:
    client, boto_client = s3_client
    boto_client.head_object.return_value = {}

    with pytest.raises(S3Exception, match='LastModified'):
        client.get_last_modified('models/demo/config.json')


def test_get_prefix_last_modified_returns_newest(
    s3_client: tuple[S3Client, MagicMock],
) -> None:
    client, boto_client = s3_client
    older = datetime(2026, 1, 1, tzinfo=timezone.utc)
    newer = datetime(2026, 1, 3, tzinfo=timezone.utc)
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {
            'Contents': [
                {'Key': 'models/demo/a', 'LastModified': older},
                {'Key': 'models/demo/b', 'LastModified': newer},
            ]
        }
    ]
    boto_client.get_paginator.return_value = paginator

    assert client.get_prefix_last_modified('models/demo') == newer


def test_get_prefix_last_modified_rejects_empty_prefix(
    s3_client: tuple[S3Client, MagicMock],
) -> None:
    client, boto_client = s3_client
    paginator = MagicMock()
    paginator.paginate.return_value = [{}]
    boto_client.get_paginator.return_value = paginator

    with pytest.raises(S3Exception, match='no objects found'):
        client.get_prefix_last_modified('models/demo')


def test_check_key_exists_handles_missing_and_errors(
    s3_client: tuple[S3Client, MagicMock],
) -> None:
    client, boto_client = s3_client
    boto_client.head_object.return_value = {}
    assert client.check_key_exists('models/demo/config.json') is True

    boto_client.head_object.side_effect = _client_error('404')
    assert client.check_key_exists('missing') is False

    boto_client.head_object.side_effect = _client_error('AccessDenied')
    with pytest.raises(S3Exception, match='check key exists failed'):
        client.check_key_exists('secret')


def test_check_prefix_exists_uses_first_listed_object(
    s3_client: tuple[S3Client, MagicMock],
) -> None:
    client, boto_client = s3_client
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {'Contents': [{'Key': 'models/demo/config.json'}]}
    ]
    boto_client.get_paginator.return_value = paginator

    assert client.check_prefix_exists('models/demo') is True


def test_copy_folder_copies_relative_keys(
    s3_client: tuple[S3Client, MagicMock],
) -> None:
    client, boto_client = s3_client
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {
            'Contents': [
                {'Key': 'src/'},
                {'Key': 'src/config.json'},
            ]
        }
    ]
    boto_client.get_paginator.return_value = paginator

    client.copy_folder('src', 'dst')

    boto_client.copy_object.assert_called_once_with(
        Bucket='test-bucket',
        Key='dst/config.json',
        CopySource={'Bucket': 'test-bucket', 'Key': 'src/config.json'},
    )


def test_copy_folder_rejects_missing_source(
    s3_client: tuple[S3Client, MagicMock],
) -> None:
    client, boto_client = s3_client
    paginator = MagicMock()
    paginator.paginate.return_value = [{}]
    boto_client.get_paginator.return_value = paginator

    with pytest.raises(S3Exception, match='source prefix does not exist'):
        client.copy_folder('missing', 'dst')


def test_normalize_prefix_rejects_empty_value(
    s3_client: tuple[S3Client, MagicMock],
) -> None:
    client, _ = s3_client

    with pytest.raises(S3Exception, match='prefix is empty'):
        client.check_prefix_exists(' / ')
