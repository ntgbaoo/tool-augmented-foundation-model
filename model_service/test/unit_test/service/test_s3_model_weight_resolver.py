import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from model_service.src.exception.model import S3ModelWeightResolverInvalidPath
from model_service.src.service.model.s3_model_weight_resolver import (
    S3ModelWeightResolver,
)
from model_service.src.service.sagemaker.sagemaker_model import (
    SageMakerListModelPackagesResponse,
    SageMakerModelPackageStatus,
    SageMakerModelPackageSummary,
)


def _resolver(
    tmp_path: Path,
) -> tuple[S3ModelWeightResolver, MagicMock, MagicMock]:
    sagemaker_client = MagicMock()
    s3_client = MagicMock()
    resolver = S3ModelWeightResolver(
        sagemaker_client=sagemaker_client,
        s3_client=s3_client,
        root_s3_model_registry='models/',
        root_local_model_registry=str(tmp_path / 'local'),
    )
    return resolver, sagemaker_client, s3_client


def _package(modified: datetime) -> SageMakerModelPackageSummary:
    return SageMakerModelPackageSummary(
        model_package_arn='arn:package',
        creation_time=modified,
        last_modified_time=modified,
        model_package_status=SageMakerModelPackageStatus.COMPLETED,
    )


def test_compute_paths_reject_empty_model_id(tmp_path: Path) -> None:
    resolver, _, _ = _resolver(tmp_path)

    with pytest.raises(S3ModelWeightResolverInvalidPath, match='must not be None'):
        resolver.compute_model_local_path('  ')
    with pytest.raises(S3ModelWeightResolverInvalidPath, match='must not be None'):
        resolver.compute_model_s3_key('')


def test_compute_paths_join_registry_roots(tmp_path: Path) -> None:
    resolver, _, _ = _resolver(tmp_path)

    assert resolver.compute_model_s3_key('google/efficientnet-b0') == (
        'models/google/efficientnet-b0'
    )
    assert resolver.compute_model_local_path(' google/efficientnet-b0 ') == (
        f'{tmp_path / "local"}/google/efficientnet-b0'
    )


def test_resolve_model_weight_rejects_file_path(tmp_path: Path) -> None:
    resolver, sagemaker_client, _ = _resolver(tmp_path)
    local_file = tmp_path / 'local' / 'google/efficientnet-b0'
    local_file.parent.mkdir(parents=True)
    local_file.write_text('not-a-dir', encoding='utf-8')
    sagemaker_client.list_model_packages.return_value = (
        SageMakerListModelPackagesResponse()
    )

    with pytest.raises(S3ModelWeightResolverInvalidPath, match='not a directory'):
        resolver.resolve_model_weight(lambda: None, 'google/efficientnet-b0')


def test_resolve_model_weight_bootstraps_when_s3_prefix_is_missing(
    tmp_path: Path,
) -> None:
    resolver, sagemaker_client, s3_client = _resolver(tmp_path)
    sagemaker_client.list_model_packages.return_value = (
        SageMakerListModelPackagesResponse()
    )
    s3_client.check_prefix_exists.return_value = False
    initialized = {'called': False}

    def _init() -> None:
        initialized['called'] = True
        local_dir = Path(resolver.compute_model_local_path('demo'))
        (local_dir / 'config.json').write_text('{}', encoding='utf-8')

    resolver.resolve_model_weight(_init, 'demo')

    assert initialized['called'] is True
    s3_client.upload_prefix.assert_called_once()


def test_resolve_model_weight_downloads_newer_s3_weights(tmp_path: Path) -> None:
    resolver, sagemaker_client, s3_client = _resolver(tmp_path)
    local_dir = Path(resolver.compute_model_local_path('demo'))
    local_dir.mkdir(parents=True)
    weight_file = local_dir / 'config.json'
    weight_file.write_text('old', encoding='utf-8')
    sagemaker_client.list_model_packages.return_value = (
        SageMakerListModelPackagesResponse()
    )
    s3_client.check_prefix_exists.return_value = True
    s3_client.get_prefix_last_modified.return_value = datetime.now(
        timezone.utc
    ) + timedelta(hours=1)

    resolver.resolve_model_weight(lambda: None, 'demo')

    s3_client.download_prefix.assert_called_once()
    s3_client.upload_prefix.assert_not_called()


def test_resolve_model_weight_publishes_newer_approved_package(
    tmp_path: Path,
) -> None:
    resolver, sagemaker_client, s3_client = _resolver(tmp_path)
    approved_at = datetime(2026, 1, 3, tzinfo=timezone.utc)
    sagemaker_client.list_model_packages.return_value = (
        SageMakerListModelPackagesResponse(
            model_package_summary_list=[_package(approved_at)]
        )
    )
    sagemaker_client.get_model_s3_key.return_value = 'packages/demo'
    s3_client.check_prefix_exists.side_effect = [True, True, True]
    s3_client.get_prefix_last_modified.side_effect = [
        datetime(2026, 1, 1, tzinfo=timezone.utc),
        datetime(2026, 1, 3, tzinfo=timezone.utc),
    ]

    resolver.resolve_model_weight(lambda: None, 'demo')

    s3_client.delete_prefix.assert_called_once_with('models/demo')
    s3_client.copy_folder.assert_called_once_with('packages/demo', 'models/demo')


def test_publish_tar_gz_weights_extracts_and_uploads(
    tmp_path: Path,
) -> None:
    resolver, _, s3_client = _resolver(tmp_path)
    archive_source = tmp_path / 'payload'
    archive_source.mkdir()
    (archive_source / 'config.json').write_text('{}', encoding='utf-8')

    def _download(key: str, destination: Path) -> None:
        with tarfile.open(destination, 'w:gz') as archive:
            archive.add(archive_source / 'config.json', arcname='config.json')

    s3_client.download_file.side_effect = _download
    uploaded: dict[str, bool] = {}

    def _upload(prefix: str, source: Path) -> None:
        uploaded['has_config'] = (source / 'config.json').is_file()
        uploaded['prefix'] = prefix == 'models/demo'

    s3_client.upload_prefix.side_effect = _upload

    resolver._publish_tar_gz_weights('packages/model.tar.gz', 'models/demo')

    assert uploaded == {'has_config': True, 'prefix': True}


def test_bootstrap_model_weight_wraps_init_failures(tmp_path: Path) -> None:
    resolver, _, s3_client = _resolver(tmp_path)
    local_dir = tmp_path / 'empty'
    local_dir.mkdir()

    def _fail() -> None:
        raise RuntimeError('download failed')

    with pytest.raises(S3ModelWeightResolverInvalidPath, match='download failed'):
        resolver.bootstrap_model_weight(local_dir, 'models/demo', _fail)

    s3_client.upload_prefix.assert_not_called()


def test_bootstrap_skips_init_when_local_weights_exist(tmp_path: Path) -> None:
    resolver, _, s3_client = _resolver(tmp_path)
    local_dir = tmp_path / 'weights'
    local_dir.mkdir()
    (local_dir / 'config.json').write_text('{}', encoding='utf-8')
    init_weight = MagicMock()

    resolver.bootstrap_model_weight(local_dir, 'models/demo', init_weight)

    init_weight.assert_not_called()
    s3_client.upload_prefix.assert_called_once_with('models/demo', local_dir)


def test_helper_time_and_group_name_normalization() -> None:
    naive = datetime(2026, 1, 2, 3, 4, 5)
    aware = S3ModelWeightResolver._as_utc(naive)

    assert aware.tzinfo == timezone.utc
    assert (
        S3ModelWeightResolver._model_package_group_name(' google/efficientnet-b0 ')
        == 'google-efficientnet-b0'
    )
    assert S3ModelWeightResolver._local_last_modified(Path('/missing')) is None
