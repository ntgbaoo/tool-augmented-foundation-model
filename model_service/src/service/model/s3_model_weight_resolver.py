import logging
import shutil
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from model_service.src.exception.model import S3ModelWeightResolverInvalidPath
from model_service.src.service.s3.s3_client import S3Client
from model_service.src.service.sagemaker.sagemaker_client import SageMakerClient
from model_service.src.service.sagemaker.sagemaker_model import (
    SageMakerListModelPackagesResponse,
    SageMakerModelApprovalStatus,
    SageMakerModelPackageStatus,
    SageMakerModelPackageSummary,
    SageMakerSortCriteria,
)
from model_service.src.utils.model_weight_util import (
    extract_archive,
    resolve_extracted_weights_dir,
)


class S3ModelWeightResolver:
    """Keeps local model weights in sync with S3 and the SageMaker model registry."""

    def __init__(
        self,
        sagemaker_client: SageMakerClient,
        s3_client: S3Client,
        root_s3_model_registry: str,
        root_local_model_registry: str,
    ) -> None:
        """Store the clients and registry roots used to resolve weights.

        Args:
            sagemaker_client: Client used to list approved model packages.
            s3_client: Client used to read and write serving weights.
            root_s3_model_registry: S3 key prefix for registered model weights.
            root_local_model_registry: Local directory that holds resolved weights.
        """
        self._sagemaker_client = sagemaker_client
        self._s3_client = s3_client
        self._root_s3_model_registry = root_s3_model_registry.rstrip('/')
        self._root_local_model_registry = root_local_model_registry.rstrip('/')

    def compute_model_local_path(self, model_id: str) -> str:
        """Return the local directory path for ``model_id``.

        Args:
            model_id: Registered model id.

        Returns:
            str: Local path under the model registry root.

        Raises:
            S3ModelWeightResolverInvalidPath: If ``model_id`` is empty.
        """
        if model_id is None or len(model_id.strip()) == 0:
            raise S3ModelWeightResolverInvalidPath(
                'S3ModelWeightResolver.compute_model_local_path: '
                'model id must not be None or empty'
            )

        return f'{self._root_local_model_registry}/{model_id.strip()}'

    def compute_model_s3_key(self, model_id: str) -> str:
        """Return the S3 key prefix for ``model_id``.

        Args:
            model_id: Registered model id.

        Returns:
            str: S3 key under the model registry root.

        Raises:
            S3ModelWeightResolverInvalidPath: If ``model_id`` is empty.
        """
        if model_id is None or len(model_id.strip()) == 0:
            raise S3ModelWeightResolverInvalidPath(
                'S3ModelWeightResolver.compute_model_s3_key: '
                'model id must not be None or empty'
            )

        return f'{self._root_s3_model_registry}/{model_id.strip()}'

    def resolve_model_weight(
        self,
        init_weight: Callable[[], None],
        model_id: str,
    ) -> None:
        """Resolve the latest weights for ``model_id`` into the local registry.

        Approved SageMaker packages are published to S3 when they are newer than
        the serving prefix. Local files are then downloaded, or bootstrapped with
        ``init_weight`` when no serving weights exist yet.

        Args:
            init_weight: Callback that writes base weights into the local directory.
            model_id: Registered model id.

        Raises:
            S3ModelWeightResolverInvalidPath: If the local path is not a directory.
        """
        local_dir_path = Path(self.compute_model_local_path(model_id))

        if local_dir_path.exists() and not local_dir_path.is_dir():
            raise S3ModelWeightResolverInvalidPath(
                internal_error_message=(
                    'S3ModelWeightResolver: provided path - '
                    f'{str(local_dir_path)} is not a directory'
                )
            )

        model_package = self._retrieve_latest_model_package(model_id)
        s3_model_key = self.compute_model_s3_key(model_id)

        if model_package is not None:
            self._sync_model_weight_model_package_and_s3(s3_model_key, model_package)

        if self._s3_client.check_prefix_exists(s3_model_key):
            self._sync_model_weight_s3_local(local_dir_path, s3_model_key)
        else:
            self.bootstrap_model_weight(local_dir_path, s3_model_key, init_weight)

    def _sync_model_weight_s3_local(
        self, local_dir_path: Path, s3_model_key: str
    ) -> None:
        """Download serving weights when S3 is newer than the local directory.

        Args:
            local_dir_path: Local directory that should hold the weights.
            s3_model_key: S3 key prefix of the serving weights.
        """
        s3_model_weight_last_update = self._s3_client.get_prefix_last_modified(
            s3_model_key
        )
        local_model_weight_modified_at = self._local_last_modified(local_dir_path)
        need_sync = local_model_weight_modified_at is None or (
            local_model_weight_modified_at < self._as_utc(s3_model_weight_last_update)
        )

        if need_sync:
            if local_dir_path.exists():
                shutil.rmtree(local_dir_path)
            self._s3_client.download_prefix(s3_model_key, local_dir_path)

    def _sync_model_weight_model_package_and_s3(
        self, s3_model_key: str, model_package: SageMakerModelPackageSummary
    ) -> None:
        """Publish an approved model package to S3 when it is newer than serving weights.

        Args:
            s3_model_key: S3 key prefix of the serving weights.
            model_package: Latest approved SageMaker model package.
        """
        latest_model_package_approval_time = model_package.last_modified_time
        prefix_exists = self._s3_client.check_prefix_exists(s3_model_key)
        if prefix_exists:
            s3_model_weight_last_update = self._s3_client.get_prefix_last_modified(
                s3_model_key
            )
            if self._as_utc(s3_model_weight_last_update) >= self._as_utc(
                latest_model_package_approval_time
            ):
                return

        latest_model_weight_key = self._sagemaker_client.get_model_s3_key(
            model_package.model_package_arn
        )
        self._publish_model_package_weights(latest_model_weight_key, s3_model_key)

    def _publish_model_package_weights(
        self, artifact_key: str, s3_model_key: str
    ) -> None:
        """Copy approved package artifacts into the serving prefix."""
        if self._s3_client.check_prefix_exists(s3_model_key):
            self._s3_client.delete_prefix(s3_model_key)

        if artifact_key.endswith('.tar.gz'):
            self._publish_tar_gz_weights(artifact_key, s3_model_key)
            return

        self._s3_client.copy_folder(artifact_key, s3_model_key)

    def _publish_tar_gz_weights(self, artifact_key: str, s3_model_key: str) -> None:
        """Extract a SageMaker ``model.tar.gz`` artifact into the serving prefix."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            archive_path = temp_path / 'model.tar.gz'
            extract_dir = temp_path / 'extracted'
            extract_dir.mkdir()
            self._s3_client.download_file(artifact_key, archive_path)
            with tarfile.open(archive_path, 'r:gz') as archive:
                extract_archive(archive, extract_dir)
            weights_dir = resolve_extracted_weights_dir(extract_dir)
            self._s3_client.upload_prefix(s3_model_key, weights_dir)

    def _retrieve_latest_model_package(
        self, model_id: str
    ) -> Optional[SageMakerModelPackageSummary]:
        """Return the newest approved, completed model package for ``model_id``.

        Args:
            model_id: Registered model id.

        Returns:
            SageMakerModelPackageSummary | None: Latest package, or ``None`` if none exist.
        """
        model_packages: SageMakerListModelPackagesResponse = (
            self._sagemaker_client.list_model_packages(
                model_package_group_name=self._model_package_group_name(model_id),
                model_approval_status=SageMakerModelApprovalStatus.APPROVED,
                model_package_status=SageMakerModelPackageStatus.COMPLETED,
                sort_by=SageMakerSortCriteria.CREATION_TIME,
                descending=True,
                max_results=1,
            )
        )

        if not model_packages.model_package_summary_list:
            logging.info(
                'S3ModelWeightResolver: no model package %s exist on Model registry on SageMaker',
                model_id,
            )
            return None

        return model_packages.model_package_summary_list[0]

    def bootstrap_model_weight(
        self,
        local_dir_path: Path,
        s3_model_key: str,
        init_weight: Callable[[], None],
    ) -> None:
        """Create local weights when needed and upload them to the serving prefix.

        Args:
            local_dir_path: Local directory that should hold the weights.
            s3_model_key: S3 key prefix that should receive the weights.
            init_weight: Callback that writes base weights when the local directory is empty.

        Raises:
            S3ModelWeightResolverInvalidPath: If ``init_weight`` fails.
        """
        logging.info(
            'S3ModelWeightResolver: bootstrapping model weight at %s',
            str(local_dir_path),
        )
        local_dir_path.mkdir(parents=True, exist_ok=True)
        is_empty = not any(local_dir_path.iterdir())
        if is_empty:
            try:
                init_weight()
            except Exception as e:
                raise S3ModelWeightResolverInvalidPath(
                    internal_error_message=(
                        f'S3ModelWeightResolver: model failed to init model weight: {e}'
                    )
                ) from e
        self._s3_client.upload_prefix(s3_model_key, local_dir_path)

    @staticmethod
    def _model_package_group_name(model_id: str) -> str:
        """Return the SageMaker model package group for ``model_id``."""
        normalized = model_id.strip()
        if normalized == 'google/efficientnet-b0':
            return 'tafm-efficientnet-b0'
        return normalized.replace('/', '-')

    @staticmethod
    def _local_last_modified(local_dir_path: Path) -> Optional[datetime]:
        """Return the newest local weight-file modification time."""
        if not local_dir_path.exists():
            return None
        mtimes = [
            path.stat().st_mtime for path in local_dir_path.rglob('*') if path.is_file()
        ]
        if not mtimes:
            return None
        return datetime.fromtimestamp(max(mtimes), tz=timezone.utc)

    @staticmethod
    def _as_utc(value: datetime) -> datetime:
        """Return ``value`` as a timezone-aware UTC datetime."""
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
