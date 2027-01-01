import tarfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from model_service.src.service.model.model_definition.efficientnet.EfficientNet import (
    MODEL_ID,
    EfficientNet,
    EfficientNetFinetuneRequest,
)
from model_service.src.service.sagemaker.sagemaker_model import (
    SageMakerTrainingJobConfig,
)


def _model(tmp_path: Path) -> EfficientNet:
    resolver = MagicMock()
    resolver.compute_model_local_path.return_value = str(tmp_path / 'weights')
    return EfficientNet.model_construct(
        s3_client=MagicMock(),
        sagemaker_client=MagicMock(),
        s3_model_weight_resolver=resolver,
        root_s3_sagemaker_submit_directory='s3://bucket/local/sagemaker/submit',
    )


def _request() -> EfficientNetFinetuneRequest:
    return EfficientNetFinetuneRequest(
        job_name='job-1',
        hyperparameters={'epochs': 1},
        sagemaker_training_job_config=SageMakerTrainingJobConfig(
            training_image='image',
            dataset_s3_key='dataset',
            model_s3_key='model',
            instance_type='ml.g4dn.xlarge',
            instance_count=1,
            volume_size_in_gb=30,
            max_runtime_in_seconds=3600,
            use_spot=False,
        ),
    )


def test_efficientnet_exposes_finetune_schema_and_script() -> None:
    assert EfficientNet.get_model_id() == MODEL_ID
    assert EfficientNet.get_finetune_request_model() is EfficientNetFinetuneRequest
    assert EfficientNet.get_sagemaker_finetune_script_path().name == (
        'sagemaker_finetune.py'
    )


def test_submit_directory_key_strips_s3_uri(tmp_path: Path) -> None:
    model = _model(tmp_path)

    assert model._submit_directory_key() == 'local/sagemaker/submit'

    model.root_s3_sagemaker_submit_directory = '/local/submit/'
    assert model._submit_directory_key() == 'local/submit'


def test_build_sourcedir_archive_contains_training_script(tmp_path: Path) -> None:
    script = tmp_path / 'sagemaker_finetune.py'
    script.write_text('print(1)', encoding='utf-8')

    archive_path = EfficientNet._build_sourcedir_archive(script)
    try:
        with tarfile.open(archive_path, 'r:gz') as archive:
            assert archive.getnames() == ['sagemaker_finetune.py']
    finally:
        archive_path.unlink(missing_ok=True)


def test_finetune_uploads_script_and_starts_training_job(tmp_path: Path) -> None:
    model = _model(tmp_path)
    request = _request()

    response = model.finetune(request)

    assert response.model_id == MODEL_ID
    assert response.job_name == 'job-1'
    model.s3_model_weight_resolver.resolve_model_weight.assert_called_once()
    model.s3_client.upload_file.assert_called_once()
    upload_key = model.s3_client.upload_file.call_args.args[0]
    assert upload_key == 'local/sagemaker/submit/job-1/sourcedir.tar.gz'
    model.sagemaker_client.create_training_job.assert_called_once_with(
        training_job_name='job-1',
        training_job_config=request.sagemaker_training_job_config,
        training_hyperparameters={'epochs': 1},
        training_script='sagemaker_finetune.py',
        tags={
            'model_id': MODEL_ID,
            'model_package_group': request.model_package_group,
            'approval_status': 'PendingManualApproval',
        },
    )


def test_finetune_deletes_archive_when_upload_fails(tmp_path: Path) -> None:
    model = _model(tmp_path)
    created: list[Path] = []
    original = EfficientNet._build_sourcedir_archive

    def _capture(script: Path) -> Path:
        archive_path = original(script)
        created.append(archive_path)
        return archive_path

    model.s3_client.upload_file.side_effect = RuntimeError('upload failed')

    with patch.object(EfficientNet, '_build_sourcedir_archive', side_effect=_capture):
        try:
            model.finetune(_request())
        except RuntimeError:
            pass

    assert created
    assert not created[0].exists()
    model.sagemaker_client.create_training_job.assert_not_called()


def test_init_base_weights_downloads_snapshot(tmp_path: Path) -> None:
    model = _model(tmp_path)

    with patch(
        'model_service.src.service.model.model_definition.efficientnet.'
        'EfficientNet.snapshot_download'
    ) as download:
        model._init_base_weights()

    download.assert_called_once_with(
        repo_id=MODEL_ID,
        local_dir=str(tmp_path / 'weights'),
    )
    assert (tmp_path / 'weights').is_dir()


def test_weights_mtime_and_label_name(tmp_path: Path) -> None:
    missing = tmp_path / 'missing'
    weights = tmp_path / 'weights'
    weights.mkdir()
    (weights / 'config.json').write_text('{}', encoding='utf-8')
    model = MagicMock()
    model.config.id2label = {1: 'tabby', '2': 'tiger'}

    assert EfficientNet._weights_mtime(missing) == -1.0
    assert EfficientNet._weights_mtime(weights) > 0
    assert EfficientNet._label_name(model, 1) == 'tabby'
    assert EfficientNet._label_name(model, 2) == 'tiger'
