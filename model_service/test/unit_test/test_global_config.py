from model_service.src.global_config import GlobalConfig


def test_s3_uri_helpers_strip_slashes() -> None:
    config = GlobalConfig()

    assert config.s3_uri('/models/') == f's3://{config.s3_bucket_name}/models'
    assert config.model_weights_s3_uri == config.s3_uri(config.model_weights_s3_prefix)
    assert config.finetune_dataset_s3_uri == config.s3_uri(
        config.finetune_dataset_s3_prefix
    )
    assert config.sagemaker_submit_s3_uri == config.s3_uri(
        config.sagemaker_submit_s3_prefix
    )
    assert config.sagemaker_output_s3_uri == config.s3_uri(
        config.sagemaker_output_s3_prefix
    )
    assert config.finetune_configs_path.is_absolute()
