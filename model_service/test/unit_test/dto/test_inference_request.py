import pytest
from pydantic import ValidationError

from model_service.src.dto.request.inference_request import InferenceRequest

MODEL_ID = 'google/efficientnet-b0'


def test_inference_request_copies_outer_model_id_when_nested_id_is_omitted() -> None:
    request = InferenceRequest.model_validate(
        {
            'model_id': MODEL_ID,
            'origin': 'web',
            'model_specific_inference_request': {'s3_key': 'images/cat.jpg'},
        }
    )

    assert request.model_specific_inference_request.model_id == MODEL_ID
    assert request.model_specific_inference_request.s3_key == 'images/cat.jpg'


def test_inference_request_rejects_mismatched_model_ids() -> None:
    with pytest.raises(ValidationError):
        InferenceRequest.model_validate(
            {
                'model_id': 'other-model',
                'origin': 'web',
                'model_specific_inference_request': {
                    'model_id': MODEL_ID,
                    's3_key': 'images/cat.jpg',
                },
            }
        )
