from pathlib import Path

from model_service.integration_test.harness import InferenceIntegration

FIXTURE = Path(__file__).parent / 'fixtures' / 'efficientnet' / 'goldfish.jpg'
MODEL_ID = 'google/efficientnet-b0'


def test_efficientnet_classifies_goldfish(inference: InferenceIntegration) -> None:
    """Upload the goldfish image and classify it with EfficientNet-B0."""
    prediction = inference.run_happy_path(
        model_id=MODEL_ID,
        local_artifact=FIXTURE,
    )

    assert prediction['predicted_label'] == 'goldfish, Carassius auratus'
    assert prediction['confidence'] > 0.5
