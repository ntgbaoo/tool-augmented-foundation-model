from datetime import datetime, timezone
from uuid import uuid4

from server.src.dto.response.prompt_response import PromptResponse
from server.src.model.prompt_model import PromptResponseModel


def test_from_prompt_response_model_maps_fields() -> None:
    prompt_request_id = str(uuid4())
    prompt_response_id = str(uuid4())
    model = PromptResponseModel(
        prompt_request_id=prompt_request_id,
        prompt_response_id=prompt_response_id,
        response='Processed prompt: hello',
        created_at=datetime.now(timezone.utc),
    )

    dto = PromptResponse.from_prompt_response_model(model)

    assert dto.prompt_request_id == prompt_request_id
    assert dto.prompt_response_id == prompt_response_id
    assert dto.result == 'Processed prompt: hello'
