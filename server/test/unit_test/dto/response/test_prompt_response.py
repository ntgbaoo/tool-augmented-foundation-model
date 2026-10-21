from uuid import uuid4

from server.src.dto.response.prompt_response import PromptResponse


def test_prompt_response_serializes_prompt_request_id() -> None:
    prompt_request_id = str(uuid4())

    dto = PromptResponse(prompt_request_id=prompt_request_id)

    assert dto.model_dump(mode='json') == {
        'prompt_request_id': prompt_request_id,
    }
