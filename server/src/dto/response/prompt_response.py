from pydantic import Field
from server.src.dto.response.response_base import ResponseBase


class PromptResponse(ResponseBase):
    prompt_request_id: str = Field(
        ..., description='The id of the prompt request', min_length=1
    )
