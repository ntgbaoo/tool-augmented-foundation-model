from pydantic import Field
from server.src.dto.response.response_base import ResponseBase
from server.src.model.prompt_model import PromptResponseModel


class PromptResponse(ResponseBase):
    prompt_request_id: str = Field(
        ..., description='The id of the prompt request', min_length=1
    )
    prompt_response_id: str = Field(
        ..., description='The id of the prompt response', min_length=1
    )
    result: str = Field(..., description='The result of the prompt', min_length=1)

    @classmethod
    def from_prompt_response_model(
        self, prompt_response_model: PromptResponseModel
    ) -> 'PromptResponse':
        return PromptResponse(
            prompt_request_id=prompt_response_model.prompt_request_id,
            prompt_response_id=prompt_response_model.prompt_response_id,
            result=prompt_response_model.response,
        )
