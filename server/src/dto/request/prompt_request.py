from typing import List, Optional

from pydantic import Field
from server.src.dto.request.media import MediaUnion
from server.src.dto.request.request_base import RequestBase
from server.src.global_config import GlobalConfig

global_config = GlobalConfig()


class PromptRequest(RequestBase):
    prompt: str = Field(
        ...,
        description='The prompt to send to the LLM',
        min_length=1,
        max_length=global_config.prompt_max_length,
    )

    media: Optional[List[MediaUnion]] = Field(
        default=None,
        description='Optional media included with the prompt',
    )
