from typing import List, Optional

from pydantic import Field
from server.src.dto.request.request_base import RequestBase
from server.src.global_config import GlobalConfig
from server.src.schema.attachment import AttachmentUnion

global_config = GlobalConfig()


class PromptRequest(RequestBase):
    prompt: str = Field(
        ...,
        description='The prompt to send to the LLM',
        min_length=1,
        max_length=global_config.prompt_max_length,
    )

    attachments: Optional[List[AttachmentUnion]] = Field(
        default_factory=list,
        description='Optional file attachments included with the prompt',
    )
