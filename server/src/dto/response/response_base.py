from pydantic import BaseModel
from pydantic.config import ConfigDict


class ResponseBase(BaseModel):
    model_config = ConfigDict(extra='forbid')
