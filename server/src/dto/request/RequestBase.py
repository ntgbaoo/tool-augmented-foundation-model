from pydantic import BaseModel
from pydantic.config import ConfigDict


class RequestBase(BaseModel):
    model_config = ConfigDict(extra='forbid')
