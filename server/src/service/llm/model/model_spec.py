from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class LLMModelProvider(str, Enum):
    """Registered vendors for chat/completion LLMs."""

    GEMINI = 'gemini'
    # Use Gemini only for now since Gemini offers free tier for development.
    # OPENAI = "openai"
    # ANTHROPIC = "anthropic"
    # OLLAMA = "ollama"


class GeminiModel(str, Enum):
    """Available Gemini model names."""

    GEMINI_3_1_FLASH_LITE = 'gemini-3.1-flash-lite'
    GEMINI_3_1_FLASH = 'gemini-3.1-flash'
    GEMINI_3_1_FLASH_PRO = 'gemini-3.1-flash-pro'
    GEMINI_3_1_FLASH_PRO_PLUS = 'gemini-3.1-flash-pro-plus'


class LLMModelSpec(BaseModel):
    """Model specification for LLM models.

    Attributes:
        provider: The provider of the model.
        model_name: The name of the model.
        temperature: The temperature of the model.
        max_tokens: The maximum number of tokens for the model.
    """

    provider: LLMModelProvider
    model_name: str = Field(..., min_length=1)
    temperature: float = Field(..., ge=0.0, le=1.0)
    max_tokens: Optional[int] = None
