from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["ollama", "openai"]


class Settings(BaseSettings):
    """Runtime configuration, read from environment variables (prefix AML_) or a .env file."""

    model_config = SettingsConfigDict(
        env_prefix="AML_", env_file=".env", extra="ignore", populate_by_name=True
    )

    llm_provider: Provider = "ollama"
    llm_model: str = "gpt-oss:20b"
    # None keeps the model's own default. Some models (gpt-oss) loop at temperature 0.
    llm_temperature: float | None = None
    # Reasoning models spend output tokens on hidden thinking too, so give them more room.
    llm_max_tokens: int = 4096
    llm_timeout_seconds: float = 180
    ollama_base_url: str = "http://localhost:11434"
    openai_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("AML_OPENAI_API_KEY", "OPENAI_API_KEY")
    )

    # A different model from the agent's, so no model grades its own writing.
    judge_provider: Provider = "ollama"
    judge_model: str = "qwen3:30b"
