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

    # The bank tools come from this MCP server (run `aml-bank-mcp`).
    bank_mcp_url: str = "http://127.0.0.1:8000/mcp"
    # The bearer token the server requires and the agent sends. Only in .env, never in code.
    bank_mcp_token: SecretStr = SecretStr("")

    # Langfuse tracing, self-hosted (see langfuse/). Tracing is off unless both keys are set.
    langfuse_public_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("AML_LANGFUSE_PUBLIC_KEY", "LANGFUSE_PUBLIC_KEY"),
    )
    langfuse_secret_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("AML_LANGFUSE_SECRET_KEY", "LANGFUSE_SECRET_KEY"),
    )
    langfuse_host: str = Field(
        default="http://localhost:3000",
        validation_alias=AliasChoices("AML_LANGFUSE_HOST", "LANGFUSE_HOST"),
    )
