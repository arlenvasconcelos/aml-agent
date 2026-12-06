from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, read from environment variables (prefix AML_) or a .env file."""

    model_config = SettingsConfigDict(env_prefix="AML_", env_file=".env", extra="ignore")

    llm_provider: Literal["ollama"] = "ollama"
    llm_model: str = "gpt-oss:20b"
    # None keeps the model's own default. Some models (gpt-oss) loop at temperature 0.
    llm_temperature: float | None = None
    llm_max_tokens: int = 4096
    llm_timeout_seconds: float = 180
    ollama_base_url: str = "http://localhost:11434"
    # A different model from the agent's, so no model grades its own writing.
    judge_model: str = "qwen3:30b"
