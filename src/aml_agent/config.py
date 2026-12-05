from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, read from environment variables (prefix AML_) or a .env file."""

    model_config = SettingsConfigDict(env_prefix="AML_", env_file=".env", extra="ignore")

    llm_provider: Literal["ollama"] = "ollama"
    llm_model: str = "gpt-oss:20b"
    llm_temperature: float = 0.0
    ollama_base_url: str = "http://localhost:11434"
