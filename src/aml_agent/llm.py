from langchain_core.language_models import BaseChatModel

from aml_agent.config import Settings


def get_chat_model(settings: Settings | None = None, model: str | None = None) -> BaseChatModel:
    """Build the chat model named in settings, or `model` if given (e.g. the eval judge).

    The rest of the code only sees BaseChatModel.
    """
    settings = settings or Settings()

    match settings.llm_provider:
        case "ollama":
            from langchain_ollama import ChatOllama

            return ChatOllama(
                model=model or settings.llm_model,
                base_url=settings.ollama_base_url,
                temperature=settings.llm_temperature,
                num_predict=settings.llm_max_tokens,
                client_kwargs={"timeout": settings.llm_timeout_seconds},
            )

    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")
