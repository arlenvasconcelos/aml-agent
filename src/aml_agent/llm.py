from langchain_core.language_models import BaseChatModel

from aml_agent.config import Provider, Settings


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """The agent's model, as named in settings. The rest of the code only sees BaseChatModel."""
    settings = settings or Settings()
    return _build(settings.llm_provider, settings.llm_model, settings)


def get_judge_model(settings: Settings | None = None) -> BaseChatModel:
    """The eval judge's model, which can come from a different provider than the agent's."""
    settings = settings or Settings()
    return _build(settings.judge_provider, settings.judge_model, settings)


def _build(provider: Provider, model: str, settings: Settings) -> BaseChatModel:
    match provider:
        case "ollama":
            from langchain_ollama import ChatOllama

            return ChatOllama(
                model=model,
                base_url=settings.ollama_base_url,
                temperature=settings.llm_temperature,
                num_predict=settings.llm_max_tokens,
                client_kwargs={"timeout": settings.llm_timeout_seconds},
            )
        case "openai":
            from langchain_openai import ChatOpenAI

            if settings.openai_api_key is None:
                raise ValueError(
                    "OpenAI models need an API key: set OPENAI_API_KEY in aml-agent/.env."
                )
            return ChatOpenAI(
                model=model,
                api_key=settings.openai_api_key,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
                timeout=settings.llm_timeout_seconds,
                # Current OpenAI models only support tool calls with reasoning via Responses.
                use_responses_api=True,
            )

    raise ValueError(f"Unsupported LLM provider: {provider}")
